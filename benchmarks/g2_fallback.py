"""Extract comparable byte fallback and spelling overhead from Raul's G2 bake-off."""
import argparse
import csv
import hashlib
import struct
from pathlib import Path

from rai_superbpe import EXTERNAL

from .common import ROOT, read, sha, write
from .coverage_g2 import paired
from .g2_audit import (
    DEFAULT_B,
    MANIFEST,
    PROFILES,
    REGIONAL,
    REGISTRY,
    RELEASE,
    REUSE,
    UNICODE,
)
from .g2_controls import LOCAL, profile_entries
from .g2_figures import FOCUS, figure, leaderboard, spelling
from .parallel import save


def vectors(counts):
    n = counts["docs"]
    out = {k: counts["tokens"][k] for k in ("normalised", "original", "cedilla", "stripped")}
    for source, label in (("partial_tokens", "partial"), ("unk_tokens", "unk")):
        for variant in ("normalised", "original"):
            sparse = counts[source][variant]
            out[label + "_" + variant] = [sparse.get(str(i), 0) for i in range(n)]
    out["affected_docs"] = [int(x > 0) for x in out["partial_normalised"]]
    for label, indices in (("inexact_docs", counts["roundtrip_failures"]["normalised"]),
                           ("lossy_docs", counts["roundtrip_loose_failures"])):
        failed = set(indices)
        out[label] = [int(i in failed) for i in range(n)]
    if any(len(x) != n for x in out.values()):
        raise ValueError("Incomplete per-document counts")
    return out


def check_replay(data, replay):
    buf = hashlib.sha256()
    for pair in zip(data["normalised"], data["partial_normalised"], strict=True):
        buf.update(struct.pack("<II", *pair))
    if buf.hexdigest() != replay["document_counts_sha256"]:
        raise ValueError("Local per-document token or fallback counts differ from G2")


def summarise(name, counts, bs, profile):
    data = vectors(counts)
    sums = {k: bs.sums(v) for k, v in data.items()}
    norm = sums["normalised"]
    rates = {
        "fallback": bs.ratio(sums["partial_normalised"], norm),
        "original_fallback": bs.ratio(sums["partial_original"], sums["original"]),
        "unk": bs.ratio(sums["unk_normalised"], norm),
        "to_stripped": bs.paired(sums["stripped"], norm),
        "to_cedilla": bs.paired(sums["cedilla"], norm),
    }
    words = bs.sums(profile["words"]["shared"])
    chars = bs.sums(profile["chars"]["normalised"])
    fertility = bs.ratio(norm, words)
    compression = bs.ratio(chars, norm)
    head = {"tokenizer": name, "vocab": counts["vocab_size"]}
    row = {**head, **{k: sum(v) for k, v in data.items()},
           "characters": sum(profile["chars"]["normalised"]), "words": sum(profile["words"]["shared"])}
    for metric, rate in (("fr", fertility), ("cr", compression)):
        for key, est in (("macro", rate.macro), ("pooled", rate.micro)):
            for suffix, value in zip(("", "_lo95", "_hi95"), est.as_list(7), strict=True):
                row[f"{key}_{metric}{suffix}"] = value
    for label, rate in rates.items():
        for key, est in (("macro", rate.macro), ("pooled", rate.micro)):
            for suffix, value in zip(("", "_lo95", "_hi95"), (est.value, est.lo, est.hi), strict=True):
                row[f"{key}_{label}_pct{suffix}"] = round(value * 100, 8)
    breakdown = []
    for d in bs.domains:
        breakdown.append({**head, "domain": d, "docs": profile["domains"].count(d),
                          **{k: int(v.point[d]) for k, v in sums.items()},
                          "characters": int(chars.point[d]), "words": int(words.point[d]),
                          "cr": round(compression.domains[d].value, 7),
                          "fr": round(fertility.domains[d].value, 7),
                          **{k + "_pct": round(v.domains[d].value * 100, 8) for k, v in rates.items()}})
    return row, breakdown, data


def paired_results(bs, rows):
    """Keep the original six contrasts and compare the v1.4 profile with each previous row."""
    samples = {key: {"tokens": data["normalised"], "partial": data["partial_normalised"]}
               for key, data in rows.items()}
    comparisons = []
    for candidate, reference in [(DEFAULT_B, RELEASE), (REUSE, DEFAULT_B), (UNICODE, DEFAULT_B),
                                 (UNICODE, REUSE), (REUSE, RELEASE), (UNICODE, RELEASE),
                                 (REGIONAL, UNICODE), (REGIONAL, REUSE), (REGIONAL, DEFAULT_B), (REGIONAL, RELEASE)]:
        rates = paired(bs, samples[candidate], samples[reference])
        comparisons.append({"candidate": candidate, "reference": reference, **rates})
    # Preserve the original top-level fields for readers of the two-model report.
    first = comparisons[0]
    return {
        "candidate": DEFAULT_B, "reference": RELEASE,
        "estimates": "[value, lower 95%, upper 95%], paired bootstrap over documents within domains",
        "macro_fallback_delta_pp": first["macro_fallback_delta_pp"],
        "macro_fallback_reduction_pct": first["macro_fallback_reduction_pct"],
        "macro_token_savings_pct": first["macro_savings_pct"],
        "pooled_token_savings_pct": first["pooled_savings_pct"],
        "comparisons": comparisons,
    }


def rank_rows(rows):
    """Keep both rankings. Equal measurements share the best position in their tie."""
    registered = [r for r in rows if r["tokenizer"] not in PROFILES]
    for row in rows:
        local = row["tokenizer"] in PROFILES
        row["source"] = "local" if local else "registry"
        for col, metric in (("fr_rank", "macro_fr"), ("fallback_rank", "macro_fallback_pct")):
            row[col] = 1 + sum(r[metric] < row[metric] for r in rows)
            row["registry_" + col] = None if local else 1 + sum(r[metric] < row[metric] for r in registered)
    rows.sort(key=lambda r: (r["fr_rank"], r["source"] == "local", r["tokenizer"]))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def markdown(rows, metric="fr"):
    ranked = metric != "controls"
    fallback = metric == "fallback"
    columns = ["Rank", "Registry rank"] if ranked else []
    columns += ["Tokenizer ID"]
    if metric != "fr":
        columns += ["Fallback %", "Raw %", "Partial / total", "UNK", "Lossy docs"]
    if not fallback:
        columns += ["CR ↑", "FR ↓", "TO% stripped", "TO% cedilla"]
    if ranked:
        columns += ["FR rank" if fallback else "Fallback rank"]

    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    lines = [line(columns), line(["---" if c == "Tokenizer ID" else "---:" for c in columns])]
    if fallback:
        rows = sorted(rows, key=lambda r: (r["fallback_rank"], r["macro_fr"], r["tokenizer"]))
    for r in rows:
        name = r["tokenizer"]
        label = f"`{name}`"
        if name in FOCUS:
            label = f"**{label}**"
        cells = []
        if ranked:
            cells.extend([r[metric + "_rank"], r["registry_" + metric + "_rank"] or "local"])
        cells.append(label)
        if metric != "fr":
            cells.extend([f"{r['macro_fallback_pct']:.5f}", f"{r['macro_original_fallback_pct']:.5f}",
                          f"{r['partial_normalised']:,} / {r['normalised']:,}", f"{r['unk_normalised']:,}",
                          f"{r['lossy_docs']:,}"])
        if not fallback:
            cells.extend([f"{r['macro_cr']:.4f}", f"{r['macro_fr']:.5f}", f"{r['macro_to_stripped_pct']:+.4f}",
                          f"{r['macro_to_cedilla_pct']:+.4f}"])
        if ranked:
            cells.append(r["fr_rank" if fallback else "fallback_rank"])
        lines.append(line(cells))
    return "\n".join(lines)


def report_table(summary, extra):
    registered = sum(r["source"] == "registry" for r in summary)
    text = (
        "# G2 Romanian tokenizer comparison\n\n"
        "[Findings and methods](README.md) · [Fallback](#byte-fallback) · [Fertility](#fertility-and-spelling) · "
        "[CSV with 95% intervals](summary.csv) · [Domain counts](domains.csv)\n\n"
        f"[All {len(summary)} on one chart](leaderboard.svg) · [Spelling overhead](spelling.svg) · [Spacing experiment](fallback.svg)\n\n"
        f"**Rank** compares all {len(summary)} candidates. **Registry rank** compares only the {registered} ready entries "
        "in the pinned registry. **Local** marks the three profiles measured alongside that registry. "
        "[PR #6](README.md#registered-replay) includes all three. The archived replay covers SuperBPE B Reuse "
        "and SuperBPE B Unicode, before the addition of SuperBPE B Unicode + regional. "
        "All candidates use the same test documents. Lower values rank first, with ties sharing a rank. "
        "Rates give each of the five domains equal weight. Counts pool all 3,806 documents.\n\n"
        "## Byte fallback\n\n"
        "A partial token decodes to text containing U+FFFD in isolation. Fallback divides partial tokens by all "
        "tokens on normalised text. Raw repeats this measure on the original sources. UNK counts unknown IDs, "
        "which are excluded from the partial count. Lossy docs counts original documents that still differ after "
        "normalising both sides of the round trip. Check these columns before interpreting a low rate.\n\n"
        + markdown(summary, "fallback")
        + "\n\n## Fertility and spelling\n\n"
        "Compression rate (CR) counts Unicode characters per token. Higher is better. "
        "Fertility (FR) counts tokens per word and determines rank here. Token overhead (TO) measures the percentage change in FR after "
        "removing Romanian diacritics or substituting legacy cedillas. Positive values mean more tokens. "
        "Ranks use the stored rates before display rounding.\n\n" + markdown(summary))
    if extra:
        text += ("\n\n## Additional local JSON controls\n\n"
                 "These [separately sourced files](../../src/rai_superbpe/external.json) use the same harness. "
                 "They are excluded from both rankings. The gated revisions remain unmeasured. "
                 "[Control CSV](local.csv)\n\n" + markdown(extra, "controls"))
    return text + "\n"


def build(results, checks, output, local=None):
    from bakeoff.bootstrap import REPLICATES, SEED, Bootstrap
    from bakeoff.metrics import cache_key
    from bakeoff.registry import DEFAULT_PATH, load_registry
    from bakeoff.run import load_gz

    profile = load_gz(results / "corpus.json.gz")
    if profile["corpus"] != MANIFEST or sha(DEFAULT_PATH) != REGISTRY:
        raise ValueError("Expected G2 corpus v0 and pinned registry")
    audit = read(checks / "audit.json")
    spaces = read(checks / "spaces.json")
    if (audit["corpus"] != MANIFEST or audit["registry"] != REGISTRY or spaces["corpus"] != MANIFEST
            or audit["documents"] != len(profile["domains"]) or audit["local_profiles"].keys() != PROFILES.keys()):
        raise ValueError("Incompatible audit data")
    bs = Bootstrap(profile["domains"])
    combined = read(results / "metrics.json")
    registry = load_registry()
    entries = {e["name"]: e for e in registry.select()}
    profiles = {e["name"]: e for e in profile_entries()}
    if len(entries) != 54 or entries.keys() & profiles.keys() or combined["corpus"] != MANIFEST:
        raise ValueError("Expected the pinned G2 run with distinct local additions")
    candidates = entries | profiles
    if (candidates.keys() != combined["tokenizers"].keys() or combined["documents"] != bs.n
            or combined["bootstrap"]["seed"] != SEED or combined["bootstrap"]["replicates"] != REPLICATES):
        raise ValueError("Use the full 57-candidate output of benchmarks.g2_controls --combine")
    if local and load_gz(local / "corpus.json.gz") != profile:
        raise ValueError("Local controls must use the same documents")
    summary, domains, extra, matched = [], [], [], {}
    evidence = {
        "corpus": MANIFEST, "registry": REGISTRY, "domains": profile["domains"],
        "words": profile["words"]["shared"], "chars": profile["chars"]["normalised"], "models": {},
        "local_manifests": {key: entry["options"]["manifest_sha256"] for key, entry in profiles.items()},
    }
    for name in [*candidates, *(["local-" + k for k in LOCAL] if local else [])]:
        ranked = name in candidates
        c = load_gz((results if ranked else local) / name / "counts.json.gz")
        if c["tokenizer"] != name or c["corpus"] != MANIFEST or c["docs"] != bs.n:
            raise ValueError(f"{name} has incompatible counts")
        if ranked:
            if c["key"] != cache_key(candidates[name], MANIFEST):
                raise ValueError(f"{name} has stale counts")
        elif c["provenance"]["files"]["tokenizer.json"] != EXTERNAL[name.removeprefix("local-")]["sha256"]:
            raise ValueError(f"Unknown control {name}")
        row, detail, data = summarise(name, c, bs, profile)
        if ranked:
            ref = combined["tokenizers"][name]
            evidence["models"][name] = {
                k: data[k] for k in ("normalised", "original", "stripped", "cedilla", "partial_normalised", "partial_original")
            }
            if any(profile["chars"][v] != evidence["chars"] for v in ("stripped", "cedilla")):
                raise ValueError("The spelling comparisons require equal code point counts")
            for avg, source in (("macro", "macro"), ("pooled", "micro")):
                for metric, score in (("fr", ref["fertility"]["shared"]), ("cr", ref["chars_per_token"])):
                    for suffix, target in zip(("", "_lo95", "_hi95"), score[source], strict=True):
                        if abs(row[f"{avg}_{metric}{suffix}"] - target) > 5.51e-7:
                            raise ValueError(f"{name} {avg} {metric} differs from the G2 harness")
            for key, score in (("fallback", ref["split_chars"]), ("original_fallback", ref["split_chars_original"]),
                               ("to_stripped", ref["variants"]["stripped"]), ("to_cedilla", ref["variants"]["cedilla"])):
                for avg, source in (("macro", "macro"), ("pooled", "micro")):
                    if abs(row[f"{avg}_{key}_pct"] / 100 - score[source][0]) > 5.01e-7:
                        raise ValueError(f"{name} {avg} {key} differs from the G2 harness")
            if name in profiles:
                if c["vocab_size"] != profiles[name]["vocab_size"]:
                    raise ValueError(f"{name} has a different vocabulary size")
                check_replay(data, audit["local_profiles"][name])
            elif name.startswith("rai-superbpe-") or name == RELEASE:
                check_replay(data, audit["models"][name])
            if name in FOCUS:
                matched[name] = data
                ctrl = spaces["models"][name]["normalised"]
                if ctrl["tokens"] != row["normalised"] or ctrl["partial"] != row["partial_normalised"]:
                    raise ValueError(f"Unmatched spacing control for {name}")
        (summary if ranked else extra).append(row)
        domains.extend(detail)

    output.mkdir(parents=True, exist_ok=True)
    rank_rows(summary)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "domains.csv", domains)
    save(output / "paired-counts.json.gz", evidence)
    write(output / "audit.json", audit)
    write(output / "spaces.json", spaces)
    (output / "fallback.svg").write_text(figure(spaces), encoding="utf-8", newline="\n")
    (output / "leaderboard.svg").write_text(leaderboard(summary), encoding="utf-8", newline="\n")
    (output / "spelling.svg").write_text(spelling(summary), encoding="utf-8", newline="\n")
    write(output / "paired.json", {"corpus": MANIFEST, "seed": SEED, "replicates": REPLICATES,
                                   **paired_results(bs, matched)})
    if extra:
        write_csv(output / "local.csv", extra)
    (output / "table.md").write_text(report_table(summary, extra), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="Combined G2 results from benchmarks.g2_controls --combine")
    parser.add_argument("--checks", type=Path, default=ROOT / "out/g2")
    parser.add_argument("--local", type=Path, help="Separate local controls directory")
    parser.add_argument("--output", type=Path, default=ROOT / "out/g2/report")
    args = parser.parse_args()
    build(args.results, args.checks, args.output, args.local)

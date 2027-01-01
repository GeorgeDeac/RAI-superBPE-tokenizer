"""Extract comparable byte fallback and spelling overhead from Raul's G2 bake-off."""
import argparse
import csv
import hashlib
import struct
from pathlib import Path

import numpy as np

from rai_superbpe import EXTERNAL

from .common import ROOT, read, sha, write
from .figures import BLUE, INK, MUTED, PINE, Chart
from .g2_audit import DEFAULT_B, MANIFEST, REGISTRY, RELEASE
from .g2_controls import LOCAL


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
    fertility = bs.ratio(norm, profile["words"]["shared"])
    head = {"tokenizer": name, "vocab": counts["vocab_size"]}
    row = {**head, **{k: sum(v) for k, v in data.items()},
           "macro_fr": round(fertility.macro.value, 7), "pooled_fr": round(fertility.micro.value, 7)}
    for label, rate in rates.items():
        for key, est in (("macro", rate.macro), ("pooled", rate.micro)):
            for suffix, value in zip(("", "_lo95", "_hi95"), (est.value, est.lo, est.hi), strict=True):
                row[f"{key}_{label}_pct{suffix}"] = round(value * 100, 8)
    breakdown = []
    for d in bs.domains:
        breakdown.append({**head, "domain": d, "docs": profile["domains"].count(d),
                          **{k: int(v.point[d]) for k, v in sums.items()},
                          "fr": round(fertility.domains[d].value, 7),
                          **{k + "_pct": round(v.domains[d].value * 100, 8) for k, v in rates.items()}})
    return row, breakdown, data


def paired_results(bs, rows):
    """Keep the same document draws for both tokenizers and both sides of each ratio."""
    def fallback(data):
        a = bs.sums(data["partial_normalised"])
        b = bs.sums(data["normalised"])
        point = np.mean([a.point[d] / b.point[d] for d in bs.domains])
        resampled = np.mean([a.replicates[d] / b.replicates[d] for d in bs.domains], axis=0)
        return point, resampled

    def interval(point, trials):
        return [round(float(x), 8) for x in (point, *np.percentile(trials, [2.5, 97.5]))]

    a, b = rows[DEFAULT_B], rows[RELEASE]
    x, xr = fallback(a)
    y, yr = fallback(b)
    savings = bs.paired(a["normalised"], b["normalised"]).map(lambda z: -100 * z)
    return {
        "candidate": DEFAULT_B, "reference": RELEASE,
        "estimates": "[value, lower 95%, upper 95%], paired bootstrap over documents within domains",
        "macro_fallback_delta_pp": interval(100 * (x - y), 100 * (xr - yr)),
        "macro_fallback_reduction_pct": interval(100 * (1 - x / y), 100 * (1 - xr / yr)),
        "macro_token_savings_pct": savings.macro.as_list(8),
        "pooled_token_savings_pct": savings.micro.as_list(8),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def figure(spaces):
    models = [spaces["models"][k] for k in (DEFAULT_B, RELEASE)]
    labels = [("legal", "Legal texts"), ("wiki", "Wikipedia"), ("books", "Books"),
              ("news", "News"), ("forums", "Forums")]
    title = "Byte fallback in Romanian text"
    description = "Share of tokens that start or end inside a UTF-8 character."
    chart = Chart(655, title, description)
    chart.label(32, 38, "RAI    /    G2     •     CORPUS v0", 16, PINE, 700)
    chart.label(1006, 38, "3,806 documents     /     5 domains     /     96,000 vocabulary entries", 16, MUTED, 500, "end")
    chart.label(32, 87, title, 34, INK, 700)
    chart.label(32, 120, description, 18, MUTED)
    for x, name, color in [(32, "SuperBPE B", PINE), (220, "RAI BPE", BLUE)]:
        chart.box(x, 148, 18, 12, color, 3)
        chart.label(x + 27, 161, name, 18, color, 700)
    chart.label(1006, 161, "All bars use a 0–0.6% scale", 16, MUTED, anchor="end")
    rows = [(label, [m["normalised"]["domain_pct"][key][0] for m in models]) for key, label in labels]
    rows += [(label, [m[key]["fallback_macro_pct"][0] for m in models])
             for key, label in [("normalised", "Domain average"), ("space", "Spaces replaced*")]]
    chart.box(18, 463, 1004, 115, "#e5edf2", 10)
    for j, (label, values) in enumerate(rows):
        y = 206 + 55 * j + (10 if j >= 5 else 0)
        chart.label(32, y + 6, label, 19, INK, 650 if j >= 5 else 500)
        for value, color, offset in zip(values, (PINE, BLUE), (-11, 11), strict=True):
            chart.box(238, y + offset - 6, 625, 12, "#d4e0e8", 2)
            chart.box(238, y + offset - 6, 625 * value / .6, 12, color, 2)
            chart.label(997, y + offset + 6, f"{value:.4f}%", 18, color, 700, "end")
    chart.label(32, 610, "* We repeated the test after replacing only nonbreaking spaces (U+00A0) with ordinary spaces.", 17, INK, 500)
    chart.label(32, 637, "Both averages give each domain equal weight. Data from the RAI G2 tokenizer bake-off, revision cc28cd6.", 16, MUTED)
    return chart.svg()


def markdown(rows):
    lines = [
        "| Tokenizer ID | Fallback % | Raw % | Partial / total | UNK | Lossy docs | FR | TO% stripped | TO% cedilla |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = r["tokenizer"]
        label = f"`{name}`"
        if name == DEFAULT_B:
            label = f"**{label}**"
        lines.append(f"| {label} | {r['macro_fallback_pct']:.5f} | {r['macro_original_fallback_pct']:.5f} | "
                     f"{r['partial_normalised']:,} / {r['normalised']:,} | {r['unk_normalised']:,} | "
                     f"{r['lossy_docs']:,} | {r['macro_fr']:.4f} | {r['macro_to_stripped_pct']:+.3f} | "
                     f"{r['macro_to_cedilla_pct']:+.3f} |")
    return "\n".join(lines)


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
    if audit["corpus"] != MANIFEST or audit["registry"] != REGISTRY or spaces["corpus"] != MANIFEST:
        raise ValueError("Incompatible audit data")
    bs = Bootstrap(profile["domains"])
    official = read(results / "metrics.json")
    registry = load_registry()
    entries = {e["name"]: e for e in registry.select()}
    if official["corpus"] != MANIFEST or not entries.keys() <= official["tokenizers"].keys():
        raise ValueError("Expected all ready G2 entries")
    if local and load_gz(local / "corpus.json.gz") != profile:
        raise ValueError("Local controls must use the same documents")
    summary, domains, extra, matched = [], [], [], {}
    for name in [*entries, *(["local-" + k for k in LOCAL] if local else [])]:
        registered = name in entries
        c = load_gz((results if registered else local) / name / "counts.json.gz")
        if c["tokenizer"] != name or c["corpus"] != MANIFEST or c["docs"] != bs.n:
            raise ValueError(f"{name} has incompatible counts")
        if registered:
            if c["key"] != cache_key(entries[name], MANIFEST):
                raise ValueError(f"{name} has stale counts")
        elif c["provenance"]["files"]["tokenizer.json"] != EXTERNAL[name.removeprefix("local-")]["sha256"]:
            raise ValueError(f"Unknown control {name}")
        row, detail, data = summarise(name, c, bs, profile)
        if registered:
            ref = official["tokenizers"][name]
            for key, score in (("fallback", ref["split_chars"]), ("original_fallback", ref["split_chars_original"]),
                               ("to_stripped", ref["variants"]["stripped"]), ("to_cedilla", ref["variants"]["cedilla"])):
                for avg, source in (("macro", "macro"), ("pooled", "micro")):
                    if abs(row[f"{avg}_{key}_pct"] / 100 - score[source][0]) > 5.01e-7:
                        raise ValueError(f"{name} {avg} {key} differs from the official report")
            if name.startswith("rai-superbpe-") or name == RELEASE:
                check_replay(data, audit["models"][name])
            if name in (DEFAULT_B, RELEASE):
                matched[name] = data
                ctrl = spaces["models"][name]["normalised"]
                if ctrl["tokens"] != row["normalised"] or ctrl["partial"] != row["partial_normalised"]:
                    raise ValueError(f"Unmatched spacing control for {name}")
        (summary if registered else extra).append(row)
        domains.extend(detail)

    output.mkdir(parents=True, exist_ok=True)
    summary.sort(key=lambda r: (r["macro_fr"], r["tokenizer"]))
    write_csv(output / "summary.csv", summary)
    write_csv(output / "domains.csv", domains)
    write(output / "audit.json", audit)
    write(output / "spaces.json", spaces)
    (output / "fallback.svg").write_text(figure(spaces), encoding="utf-8", newline="\n")
    write(output / "paired.json", {"corpus": MANIFEST, "seed": SEED, "replicates": REPLICATES,
                                   **paired_results(bs, matched)})
    text = ("# Byte fallback and spelling overhead\n\n"
            "[Interpretation and reproduction](README.md) · [CSV with 95% intervals](summary.csv) · "
            "[Domain counts](domains.csv)\n\n"
            "Each domain has equal weight in the rates. Fallback counts tokens that decode with U+FFFD "
            "in isolation, excluding unknown IDs. Raw uses the original source spelling. Token counts are "
            "pooled over normalised text. Lossy docs counts original documents that differ after a full "
            "round trip even after NFC and Romanian cedilla correction on both sides. "
            "FR means tokens per word. TO measures the percentage change in fertility against normalised "
            "text after removing Romanian diacritics or substituting legacy cedillas.\n\n"
            f"## G2 corpus v0 · {len(summary)} ready entries ordered by fertility\n\n" + markdown(summary))
    if extra:
        write_csv(output / "local.csv", extra)
        text += ("\n\n## Additional local JSON controls\n\n"
                 "These [separately sourced files](../../src/rai_superbpe/external.json) use the same harness. "
                 "The official gated checkpoints remain unmeasured. [Control CSV](local.csv)\n\n" + markdown(extra))
    (output / "table.md").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="Output of bakeoff.run and bakeoff.report")
    parser.add_argument("--checks", type=Path, default=ROOT / "out/g2")
    parser.add_argument("--local", type=Path, help="Separate local controls directory")
    parser.add_argument("--output", type=Path, default=ROOT / "out/g2/report")
    args = parser.parse_args()
    build(args.results, args.checks, args.output, args.local)

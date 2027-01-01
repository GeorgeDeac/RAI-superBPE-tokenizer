"""Refresh adaptive regional fits and scores, or verify all derived evidence offline."""

import argparse
import csv
import io
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.common import EXPERIMENT, ROOT, read, sha
from benchmarks.coverage_domains import REGIONAL_LANGUAGES, SPLITS
from benchmarks.figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from benchmarks.parallel import DEST, read_counts, save
from benchmarks.parallel_inputs import LOCK
from benchmarks.parallel_stats import draws, estimate
from rai_superbpe import DEFAULT, MODELS, load, load_path
from rai_superbpe.runtime import _complete
from training import adaptive_regional as adaptive
from training import unicode_upgrade
from training.adaptive_regional import BUDGET, FLOOR, LANGS, MODES, SIZE
from training.regional import BASE, VOCAB, _json, _sha
from training.regional_eval import TARGETS, inputs, measure
from training.regional_prepare import CORPUS, SOURCES
from training.regional_prepare import REPORT as REGIONAL

REPORT = ROOT / "reports/adaptive-regional"
OUTPUT = ROOT / "out/research/adaptive-regional"
ARMS = ("source", "release", *MODES)
ROMANIAN = ("wiki", "books", "legal", "web")
EXTRA = ("en", "code", "maths")
NEIGHBORS = TARGETS[2:]
LABELS = {
    "source": "Before allocation", "release": "v1.4.0", "equal": "Equal rotation",
    "fragmentation": "Fragmentation", "savings": "Expected savings",
    "minimum": "Minimum + pool", "shared": "Minimum + reward",
}
LANGUAGE = dict(zip(LANGS, ("Romanian", "German", "Hungarian", "Ukrainian", "Bulgarian", "Serbian"), strict=True))


def _inputs(flores, heldout):
    data = dict(inputs(flores, heldout / "web.jsonl"))
    lock = read(EXPERIMENT / "input_hashes.json")
    for name in EXTRA:
        path = heldout / f"{name}.jsonl"
        if sha(path) != lock[name]:
            raise ValueError(f"Different {name} holdout")
        data[name] = [json.loads(row)["text"] for row in path.read_bytes().splitlines()]
    return data


def _provenance():
    locked = read(EXPERIMENT / "input_hashes.json")
    return {
        "flores": LOCK["archives"]["flores"]["sha256"], "public": SOURCES["public_sha256"],
        "heldout": {k: locked[k] for k in ("web", *EXTRA)},
        "training": sha(VOCAB), "sources": sha(REGIONAL / "sources.json"),
        "overlap": sha(REGIONAL / "overlap.json"), "release": sha(MODELS / DEFAULT / "manifest.json"),
    }


def _measure(paths, data, fit, groups):
    records = {k: {"bytes": sum(len(t.encode()) for t in texts), "partial": {}, "savings": {}}
               for k, texts in data.items()}
    for arm, path in paths.items():
        tok = load_path(path, normalization="literal")
        if arm == "source":
            original = tok._surface
            prefix = tok.rules
        if original != tok._surface[:SIZE] or prefix != tok.rules[:len(prefix)]:
            raise ValueError("Frozen IDs or merge order changed")
        partial = [not _complete(tok._pieces[i]) for i in range(tok.get_vocab_size())]
        if arm in MODES:
            # Check every predicted training merge against actual applications.
            for j, lang in enumerate(LANGS):
                texts = [t for _, t in groups[lang]]
                hits = Counter(i for ids in tok.raw_batch(texts) for i in ids)
                expected = [row[-1][j] for row in fit["rules"][arm]]
                if ([hits[SIZE + i] for i in range(BUDGET)] != expected
                        or hits.total() + sum(expected) != fit["signals"][lang]["tokens"]):
                    raise ValueError(f"Different training savings for {arm}/{lang}")
        for key, texts in data.items():
            row = records[key]
            lengths, fragments, _ = measure(tok, texts, partial, row.get("lengths"))
            row["partial"][arm] = fragments
            if arm == "source":
                row["lengths"] = lengths
            else:
                row["savings"][arm] = [[i, m - n] for i, (m, n) in
                                        enumerate(zip(row["lengths"], lengths, strict=True)) if m != n]
            if key in TARGETS or "_" not in key:
                print(arm, key, sum(lengths), flush=True)
        del tok
    return records


def _export(path, destination):
    if destination.exists():
        for file in path.iterdir():
            if sha(file) != sha(destination / file.name):
                raise FileExistsError(f"Choose a fresh --output directory instead of {destination}")
    else:
        shutil.copytree(path, destination)


def refresh(args):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        source = unicode_upgrade.extend_checkpoint(BASE, root / "source", 1280)
        groups = adaptive.training_sample(args.corpus, args.download)
        fit = adaptive.fit(source, groups)
        paths = {"source": source, "release": MODELS / DEFAULT}
        for mode in MODES:
            paths[mode] = adaptive.write_checkpoint(source, root / mode, mode, fit)
        fit["rules_sha256"] = {k: sha(path / "rules.tsv") for k, path in paths.items()}
        _export(paths["shared"], args.output)
        # Freeze every tokenizer before loading any evaluation text.
        data = _inputs(args.flores, args.heldout)
        records = _measure(paths, data, fit, groups)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "fit.json").write_bytes(_json(fit))
    save(args.report_dir / "observations.json.gz", {"inputs": _provenance(), "records": records})
    print("Saved observations for", len(records), "datasets", flush=True)


def verify_fit(fit):
    """Check all rule operands, outputs, source hashes and allocation invariants."""
    tok = load(DEFAULT)
    source = tok.manifest["regional"]
    prefix = b"".join((MODELS / DEFAULT / "rules.tsv").read_bytes().splitlines(keepends=True)[:-BUDGET])
    if (fit["languages"] != list(LANGS) or fit["training"] != read(VOCAB)["training"]["mixed"]
            or list(fit["signals"]) != list(LANGS) or set(fit["rules"]) != set(MODES)
            or fit["source_manifest_sha256"] != source["source_manifest_sha256"]
            or fit["source_rules_sha256"] != _sha(prefix) or _sha(prefix) != source["source_rules_sha256"]
            or fit["rules_sha256"]["release"] != tok.manifest["rules_sha256"]
            or fit["rules_sha256"]["source"] != _sha(prefix)):
        raise ValueError("Mixed training sample or frozen source changed")
    if sum(row["articles"] for row in fit["training"].values()) != 325:
        raise ValueError("Different mixed sample size")
    existing = {tok._pieces[i] for i in range(SIZE)}
    for mode, rules in fit["rules"].items():
        if len(rules) != BUDGET or _sha(prefix + adaptive.tsv(rules)) != fit["rules_sha256"][mode]:
            raise ValueError(f"Different fitted rules for {mode}")
        seen = existing.copy()
        for a, b, lang, docs, count, gains in rules:
            if (not 128 <= min(a, b) <= max(a, b) < SIZE or not 3 <= docs <= count
                    or docs > fit["training"][lang]["articles"] or len(gains) != len(LANGS)
                    or min(gains) < 0 or gains[LANGS.index(lang)] > count):
                raise ValueError(f"Invalid training evidence for {mode}")
            surface = tok._pieces[a] + tok._pieces[b]
            if surface in seen or not surface.decode().removeprefix(" ").isalpha():
                raise ValueError(f"Duplicate or invalid surface for {mode}")
            seen.add(surface)
        expected = adaptive.allocation(mode, fit["signals"])
        turns = [k for i in range(max(expected.values())) for k in LANGS if i < expected[k]]
        if [r[2] for r in rules[:len(turns)]] != turns:
            raise ValueError(f"Incorrect allocation for {mode}")
        if mode in ("minimum", "shared"):
            if rules[:len(turns)] != fit["rules"]["equal"][:len(turns)]:
                raise ValueError(f"Different guaranteed turns for {mode}")
            scores = [adaptive._score(r[-1], mode == "shared") for r in rules[len(turns):]]
            if min(scores) <= 0 or scores != sorted(scores, reverse=True):
                raise ValueError(f"Marginal scores increased for {mode}")


def _lengths(row, arm):
    """Expand sparse savings with strict bounds and no repeated document indices."""
    lengths = row["lengths"].copy()
    previous = -1
    for i, saved in row["savings"].get(arm, []):
        if not previous < i < len(lengths) or not 0 < saved <= lengths[i] // 2:
            raise ValueError(f"Invalid savings for {arm}")
        lengths[i] -= saved
        previous = i
    return lengths


def _counts(observations):
    if observations["inputs"] != _provenance():
        raise ValueError("Different inputs")
    with (REGIONAL / "counts.csv").open(encoding="utf-8") as stream:
        locked = {r["dataset"]: (int(r["docs"]), int(r["bytes"]))
                  for r in csv.DictReader(stream) if r["arm"] == "base"}
    records = observations["records"]
    if set(records) != set(locked) | set(EXTRA):
        raise ValueError("Held-out roster differs")
    for key, row in records.items():
        docs = len(row["lengths"])
        if (min(row["lengths"]) < 1 or row["bytes"] < sum(row["lengths"])
                or (key in locked and locked[key] != (docs, row["bytes"]))
                or set(row["partial"]) != set(ARMS) or set(row["savings"]) != set(ARMS[1:])):
            raise ValueError(f"Invalid evidence for {key}")
        released = _lengths(row, "release")
        for arm in ARMS:
            lengths = _lengths(row, arm)
            total = sum(lengths)
            if not 0 <= row["partial"][arm] <= min(total, row["partial"]["source"]):
                raise ValueError(f"Invalid UTF-8 count for {key}/{arm}")
            yield {
                "dataset": key, "arm": arm, "vocab": SIZE if arm == "source" else SIZE + BUDGET,
                "docs": docs, "bytes": row["bytes"], "tokens": total,
                "devtest_tokens": sum(lengths[SPLITS["dev"]:]) if "_" in key else "",
                "partial_utf8": row["partial"][arm],
                "shorter_vs_source": len(row["savings"].get(arm, [])),
                "shorter_vs_release": sum(m < n for m, n in zip(lengths, released, strict=True)),
                "longer_vs_release": sum(m > n for m, n in zip(lengths, released, strict=True)),
                "lengths_sha256": _sha(_json(lengths)),
            }


def _intervals(records):
    # Reuse the locked aligned article groups from the parallel study.
    parallel = read_counts(DEST / "counts.json.gz")
    if parallel["archives"]["flores"] != _provenance()["flores"]:
        raise ValueError("Different FLORES archive for paired groups")
    groups = parallel["inputs"]["flores"]["groups"]
    matrix = np.array([[_lengths(records[k], arm) for k in NEIGHBORS] for arm in ARMS])
    samples = draws(matrix.sum(axis=1).T, groups)
    return {
        arm: {ref: estimate(100 * (1 - samples[:, i] / samples[:, ARMS.index(ref)]))
              for ref in ("source", "release", "equal", "minimum")}
        for i, arm in enumerate(ARMS)
    }


def _csv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _totals(index, keys, field="tokens"):
    return {arm: sum(index[key, arm][field] for key in keys) for arm in ARMS}


def summarize(fit, observations, rows):
    index = {(r["dataset"], r["arm"]): r for r in rows}
    flores = [k for k in observations["records"] if "_" in k]
    allocation = {}
    for mode, rules in fit["rules"].items():
        allocation[mode] = {
            "nominations": {lang: sum(r[2] == lang for r in rules) for lang in LANGS},
            "savings": {lang: sum(r[-1][i] for r in rules) for i, lang in enumerate(LANGS)},
            "multilingual": sum(sum(n > 0 for n in r[-1]) >= 2 for r in rules),
            "active": sum(any(r[-1]) for r in rules),
        }
    panels = {"regional": NEIGHBORS, "romanian": ROMANIAN, "flores": flores}
    return {
        "fit_sha256": _sha(_json(fit)), "observations_sha256": _sha(_json(observations)),
        "allocations": allocation, "regional_savings_pct": _intervals(observations["records"]),
        "tokens": {k: _totals(index, keys) for k, keys in panels.items()},
        "regional_devtest": _totals(index, NEIGHBORS, "devtest_tokens"),
        "regional_partial": _totals(index, NEIGHBORS, "partial_utf8"),
        "docs": sum(r["docs"] for r in rows if r["arm"] == "source"),
    }


def allocation_figure(summary):
    title = "Who nominates each of the 512 regional rules?"
    desc = "All five fits use the same six Wikipedia samples. A nomination can save tokens in several languages."
    chart = Chart(492, title, desc)
    chart.label(28, 42, title, 26, INK, 700)
    chart.label(28, 73, "SuperBPE B Unicode + regional  /  325 training articles  /  48 guaranteed turns in the last two fits",
                16, MUTED)
    fits = summary["allocations"]
    peak = max(max(row["nominations"].values()) for row in fits.values())
    for i, lang in enumerate(LANGS):
        chart.label(257 + 113*i, 123, LANGUAGE[lang], 16, INK, 600, "middle")
    chart.label(964, 123, "Shared*", 16, PINE, 600, "middle")
    for j, mode in enumerate(MODES):
        row = fits[mode]
        y = 162 + j*58
        chart.label(28, y+5, LABELS[mode], 17, INK, 600)
        for i, lang in enumerate(LANGS):
            x = 257 + 113*i
            n = row["nominations"][lang]
            chart.label(x, y, n, 18, INK, 600, "middle")
            chart.box(x-44, y+9, 88, 8, "#dde7f1")
            chart.box(x-44, y+9, 88*n/peak, 8, BLUE)
        chart.label(964, y+5, row["multilingual"], 19, PINE, 700, "middle")
    chart.label(28, 456, "* Rules that reduced training token counts in at least two languages, including the reserved turns.",
                16, MUTED)
    return chart.svg()


def savings_figure(summary, index):
    title = "Where does regional allocation save tokens?"
    desc = "Positive values mean fewer tokens than SuperBPE B Unicode + regional v1.4.0. Negative values mean more."
    chart = Chart(674, title, desc)
    chart.label(28, 42, title, 26, INK, 700)
    chart.label(28, 73, "FLORES-200  /  percent saved against SuperBPE B Unicode + regional v1.4.0  /  higher is better",
                16, MUTED)
    chart.label(28, 114, "Five translations pooled", 18, INK, 600)
    chart.label(1006, 114, "95% paired article intervals", 16, MUTED, 500, "end")
    stats = summary["regional_savings_pct"]
    ceiling = int(max(stats[k]["release"][2] for k in MODES)) + 1
    step = 510 / ceiling
    for tick in range(ceiling + 1):
        x = round(220 + step*tick, 2)
        chart.label(x, 152, f"{tick}%", 14, MUTED, 400, "middle")
        chart.box(x, 164, 1, 180, "#ccdce7")
    for j, mode in enumerate(MODES):
        y = 182 + j*36
        point, lo, hi = stats[mode]["release"]
        chart.label(28, y+5, LABELS[mode], 16, INK, 600)
        chart.box(round(220 + lo*step, 2), y-1, (hi-lo)*step, 2, PINE)
        for bound in (lo, hi):
            chart.box(round(219 + bound*step, 2), y-5, 2, 10, PINE, 1)
        chart.box(round(216.5 + point*step, 2), y-3.5, 7, 7, PINE, 4)
        chart.label(1006, y+5, f"{point:+.2f}%  [{lo:.2f}, {hi:.2f}]", 17, PINE, 600, "end")
    chart.label(28, 390, "Each translation", 18, INK, 600)
    chart.label(1006, 390, "Green saves tokens    /    Amber costs tokens", 16, MUTED, 500, "end")
    for i, key in enumerate(NEIGHBORS):
        x = 290 + i*157
        chart.label(x, 432, REGIONAL_LANGUAGES[key], 16, INK, 600, "middle")
        for j, mode in enumerate(MODES):
            y = 466 + j*38
            if not i:
                chart.label(28, y+5, LABELS[mode], 16, INK, 600)
            pct = 100 * (1 - index[key, mode]["tokens"] / index[key, "release"]["tokens"])
            chart.box(x-75, y-16, 150, 32, "#def2eb" if pct >= 0 else "#f8ead6")
            chart.label(x, y+5, f"{pct:+.2f}%", 17, PINE if pct >= 0 else GOLD, 600, "middle")
    return chart.svg()


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    for row in rows:
        lines.append("| " + " | ".join(f"{n:,}" if isinstance(n, int) else n for n in row) + " |")
    return "\n".join(lines)


def _interval(stats):
    point, lo, hi = stats
    return f"{point:+.2f}% [{lo:+.2f}, {hi:+.2f}]"


def tables(fit, summary, index):
    panels = summary["tokens"]
    stats = summary["regional_savings_pct"]
    allocation = summary["allocations"]
    pooled, shared = (stats[k]["release"][0] for k in ("minimum", "shared"))
    cost = panels["romanian"]["shared"] - panels["romanian"]["release"]
    main = _table(["Regional allocation", "Tokens", "Devtest", "vs 97,792", "vs v1.4.0 [95%]", "vs equal [95%]"], [
        [LABELS[k], panels["regional"][k], summary["regional_devtest"][k], f"{stats[k]['source'][0]:+.2f}%",
         _interval(stats[k]["release"]), _interval(stats[k]["equal"])] for k in ARMS
    ])
    counts = {"Romanian": TARGETS[0], "English": TARGETS[1], **{v: k for k, v in REGIONAL_LANGUAGES.items()}}
    domains = dict(zip(("Wikipedia", "Books", "Legal", "Web", "English", "Code", "Mathematics"),
                       (*ROMANIAN, *EXTRA), strict=True))

    def totals(title, labels, extra):
        return _table([title, *(LABELS[k] for k in ARMS)], [
            *[[name, *(index[key, k]["tokens"] for k in ARMS)] for name, key in labels.items()],
            *[[name, *(row[k] for k in ARMS)] for name, row in extra.items()],
        ])

    translations = totals("FLORES-200", counts, {"All 204 subsets": panels["flores"]})
    heldout = totals("Held-out domain", domains, {"Romanian pooled": panels["romanian"]})
    turns = _table(["Allocation", *LANGUAGE.values(), "Active", "Shared", "Tokens saved"], [
        [LABELS[k], *row["nominations"].values(), row["active"], row["multilingual"], sum(row["savings"].values())]
        for k, row in allocation.items()
    ])
    signals = _table(["Language", "Articles", "Source tokens", "Letters", "Splits per 1,000", "Pilot savings"], [
        [LANGUAGE[k], fit["training"][k]["articles"], s["tokens"], s["letters"],
         f"{1000*s['splits']/s['letters']:.2f}", s["pilot_savings"]] for k, s in fit["signals"].items()
    ])
    return f"""# Adaptive regional allocation for SuperBPE B Unicode + regional

**The unweighted pool saved {pooled:.2f}% and the rewarded pool saved {shared:.2f}%** against v1.4.0 on the five regional FLORES-200 translations pooled by token count. The rewarded pool used {cost:,} extra tokens on the four Romanian document sets. These results measure compression on a single training sample.

[Methods and replay](../../docs/adaptive-regional.md) · [Per-dataset counts](counts.csv) · [Fitted rules](fit.json) · [Summary](summary.json)

## Five regional translations

All fits start with the same 97,792 IDs. The five refits and the released SuperBPE B Unicode + regional v1.4.0 each have 98,304 IDs. Positive percentages mean fewer tokens. Devtest is also included in the pooled totals.

{main}

The comparison that isolates the cross-language reward gives **{_interval(stats['shared']['minimum'])}** against the unweighted pool. Intervals use 10,000 paired article resamples of the five aligned translations. They describe evaluation sampling uncertainty for these fixed tokenizers.

![Pooled savings and differences by language](savings.svg)

{translations}

## Romanian and other held-out documents

The Romanian total includes Wikipedia, books, legal and web documents. Each count uses exact input bytes with literal normalization and no inserted controls.

{heldout}

Every arm reconstructed the text and token bytes on all {summary['docs']:,} inputs. No extension lengthened an input relative to its 97,792-ID source. The [counts](counts.csv) also record which comparisons had longer inputs against v1.4.0 and how many incomplete UTF-8 tokens remained.

## How the training sample shaped the vocabulary

{signals}

The pilot applies 85 supported pairs independently in each language. The two pool fits reserve {FLOOR} nominations per language, leaving {BUDGET-FLOOR*len(LANGS)} for marginal savings. The reward gives extra weight to savings outside the largest beneficiary.

![Regional nominations and multilingual use in training](allocation.svg)

{turns}

The six language columns count nominations. Active rules fired in training. Shared rules fired in two or more languages. The [ordered observations](observations.json.gz) store per-input lengths for the common source and sparse savings for all extensions.
"""


def report(check=True, directory=REPORT):
    fit = read(directory / "fit.json")
    verify_fit(fit)
    observations = read_counts(directory / "observations.json.gz")
    rows = list(_counts(observations))
    summary = summarize(fit, observations, rows)
    index = {(r["dataset"], r["arm"]): r for r in rows}
    files = {
        "summary.json": json.dumps(summary, indent=2) + "\n",
        "counts.csv": _csv(rows),
        "allocation.svg": allocation_figure(summary) + "\n",
        "savings.svg": savings_figure(summary, index) + "\n",
        "README.md": tables(fit, summary, index),
    }
    for name, text in files.items():
        path = directory / name
        if check:
            if path.read_bytes() != text.encode():
                raise ValueError(f"Different adaptive regional evidence in {name}")
        else:
            path.write_bytes(text.encode())
    print(f"{len(rows)} measurements across {summary['docs']:,} inputs and {len(ARMS)} tokenizers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Verify saved evidence without external data")
    action.add_argument("--refresh", action="store_true", help="Refit all policies and re-encode every input")
    action.add_argument("--render", action="store_true", help="Regenerate derived files from saved observations")
    parser.add_argument("--report-dir", type=Path, default=REPORT, help="Directory for raw and derived evidence")
    parser.add_argument("--flores", type=Path, default=ROOT / "out/parallel-inputs/flores.tgz")
    parser.add_argument("--heldout", type=Path, default=ROOT.parent / "results/audit/recovery/eval")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned Wikipedia ranges")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination for the rewarded checkpoint")
    args = parser.parse_args()
    if args.refresh:
        refresh(args)
    if args.render and not any((args.report_dir / k).exists() for k in ("fit.json", "observations.json.gz")):
        args.report_dir.mkdir(parents=True, exist_ok=True)
        for name in ("fit.json", "observations.json.gz"):
            shutil.copyfile(REPORT / name, args.report_dir / name)
    report(args.check, args.report_dir)


if __name__ == "__main__":
    main()

"""Reproduce the fixed-budget Unicode allocation experiment before regional training."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks import coverage_domains as cov
from benchmarks import sensitivity_noise as noise
from benchmarks.common import ROOT, read, sha, texts
from benchmarks.figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from rai_superbpe import UNICODE, load, load_path
from rai_superbpe.runtime import _complete
from training import optimized_unicode as fit
from training.optimized_unicode import BASE, CHECKPOINT, EXTRA, REPORT, SOURCE
from training.unicode_upgrade import EMOJI_TEST_SHA, _digest, _emoji_panels, _json
from training.unicode_upgrade import extend_checkpoint as old_upgrade

RECOVERY = ROOT.parent / "results/audit/recovery"
ARCHIVE = ROOT / "reports/unicode-upgrade"
EMOJI_FILE = ROOT / "out/upgrade/unicode/emoji-test-16.0.txt"
MODELS = ("frozen", "previous", "optimized", "forced")
NAMES = ("Frozen", "Previous", "Training-ranked", "Forced diagnostic")
PROBE = [prefix + ch for prefix in ("", " ") for ch in noise.EMOJI]
UTS = tuple(f"uts51-{kind}-{ctx}" for kind in ("single", "sequence") for ctx in ("bare", "space"))
OUTSIDE = tuple(key.replace("uts51", "outside") for key in UTS)
NOISE = ("noise-clean-0", "noise-emoji-10", "noise-emoji-100")
PANELS = (*cov.HELDOUT, *UTS, *OUTSIDE, "probe-bare", "probe-space", *NOISE)


def panels(heldout, emoji):
    lock = read(ROOT / "data/training.json")["holdout_sha256"]
    groups = {}
    for domain in cov.HELDOUT:
        path = heldout / f"{domain}.jsonl"
        if sha(path) != lock[path.name]:
            raise ValueError(f"Different held-out file for {domain}")
        groups[domain] = list(texts(path))
    groups.update(_emoji_panels(emoji))
    for full, outside in zip(UTS, OUTSIDE, strict=True):
        groups[outside] = [s for s in groups[full] if set(s).isdisjoint(noise.EMOJI)]
    groups.update({"probe-bare": PROBE[:80], "probe-space": PROBE[80:]})
    docs, _ = noise.sample()
    groups[NOISE[0]] = docs
    for dose, _, _, batch in noise.perturb(docs, "emoji"):
        if dose in (10, 100):
            groups[f"noise-emoji-{dose}"] = batch
    return groups


def usage(tok, training):
    """Each paid prefix applies at every match, but a child can consume its new ID."""
    stats = {tuple(p): (n, d) for p, n, d in training["paths"]}
    counts, paths, records = Counter(), {}, []
    for i, (a, b) in enumerate(tok.rules[BASE - tok.cutoff:], BASE):
        path = paths.get(a, (a,)) + (b,)
        paths[i] = path
        n, docs = stats.get(path, (0, 0))
        counts[i] = n
        if a >= BASE:
            counts[a] -= n
        data = tok._pieces[i]
        whole = _complete(data)
        records.append({"id": i, "left": a, "right": b, "context": "space" if data.startswith(b" ") else "bare",
                            "kind": "scalar" if whole else "prefix", "utf8_hex": data.hex(),
                            "applications": n, "documents": docs, "partial_removed": n * (1 + whole)})
    for row in records:
        row["emitted"] = counts[row["id"]]
    return records


def _exposure(tok, rows):
    """Independent replay, including every prefix that survives into the encoded text."""
    partial = {i for i, data in tok._pieces.items() if not _complete(data)}
    counts = Counter()
    for start in range(0, len(rows), 64):
        for ids in tok.raw_batch(rows[start:start + 64], normalized=True):
            counts.update(ids)
    return (counts.total(), sum(counts[i] for i in partial),
            [counts[i] for i in range(BASE, BASE + EXTRA)])


def _replay(tok, training, rows):
    records = usage(tok, training)
    expected = (training["tokens"] - sum(r["applications"] for r in records),
                training["partial"] - sum(r["partial_removed"] for r in records),
                [r["emitted"] for r in records])
    if _exposure(tok, rows) != expected:
        raise ValueError("Predicted training gains differ from re-encoding")


def _models(directory, tok, spec, forced):
    """Discard comparison checkpoints after scoring. Never publish the diagnostic."""
    yield tok
    yield load_path(old_upgrade(SOURCE, directory / "previous", EXTRA))
    for name, rules in (("optimized", spec), ("forced", forced)):
        yield load_path(fit._materialize(SOURCE, directory / name, rules))


def measure(directory, tok, spec, forced, training, rows, groups):
    scores = {}
    for name, model in zip(MODELS, _models(directory, tok, spec, forced), strict=True):
        if model._surface[:BASE] != tok._surface or model.rules[:len(tok.rules)] != tok.rules:
            raise ValueError("Changed original vocabulary or rank order")
        if name != "frozen":
            _replay(model, training, rows)
        tables = cov.piece_tables(model)
        panels = {}
        for key in PANELS:
            row, pairs = cov.score(model, tables, groups[key], key)
            panels[key] = {"pairs": pairs.tolist(), "splits": row["splits"]}
        print(name, "scored", sum(map(len, groups.values())), "inputs", flush=True)
        scores[name] = {"rules_sha256": model.manifest["rules_sha256"], "panels": panels}
    return scores


def refresh(parts, heldout, emoji, checkpoint, report_dir):
    rows, sources = fit.sample(parts, heldout)
    print("Selected", len(rows), "training excerpts", flush=True)
    tok = load(UNICODE)
    training = dict(sources=sources, **fit.observations(tok, rows))
    spec = fit.allocate(tok, training)
    # Freeze all primary decisions before admitting any probe-specific targets.
    forced = fit.allocate(tok, training, diagnostic=PROBE)
    groups = panels(heldout, emoji)
    with TemporaryDirectory() as temp:
        scores = measure(Path(temp), tok, spec, forced, training, rows, groups)
    if checkpoint.exists():
        existing = load_path(checkpoint)
        if (existing.manifest["rules_sha256"] != scores["optimized"]["rules_sha256"]
                or existing.manifest.get("unicode_upgrade", {}).get("optimized_sha256") != _digest(_json(spec))):
            raise FileExistsError(f"Different checkpoint exists at {checkpoint}. Supply a fresh --checkpoint")
    else:
        fit._materialize(SOURCE, checkpoint, spec)
    report_dir.mkdir(exist_ok=True, parents=True)
    for filename, data in (("training.json", training), ("rules.json", spec)):
        (report_dir / filename).write_bytes(_json(data))
    (report_dir / "paired.json.gz").write_bytes(gzip.compress(_json(scores), mtime=0))


def _counts(scores):
    with (ARCHIVE / "diagnostic-counts.csv").open(encoding="utf-8") as file:
        archive = {(int(r["extra"]), r["domain"]): r for r in csv.DictReader(file)}
    for domain in PANELS:
        initial = scores["frozen"]["panels"][domain]
        previous = np.array(scores["previous"]["panels"][domain]["pairs"])
        frozen = np.array(initial["pairs"])
        for name in MODELS:
            data = scores[name]["panels"][domain]
            pairs = np.array(data["pairs"])
            if (pairs.shape != frozen.shape or pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0
                    or pairs.dtype.kind != "i" or np.any(pairs[:, 0] <= 0) or np.any(pairs[:, 1] < 0)
                    or np.any(pairs[:, 1] > pairs[:, 0]) or np.any(pairs > frozen)):
                raise ValueError(f"Invalid counts on {name} / {domain}")
            # Only a final scalar merge changes the split-codepoint total.
            tokens, partial = map(int, pairs.sum(axis=0))
            splits = initial["splits"] - int((frozen - pairs)[:, 1].sum()) + int((frozen - pairs)[:, 0].sum())
            if not 0 <= splits <= partial or data["splits"] != splits:
                raise ValueError(f"Invalid split counts on {name} / {domain}")
            digest = _digest(pairs.astype("<u4").tobytes())
            if name in MODELS[:2] and domain in (*cov.HELDOUT, *UTS, *NOISE):
                archived = archive[0 if name == "frozen" else EXTRA, domain]
                if digest != archived["document_counts_sha256"] or splits != int(archived["splits"]):
                    raise ValueError(f"Did not reproduce {name} on {domain}")
            delta = pairs - previous
            yield {"model": name, "domain": domain, "docs": len(pairs), "tokens": tokens, "partial": partial, "splits": splits,
                       "affected": int(np.count_nonzero(pairs[:, 1])), "fallback_pct": round(100 * partial / tokens, 6),
                       "shorter": int((delta[:, 0] < 0).sum()), "longer": int((delta[:, 0] > 0).sum()),
                       "fewer_partial": int((delta[:, 1] < 0).sum()), "more_partial": int((delta[:, 1] > 0).sum()),
                       "largest_partial_increase": int(delta[:, 1].max(initial=0)),
                       "document_counts_sha256": digest}


def _total(rows, domains):
    totals = {k: sum(row[k] for row in rows if row["domain"] in domains)
              for k in ("docs", "tokens", "partial", "splits", "affected", "shorter", "longer",
                        "fewer_partial", "more_partial")}
    return dict(**totals, fallback_pct=round(100 * totals["partial"] / totals["tokens"], 6))


def _summary(training, scores, records, report_dir):
    tok = load(UNICODE)
    if {s: r["docs"] for s, r in training["sources"].items()} != fit.DOCUMENTS:
        raise ValueError("Unexpected training sample")
    if any(not 1 <= d <= n or not 2 <= len(p) <= 4 for p, n, d in training["paths"]):
        raise ValueError("Invalid training statistics")
    spec = fit.allocate(tok, training)
    if _json(spec) != (report_dir / "rules.json").read_bytes():
        raise ValueError("Allocation differs from saved rules")
    forced = fit.allocate(tok, training, diagnostic=PROBE)
    source = read(ROOT / "data/training.json")
    summary = {"parts_sha256": source["parts_sha256"], "heldout_sha256": source["holdout_sha256"],
                   "emoji_sha256": EMOJI_TEST_SHA, "training_sha256": spec["training_sha256"],
                   "paired_sha256": _digest(_json(scores)), "optimized_sha256": _digest(_json(spec)),
                   "diagnostic_sha256": _digest(_json(forced)), "models": {}}
    allocation = []
    with TemporaryDirectory() as temp:
        for name, model in zip(MODELS, _models(Path(temp), tok, spec, forced), strict=True):
            if model.manifest["rules_sha256"] != scores[name]["rules_sha256"]:
                raise ValueError(f"Rule digest mismatch for {name}")
            if tuple(scores[name]["panels"]) != PANELS:
                raise ValueError("Changed evaluation panel roster")
            used = usage(model, training)
            if any(r["emitted"] < 0 for r in used):
                raise ValueError("Inconsistent prefix and child counts")
            if name == "optimized":
                allocation = [dict(**row, selection=rule[2]) for row, rule in zip(used, spec["rules"], strict=True)]
            probes = model.raw_batch(PROBE)
            missing = []
            for idx, (form, ids) in enumerate(zip(PROBE, probes, strict=True)):
                partial = sum(not _complete(model._pieces[i]) for i in ids)
                key = "probe-space" if idx >= 80 else "probe-bare"
                if [len(ids), partial] != scores[name]["panels"][key]["pairs"][idx % 80]:
                    raise ValueError("Different probe encoding")
                if partial:
                    missing.append(f"{key} U+{ord(form[-1]):04X}")
            if (name == "previous" and len(missing) != 28) or (name == "forced" and missing):
                raise ValueError("Probe mismatch")
            per_model = [row for row in records if row["model"] == name]
            summary["models"][name] = {
                "vocab": model.get_vocab_size(), "rules_sha256": model.manifest["rules_sha256"],
                "families": model.manifest.get("unicode_upgrade", {}).get("families", {}),
                "training": {"tokens": training["tokens"] - sum(r["applications"] for r in used),
                              "partial": training["partial"] - sum(r["partial_removed"] for r in used),
                              "active": sum(r["emitted"] > 0 for r in used),
                              "ten_hits": sum(r["emitted"] >= 10 for r in used),
                              "new_tokens": sum(r["emitted"] for r in used),
                              "prefixes": sum(r["kind"] == "prefix" for r in used),
                              "space": sum(r["context"] == "space" for r in used)},
                "heldout": _total(per_model, cov.HELDOUT), "uts51": _total(per_model, UTS),
                "outside": _total(per_model, OUTSIDE), "missing": missing}
    return summary, allocation


def allocation_figure(models):
    title = "More of the new vocabulary appears in training"
    chart = Chart(407, title, "New IDs grouped by emitted occurrences in the screened training sample.")
    chart.label(32, 43, title, 26, INK, 700)
    chart.label(32, 74, "SuperBPE B Unicode   /   1,280 additional IDs   /   14,336 training excerpts", 17, MUTED)
    colors = (PINE, BLUE, "#dbe4eb")
    for x, label, color in zip((244, 448, 638), ("10 or more hits", "1 to 9 hits", "Unused IDs"), colors, strict=True):
        chart.box(x, 109, 16, 16, color, 3)
        chart.label(x + 24, 123, label, 16, MUTED, 600)
    chart.label(1006, 123, "Active IDs", 16, MUTED, 600, "end")
    for j, name in enumerate(MODELS[1:]):
        y = 145 + j * 61
        x = 244
        r = models[name]["training"]
        chart.label(32, y + 26, NAMES[j + 1], 17, INK, 600)
        for i, qty in enumerate((r["ten_hits"], r["active"] - r["ten_hits"], EXTRA - r["active"])):
            width = 640 * qty / EXTRA
            chart.box(x, y, width, 40, colors[i], 0)
            chart.label(x + width / 2, y + 26, qty, 16, INK if i == 2 else "#ffffff", 600, "middle")
            x += width
        chart.label(1006, y + 27, r["active"], 21, PINE, 700, "end")
    chart.box(30, 341, 980, 1, "#c8d6df")
    chart.label(32, 375, "Activity counts emitted IDs. A prefix can enable many complete characters and never appear alone.",
                16, MUTED)
    return chart.svg()


def evaluation_figure(index):
    title = "Maths outweighs gains in code and English"
    chart = Chart(454, title, "Partial UTF-8 token counts by held-out domain. Lower counts are better.")
    chart.label(32, 43, title, 26, INK, 700)
    chart.label(32, 74, "SuperBPE B Unicode   /   two 97,792-ID allocations   /   2,250 held-out documents", 17, MUTED)
    for x, txt, color in ((263, "Previous", BLUE), (438, "Training-ranked", PINE)):
        chart.box(x, 102, 14, 14, color, 3)
        chart.label(x + 22, 115, txt, 16, color, 600)
    chart.label(1006, 115, "Change in partial tokens", 16, MUTED, 600, "end")
    maximum = max(index[name, d]["partial"] for name in MODELS[1:3] for d in cov.HELDOUT)
    for j, (domain, label) in enumerate(cov.HELDOUT.items()):
        y = 147 + j * 61
        chart.label(32, y + 16, "Romanian web" if domain == "web" else label, 17, INK, 600)
        previous, current = [index[m, domain]["partial"] for m in MODELS[1:3]]
        for i, (n, color) in enumerate(((previous, BLUE), (current, PINE))):
            width = round(505 * n / maximum, 2)
            chart.box(263, y - 10 + i * 22, width, 16, color, 3)
            chart.label(274 + width, y + 3 + i * 22, f"{n:,}", 15, color, 600)
        delta = current - previous
        chart.label(1006, y + 17, f"{delta:+,}", 21, GOLD if delta > 0 else PINE, 700, "end")
    chart.box(30, 383, 980, 1, "#c8d6df")
    peak = index["optimized", "maths"]["largest_partial_increase"]
    chart.label(32, 420, f"One maths document accounts for {peak:,} extra partial tokens. The totals retain all documents.",
                16, MUTED)
    return chart.svg()


def _csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def markdown(models, index):
    old, new = (models[m]["heldout"] for m in MODELS[1:3])
    peak = index["optimized", "maths"]["largest_partial_increase"]
    lines = [
        "# SuperBPE B Unicode at a fixed vocabulary size", "",
        (f"**Training-ranked rules produced {new['partial'] - old['partial']:,} more partial tokens** "
        f"and {new['tokens'] - old['tokens']:,} more tokens overall on 2,250 held-out documents. "
        f"{new['shorter']} documents got shorter and {new['longer']} got longer. "
        "Keep the previous upgrade for general use."), "",
        ("[Method and replay](../../docs/optimized-unicode.md) · [Paired counts](paired.json.gz) · "
        "[All panels](counts.csv) · [Summary](summary.json) · [ID use](allocation.csv)"), "",
        ("All variants start from SuperBPE B Unicode · 65% Romanian · digits + hyphens. "
        "Frozen has 96,512 IDs. Each other row has 97,792 IDs before any regional extension. "
        "Previous uses the published priority lists. Only the forced diagnostic requires all 80 probe emoji."), "",
        "## Held-out text", "", "![Partial tokens by held-out domain](evaluation.svg)", "",
        "| Allocation | Tokens | Partial tokens | Split characters | Affected documents | Fallback |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, label in zip(MODELS, NAMES, strict=True):
        h = models[name]["heldout"]
        lines.append(f"| {label} | {h['tokens']:,} | {h['partial']:,} | {h['splits']:,} | {h['affected']} "
                     f"| {h['fallback_pct']:.4f}% |")
    lines.extend(["", ("Fallback is the share of emitted tokens that contain incomplete UTF-8. "
                  f"The largest single increase was {peak:,} partial tokens on a maths document. "
                  "All results include this document."), "",
                  "| Domain | Documents | Previous partial | Training-ranked partial | Fewer | More | Token change |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for key, label in cov.HELDOUT.items():
        a, b = index["previous", key], index["optimized", key]
        lines.append(f"| {label} | {b['docs']:,} | {a['partial']:,} | {b['partial']:,} | {b['fewer_partial']} "
                     f"| {b['more_partial']} | {b['tokens'] - a['tokens']:+,} |")
    lines.extend(["", ("Fewer and more count documents with a change in partial tokens. "
                  "Token change includes complete and partial pieces."), "",
                  "## Exposure on the fitting sample", "", "![New IDs grouped by training exposure](allocation.svg)", "",
                  "| Allocation | Active IDs | At least 10 hits | New tokens | Partial tokens | Prefix IDs | Space IDs |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for name, label in zip(MODELS, NAMES, strict=True):
        r = models[name]["training"]
        lines.append(f"| {label} | {r['active']} | {r['ten_hits']} | {r['new_tokens']:,} | {r['partial']:,} "
                     f"| {r['prefixes']} | {r['space']} |")
    lines.extend(["", ("An ID can be both a prefix and space-prefixed. The [training counts](training.json) "
                  "determine the [saved rules](rules.json). These exposure figures describe the same 14,336 excerpts."), "",
                  "## Emoji diagnostics", "",
                  ("Unicode 16.0 contributes 3,781 fully qualified forms, each tested bare and after one ASCII space. "
                  "The last column drops every single and sequence containing any probe character, leaving 7,168 inputs. "
                  "The two context columns pool singles and sequences separately for each context."), "",
                  "| Allocation | Bare fallback | After space | All 7,562 | Outside the probe |",
                  "|---|---:|---:|---:|---:|"])
    for name, label in zip(MODELS, NAMES, strict=True):
        rows = [index[name, key] for key in UTS]
        rates = [_total(rows, UTS[k::2])["fallback_pct"] for k in (0, 1)]
        rates.extend(models[name][key]["fallback_pct"] for key in ("uts51", "outside"))
        lines.append(f"| {label} | " + " | ".join(f"{r:.4f}%" for r in rates) + " |")
    lines.extend(["", "### Benchmark-informed diagnostic", "",
                  ("Complete counts are out of 80 per context. The last three columns count partial tokens across "
                  "288 Romanian passages, first clean and then with emoji substitutions."), "",
                  "| Allocation | Bare complete | After space | Clean | 10% edits | 100% edits |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name, label in zip(MODELS, NAMES, strict=True):
        cells = [80 - index[name, key]["affected"] for key in ("probe-bare", "probe-space")]
        cells.extend(index[name, key]["partial"] for key in NOISE)
        lines.append(f"| {label} | " + " | ".join(f"{n:,}" for n in cells) + " |")
    lines.extend(["", ("The forced diagnostic spends 28 rows on the 14 missing characters in both contexts. "
                  "Its gain over training-ranked rules disappears outside the probe. "
                  "No boundary repair was active. The 22 partial tokens on clean text remain after substitution."), ""])
    return "\n".join(lines)


def report(report_dir, check):
    training = read(report_dir / "training.json")
    scores = json.loads(gzip.decompress((report_dir / "paired.json.gz").read_bytes()))
    records = list(_counts(scores))
    summary, allocation = _summary(training, scores, records, report_dir)
    index = {(r["model"], r["domain"]): r for r in records}
    files = {
        "summary.json": json.dumps(summary, indent=2) + "\n",
        "counts.csv": _csv(records),
        "allocation.csv": _csv(allocation),
        "allocation.svg": allocation_figure(summary["models"]) + "\n",
        "evaluation.svg": evaluation_figure(index) + "\n",
        "README.md": markdown(summary["models"], index),
    }
    for name, text in files.items():
        path = report_dir / name
        if check:
            if path.read_bytes() != text.encode():
                raise ValueError(f"Different optimized Unicode evidence in {name}")
        else:
            path.write_bytes(text.encode())
    print("Verified" if check else "Rendered", len(records), "panels and", len(allocation), "rules")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--check", action="store_true", help="Verify saved evidence offline, without writing")
    task.add_argument("--render", action="store_true", help="Rebuild tables and figures from saved measurements")
    task.add_argument("--refresh", action="store_true", help="Resample, refit, re-encode and render")
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--parts", type=Path, default=RECOVERY / "parts")
    parser.add_argument("--heldout", type=Path, default=RECOVERY / "eval")
    parser.add_argument("--emoji-test", type=Path, default=EMOJI_FILE)
    args = parser.parse_args()
    if args.refresh:
        refresh(args.parts, args.heldout, args.emoji_test, args.checkpoint, args.report_dir)
    report(args.report_dir, args.check)


if __name__ == "__main__":
    main()

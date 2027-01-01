"""Audit paired evidence for the 98,304-ID factorial and the independent 96k study."""

import csv
import gzip
import io
import json
import math
from dataclasses import asdict
from statistics import mean

from . import common, coverage_domains, proxy, public
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .interactions import (
    EXTENSIONS,
    LABELS,
    LANGUAGES,
    PACKAGED,
    PAIRS,
    REFITS,
    SEEDS,
    candidate,
)
from .runner import store


def assemble(work, fits):
    rows = {}
    for key in LABELS:
        _, path = candidate(key, work, fits)
        checkpoint = store.checkpoint(path)
        row = rows[key] = {"checkpoint": checkpoint, "repair": key in PAIRS}
        for part in ("text", "morphology", "quality"):
            entry = common.read(work / part / (key + ".json"))
            if (entry["key"], entry["checkpoint"], entry["repair"]) != (key, checkpoint, row["repair"]):
                raise ValueError(f"{key} has a different {part} checkpoint")
            row[part] = entry["result"]
    return rows


def check_text(row):
    public_counts = row["public_counts"]
    counts = [n for domain in public.DOMAINS for n in public_counts[domain]]
    if len(counts) != 3126 or min(counts) <= 0 or sum(counts) != row["public"]:
        raise ValueError("Invalid public totals")
    g2, domains = row["g2"], list(row["domains"].values())
    if (len(domains) != 5 or sum(d["docs"] for d in domains) != 3806
            or sum(d["tokens"] for d in domains) != g2["G2 tokens"]
            or sum(d["partial"] for d in domains) != g2["G2 partial tokens"]
            or round(100 * mean(d["partial"] / d["tokens"] for d in domains), 8) != g2["G2 byte fallback (%)"]
            or any(d["unknown"] or d["inexact"] for d in domains)):
        raise ValueError("Invalid G2 totals")
    subsets = row["panels"]
    if (set(subsets) != {*LANGUAGES, *coverage_domains.HELDOUT}
            or sum(subsets[k]["docs"] for k in coverage_domains.HELDOUT) != 2250
            or any(subsets[k]["docs"] != 2009 for k in LANGUAGES)):
        raise ValueError("Incorrect held-out corpus or FLORES panel")


def check_quality(key, quality, inputs):
    p = proxy.Protocol()
    if (quality["inputs"] != inputs or quality["protocol"] != asdict(p)
            or inputs["train"]["n"] != p.batch_size * p.steps
            or [run["seed"] for run in quality["runs"]] != list(SEEDS)
            or quality["config"]["vocab_size"] != (96000 if key in REFITS else 98304)):
        raise ValueError(f"Unmatched training protocol for {key}")
    for run, windows in zip(quality["runs"], quality["windows"], strict=True):
        if len(windows) != p.examples * 4 or run["loss_curve"][-1]["step"] != p.steps:
            raise ValueError(f"Incomplete run for {key}")
        bits, sizes = zip(*windows, strict=True)
        if min(bits) <= 0 or not math.isclose(sum(bits) / sum(sizes), run["bpb"], abs_tol=1e-10):
            raise ValueError(f"Wrong pooled loss for {key}")
        for i, d in enumerate((*common.PUBLIC, "web")):
            s = slice(i * p.examples, (i + 1) * p.examples)
            if (sum(sizes[s]) != inputs[d]["nbytes"]
                    or not math.isclose(sum(bits[s]) / sum(sizes[s]), run["domains"][d], abs_tol=1e-10)):
                raise ValueError(f"Unmatched {d} windows for {key}")


def verify(rows):
    if set(rows) != LABELS.keys():
        raise ValueError("Missing or unexpected tokenizer")
    inputs = rows["release"]["quality"]["inputs"]
    for key, row in rows.items():
        check_text(row["text"])
        check_quality(key, row["quality"], inputs)
        reference = "frequency" if key in REFITS else "release"
        if row["quality"]["config"] != rows[reference]["quality"]["config"] or row["repair"] != (key in PAIRS):
            raise ValueError(f"Mismatched model for {key}")
        if key in PACKAGED:
            from rai_superbpe import MODELS
            if row["checkpoint"] != store.checkpoint(MODELS / PACKAGED[key]):
                raise ValueError("Reference tokenizer changed")
        if key in PAIRS:
            base = rows[PAIRS[key]]
            a, b = row["text"], base["text"]
            measured = row["quality"]["repair_exposure"]
            for part, limit in (("train", inputs["train"]["n"]), ("eval", len(row["quality"]["windows"][0]))):
                n, ids = measured[part]["windows"], measured[part]["ids"]
                if not 0 <= n <= limit or ids % 2 or not 2 * n <= ids <= n * proxy.Protocol().width:
                    raise ValueError(f"Invalid repair exposure for {key}")
            if any(row["quality"][k] != base["quality"][k] for k in ("tokens", "padded_positions")):
                raise ValueError(f"Repair changed the training budget for {key}")
            if (base["checkpoint"] != row["checkpoint"] or a["public_counts"] != b["public_counts"]
                    or a["g2"]["G2 tokens"] != b["g2"]["G2 tokens"]
                    or a["g2"]["G2 partial tokens"] > b["g2"]["G2 partial tokens"]
                    or any(v["tokens"] != b["panels"][d]["tokens"] or v["partial"] > b["panels"][d]["partial"]
                           for d, v in a["panels"].items())):
                raise ValueError(f"Inconsistent paired repair for {key}")
        m = row["morphology"]
        if (m["forms"] != 512 or m["tp"] + m["fn"] != 484
                or m["coverage"] != m["representable"] / m["forms"]
                or m["precision"] != m["tp"] / (m["tp"] + m["fp"])
                or m["recall"] != m["tp"] / (m["tp"] + m["fn"])
                or m["f1"] != 2 * m["tp"] / (2 * m["tp"] + m["fp"] + m["fn"])):
            raise ValueError(f"Invalid morphological scores for {key}")


def summary(rows):
    verify(rows)
    metrics = {}
    for key in LABELS:
        row = rows[key]
        text, morph, quality = row["text"], row["morphology"], row["quality"]
        reference = "frequency" if key in REFITS else "release"
        base = rows[reference]
        def counts(x):
            return {"domains": {d: {"counts": v} for d, v in x["text"]["public_counts"].items()}}
        public_diff = public.paired(counts(row), counts(base))
        loss = proxy.paired_delta(quality["windows"], base["quality"]["windows"])
        data, g2, edits = text["panels"], text["g2"], text["stability"]
        metrics[key] = dict(
            label=LABELS[key], reference=LABELS[reference], vocab=quality["config"]["vocab_size"],
            public=text["public"], shorter=public_diff["shorter"], longer=public_diff["longer"],
            saving_pct=public_diff["savings_pct"], saving_low=public_diff["ci95"][0],
            saving_high=public_diff["ci95"][1], g2_tokens=g2["G2 tokens"], g2_partial=g2["G2 partial tokens"],
            fallback=g2["G2 byte fallback (%)"],
            heldout_tokens=sum(data[k]["tokens"] for k in coverage_domains.HELDOUT),
            heldout_partial=sum(data[k]["partial"] for k in coverage_domains.HELDOUT),
            regional=sum(data[k]["tokens"] for k in LANGUAGES[1:]), hungarian=data["hun_Latn"]["tokens"],
            rewrites=edits["Rewrites · mean absolute change (tokens)"],
            perturbation_pct=edits["Perturbations · increase across doses (%)"],
            emoji_pct=edits["Artificial emoji at 10% · fallback (%)"],
            precision=morph["precision"], recall=morph["recall"], f1=morph["f1"], coverage=morph["coverage"],
            train_tokens=quality["tokens"], bpb=mean(r["bpb"] for r in quality["runs"]),
            **{f"seed{r['seed']}": r["bpb"] for r in quality["runs"]},
            delta=loss["delta_bpb"], low=loss["paired_windows_ci95"][0], high=loss["paired_windows_ci95"][1],
        )
    release = rows["release"]["quality"]
    changed = rows["release-repair"]["quality"]["repair_exposure"]["eval"]["ids"]
    if not changed and any(run["alternate_windows"] != raw
                           for run, raw in zip(release["runs"], release["windows"], strict=True)):
        raise ValueError("Frozen weights yielded different loss on unchanged IDs")
    before, after = zip(*(r["affected"] for r in release["runs"]), strict=True)
    if any(len(w) != 29 for w in (*before, *after)):
        raise ValueError("Expected 29 affected G2 windows")
    if any(not (0 < n <= proxy.Protocol().width and math.isfinite(bits) and bits > 0)
           for w in (*before, *after) for bits, n in w):
        raise ValueError("Invalid affected G2 windows")
    frozen = {
        "exposure": {k: rows[k]["quality"]["repair_exposure"] for k in PAIRS},
        "pooled": proxy.paired_delta([r["alternate_windows"] for r in release["runs"]], release["windows"]),
        "affected": proxy.paired_delta(after, before),
        "by_seed": [proxy.paired_delta([a], [b])["delta_bpb"] for a, b in zip(after, before, strict=True)],
        "window_deltas": [
            [round((a - b) / n, 9) for (a, n), (b, _) in zip(left, right, strict=True)]
            for left, right in zip(after, before, strict=True)
        ],
    }
    return metrics, frozen


def frozen_plot(frozen):
    """Keep both seeds visible, including the small changes close to zero."""
    title = "Changing the tokenizer with decoder weights held fixed"
    desc = "Repair on minus off, in bits per byte. Each pair of points represents one selected G2 window."
    chart = Chart(467, title, desc)
    chart.label(30, 43, title, 25, INK, 700)
    chart.label(30, 76, desc, 17, MUTED)
    pairs = sorted(zip(*frozen["window_deltas"], strict=True), key=sum)
    close = [pair for pair in pairs if max(map(abs, pair)) <= .005]
    for x, seed, color in zip((747, 884), SEEDS, (BLUE, GOLD), strict=True):
        chart.box(x, 104, 11, 11, color, 5)
        chart.label(x + 18, 115, f"Seed {seed}", 16)

    def panel(x, width, values, bottom, top, ticks, label):
        chart.label(x, 150, label, 17, INK, 700)
        def y(v):
            return round(180 + 187 * (top - v) / (top - bottom), 2)
        left = x + 64
        for tick in ticks:
            chart.label(left - 9, y(tick) + 5, f"{tick:+.3f}" if tick else "0", 14, MUTED, 500, "end")
            chart.box(left, y(tick), width, 1 if tick else 2, "#dce5eb" if tick else MUTED, 0)
        for i, pair in enumerate(values):
            center = round(left + width * (i + .5) / len(values), 2)
            a, b = map(y, pair)
            chart.box(center - 1, min(a, b), 2, round(abs(a - b), 2), MUTED, 0)
            for dx, point, color in ((-3, a, BLUE), (3, b, GOLD)):
                chart.box(center + dx - 3.5, point - 3.5, 7, 7, color, 4)

    bound = max(.08, max(abs(v) for pair in pairs for v in pair))
    panel(30, 494, pairs, -bound * 1.05, max(.01, max(map(max, pairs)) * 1.05),
          (0, -.02, -.04, -.06, -.08), f"All {len(pairs)} windows, ordered by average change")
    panel(633, 296, close, -.005, .005, (.005, 0, -.005), f"Detail · {len(close)} pairs within ±0.005")
    chart.label(30, 412, "Below zero favors repair. The right panel enlarges the small differences on the left.", 16, MUTED)
    chart.label(30, 439, "These windows were selected because the IDs changed. They cannot estimate the average effect on G2.", 16, MUTED)
    return chart.svg()


def coverage_plot(metrics):
    title = "Repair reduces partial tokens across all six vocabularies"
    desc = "Gray shows counts before repair and green shows counts after. Each row uses 98,304 IDs."
    chart = Chart(448, title, desc)
    chart.label(28, 43, title, 23, INK, 700)
    chart.label(28, 75, desc, 17, MUTED)
    for x, label in ((28, "SuperBPE checkpoint"), (405, "G2 · 3,806 documents"), (714, "Held out · 2,250 documents")):
        chart.label(x, 121, label, 16, MUTED, 600)
    for i, (key, name) in enumerate(EXTENSIONS.items()):
        y = 158 + 45 * i
        chart.label(28, y, name, 16, INK, 600)
        for x, field in ((405, "g2_partial"), (714, "heldout_partial")):
            scale = 136 / max(row[field] for k, row in metrics.items() if k in EXTENSIONS)
            a, b = metrics[key][field], metrics[key + "-repair"][field]
            chart.box(x, y - 15, round(scale * a, 2), 8, "#94a9bb", 3)
            chart.box(x, y - 4, round(scale * b, 2), 8, PINE, 3)
            chart.label(x + 149, y, f"{a:,} → {b:,}", 16)
    chart.label(28, 427, "G2 counts each partial token once. The ranking by domain-averaged rate can differ.", 15, MUTED)
    return chart.svg()


def loss_plot(metrics):
    title = "Decoder loss at two vocabulary sizes"
    desc = "Change in bits per byte against the reference in each group. Lower is better."
    chart = Chart(874, title, desc)
    chart.label(30, 43, title, 26, INK, 700)
    chart.label(30, 76, desc, 17, MUTED)
    y = 119
    for reference, keys in (("release", list(LABELS)[:2 * len(EXTENSIONS)]), ("frequency", REFITS)):
        rows = [metrics[k] for k in keys if k != reference]
        scale = max(abs(row[k]) for row in rows for k in ("low", "high")) or 1
        chart.label(30, y, f"{metrics[reference]['vocab']:,} IDs    /    vs {LABELS[reference]}", 18, INK, 700)
        chart.label(589, y, "0", 15, MUTED, 600, "middle")
        chart.label(1009, y, "Change   [95% interval]", 15, MUTED, 600, "end")
        chart.box(588, y + 9, 2, 35 * len(rows), "#bdcbd6", 0)
        for row in rows:
            y += 35
            shade = BLUE if row["high"] < 0 else (GOLD if row["low"] > 0 else MUTED)
            left, point, right = [round(589 + 159 * row[k] / scale, 2) for k in ("low", "delta", "high")]
            chart.label(30, y, row["label"], 15.5, INK)
            chart.box(left, y - 7, max(right - left, 1), 3, shade, 1)
            chart.box(point - 5, y - 11, 10, 11, shade, 5)
            delta = f"{row['delta']:+.4f}  [{row['low']:+.4f}, {row['high']:+.4f}]"
            chart.label(1009, y, delta, 15, shade, 600, "end")
        y += 57
    chart.label(30, 824, "Separate scales per group. Intervals use 1,000 paired draws of 256 windows after averaging two seeds.", 16, MUTED)
    chart.label(30, 851, "Each tokenizer received a fresh four-layer decoder and 4,096 Romanian training windows.", 16, MUTED)
    return chart.svg()


def markdown(metrics, frozen):
    lines = [
        "# What changes when the experiments are combined?",
        "",
        ("[Methods and reproduction](../../docs/research.md) · [All metrics](metrics.csv) · "
        "[Matched window and document counts](evidence.json.gz) · [Frozen decoder](frozen.json)"),
        "",
        "## Unicode allocation, regional rankings and repair",
        "",
        ("Read each pair of rows as the same tokenizer with the boundary pass off and on. "
        "All six vocabularies start with the same 96,512 IDs. The last 1,792 entries vary. "
        "The published regional ranking was learned **before** the 1,280 Unicode additions. "
        "New rotation and shared allocation rank pairs **after** those additions."),
        "",
        "![Partial tokens before and after boundary repair](repair.svg)",
        "",
        ("Public counts cover 3,126 Romanian documents. G2 rates average five domains equally. "
        "Held-out counts cover web, English, code and maths. "
        "Regional tokens sum the German, Hungarian, Ukrainian, Bulgarian and Serbian Cyrillic FLORES sides."),
        "",
        "| Tokenizer | Public tokens | G2 partial | G2 rate | Held-out partial | Regional tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in LABELS:
        if key in REFITS:
            continue
        r = metrics[key]
        lines.append(f"| {r['label']} | {r['public']:,} | {r['g2_partial']:,} | {r['fallback']:.5f}% | "
                     f"{r['heldout_partial']:,} | {r['regional']:,} |")
    lines += [
        "",
        "## ByteSpan-inspired refits at 96,000 IDs",
        "",
        ("The five new tokenizers share the first 80,000 entries and fit 16,000 merges on the same text. "
        "The two earlier tokenizers provide context. Morphology pools both contexts of 256 synthetic "
        "Romanian forms awaiting independent review. Rewrite sensitivity is the mean absolute token change "
        "on 450 meaning-preserving pairs."),
        "",
        "| Tokenizer | Public tokens | G2 partial | Rewrite change | Boundary F1 | Coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in REFITS:
        r = metrics[key]
        lines.append(f"| {r['label']} | {r['public']:,} | {r['g2_partial']:,} | {r['rewrites']:.3f} | "
                     f"{r['f1']:.2%} | {r['coverage']:.2%} |")
    lines += [
        "",
        "[Full morphology leaderboard](../morphology/README.md) · [Edit survival and byte model](../bytespan/README.md)",
        "",
        "## Equal-byte decoder training",
        "",
        "![Paired differences in bits per byte for all training trials](loss.svg)",
        "",
        ("The first group compares with SuperBPE B Unicode + regional. "
        "The second compares with SuperBPE B Frequency. Negative differences favor the candidate. "
        "The 95% intervals capture window sampling variability at these seeds. They are pointwise, "
        "and two seeds cannot establish robustness to initialization. "
        "The comparisons use [different training windows from the historical runs](../../docs/research.md#what-the-decoder-sees)."),
    ]
    for size in (98304, 96000):
        lines += ["", f"### {size:,} IDs", "",
                  "| Tokenizer | Training tokens | Seed 42 | Seed 73 | Mean BPB | Difference [95% interval] |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in metrics.values():
            if r["vocab"] == size:
                effect = ("Reference" if r["label"] == r["reference"] else
                          f"{r['delta']:+.5f} [{r['low']:+.5f}, {r['high']:+.5f}]")
                lines.append(f"| {r['label']} | {r['train_tokens']:,} | {r['seed42']:.5f} | "
                             f"{r['seed73']:.5f} | {r['bpb']:.5f} | {effect} |")
    lines += ["", "## How often did repair change the decoder input?", "",
              ("Compare each vocabulary with itself before and after repair. Each changed boundary replaces "
               "two target IDs. Counts cover one pass over the shared windows. Both seeds saw the same text."),
              "", "| Vocabulary | Training windows / 4,096 | Training IDs changed | Evaluation windows / 256 | Evaluation IDs changed |",
              "|---|---:|---:|---:|---:|"]
    for key, base in PAIRS.items():
        counts = frozen["exposure"][key]
        a, b = counts["train"], counts["eval"]
        lines.append(f"| {LABELS[base]} | {a['windows']} | {a['ids']} | {b['windows']} | {b['ids']} |")
    lines += ["", "## Turning on repair after training", "",
              ("Each SuperBPE B Unicode + regional decoder trained with repair off. We scored the same "
              "weights twice. The second row isolates one window around the first ID change in each affected "
              "G2 document. It measures risk on deliberately selected cases and cannot estimate prevalence."),
              "", "| Panel | Windows | Change in BPB | 95% paired interval |", "|---|---:|---:|---:|"]
    for key, name, n in (("pooled", "Ordinary evaluation", 256), ("affected", "G2 with changed IDs", 29)):
        lo, hi = frozen[key]["paired_windows_ci95"]
        lines.append(f"| {name} | {n} | {frozen[key]['delta_bpb']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lower = sum(max(pair) < 0 for pair in zip(*frozen["window_deltas"], strict=True))
    higher = sum(min(pair) > 0 for pair in zip(*frozen["window_deltas"], strict=True))
    lines += [
        "", "![Window-by-window change in decoder loss on G2](frozen.svg)", "",
        (f"Both seeds favored repair on {lower} windows and ordinary encoding on {higher}. "
         "The remaining windows included a tie or a change in direction. Small differences can reflect numerical "
         "precision. The pooled difference weights each window by its byte count."),
    ]
    return "\n".join(lines) + "\n"


def render(rows):
    metrics, frozen = summary(rows)
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(metrics["release"]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(metrics.values())
    return {
        "metrics.csv": table.getvalue().encode(),
        "frozen.json": store.encoded(frozen),
        "README.md": markdown(metrics, frozen).encode(),
        "repair.svg": coverage_plot(metrics).encode(),
        "loss.svg": loss_plot(metrics).encode(),
        "frozen.svg": frozen_plot(frozen).encode(),
    }


def report(args):
    path = args.out / "evidence.json.gz"
    rows = (assemble(args.work, args.fits) if args.assemble
            else json.loads(gzip.decompress(path.read_bytes())))
    files = render(rows)
    if args.assemble:
        store.save(path, gzip.compress(store.encoded(rows), mtime=0))
    for name, body in files.items():
        dest = args.out / name
        if args.check:
            if dest.read_bytes() != body:
                raise ValueError(f"Stale {name}")
        else:
            store.save(dest, body)
    print(f"Verified {len(rows)} tokenizers and {len(rows) * len(SEEDS)} decoder runs.")

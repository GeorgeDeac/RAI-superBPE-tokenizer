"""Pair the original two coverage experiments with SuperBPE B on matched seeds and UTF-8 windows."""
import argparse
from pathlib import Path

from rai_superbpe import B96, load
from rai_superbpe.names import label_for

from .common import COVERAGE, EXPERIMENT, ROOT, domains, read, texts, write
from .figures import BLUE, INK, MUTED, PINE, Chart
from .proxy import Protocol, paired_delta, sample_inputs

REPORT = ROOT / "reports" / "coverage"
BASES = (B96, *COVERAGE)
DOMAINS = ("wiki", "books", "legal", "web")
SEEDS = [42, 73]


def collect(folder, training, extra):
    report = read(folder / "proxy.json")
    samples, meta = sample_inputs(domains(extra, proxy=True), texts(training), Protocol())
    if report["inputs"] != meta or meta != read(EXPERIMENT / "proxy.json")["inputs"]:
        raise ValueError("Expected the original training and evaluation windows")
    windows = {}
    for key, model in report["models"].items():
        if [r["seed"] for r in model["runs"]] != SEEDS:
            raise ValueError("Expected both seeds in training order")
        windows[key] = []
        for run in model["runs"]:
            trial = read(folder / run["file"])
            p = trial["params"]
            if (p["smoke"] or p["inputs"] != meta or p["seed"] != run["seed"]
                    or trial["sha256"] != run["sha256"] or p["protocol"] != vars(Protocol())):
                raise ValueError(f"Trial metadata mismatch for {key}")
            rows = [(r["bits"], r["nbytes"]) for d in DOMAINS for r in trial["metrics"][d]["rows"]]
            if ([n for _, n in rows] != [len(t.encode()) for d in DOMAINS for t in samples[d]]
                    or abs(sum(x for x, _ in rows) / sum(n for _, n in rows) - run["bpb"]) > 1e-10):
                raise ValueError(f"Window mismatch for {key}")
            windows[key].append(rows)
            run["parameters"] = trial["parameters"]
            run["vocab"] = p["config"]["vocab_size"]
            del run["file"]
    for suffix in ("", "-composed"):
        ref = B96 + suffix
        for variant in COVERAGE:
            key = variant + suffix
            report["models"][key]["vs_b"] = dict(reference=ref, **paired_delta(windows[key], windows[ref]))
    tok = load(COVERAGE[1])
    usage = {}
    for part, docs in (("train", samples["train"]), ("clean", [t for d in DOMAINS for t in samples[d]])):
        ids = [i for row in tok.raw_batch(docs) for i in row]
        added = [i for i in ids if i >= 96000]
        usage[part] = {"tokens": len(ids), "occurrences": len(added), "distinct": len(set(added))}
    if usage["train"]["tokens"] != report["models"][COVERAGE[1]]["runs"][0]["tokens"]:
        raise ValueError("Unicode training token count changed")
    report["unicode_usage"] = usage
    return report


def figure(report):
    title = "Language-model loss at 96,000 and 96,512 vocabulary entries"
    desc = "Each dot shows one seed. Lower bits per byte indicate better prediction on the same Romanian text."
    chart = Chart(418, title, desc)
    chart.label(30, 43, title, 26, INK, 700)
    chart.label(30, 74, "256 held-out windows   ·   4,096 training windows   ·   lower bits per byte is better", 17, MUTED)
    for j, (suffix, heading) in enumerate((("", "Random embeddings"), ("-composed", "Composed embeddings"))):
        x = 235 + j * 390
        chart.label(x, 120, heading, 19, INK, 600)
        chart.label(x + 352, 120, "Mean", 15, MUTED, 500, "end")
        for tick in range(276, 283, 2):
            pos = x + (tick - 276) * 44
            chart.box(pos, 144, 1, 150, "#d0dce3", 0)
            chart.label(pos, 318, f"{tick/100:.2f}", 14, MUTED, 400, "middle")
        for k, key in enumerate(BASES):
            y = 167 + 52 * k
            if j == 0:
                chart.label(30, y + 6, label_for(key).title, 17, INK, 600)
            row = report["models"][key + suffix]
            points = [x + (r["bpb"] - 2.76) * 4400 for r in row["runs"]]
            if min(points) < x or max(points) > x + 264:
                raise ValueError("Seed result outside the shared plot range")
            chart.box(min(points), y - 2, abs(points[1] - points[0]), 4, "#abd0d0", 2)
            for pos, color in zip(points, (PINE, BLUE), strict=True):
                chart.box(pos - 6, y - 6, 12, 12, color, 6)
            chart.label(x + 352, y + 6, f"{row['mean_bpb']:.4f}", 17, INK, 600, "end")
    for x, seed, color in ((30, 42, PINE), (150, 73, BLUE)):
        chart.box(x, 348, 12, 12, color, 6)
        chart.label(x + 20, 360, f"Seed {seed}", 16, MUTED)
    chart.label(30, 393, "Only 26 of the 512 added Unicode IDs appeared in this small training sample.", 17, INK, 500)
    return chart.svg()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, help="Output directory from benchmarks.proxy")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--extra-domains", type=Path)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--check", action="store_true", help="Render from existing scores and compare the plot")
    args = parser.parse_args()
    scores = args.output / "proxy.json"
    plot = args.output / "quality.svg"
    if args.check:
        if plot.read_text(encoding="utf-8") != figure(read(scores)):
            parser.error("Coverage quality plot is stale")
    else:
        if not (args.quality and args.train and args.extra_domains):
            parser.error("Supply --quality, --train and --extra-domains to rebuild the report")
        report = collect(args.quality, args.train, args.extra_domains)
        svg = figure(report)
        write(scores, report)
        plot.write_text(svg, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

"""Rebuild the paired sensitivity tables, intervals and figures offline."""

import argparse
import csv
import io
import json
from pathlib import Path

from rai_superbpe import display_name
from rai_superbpe.names import MIXES, RELEASE, SPLITS

from . import sensitivity_figures as figures
from .common import ROOT, read
from .romanian_pairs_report import DEFAULT_TITLE, TOPICS
from .sensitivity_stats import METRICS, MODELS, run

DEST = ROOT / "reports/sensitivity"


def name(key):
    return "RAI BPE 96k (released)" if key == RELEASE else display_name(key)


def band(data):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(*data)


def model_csv(data):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "origin",
            "topic",
            "id",
            "tokenizer",
            "standard_tokens",
            "variant_tokens",
            "shorter",
            "same",
            "longer",
            "p95_absolute",
            "net",
            "absolute",
            "raw_pct",
            "overhead_pct",
            *[f"default_minus_{k}{s}" for k in METRICS for s in ("", "_lo95", "_hi95")],
        ]
    )
    groups = [("synthetic", "all", data["models"]), ("pr4", "all", data["pilot26"])]
    groups.extend(("synthetic", k, v["models"]) for k, v in data["topics"].items())
    for origin, topic, group in groups:
        for key, row in group.items():
            writer.writerow(
                [
                    origin,
                    topic,
                    key,
                    name(key),
                    row["standard"],
                    row["variant"],
                    row["shorter"],
                    row["same"],
                    row["longer"],
                    row["p95_abs"],
                    *(row["estimates"][k][0] for k in ("net", "absolute", "raw_pct", "overhead_pp")),
                    *(v for k in METRICS for v in row["default_minus_row"][k]),
                ]
            )
    return output.getvalue()


def tables(data):
    models = data["models"]
    inference = data["inference"]
    sections = [
        "# Compression and sensitivity to Romanian rewrites",
        "",
        "[Overview and methods](README.md) · [All topic rows](summary.csv) · [All estimates and tests](statistics.json)",
        "",
        "## Token counts and stability",
        "",
        (
            "Each row covers 450 synthetic pairs with the same intended answer. Total counts both sides once. "
            "Net is the mean of variant minus standard. Absolute is the mean magnitude of that change. "
            "P95 is the nearest-rank 95th percentile of the magnitude. All three are in tokens per pair. "
            "The three counts in the middle compare each variant with its own standard prompt."
        ),
        "",
        "![Compression and stability frontier for all 15 SuperBPE configurations](frontier.svg)",
        "",
        (
            "A tokenizer is on the frontier when no other tested tokenizer has both a lower or equal total and "
            "a lower or equal absolute change, with at least one strict improvement. The percentage is the share of "
            f"5,000 resamples in which the tokenizer qualifies among all {len(models)}. Ties stay together. "
            "This frequency describes "
            "stability under template resampling. Deployment traffic may have a different mix."
        ),
        "",
        "| Tokenizer | Total | Shorter | Same | Longer | Net | Absolute | P95 | Frontier | In draws |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    order = sorted(MODELS, key=lambda k: models[k]["standard"] + models[k]["variant"])
    for k in order:
        row, front = models[k], data["frontier"][k]
        sections.append(
            f"| {name(k)} | {row['standard'] + row['variant']:,} | {row['shorter']} | {row['same']} | "
            f"{row['longer']} | {row['estimates']['net'][0]:+.3f} | {row['estimates']['absolute'][0]:.3f} | "
            f"{row['p95_abs']} | {'Yes' if front['front'] else '—'} | {front['frequency']:.1%} |"
        )
    sections += [
        "",
        "### Does the frontier change with more tokenizers?",
        "",
        ("The [68-tokenizer comparison](../leaderboards/rewrites.md) uses the same 450 pairs. "
         "The same four SuperBPE configurations remain on the frontier. "
         "The open square marks Lab Unigram, which lost text on 60 variants and cannot qualify for the frontier."),
        "",
        "![Compression and absolute change across all 68 tokenizers](../leaderboards/rewrites-frontier.svg)",
        "",
        "## What changed relative to each tokenizer?",
        "",
        (
            f"Each cell subtracts the named row from {DEFAULT_TITLE}. A negative net difference means a smaller "
            "increase or a larger decrease. A negative absolute difference means less movement in either direction. "
            "The intervals are paired, pointwise 95% bootstrap intervals. The signed-rank p-values use Holm correction "
            "over both metrics and all 21 distinct comparisons. SuperBPE B Unicode represents the three profiles "
            "with identical sequences here, including SuperBPE B and SuperBPE B Reuse with the same recipe."
        ),
        "",
        "| Reference | Net difference [95%] | Holm p | Absolute difference [95%] | Holm p |",
        "|---|---:|---:|---:|---:|",
    ]
    p = {(r["metric"], r["reference"]): r["p_holm"] for r in inference["wilcoxon"]}
    for k in order:
        if ("net", k) in p:
            columns = [f"{band(models[k]['default_minus_row'][m])} | {p[m, k]:.4g}" for m in METRICS]
            sections.append(f"| {name(k)} | " + " | ".join(columns) + " |")
    sections += ["", "## Global and equivalence tests", ""]
    for metric, row in inference["friedman"].items():
        sections.append(
            f"- **{metric.capitalize()} change.** Friedman χ²({row['df']}) = {row['chi2']:.2f}, "
            f"Bonferroni-adjusted p = {row['p_adj']:.3g}, Kendall’s W = {row['kendall_w']:.3f}. "
            f"{row['informative']} of {row['n']} families have at least one difference."
        )
    sections += [
        "",
        (
            f"The two one-sided tests (TOST) compare {DEFAULT_TITLE} with released RAI BPE 96k. "
            "Equivalence at the 5% level requires the entire 90% interval to lie strictly inside the chosen margin. "
            "The margins are exploratory tolerances in tokens per prompt. They have no status as release requirements."
        ),
        "",
        "| Measure | Difference | 90% t interval | Margin | Larger one-sided p | Equivalent at this margin? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for m, result in inference["equivalence"].items():
        for test in result["tests"]:
            lo, hi = result["ci90"]
            sections.append(
                f"| {m.capitalize()} | {result['mean']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                f"±{test['margin']:.2f} | {test['p']:.4g} | {'Yes' if test['equivalent'] else 'Inconclusive'} |"
            )
    sections += [
        "",
        "## Which configuration choices matter?",
        "",
        (
            "Each contrast subtracts the second condition from the first and averages over all matching settings "
            "in the 12 original SuperBPE configurations. Each cell gives tokens per prompt and a pointwise 95% "
            "family interval. The 65% and 70% recipes also change the non-Romanian data sources."
        ),
        "",
        "| First minus second | Net change | Absolute change |",
        "|---|---:|---:|",
    ]
    levels = {**MIXES, **SPLITS, **{c: "SuperBPE " + c for c in "ABC"}}
    for a, b in zip(*(data["design"][m]["contrasts"] for m in METRICS), strict=True):
        sections.append(
            f"| {levels[a['first']]} minus {levels[a['second']]} | {band(a['delta'])} | {band(b['delta'])} |"
        )
    sections += [
        "",
        (
            "The mixed model describes variation in **family averages** across the 12 configurations. "
            "Shares combine empirical variation in the fitted means with estimated variance components. "
            "Small differences between configurations can coexist with large differences between individual rewrites."
        ),
        "",
        "| Outcome | Topic | Tokenizer | Topic × tokenizer | Family within topic | Residual |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m, result in data["design"].items():
        sections.append(f"| {m.capitalize()} | " + " | ".join(f"{v:.2%}" for v in result["shares"].values()) + " |")
    sections += [
        "",
        "## How much does the sample mix matter?",
        "",
        (
            f"Leave one rewrite topic out at a time. Rank uses total tokens among the {len(models)} tokenizers. "
            f"Ties share the best rank. Savings and extra net change compare {DEFAULT_TITLE} with RAI BPE 96k."
        ),
        "",
        "| Topic omitted | Default rank | Savings | Extra net tokens per pair | Fewest tokens |",
        "|---|---:|---:|---:|---|",
    ]
    for t, result in data["composition"]["without_topic"].items():
        sections.append(
            f"| {TOPICS[t]} | {result['default_rank']} | {result['default_saved_pct']:.2f}% | "
            f"{result['extra_net']:+.3f} | {', '.join(map(name, result['winners']))} |"
        )
    sections += [
        "",
        (
            f"Change the source mix of the 3,126-document benchmark using the same {len(models)} tokenizers. "
            "Equal source weights average tokens per character across the three sources before ranking. "
            "The other rows use pooled counts on the included documents. These ranks are specific to this roster."
        ),
        "",
        "| Document mixture | Default rank | Savings vs RAI BPE 96k | Fewest tokens |",
        "|---|---:|---:|---|",
    ]
    descriptions = {
        "pooled": "All documents",
        "equal_characters": "Equal character budgets",
        "without_wiki": "Without Wikipedia",
        "without_books": "Without books",
        "without_legal": "Without legal text",
    }
    for d, result in data["composition"]["documents"].items():
        sections.append(
            f"| {descriptions[d]} | {result['default_rank']} | {result['default_saved_pct']:.2f}% | "
            f"{', '.join(map(name, result['winners']))} |"
        )
    return "\n".join(sections) + "\n"


def outputs(data):
    # Avoid exposing platform-dependent last bits of BLAS or distribution functions.
    canonical = json.loads(json.dumps(data, allow_nan=False), parse_float=lambda x: float(f"{float(x):.9g}"))
    yield "statistics.json", json.dumps(canonical, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    yield "summary.csv", model_csv(data)
    yield "tables.md", tables(data)
    for filename, render in (
        ("paired", figures.paired),
        ("topics", figures.topics),
        ("frontier", figures.frontier),
    ):
        yield filename + ".svg", render(data) + "\n"
    yield "pilot.svg", figures.pilot(read(DEST / "pilot.json")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--check", action="store_true", help="Validate the archived outputs without writing")
    args = parser.parse_args()
    for filename, content in outputs(run()):
        p = args.output / filename
        if args.check:
            if p.read_bytes() != content.encode():
                raise ValueError(f"Stale {p}")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content.encode())
        print(p)


if __name__ == "__main__":
    main()

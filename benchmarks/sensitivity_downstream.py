"""Replay paired Rai-150M wording sensitivity from the public G4 score archive."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .common import ROOT, sha
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .g4 import REPORT, RUNS, SEEDS
from .g4_report import label, summarize, table
from .parallel import read_counts

SOURCE = REPORT / "scores.json.gz"
DEST = ROOT / "reports/sensitivity"
FAMILIES, PER_FAMILY = 90, 5
DRAWS, SEED = 10_000, 42


@dataclass(frozen=True)
class Outcomes:
    """Arrays are indexed by sorted template family and then by pair ID."""

    standard: np.ndarray
    variant: np.ndarray
    strict_change: np.ndarray
    tokens: np.ndarray

    @property
    def change(self):
        return self.variant - self.standard


def paired(rows):
    sides = {"standard": {}, "variant": {}}
    for row in rows:
        if row["group"] != "equivalent":
            continue
        side, key = row["side"], row["pair_id"]
        if side not in sides or key in sides[side]:
            raise ValueError("Invalid or duplicate pair side")
        sides[side][key] = row
    a, b = sides.values()
    if a.keys() != b.keys() or any(a[k]["family"] != b[k]["family"] for k in a):
        raise ValueError("Missing or mismatched pair")
    counts = Counter(r["family"] for r in a.values())
    if len(counts) != FAMILIES or set(counts.values()) != {PER_FAMILY}:
        raise ValueError("Expected 90 families with five pairs each")
    order = sorted(a, key=lambda k: (a[k]["family"], k))

    def values(side, field):
        return np.array([side[k][field] for k in order], dtype=np.int64).reshape(FAMILIES, PER_FAMILY)

    return Outcomes(
        values(a, "correct"),
        values(b, "correct"),
        values(b, "strict") - values(a, "strict"),
        values(b, "input_tokens") - values(a, "input_tokens"),
    )


def totals(values, draws):
    """Full sample first, then one sum for each resample of whole families."""
    by_family = values.sum(axis=1)
    return np.r_[by_family.sum(), by_family[draws].sum(axis=1)]


def estimate(series):
    return {
        "estimate": round(float(series[0]), 4),
        "interval": np.quantile(series[1:], [0.025, 0.975]).round(4).tolist(),
    }


def percentage(values, draws):
    return estimate(100 * totals(values, draws) / values.size)


def slope(x, y, draws):
    """Pair-level OLS with intercept, recomputed from integer sums within each draw."""
    sx, sy = totals(x, draws), totals(y, draws)
    denominator = x.size * totals(x * x, draws) - sx * sx
    if (denominator == 0).any():
        raise ValueError("Cannot estimate a slope with constant token changes")
    return estimate(100 * (x.size * totals(x * y, draws) - sx * sy) / denominator)


def describe(p, draws):
    d = p.change
    return {
        "standard": int(p.standard.sum()),
        "variant": int(p.variant.sum()),
        "both": int((p.standard * p.variant).sum()),
        "neither": int(((1 - p.standard) * (1 - p.variant)).sum()),
        "lost": int((d < 0).sum()),
        "gained": int((d > 0).sum()),
        "flips": int(abs(d).sum()),
        "change_pp": percentage(d, draws),
        "flip_pct": percentage(abs(d), draws),
        "loss_pct": percentage(d < 0, draws),
        "gain_pct": percentage(d > 0, draws),
        "strict_change_pp": percentage(p.strict_change, draws),
        "token_change": int(p.tokens.sum()),
        "slope_pp_per_token": slope(p.tokens, d, draws),
        "unchanged_tokens": int((p.tokens == 0).sum()),
        "flips_at_unchanged_tokens": int(abs(d[p.tokens == 0]).sum()),
    }


def shared_baseline(target, reference, correct, draws):
    """Compare the same opportunities to lose or gain, retaining variable family sizes."""
    eligible = (target.standard == correct) & (reference.standard == correct)
    sizes = totals(eligible, draws)
    if not sizes.all():
        raise ValueError("Empty shared baseline in a family resample")
    difference = (target.variant - reference.variant) * eligible
    return {
        "pairs": int(eligible.sum()),
        "families": int(eligible.any(axis=1).sum()),
        "target_flips": int(abs(target.change[eligible]).sum()),
        "reference_flips": int(abs(reference.change[eligible]).sum()),
        "variant_gap_pp": estimate(100 * totals(difference, draws) / sizes),
    }


def compare(target, reference, draws):
    diff = target.change - reference.change
    return {
        "standard_gap_pp": percentage(target.standard - reference.standard, draws),
        "variant_gap_pp": percentage(target.variant - reference.variant, draws),
        "difference_in_differences_pp": percentage(diff, draws),
        "strict_difference_in_differences_pp": percentage(target.strict_change - reference.strict_change, draws),
        "flip_gap_pp": percentage(abs(target.change) - abs(reference.change), draws),
        "both_standard_correct": shared_baseline(target, reference, 1, draws),
        "both_standard_wrong": shared_baseline(target, reference, 0, draws),
        "slope_pp_per_token": slope(target.tokens - reference.tokens, diff, draws),
    }


def analyze(data):
    # Validate the archive's model IDs, prompt lock, cross-run alignment, grades and task sizes.
    verified = summarize(data)
    pairs = {k: paired(data["runs"][k]["answers"]) for k in RUNS}
    draws = np.random.default_rng(SEED).integers(FAMILIES, size=(DRAWS, FAMILIES))
    runs = {}
    for k, p in pairs.items():
        c = verified[k]["groups"]["contrast"]
        runs[k] = {
            "model": label(k),
            "equivalent": describe(p, draws),
            "contrast": {"both": c["both"], "lost": c["lost"], "gained": c["gained"], "neither": c["both_wrong"]},
        }
    comparisons = {}
    for seed in SEEDS:
        a, b = f"unicode-{seed}", f"rai-{seed}"
        comparisons[str(seed)] = dict(target=a, reference=b, **compare(pairs[a], pairs[b], draws))
    return {
        "prompt_sha256": data["prompt_sha256"],
        "equivalent_pairs": FAMILIES * PER_FAMILY,
        "contrast_pairs": 100,
        "direction": "variant minus standard",
        "bootstrap": {
            "unit": "template family",
            "families": FAMILIES,
            "pairs_per_family": PER_FAMILY,
            "draws": DRAWS,
            "seed": SEED,
            "interval": "95% percentile",
        },
        "runs": runs,
        "comparisons": comparisons,
    }


def interval(metric):
    low, high = metric["interval"]
    return f"{metric['estimate']:+.2f} [{low:+.2f}, {high:+.2f}]"


def figure(stats):
    chart = Chart(
        640,
        "Change in accepted answers after a rewrite",
        "Variant minus standard accuracy in percentage points, with 95% family bootstrap intervals. "
        "All seven changes and both differences in differences span zero.",
    )
    chart.label(32, 37, "RAI-150M    /    450 SYNTHETIC REWRITES    ·    90 FAMILIES", 15, PINE, 700)
    chart.label(32, 83, "How much did accuracy change with the wording?", 29, INK, 700)
    chart.label(
        32,
        117,
        "Variant minus standard, in percentage points. Whiskers show 95% family bootstrap intervals.",
        17,
        MUTED,
    )

    def x(value):
        return round(566 + value * 22, 2)

    def row(y, name, metric, color):
        low, high = metric["interval"]
        chart.label(32, y + 6, name, 16, INK, 600)
        chart.box(x(low), y - 2, x(high) - x(low), 4, color)
        for value in (low, high):
            chart.box(x(value) - 1, y - 6, 2, 12, color)
        chart.box(x(metric["estimate"]) - 7, y - 7, 14, 14, color, 7)
        chart.label(1006, y + 6, interval(metric), 17, color, 650, "end")

    chart.label(32, 158, "Model · seed", 16, MUTED, 600)
    chart.label(1006, 158, "Change [95% interval]", 16, MUTED, 600, "end")
    for tick in range(-12, 9, 4):
        chart.label(x(tick), 158, f"{tick:+d}" if tick else "0", 15, MUTED, 500, "middle")
        for start, height in ((174, 277), (509, 76)):
            chart.box(x(tick) - 1, start, 2, height, MUTED if tick == 0 else "#dce5eb")
    colors = {"released": MUTED, "rai": BLUE, "unicode": PINE, "domain": GOLD}
    for i, key in enumerate(RUNS):
        y = 193 + 37 * i + 8 * (i > 0) + 8 * (i > 3)
        row(y, label(key), stats["runs"][key]["equivalent"]["change_pp"], colors[key.partition("-")[0]])
    chart.label(32, 489, "Difference in changes   ·   SuperBPE B Unicode minus continued RAI BPE 96k", 18, INK, 700)
    for i, (seed, c) in enumerate(stats["comparisons"].items()):
        row(528 + 37 * i, "Matched seed " + seed, c["difference_in_differences_pp"], INK)
    chart.label(
        32,
        617,
        "Positive differences mean a more favorable change. The intervals allow either ordering.",
        16,
        MUTED,
    )
    return chart.svg() + "\n"


def markdown(stats):
    runs = stats["runs"]
    comparisons = stats["comparisons"]
    paired_rows, costs, contrasts = [], [], []
    for k in RUNS:
        e, c = runs[k]["equivalent"], runs[k]["contrast"]
        paired_rows.append(
            [
                label(k),
                e["standard"],
                e["variant"],
                e["lost"],
                e["gained"],
                f"{e['flips']} ({e['flip_pct']['estimate']:.1f}%)",
                interval(e["change_pp"]),
            ]
        )
        costs.append(
            [
                label(k),
                f"{e['token_change']:+d}",
                f"{e['flips_at_unchanged_tokens']} / {e['unchanged_tokens']}",
                interval(e["slope_pp_per_token"]),
            ]
        )
        contrasts.append([label(k), c["both"], c["lost"], c["gained"], c["neither"]])

    def gap_row(seed, c):
        return [
            seed,
            f"{c['standard_gap_pp']['estimate']:+.2f}",
            f"{c['variant_gap_pp']['estimate']:+.2f}",
            interval(c["difference_in_differences_pp"]),
            interval(c["flip_gap_pp"]),
        ]

    shared = []
    for seed, c in comparisons.items():
        for field, event in (("both_standard_correct", "Loss"), ("both_standard_wrong", "Gain")):
            s = c[field]
            shared.append(
                [seed, event, s["pairs"], s["target_flips"], s["reference_flips"], interval(s["variant_gap_pp"])]
            )

    return (
        "\n\n".join(
            [
                "# Does rewriting a question change whether Rai-150M gets it right?",
                (
                    "[Saved G4 scores](../g4/scores.json.gz) · [Scoring protocol](../../docs/g4.md) · "
                    "[Estimates and intervals](downstream.json) · [Analysis code](../../benchmarks/sensitivity_downstream.py)"
                ),
                (
                    "All seven checkpoints answered fewer questions correctly after a rewrite. **The difference in the "
                    "accuracy drop between SuperBPE B Unicode and continued RAI BPE 96k is uncertain.** Both matched "
                    "comparisons allow a larger or a smaller drop. SuperBPE B Unicode started with lower accuracy on "
                    "the standard questions and also scored lower on the variants. Both SuperBPE B Unicode runs "
                    "used 96,512 IDs. The separate domain runs used seven additional IDs. These scores do not "
                    "evaluate the 98,304-ID regional default."
                ),
                "![Accuracy changes and paired differences by seed with family bootstrap intervals](downstream.svg)",
                "## Which questions changed score?",
                (
                    "Each run covers the same 450 synthetic pairs intended to keep the answer fixed. A loss means only "
                    "the standard wording passed the local short-answer grader. A gain means only the variant passed. "
                    "Their sum counts correctness flips, even if the net change is small. A different response can receive "
                    "the same grade. The accuracy change in percentage points (pp) is 100 × (gains − losses) / 450."
                ),
                table(
                    [
                        "Model · seed",
                        "Standard correct",
                        "Variant correct",
                        "Lost",
                        "Gained",
                        "Flips",
                        "Change, pp [95%]",
                    ],
                    paired_rows,
                ),
                (
                    "A model with fewer correct standard answers has fewer opportunities to lose one. That makes the "
                    "flip count alone a poor measure of robustness. We check the common starting answers below."
                ),
                "## Did the models respond differently to the same edits?",
                (
                    "Within each continuation seed, subtract the RAI BPE 96k accuracy from the SuperBPE B Unicode "
                    "accuracy on each wording. The difference in differences is the variant gap minus the standard gap. "
                    "A positive result means the gap moved in favor of SuperBPE B Unicode. The flip gap compares the "
                    "shares of pairs that changed grade. All columns are in percentage points."
                ),
                table(
                    ["Seed", "Standard gap", "Variant gap", "Difference in differences [95%]", "Flip gap [95%]"],
                    [gap_row(seed, c) for seed, c in comparisons.items()],
                ),
                "The primary outcome uses accepted first-line answers. As a scoring check, exact first-line matching "
                "gives differences in differences of "
                + " and ".join(
                    f"{interval(c['strict_difference_in_differences_pp'])} pp for seed {seed}"
                    for seed, c in comparisons.items()
                )
                + ".",
                "### What if both models started with the same grade?",
                (
                    "For losses we restrict the comparison to questions both models initially got right. For gains we "
                    "use questions both initially got wrong. The last column still measures SuperBPE B Unicode minus "
                    "continued RAI BPE 96k accuracy on the variant. More losses mean a negative gap."
                ),
                table(
                    [
                        "Seed",
                        "Event",
                        "Eligible pairs",
                        "SuperBPE B Unicode",
                        "RAI BPE 96k",
                        "Variant gap, pp [95%]",
                    ],
                    shared,
                ),
                (
                    "On the shared set of initially correct answers, SuperBPE B Unicode lost two more answers in each "
                    "seed. These exploratory subsets depend on the models’ own scores and differ by seed. The bootstrap "
                    "recounts eligible pairs in each draw. We retain all pairs in the primary comparison."
                ),
                "## Does the token change track the grade change?",
                (
                    "Input counts include the beginning-of-sequence token, four examples and the complete question. "
                    "These totals can differ from tokenizing questions in isolation. The total is the sum of "
                    "variant minus standard input tokens. Equal lengths can still conceal different tokens and different "
                    "grades. The last column gives the exploratory linear slope of signed correctness change "
                    "(−1, 0, +1) against signed input length change, with an intercept and one observation per pair."
                ),
                table(
                    ["Model · seed", "Total token change", "Flips / pairs at equal length", "pp per token [95%]"],
                    costs,
                ),
                "We also subtracted the continued RAI BPE 96k changes from the SuperBPE B Unicode changes on each pair "
                "before fitting the slope. The estimates are "
                + " and ".join(
                    f"{interval(c['slope_pp_per_token'])} pp per token for seed {seed}"
                    for seed, c in comparisons.items()
                )
                + ". Both intervals include zero. Edits can change wording, "
                "length and difficulty together. These associations cannot identify a causal effect of token count.",
                "## Separate check on 100 contrasts",
                (
                    "Here the intended answer changes. Getting both right requires following the distinction. These counts "
                    "are excluded from the rewrite estimates, as are the 26 published pairs and the retrieval and grammar tasks."
                ),
                table(["Model · seed", "Both correct", "Standard only", "Variant only", "Neither"], contrasts),
                "## Interpretation and replay",
                (
                    "The 95% percentile intervals resample 90 template families with replacement 10,000 times "
                    "(NumPy default generator, seed 42). Each draw keeps the five pairs in a family, both wordings and all "
                    "models together. We compute differences and refit slopes within each draw. Intervals are pointwise "
                    "and describe variation across these templates. They do not establish equivalence or account for "
                    "training variation, label errors or real-world traffic."
                ),
                (
                    "The synthetic keys still need independent review, and the grader may reject valid paraphrases. "
                    "The two seeds change training order. All continuations share an initial checkpoint and 240 updates. "
                    "The transfer also changes embeddings, so these results cannot isolate the tokenizer’s contribution."
                ),
                (
                    "Run the following offline from the repository root with the project’s analysis dependencies. "
                    "Omit `--check` to regenerate the three files. The [G4 instructions](../../docs/g4.md#reproduce) "
                    "cover inference and regrading separately."
                ),
                "```bash\npython -m benchmarks.sensitivity_downstream --check\n```",
            ]
        )
        + "\n"
    )


def artifacts():
    stats = analyze(read_counts(SOURCE))
    stats["scores_sha256"] = sha(SOURCE)
    return {
        "downstream.json": json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        "downstream.md": markdown(stats),
        "downstream.svg": figure(stats),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify all three files without writing")
    args = parser.parse_args()
    for name, content in artifacts().items():
        path = DEST / name
        if args.check:
            if not path.is_file() or path.read_bytes() != content.encode():
                raise ValueError(f"{path} differs from the G4 score replay")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
    print(f"Checked {len(RUNS)} runs on {FAMILIES * PER_FAMILY} paired rewrites and 100 separate contrasts.")


if __name__ == "__main__":
    main()

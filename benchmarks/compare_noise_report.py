"""Render the clean-anchored growth and UTF-8 fragmentation leaderboards."""

from rai_superbpe import DEFAULT, UNICODE
from rai_superbpe.names import RELEASE

from . import sensitivity_noise as study
from .compare_common import name, short
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel_figures import PURPLE, dot, line, path


def order(models, field):
    return sorted(models, key=lambda k: (models[k][field][0], models[k]["edited"]))


def case(row, family, dose):
    pos = list(study.FAMILIES).index(family) * len(study.DOSES) + study.DOSES.index(dose)
    return row["cases"][1 + pos]


def curves(models):
    title = "How token counts change as edits accumulate"
    subtitle = "Net change from clean text (%)  ·  288 passages  ·  Horizontal axis shows the share of eligible sites edited"
    chart = Chart(608, title, subtitle)
    chart.label(26, 42, title, 28, INK, 700)
    chart.label(26, 74, subtitle, 17, MUTED)
    colors = {"deepseek": PURPLE, "neurograf-80k": BLUE, RELEASE: GOLD, UNICODE: INK, DEFAULT: PINE}
    ticks = {
        "legacy": (-5, 0, 5, 10, 15),
        "strip": (-10, -5, 0, 5),
        "space": (0, 20, 40, 60),
        "latin": (0, 35, 70, 105, 140),
        "emoji": (0, 50, 100, 150, 200),
    }
    for i, (family, label) in enumerate(study.FAMILIES.items()):
        left, top = 70 + 336 * (i % 3), 141 + (i // 3) * 247
        axis = ticks[family]
        chart.label(left, top - 18, label, 18, INK, 650)

        def point(dose, change, left=left, top=top, axis=axis):
            if not axis[0] <= change <= axis[-1]:
                raise ValueError("Dose response outside the chart")
            return (left + 2.45 * dose, top + 157 * (axis[-1] - change) / (axis[-1] - axis[0]))

        for value in axis:
            _, y = point(0, value)
            line(chart, left, y, left + 245, y, MUTED if value == 0 else "#d2dfe6")
            chart.label(left - 9, y + 5, f"{value}%", 13, MUTED, 500, "end")
        for dose in (0, 25, 50, 100):
            chart.label(left + 2.45 * dose, top + 180, f"{dose}%", 14, MUTED, 500, "middle")
        for key in [*(k for k in models if k not in colors), *colors]:
            series = [point(0, 0)] + [
                point(d, case(models[key], family, d)["token_change_pct"][0]) for d in study.DOSES
            ]
            path(chart, series, colors.get(key, "#cad5de"), 2.8 if key in colors else 1)
            if key in colors:
                for x, y in series[1:]:
                    dot(chart, x, y, colors[key], r=3.2)
    chart.label(723, 370, f"{len(models)} tokenizers", 18, INK, 650)
    for i, (key, color) in enumerate([*reversed(colors.items()), (None, "#b2c2ce")]):
        y = 405 + 32 * i
        line(chart, 724, y, 754, y, color, 3)
        chart.label(766, y + 5, short(key) if key else "Other tokenizers", 16, INK, 500)
    chart.label(
        26,
        595,
        "Each panel has its own vertical scale. Negative values mean fewer tokens after editing.",
        15,
        MUTED,
    )
    return chart.svg() + "\n"


def heat(value, limit, tint):
    """Retain dark labels on a linear scale from white to a pastel endpoint."""
    if not 0 <= value <= limit:
        raise ValueError(f"{value} outside heatmap scale [0, {limit}]")
    return "#" + "".join(f"{round(255 - (255 - c) * value / limit):02x}" for c in tint)


def figure(models, fallback=False):
    keys = order(models, "degradation_pct")
    n = study.PER_DOMAIN * study.N_DOMAINS
    title = (
        "Partial UTF-8 tokens under artificial substitutions"
        if fallback
        else "How much do edits increase token counts?"
    )
    subtitle = (
        "Share of tokens containing incomplete UTF-8 characters (%) · Same positions at each matched dose."
        if fallback
        else "Area under the increase curve (% of clean tokens) · Passage-level reductions are counted separately."
    )
    top, step = 202, 34
    bottom = top + step * len(keys)
    chart = Chart(bottom + 99, title, subtitle)
    chart.label(24, 34, "RAI   /   ROMANIAN TOKENIZERS", 15, PINE, 700)
    chart.label(1016, 34, f"{n} passages    /    {len(keys)} tokenizers", 16, MUTED, 500, "end")
    chart.label(24, 78, title, 30, INK, 700)
    chart.label(24, 110, subtitle, 18, MUTED)
    chart.label(24, 168, "Tokenizer", 16, MUTED, 600)
    if fallback:
        chart.label(459, 168, "Clean", 14, MUTED, 600, "middle")
        for group, (label, color) in enumerate([("Latin Extended-A", BLUE), ("Emoji", GOLD)]):
            chart.label(620 + group * 270, 143, label, 16, color, 700, "middle")
            for j, dose in enumerate(study.DOSES):
                chart.label(516 + j * 52 + group * 270, 168, f"{dose}%", 14, MUTED, 600, "middle")
    else:
        for j, label in enumerate(["Cedillas", "Stripped", "Spaces", "Latin", "Emoji", "Mean"]):
            chart.label(474 + 81 * j, 168, label, 15, PINE if j == 5 else MUTED, 650, "middle")
        chart.label(1015, 147, "Edited", 15, BLUE, 650, "end")
        chart.label(1015, 168, "tokens", 15, BLUE, 650, "end")
        chart.label(636, 143, "Increase by edit family (%)", 16, GOLD, 650, "middle")
    for i, key in enumerate(keys):
        y = top + step * i
        row = models[key]
        if i % 2 == 0:
            chart.box(12, y - 21, 1016, 32, "#ffffff")
        chart.label(
            24, y, display(key, row, compact=True), 14, PINE if key == DEFAULT else INK, 650 if key == DEFAULT else 500
        )
        if fallback:
            chart.label(459, y, f"{row['cases'][0]['fallback_pct']:.2f}", 14, MUTED, 600, "middle")
            for g, family in enumerate(("latin", "emoji")):
                for j, dose in enumerate(study.DOSES):
                    value = case(row, family, dose)["fallback_pct"]
                    x = 516 + j * 52 + g * 270
                    tint = (130, 180, 236) if not g else (250, 182, 104)
                    chart.box(x - 25, y - 20, 50, 30, heat(value, 55, tint))
                    chart.label(x, y, f"{value:.2f}", 14, INK, 550, "middle")
        else:
            for j, family in enumerate(study.FAMILIES):
                value = row["family_degradation_pct"][family][0]
                x = 474 + 81 * j
                chart.box(x - 39, y - 20, 78, 30, heat(value, 100, (250, 182, 104)))
                chart.label(x, y, f"{value:.2f}", 15, INK, 550, "middle")
            chart.label(879, y, f"{row['degradation_pct'][0]:.2f}", 16, PINE, 700, "middle")
            chart.label(1015, y, f"{row['edited']:,}", 15, BLUE, 600, "end")
    notes = (
        [
            "Both color scales span 0–55% partial tokens. The dose is the share of eligible letters replaced.",
            "Rows follow the mean token increase ranking. A split character can contribute several partial tokens.",
        ]
        if fallback
        else [
            "Shading spans 0–100%. The mean gives each family equal weight. Lower values indicate less growth.",
            "Edited tokens count all 25 edited batches. Tokenizers with low relative growth can still cost more overall.",
        ]
    )
    for j, note in enumerate(notes):
        chart.label(24, bottom + 16 + 26 * j, note, 16, MUTED)
    chart.label(
        24,
        bottom + 68,
        "† Decoded text lost a leading space on some passages. Counts include these cases.",
        16,
        GOLD,
    )
    return chart.svg() + "\n"


def ci(triple):
    point, low, high = triple
    return f"{point:.2f} [{low:.2f}, {high:.2f}]"


def rank(values, key):
    """Tied estimates share rank. Rank counts strictly smaller estimates plus one."""
    return 1 + sum(value < values[key] for value in values.values())


def display(key, row, *, compact=False):
    flag = any(c["failures"] or c["unk"] for c in row["cases"])
    return (short(key) if compact else name(key)) + (" †" if flag else "")


def markdown(summary):
    models = summary["models"]
    net = {k: r["net_pct"][0] for k, r in models.items()}
    cost = {k: r["edited"] for k, r in models.items()}
    area = {k: r["degradation_pct"][0] for k, r in models.items()}
    low, cheap = min(net, key=net.get), min(cost, key=cost.get)
    default = models[DEFAULT]
    previous = models[UNICODE]
    n = study.PER_DOMAIN * study.N_DOMAINS
    k = len(summary["conditions"]) - 1
    all_cases = [case for row in models.values() for case in row["cases"]]
    failures = sum(c["failures"] for c in all_cases)
    lost_spaces = sum(c["missing_space"] for c in all_cases)
    unknown = sum(c["unk"] for c in all_cases)
    changed = sum(c["changed"] for c in all_cases)
    affected = [name(key) for key, r in models.items() if any(c["failures"] or c["unk"] for c in r["cases"])]
    by_area = order(models, "degradation_pct")
    closest = summary["leaders"]["net_pct"]
    zero_partial = [name(key) for key, row in models.items() if not any(c["partial"] for c in row["cases"])]
    # The interpretation below describes this fixed roster and sample.
    warning_counts = {c["failures"] for row in models.values() if row["label"] in affected for c in row["cases"]}
    if (
        failures != lost_spaces
        or len(affected) != 1
        or len(warning_counts) != 1
        or low != by_area[0]
        or not zero_partial
        or not closest["gap_pp"][1] <= 0 <= closest["gap_pp"][2]
    ):
        raise ValueError("Review the leading tokenizer and reconstruction note against the new measurements")
    lines = [
        "# How much do Romanian text edits cost across tokenizers?",
        "",
        (
            f"**{name(low)}** had the smallest pooled increase ({net[low]:.2f}%) "
            f"and the smallest area under the degradation curve ({area[low]:.2f}%). "
            f"**{name(cheap)}** used the fewest tokens across all edited inputs "
            f"({cost[cheap]:,} versus {cost[low]:,} for {name(low)}). "
            f"On clean text the two used {models[cheap]['clean']:,} and {models[low]['clean']:,}, respectively. "
            "A larger clean denominator can make a given increase look smaller."
        ),
        "",
        (
            f"We ran all {len(models)} tokenizers on the same {n} clean passages and {k} edited versions of each. "
            "The experiment measures token use and text reconstruction. The artificial doses do not estimate how "
            "often these edits occur or how well a language model understands them."
        ),
        "",
        (
            f"**† Reconstruction warning.** {', '.join(affected)} had {failures:,} mismatches after Romanian "
            f"normalization. Each mismatch was one dropped leading space, "
            f"affecting {failures // (k + 1)} windows per condition. We include these counts. "
            f"Across all {len(all_cases) * n:,} encodings we observed "
            f"{unknown:,} unknown-token IDs."
        ),
        "",
        "![Positive token growth by edit family and total edited token counts](noise.svg)",
        "",
        f"![Net token change over five doses for all {len(models)} tokenizers](noise-curves.svg)",
        "",
        "The curves include both increases and decreases. The heatmap above keeps only increases when measuring degradation.",
        "",
        "## Pooled net growth and actual cost",
        "",
        (
            f"The clean column counts one pass over {n} windows. The edited column counts {k * n:,} windows, "
            f"excluding clean. **Net growth** is `100 × (edited / ({k} × clean) − 1)`. "
            "Each dose has equal weight. Added and saved count tokens separately on longer and shorter "
            "versions of each passage. Subtracting saved from added gives the net token difference. "
            "Cost rank uses edited tokens alone."
        ),
        "",
        (
            "Brackets show paired 95% intervals. The last column subtracts the default "
            f"({name(DEFAULT)}) on each draw, in percentage points. All ranks use point estimates before display "
            "rounding, with equal estimates sharing a rank. Small rank gaps can reflect sampling noise."
        ),
        "",
        (
            f"{name(closest['second'])} was only {ci(closest['gap_pp'])} percentage points above "
            f"{name(closest['first'])} in net growth. This descriptive interval includes zero. "
            "It holds the two observed leaders fixed after selection."
        ),
        "",
        "| Net rank | Tokenizer | Clean | Edited | Cost rank | Added | Saved | Net growth (%) | vs default (pp) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in order(models, "net_pct"):
        row = models[key]
        lines.append(
            f"| {rank(net, key)} | {display(key, row)} | {row['clean']:,} | {row['edited']:,} | "
            f"{rank(cost, key)} | {row['extra']:,} | {row['saved']:,} | {ci(row['net_pct'])} | "
            f"{ci(row['net_pct_vs_default_pp'])} |"
        )
    lines += [
        "",
        "## Degradation across the dose range",
        "",
        (
            "For each passage at each dose we compute `max(edited tokens − clean tokens, 0)`. "
            "We sum those increases over passages and divide by the tokenizer’s clean total, in percent. "
            "This keeps reductions on other passages from offsetting the increases. The reduction curve "
            "uses the reverse subtraction with the same zero floor."
        ),
        "",
        (
            "**Degradation AUC** is the area under the increase curve. We start each family at zero change "
            "on clean text and join points at 5%, 10%, 25%, 50% and 100% of eligible sites by straight lines. "
            "Trapezoids span dose fractions from 0 to 1, so the area reads as an average percentage increase. "
            "The ranking averages the five family areas equally. The reduction AUC uses the same weights. "
            "Unlike the pooled net measure, the area gives wider dose gaps more weight."
        ),
        "",
        (
            f"The regional rules reduced the mean increase area by "
            f"{ci(previous['degradation_pct_vs_default_pp'])} percentage points relative to {short(UNICODE)}. "
            f"The largest difference was on emoji, where the increase area fell from "
            f"{previous['family_degradation_pct']['emoji'][0]:.2f}% to "
            f"{default['family_degradation_pct']['emoji'][0]:.2f}%. "
            f"For Latin Extended-A letters, the two areas were {previous['family_degradation_pct']['latin'][0]:.2f}% "
            f"and {default['family_degradation_pct']['latin'][0]:.2f}% respectively."
        ),
        "",
        "| AUC rank | Tokenizer | Increase AUC (%) | Reduction AUC (%) | Increase vs default (pp) |",
        "|---:|---|---:|---:|---:|",
    ]
    for key in by_area:
        row = models[key]
        lines.append(
            f"| {rank(area, key)} | {display(key, row)} | {ci(row['degradation_pct'])} | "
            f"{ci(row['reduction_pct'])} | {ci(row['degradation_pct_vs_default_pp'])} |"
        )
    latin = case(default, "latin", 10)
    emoji = case(default, "emoji", 10)
    sites = {c["family"]: c["eligible"] for c in summary["conditions"]}
    lines += [
        "",
        "## Partial UTF-8 tokens",
        "",
        (
            "A partial token starts or ends inside a UTF-8 character. We count each occurrence and divide by "
            "all tokens at that dose. A split character can contribute several partial tokens. The denominator "
            "can grow even when the partial count stays fixed. Zero fallback alone says nothing about total cost."
        ),
        "",
        (
            f"At the same {sites['latin'] // 10:,} positions, the default produced "
            f"{latin['partial']:,} partial tokens out of {latin['tokens']:,} for Latin Extended-A letters "
            f"and {emoji['partial']:,} out of {emoji['tokens']:,} for emoji. "
            f"{', '.join(zero_partial)} recorded zero partial tokens across all 26 conditions. "
            "The table gives shares in percent. The chart includes all five doses."
        ),
        "",
        "![Partial UTF-8 token rates from clean through all Latin and emoji doses](noise-fallback.svg)",
        "",
        "| Tokenizer | Clean (%) | Latin 10% | Latin 100% | Emoji 10% | Emoji 100% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in by_area:
        row = models[key]
        cells = [row["cases"][0]] + [case(row, f, d) for f in ("latin", "emoji") for d in (10, 100)]
        lines.append(f"| {display(key, row)} | " + " | ".join(f"{r['fallback_pct']:.3f}" for r in cells) + " |")
    lines += [
        "",
        "## Sampling and interpretation",
        "",
        (
            f"We reuse the [original experiment](../sensitivity/noise.md), including one {study.WIDTH}-character "
            f"window from each of {study.PER_DOMAIN} eligible documents per source (Wikipedia, Wikisource books "
            f"and Wikisource legal texts, seed {study.SAMPLE_SEED}). Clean text uses NFC and Romanian normalization. "
            f"Each family starts afresh and shuffles eligible positions once with seed {study.EDIT_SEED}. "
            "Each dose takes the stated share of all sites rounded down and keeps earlier replacements."
        ),
        "",
        (
            f"- **Cedillas** replace {sites['legacy']:,} eligible ș and ț letters with legacy forms at full dose. "
            "RAI normalization reverses these substitutions."
        ),
        (
            f"- **Stripped** removes diacritics from up to {sites['strip']:,} Romanian ă, â, î, ș and ț letters. "
            "Both spelling tests include uppercase letters."
        ),
        (
            f"- **Spaces** duplicates up to {sites['space']:,} single spaces after a non-whitespace character and "
            "before an ASCII letter. The measured cost includes the additional characters."
        ),
        (
            "- **Latin** and **emoji** replace the ASCII letters at the same sites. We sample uniformly from "
            "U+0100–U+017F excluding Romanian diacritics and legacy forms, or U+1F600–U+1F64F, respectively."
        ),
        "",
        (
            f"We resampled {study.PER_DOMAIN} documents per source with replacement {study.DRAWS:,} times "
            f"(seed {study.RESAMPLE_SEED}). Each draw keeps passages, versions and tokenizers paired. "
            "Ratios and areas use pooled counts on that draw. Intervals use the 2.5th and 97.5th percentiles "
            "and are pointwise, conditional on the fixed edits and trained tokenizers. They do not adjust "
            "for ranking multiple systems."
        ),
        "",
        (
            f"We encoded raw content without automatic wrappers. Of {changed:,} literal decode mismatches, "
            f"{changed - failures:,} disappear after the same NFC and Romanian normalization on both strings. "
            "Each observed non-UNK ID was decoded alone. A replacement character signals an incomplete UTF-8 "
            "sequence for these codecs. The inputs contain no literal U+FFFD. Unknown markers and full-sequence "
            "reconstruction failures are counted separately. A short sequence with lost content is unreliable."
        ),
        "",
        "## Reproduce on CPU",
        "",
        (
            "With the repository’s `[analysis]` dependencies, check the reports offline from "
            "[paired counts](noise-counts.json.gz). This compares condition hashes and ordered token and partial "
            "counts with the [sensitivity archive](../sensitivity/noise.json) for all 26 conditions. "
            "The [summary](noise.json) includes raw totals, decode checks, paired intervals and each dose’s "
            "change from clean. Cases follow the conditions array in order. Neither file includes passages."
        ),
        "",
        "```sh",
        "python -m benchmarks.compare_noise --check",
        "```",
        "",
        (
            f"For a full [replay](../../benchmarks/compare_noise.py), use the `[parallel]` extra "
            f"with tokenizers {summary['versions']['tokenizers']} and tiktoken {summary['versions']['tiktoken']}. "
            "Keep [verified external files](../../src/rai_superbpe/external.json) in "
            "`external/<id>/tokenizer.json` and the [pinned references](../../data/parallel.json) "
            "`gemma4.json`, `deepseek.json` and `o200k.tiktoken` in `out/parallel-inputs`. "
            "Run from the repository root. This command uses local files only."
        ),
        "",
        "```sh",
        "RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.compare_noise \\",
        "  --external-dir external --inputs out/parallel-inputs --output out/leaderboards/noise",
        "```",
    ]
    return "\n".join(lines) + "\n"

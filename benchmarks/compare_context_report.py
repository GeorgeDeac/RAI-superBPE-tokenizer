"""Long-prompt and prefix-cache figures and tables from the saved evidence."""

from rai_superbpe import DEFAULT, UNICODE
from rai_superbpe.names import RELEASE

from .compare_common import CONTROL, name, short
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel_figures import line, whisker
from .rai_context import WIDTHS

LAST = WIDTHS[-1]
TOP, STEP = 200, 34


def label(key, row, task, *, compact=False):
    a = row["audit"][task]
    return (short(key) if compact else name(key)) + (" †" if a["changed"] or a["unknown"] else "")


def layout(models, title, description, task, order, notes):
    bottom = TOP + STEP * len(models)
    c = Chart(bottom + 78, title, description)
    c.label(24, 34, "RAI   /   ROMANIAN TOKENIZERS", 15, PINE, 700)
    c.label(1016, 34, f"{len(models)} tokenizers", 16, MUTED, 500, "end")
    c.label(24, 78, title, 30, INK, 700)
    c.label(24, 110, description, 17, MUTED)
    c.label(24, 166, "Tokenizer", 16, MUTED, 600)
    for i, key in enumerate(order):
        y = TOP + STEP * i
        if key == DEFAULT or i % 2 == 0:
            c.box(12, y - 22, 1016, 32, "#d5eee7" if key == DEFAULT else "#ffffff")
        c.label(
            24,
            y,
            label(key, models[key], task, compact=True),
            14,
            PINE if key == DEFAULT else INK,
            650 if key == DEFAULT else 500,
        )
    for j, note in enumerate(notes):
        c.label(24, bottom + 12 + j * 26, note, 16, MUTED)
    return c


def long_chart(summary):
    models = summary["models"]
    order = sorted(models, key=lambda k: models[k]["prompts"][LAST]["total"])
    c = layout(
        models,
        "How many tokens do the same long prompts need?",
        "72 documents at four widths. The right panel shows the default tokenizer’s saving against each row at 3,968.",
        "prompts",
        order,
        [
            "Widths refer to the released RAI BPE before decoding. Whiskers show paired 95% document intervals.",
            f"Positive savings favor {short(DEFAULT)}.   † Some prompts changed on decoding.",
        ],
    )
    c.label(565, 142, "Mean IDs per prompt", 15, INK, 650, "middle")
    for j, width in enumerate(WIDTHS):
        c.label(466 + j * 78, 166, f"{width:,}", 15, PINE if width == LAST else MUTED, 650, "end")
    c.label(867, 142, "Default saving at 3,968", 15, BLUE, 650, "middle")

    def scale(p):
        if not -5 <= p <= 50:
            raise ValueError("Saving outside the displayed interval")
        return 749 + 3.6 * p

    for p in (0, 10, 20, 30, 40, 50):
        line(c, scale(p), TOP - 22, scale(p), TOP + len(models) * STEP - 24, MUTED if p == 0 else "#d7e1e9")
        c.label(scale(p), 166, f"{p}%", 13, MUTED, 500, "middle")
    for i, key in enumerate(order):
        row = models[key]["prompts"]
        y = TOP + STEP * i
        for j, width in enumerate(WIDTHS):
            c.label(
                466 + j * 78,
                y,
                f"{row[width]['mean']:,.0f}",
                16,
                PINE if width == LAST else INK,
                650 if width == LAST else 500,
                "end",
            )
        if key == DEFAULT:
            c.label(1016, y, "Reference", 15, PINE, 650, "end")
            continue
        values = row[LAST]["saving"]
        color = BLUE if values[0] >= 0 else GOLD
        whisker(c, scale, y - 5, values, color)
        c.label(1016, y, f"{values[0]:.2f}%", 15, color, 650, "end")
    return c.svg()


def cache_chart(summary):
    models = summary["models"]
    order = sorted(models, key=lambda k: models[k]["public"]["prefill"])
    c = layout(
        models,
        "When does an append change earlier tokens?",
        "Rollback removes an old ID. Prefill counts all IDs after the first mismatch, including replacements.",
        "public",
        order,
        [
            "Bars start at zero. Full width represents 25% of appends for rollback and 16 IDs per append for prefill.",
            "Changed words count intact words with different tokens.   † Some public inputs changed on decoding.",
        ],
    )
    c.label(607, 142, "2,500 public appends", 15, INK, 650, "middle")
    c.label(916, 142, "450 rewrites", 15, INK, 650, "middle")
    for x, title, color in [
        (511, "Rollback rate", GOLD),
        (702, "Mean prefill", PINE),
        (877, "Words changed", BLUE),
        (975, "Mean prefill", BLUE),
    ]:
        c.label(x, 166, title, 14, color, 650, "middle")
    for i, key in enumerate(order):
        y = TOP + STEP * i
        row = models[key]
        public = row["public"]
        rollback = public["changed"] / public["n"]
        prefill = public["prefill"] / public["n"]
        for x, frac, color, text in [
            (430, rollback / 0.25, GOLD, f"{rollback:.2%}"),
            (625, prefill / 16, PINE, f"{prefill:.2f}"),
        ]:
            if not 0 <= frac <= 1:
                raise ValueError("Append result outside the displayed interval")
            c.box(x, y - 11, 100, 12, "#dfe8ee", 2)
            c.box(x, y - 11, 100 * frac, 12, color, 2)
            c.label(x + 163, y, text, 15, color, 650, "end")
        c.label(908, y, f"{row['edits']['words_changed'] / summary['words']:.2%}", 15, BLUE, 600, "end")
        c.label(1005, y, f"{row['rewrites']['prefill'] / row['rewrites']['n']:.2f}", 15, BLUE, 600, "end")
    return c.svg()


def ci(values, digits=2):
    point, low, high = values
    return f"{point:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|---|" + "---:|" * (len(headers) - 1),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def cache_cells(row):
    n = row["n"]
    return [
        f"{row['changed'] / n:.2%}",
        f"{row['rolled_back_ids'] / n:.3f}",
        f"{row['p95']} / {row['max_rollback']}",
        f"{row['prefix_ids']:,} / {row['previous_ids']:,}",
        f"{row['prefix_ids'] / row['previous_ids']:.2%}",
        f"{row['prefill'] / n:.3f}",
    ]


def markdown(summary):
    models = summary["models"]
    long = sorted(models, key=lambda k: models[k]["prompts"][LAST]["total"])
    rewrites = sorted(models, key=lambda k: models[k]["rewrites"]["prefill"])
    public = sorted(models, key=lambda k: models[k]["public"]["prefill"])
    branches = sorted(models, key=lambda k: models[k]["branches"]["prefill"])
    ref = models[DEFAULT]
    base = models[RELEASE]
    previous = models[UNICODE]
    winner = long[0]
    best_external = next(k for k in long if k in CONTROL and not models[k]["audit"]["prompts"]["changed"])
    exact_n = ref["prompts"][LAST]["exact_n"]
    flags = []
    for key, row in models.items():
        for task, title in [
            ("prompts", "long prompts"),
            ("public", "public prefix or full strings"),
            ("synthetic", "synthetic strings"),
        ]:
            a = row["audit"][task]
            if a["changed"] and a["changed"] == a["removed_leading_space"] == a["lossy"]:
                flags.append(
                    f"{name(key)} dropped one leading space on {a['changed']:,} of {a['inputs']:,} {title}."
                )
            elif a["changed"]:
                flags.append(
                    f"{name(key)} changed {a['changed']:,} of {a['inputs']:,} {title} on decode. "
                    f"{a['lossy']:,} still differed after Romanian normalization and "
                    f"{a['removed_leading_space']:,} lost exactly one leading space."
                )
    unknown = sum(a["unknown"] for row in models.values() for a in row["audit"].values())
    columns = ["Tokenizer", "Rollback", "Removed", "p95 / max", "Reused / old IDs", "Prefix reuse", "Prefill"]
    p, q = ref["public"], base["public"]
    lines = [
        "# Romanian prompts and prefix reuse",
        (
            "[Per-input counts](context-counts.json.gz) · [Totals and intervals](context.json) · "
            "[Original prompt study](../efficiency/README.md) · [Merge audit](../sensitivity/merges.md) · "
            "[Append probes](../linguistic/diagnostics.md)"
        ),
        (
            f"**{name(winner)}** used the fewest IDs on the longest prompts "
            f"({models[winner]['prompts'][LAST]['total']:,}). The default, **{name(DEFAULT)}**, used "
            f"{ref['prompts'][LAST]['total']:,} IDs, saving {base['prompts'][LAST]['saving'][0]:.2f}% against "
            f"{name(RELEASE)} and {models[best_external]['prompts'][LAST]['saving'][0]:.2f}% against "
            f"{name(best_external)}, the shortest external tokenizer with exact reconstruction on all four widths."
        ),
        (
            f"Compared with {short(UNICODE)}, the regional rules saved "
            f"{previous['prompts'][LAST]['total'] - ref['prompts'][LAST]['total']:,} IDs across the 72 longest "
            f"prompts and {previous['public']['prefill'] - ref['public']['prefill']:,} prefill IDs across "
            f"the 2,500 public appends. Both tokenizers rolled back on {p['changed']:,} appends."
        ),
        (
            f"The default rolled back previous IDs on **{p['changed']:,} of 2,500 appends** versus "
            f"{q['changed']:,} for {name(RELEASE)}. It still required fewer new IDs after reuse "
            f"({p['prefill']:,} versus {q['prefill']:,}). Most of its rollbacks came from appending inside words "
            f"({ref['groups']['inside']['changed']} of {p['changed']})."
        ),
        (
            "All tokenizers received identical visible strings with Romanian normalization (NFC and cedilla repair). "
            "Each retained its own tokenizer processing. We encoded content without added controls and decoded with "
            "special IDs visible. These comparisons measure IDs only. They do not measure model quality, latency, "
            "native streaming support or the cost of a particular cache implementation."
        ),
        "**† Decode audit.** " + " ".join(flags) + " Romanian normalization did not restore the missing spaces. "
        f"We counted {unknown:,} unknown IDs overall. "
        "All primary rows retain all observations. The exact-only columns use common subsets across all tokenizers.",
        "## Four views of each document",
        "![Mean prompt lengths and paired savings at the longest width](context.svg)",
        (
            "We reused the 72 Rai-150M-Base documents, 24 each from Wikipedia, books and legal text. The four "
            "nested windows end immediately before the same continuation within each document. Headings give the "
            "released RAI BPE width before decoding. Re-encoding the isolated text can change even that tokenizer’s "
            "count. Means divide by 72. No target, chat template or padding enters the comparison."
        ),
        (
            "Rows follow the 3,968-ID window totals. **Fit** counts prompts that need at most 4,096 positions, "
            "with no output reserve. This common budget is illustrative. **Default saving** is "
            "`100 × (1 − default total / row total)` at 3,968. Brackets give paired 95% percentile intervals from "
            "10,000 document draws within domains (seed 42), shared across widths and tokenizers. "
            f"**Exact mean** uses the {exact_n} longest-width strings reproduced exactly by everyone."
        ),
        table(
            ["Tokenizer", *(f"{w:,}" for w in WIDTHS), "Fit / 72", "Default saving (%)", "Exact mean"],
            (
                [
                    label(k, models[k], "prompts"),
                    *(f"{r[w]['mean']:,.2f}" for w in WIDTHS),
                    r[LAST]["fit"],
                    "Reference" if k == DEFAULT else ci(r[LAST]["saving"]),
                    f"{r[LAST]['exact_total'] / exact_n:,.2f}",
                ]
                for k in long
                for r in [models[k]["prompts"]]
            ),
        ),
        "## Prefix reuse on public text",
        "![Rollback frequency and prefill after appends and rewrites](context-cache.svg)",
        (
            "For every update we independently encode both strings. If their longest common ID prefix has length "
            "`k`, a causal cache can reuse those first `k` positions. **Removed** is the old length minus `k`. "
            "**Prefill** is the new length minus `k`. A later matching suffix cannot be reused under this rule. "
            "Both means include zeros. **Rollback** counts updates removing any old ID. **Prefix reuse** divides total "
            "reused IDs by total old IDs. The 95th percentile uses the higher order statistic across all updates."
        ),
        (
            "Each public prefix contains up to 120 characters. We appended 40 characters at five kinds of cuts, "
            "500 per group. Documents can recur across groups, so these results are descriptive. Rows follow mean "
            f"prefill. **Exact prefill** restricts the mean to the {ref['exact_public']['n']:,} updates where every "
            "tokenizer reproduced both strings."
        ),
        table(
            [*columns, "Exact prefill"],
            (
                [label(k, models[k], "public"), *cache_cells(models[k]["public"]), f"{r['prefill'] / r['n']:.3f}"]
                for k in public
                for r in [models[k]["exact_public"]]
            ),
        ),
        "### Rollback rate by cut",
        (
            "Word cuts precede a space and a letter. Inside cuts fall between letters. Sentence and colon cuts "
            "precede a space and a letter after the corresponding punctuation. Newline cuts precede a letter."
        ),
        table(
            ["Tokenizer", "Word", "Inside", "Sentence", "Colon", "Newline"],
            (
                [
                    label(k, models[k], "public"),
                    *(f"{a['changed'] / a['n']:.1%}" for a in models[k]["groups"].values()),
                ]
                for k in public
            ),
        ),
        "## Replacing completed prompts",
        (
            f"Rewriting changed how the default encoded **{ref['edits']['words_changed']} intact words** compared "
            f"with {base['edits']['words_changed']} for {name(RELEASE)}. The default required "
            f"{ref['rewrites']['prefill']:,} new IDs across all replacements, "
            f"{base['rewrites']['prefill'] - ref['rewrites']['prefill']:,} fewer than the released tokenizer."
        ),
        (
            f"The [450 synthetic equivalent pairs](../../data/romanian_pairs/README.md) include "
            f"{summary['equal']} identical pairs after normalization. We replace the standard prompt with the "
            "variant. Each row gives the total number of changed boundaries, affected intact words and shared "
            "prefix bytes outside the reusable ID prefix, followed by cache metrics. Removed IDs and prefill are "
            "means across all 450 replacements."
        ),
        (
            "We aligned characters by minimum edit distance using the original merge audit’s tie rules and "
            "verified the byte pieces against both inputs. **Flips** count changes in whether an ID ends at each "
            f"of {summary['gaps']:,} internal UTF-8 byte gaps whose two neighbors stay adjacent and equal. "
            "This includes gaps within split characters. **Words** count intact word spans touched by any old "
            "token whose aligned span and ID fail to survive together. The original probes treat hyphenated "
            "letter runs and numbers with decimal separators as single words. A token crossing into edited text can "
            "affect a whole word without flipping a boundary inside it."
        ),
        table(
            [
                "Tokenizer",
                "Flips",
                f"Words / {summary['words']:,}",
                "Bytes back",
                "Removed",
                "Prefix reuse",
                "Prefill",
            ],
            (
                [
                    name(k),
                    e["flips"],
                    e["words_changed"],
                    e["rollback_bytes"],
                    f"{r['rolled_back_ids'] / r['n']:.3f}",
                    f"{r['prefix_ids'] / r['previous_ids']:.2%}",
                    f"{r['prefill'] / r['n']:.3f}",
                ]
                for k in rewrites
                for e, r in [(models[k]["edits"], models[k]["rewrites"])]
            ),
        ),
        "## Extending just the shared prefix",
        (
            "For each pair we encode its longest common character prefix in isolation, then compare it separately "
            f"to each complete branch. These 900 appends include two starts per pair, even for the {summary['empty']} "
            "empty prefixes and the normalized ties. Cache definitions match the public experiment."
        ),
        table(columns, ([name(k), *cache_cells(models[k]["branches"])] for k in branches)),
        "## Paired differences on synthetic inputs",
        (
            f"Each estimate subtracts **{name(DEFAULT)}** from the row. Positive values mean more affected words "
            "(percentage points), more prefill IDs per completed replacement, or more removed IDs per branch. "
            "We resample the 90 template families within phenomena, retaining each pair and both branches together "
            "for all tokenizers. Brackets give pointwise 95% percentile intervals from 5,000 draws (seed 20270101). "
            "These intervals describe the sampled templates. They do not estimate traffic frequencies or adjust "
            "for multiple comparisons."
        ),
        table(
            ["Tokenizer", "Words (pp)", "Rewrite prefill", "Removed per branch"],
            (
                [name(k), *(ci(models[k]["paired"][metric], 3) for metric in ("words_pp", "prefill", "removed"))]
                for k in rewrites
            ),
        ),
        "## Reproduction",
        (
            "From the repository root, install the analysis extra and run `python -m benchmarks.compare_context --check` "
            "to rebuild the statistics offline, verify the overlapping RAI counts and compare both figures, the "
            "summary and this report. Use `--render` to rewrite the derived files. A fresh CPU run with "
            "`python -m benchmarks.compare_context` also needs the parallel extra and pinned tokenizer files in "
            "`external/` and `out/parallel-inputs/`. Override these with `--external-dir` and `--inputs`."
        ),
        (
            "The archive orders prompts by increasing width then original document order, rewrites by the saved "
            "pair IDs, branches by pair then standard and variant, and public appends by the five groups above. "
            "It records column names, input fingerprints, library versions and zero-based decode mismatch indices. "
            "Synthetic decode checks use standard, variant and shared prefix once per pair. Public checks use "
            "prefix then full text for each update. The summary SHA-256 covers canonical uncompressed counts."
        ),
    ]
    return "\n\n".join(lines)

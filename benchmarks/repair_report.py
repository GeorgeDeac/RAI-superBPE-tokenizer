"""Deterministic tables and figure for the frozen v1.4 boundary repair replay."""

from .figures import INK, MUTED, PINE, Chart

HEADLINE = (
    ("g2/normalised", "G2 normalised"),
    ("heldout", "Heldout documents"),
    ("flores", "FLORES-200"),
    ("noise/emoji-100", "Emoji at 100% of sites"),
)


def reduction(row):
    return 100 * (row["base_partial"] - row["repair_partial"]) / row["base_partial"]


def figure(data):
    rows = [(label, data["totals"][key]) for key, label in HEADLINE]
    title = "How many partial tokens does boundary repair remove?"
    desc = ". ".join(f"{label} fell from {r['base_partial']:,} to {r['repair_partial']:,}"
                     for label, r in rows) + ". Total token counts stayed the same."
    chart = Chart(498, title, desc)
    chart.label(32, 39, "RAI   /   OPTIONAL UTF-8 REPAIR", 16, PINE, 700)
    chart.label(1008, 39, f"{data['vocab']:,} IDs    /    {data['rules']} rules", 16, MUTED, 500, "end")
    chart.label(32, 89, title, 32, INK, 700)
    chart.label(32, 125, "Each repair removes two incomplete tokens and replaces them with two complete tokens.",
                18, MUTED)
    chart.box(18, 152, 1004, 278, "#ffffff", 12)
    chart.label(34, 185, "Evaluation", 16, MUTED, 600)
    for x, label in ((404, "Default"), (560, "Repaired"), (1004, "Reduction")):
        chart.label(x, 185, label, 16, MUTED, 600, "end")
    peak = max(5, 5 * (1 + int(max(reduction(r) for _, r in rows) // 5)))
    for i in range(3):
        x = 592 + i * 147
        chart.label(x, 185, f"{peak * i / 2:g}%", 15, MUTED, 500, "middle")
        chart.box(x, 198, 1, 207, "#dce5eb", 0)
    for i, (label, row) in enumerate(rows):
        y = 225 + 54 * i
        chart.label(34, y + 6, label, 17, INK, 600)
        chart.label(404, y + 6, f"{row['base_partial']:,}", 18, INK, 500, "end")
        chart.label(560, y + 6, f"{row['repair_partial']:,}", 18, PINE, 650, "end")
        pct = reduction(row)
        chart.box(592, y - 9, 294 * pct / peak, 18, PINE, 3)
        chart.label(1004, y + 6, f"{pct:.2f}%", 18, PINE, 700, "end")
    chart.label(32, 469, "Bars show the relative decrease in partial tokens. The total number of IDs per input is unchanged.",
                17, MUTED)
    return chart.svg() + "\n"


def table(pairs):
    lines = [
        "| Evaluation | Inputs | Tokens in either mode | Default partial | Repaired partial | Split characters before → after | Inputs changed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in pairs:
        lines.append(
            f"| {label} | {row['docs']:,} | {row['tokens']:,} | {row['base_partial']:,} | "
            f"{row['repair_partial']:,} | {row['base_splits']:,} → {row['repair_splits']:,} | "
            f"{row['changed_docs']:,} |"
        )
    return "\n".join(lines)


def markdown(rows, data):
    totals = data["totals"]
    index = {(r["group"], r["subset"]): r for r in rows}

    def panel(group):
        return table((name, r) for (g, name), r in index.items() if g == group)

    languages = ("ron_Latn", "eng_Latn", "deu_Latn", "hun_Latn", "ukr_Cyrl", "bul_Cyrl", "srp_Cyrl")
    examples = table((name, index["flores", name]) for name in languages)
    headline = table((label, totals[key]) for key, label in HEADLINE)
    return f"""# UTF-8 boundary repair on the v1.4 tokenizer

On normalised G2 text the optional pass removed **{reduction(totals['g2/normalised']):.2f}%** of partial tokens. It removed **{reduction(totals['flores']):.2f}%** across all 204 FLORES-200 subsets. Every input kept the same length in tokens and reconstructed the same normalized bytes.

![Reductions in partial tokens on G2, heldout text, FLORES-200 and artificial emoji](repair.svg)

{headline}

Both runs use SuperBPE B Unicode + regional with {data['vocab']:,} IDs. The second run applies {data['rules']} optional pair rewrites after the final merge. A partial token fails strict UTF-8 decoding by itself. A split character can span multiple partial tokens. A genuine U+FFFD counts as complete. Each applied rule removes one split and two partial tokens.

## Romanian G2

{panel('g2')}

The four views use the same documents. This local replay reports pooled counts. It does not update the G2 registry. The original and cedilla views still use the tokenizer’s Romanian normalizer.

## Heldout documents

{panel('heldout')}

## FLORES-200

Repair reduced partial tokens in **{data['flores_subsets_improved']} of 204** language and script subsets. The rest were unchanged. Each subset contains 997 dev and 1,012 devtest sentences. The pooled rate gives more weight to longer token sequences. The table shows Romanian, English and the other five regional training languages.

{examples}

## Artificial emoji substitutions

{panel('noise')}

Each dose replaces that percentage of eligible ASCII letters after a space in the same 288 Romanian passages. Repair removed 22 partial tokens from the clean passages and from every edited version. **Emoji substitutions added just as many partial tokens in both modes.** These nested stress tests do not estimate how people use emoji.

## Additional probes

{panel('probes')}

The [complete counts](counts.csv) include all 204 subsets and per-panel digests of ordered token and partial-token counts. [Summary and input hashes](summary.json) record the locked inputs, rule digest and pooled counts. See [the implementation and replay instructions](../../docs/repair.md) for offsets, timing and compatibility limits. This experiment measures segmentation only. It gives no evidence about language-model quality.
"""

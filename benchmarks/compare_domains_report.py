"""Heatmaps and compact leaderboards for the domain and FLORES comparisons."""

from html import escape

from rai_superbpe import DEFAULT, UNICODE

from .compare_common import CONTROL, name, short
from .figures import GOLD, INK, MUTED, PINE, Chart

DOMAINS = {"web": "RO web", "en": "English", "code": "Code", "maths": "Math", "all": "Pooled"}
LANGUAGES = {
    "ron_Latn": "RO",
    "eng_Latn": "EN",
    "Latn": "Latin¹",
    "Arab": "Arabic",
    "Cyrl": "Cyrillic",
    "Deva": "Devanagari",
    "Other": "Other",
    "all": "Pooled",
}


def order(table):
    return sorted(table["all"], key=lambda k: (table["all"][k]["tokens"], name(k)))


def percent(value):
    if not value:
        return "0"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}" if value < 1 else f"{value:.2f}"


def shade(value, limits, tint):
    low, high = limits
    fraction = (value - low) / (high - low) if high > low else 0
    return "#" + "".join(f"{round(255 - fraction * (255 - c)):02x}" for c in tint)


def figure(summary, group):
    multi = group == "flores"
    table = summary[group]
    keys = order(table)
    labels = LANGUAGES if multi else DOMAINS
    title = "Compression across writing systems" if multi else "Compression on held-out documents"
    desc = (
        "Input bytes per token and the percentage of tokens flagged by isolated decoding. "
        "Rows are sorted by pooled token count, lowest first."
    )
    top, step = (223, 54) if multi else (189, 43)
    bottom = top + step * len(keys)
    chart = Chart(bottom + (58 if multi else 92), title, desc)
    chart.label(24, 35, "RAI   /   ROMANIAN TOKENIZERS", 15, PINE, 700)
    n = table["all"][DEFAULT]["docs"]
    sample = f"FLORES-200    /    {n:,} sentences" if multi else f"{n:,} documents"
    chart.label(1016, 35, f"{sample}    /    {len(keys)} tokenizers", 16, MUTED, 500, "end")
    chart.label(24, 78, title, 30, INK, 700)
    chart.label(
        24, 110, "Rows run from fewest to most tokens overall. Each column has its own color range.", 17, MUTED
    )
    chart.label(24, top - (35 if multi else 18), "Tokenizer", 15, MUTED, 600)
    spacing = 93 if multi else 73
    if multi:
        chart.label(24, 147, "Top    /    input bytes per token ↑", 16, PINE, 700)
        chart.label(398, 147, "Bottom    /    fallback proxy (%) ↓", 16, GOLD, 700)
        for i, (domain, label) in enumerate(labels.items()):
            x = 312 + spacing * i
            chart.label(x, top - 35, label, 15, INK, 650, "middle")
            count = 204 if domain == "all" else len(summary["subsets"][domain])
            chart.label(x, top - 15, str(count), 14, MUTED, 500, "middle")
        chart.label(24, top - 15, "Subsets →", 14, MUTED, 500)
    for m, (metric, legend, color, tint) in enumerate(
        [
            ("bytes_per_token", "Input bytes per token ↑", PINE, (103, 207, 177)),
            ("fallback_pct", "Fallback proxy (%) ↓", GOLD, (246, 170, 95)),
        ]
    ):
        origin = 312 if multi else 306 + 381 * m
        if not multi:
            chart.label(origin + 2 * spacing, top - 45, legend, 17, color, 700, "middle")
        for i, (domain, label) in enumerate(labels.items()):
            x = origin + spacing * i
            if not multi:
                chart.label(x, top - 18, label, 15, INK, 650, "middle")
            series = [table[domain][key][metric] for key in keys]
            limits = min(series), max(series)
            for j, (key, value) in enumerate(zip(keys, series, strict=True)):
                row = table[domain][key]
                y = top + step * j + (24 * m if multi else 0)
                height = 23 if multi else 39
                detail = (
                    f"{name(key)} · {label} · {row['tokens']:,} tokens · {row['partial']:,} flagged · "
                    f"{row['changed']:,} changed · {row['failures']:,} normalized mismatches"
                )
                chart.items.append(f"<g><title>{escape(detail)}</title>")
                chart.box(x - spacing / 2 + 1.5, y, spacing - 3, height, shade(value, limits, tint), 3)
                text = f"{value:.3f}" if m == 0 else percent(value) + ("%" if multi else "")
                chart.label(x, y + height // 2 + 5, text, 15, INK, 700 if domain == "all" else 500, "middle")
                chart.items.append("</g>")
    for j, key in enumerate(keys):
        y = top + step * j + (24 if multi else 20)
        label, _, note = name(key).partition(" · ")
        if key == DEFAULT:
            chart.box(12, y - 17, 5, 35, PINE, 2)
        chart.label(
            24, y - 2 if note else y + 5, label, 14 if key == DEFAULT else 16, PINE if key == DEFAULT else INK, 650
        )
        if note:
            chart.label(24, y + 15, note, 13, MUTED)
    if multi:
        chart.label(
            24,
            bottom + 30,
            "¹ Latin excludes RO and EN. Each subset contains the same 2,009 sentence positions.",
            16,
            MUTED,
        )
    else:
        chart.label(
            24,
            bottom + 23,
            "Darker green means more input bytes per token. Darker orange means a higher fallback rate.",
            16,
            MUTED,
        )
        chart.label(
            24,
            bottom + 58,
            "A flag means an isolated token decodes with U+FFFD. See the table for round trips and unknown IDs.",
            16,
            MUTED,
        )
    return chart.svg() + "\n"


def diagnostics(row):
    return f"{row['changed']:,} / {row['failures']:,} / {row['unk']:,}"


def leaders(table, columns, shortest=None):
    best = {d: min(row["tokens"] for row in table[d].values()) for d in columns}
    for key in order(table):
        cells = []
        for d in columns:
            row = table[d][key]
            cell = f"{row['bytes_per_token']:.3f} / {percent(row['fallback_pct'])}%"
            cells.append(f"**{cell}**" if row["tokens"] == best[d] else cell)
        total = table["all"][key]
        cells.append(f"{total['tokens']:,}")
        if shortest is not None:
            cells.append(str(shortest[key]))
        yield f"| {name(key)} | " + " | ".join(cells) + f" | {diagnostics(total)} |"


def markdown(summary):
    heldout, flores = summary["heldout"], summary["flores"]
    web = heldout["web"]
    top = min(web, key=lambda k: web[k]["tokens"])
    ref = min(CONTROL, key=lambda k: web[k]["tokens"])
    first = order(flores)[0]
    shortest = summary["shortest_subsets"]
    most = max(shortest, key=shortest.get)
    all_flores = flores["all"]
    overall = order(heldout)[0]
    total = heldout["all"][DEFAULT]
    literals = summary["extra_flags_from_literal_fffd"]
    counts = [heldout[d][DEFAULT]["docs"] for d in DOMAINS if d != "all"]
    lines = [
        "# Compression and byte fallback by domain and language",
        "",
        (
            f"**{name(top)}** used the fewest tokens on Romanian web text ({web[top]['tokens']:,}), "
            f"{100 * (1 - web[top]['tokens'] / web[ref]['tokens']):.1f}% fewer than the shortest external "
            f"encoding from {name(ref)} ({web[ref]['tokens']:,}). "
            f"Across all four held-out sets, **{name(overall)}** used the fewest tokens "
            f"({heldout['all'][overall]['tokens']:,}). Romanian web text accounts for "
            f"{100 * web[DEFAULT]['input_bytes'] / total['input_bytes']:.1f}% of the input bytes."
        ),
        "",
        f"![Bytes per token and fallback rates for {len(web)} tokenizers on four held-out files](domains.svg)",
        "",
        "## Held-out documents",
        "",
        (
            f"The regional rules reduced the pooled count from {heldout['all'][UNICODE]['tokens']:,} IDs "
            f"for {short(UNICODE)} to {total['tokens']:,} for {short(DEFAULT)}. "
            f"Isolated decoding flagged {total['partial']:,} tokens, down from {heldout['all'][UNICODE]['partial']:,}."
        ),
        "",
        (
            f"Every tokenizer received the same **{total['docs']:,} documents** from Romanian web text "
            f"({counts[0]:,}), English ({counts[1]}), code ({counts[2]}) and mathematics ({counts[3]}). "
            "Each cell gives **input bytes per token / fallback percentage**. Higher compression and lower "
            "fallback are preferable. Bold cells mark the fewest tokens in that column, including ties. "
            "Pooled rates use totals over all documents."
        ),
        "",
        (
            "The final column lists **changed / remaining / UNK**. The first count is inputs whose full decoding "
            "differs from the text supplied. The second counts mismatches that remain after NFC and Romanian "
            "cedilla-to-comma mapping on both sides. The third counts unknown token occurrences. "
            "A short encoding with mismatches may lose information. Only Salamandra 2B had a mismatch "
            "after normalization, on one code document."
        ),
        "",
        "| Tokenizer | RO web | English | Code | Math | Pooled | Tokens | Changed / remaining / UNK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *leaders(heldout, DOMAINS),
        "",
        "## FLORES-200 across 204 language and script subsets",
        "",
        (
            f"**{name(first)}** used the fewest tokens across all 409,836 sentences "
            f"({all_flores[first]['tokens']:,}). Its fallback rate was {percent(all_flores[first]['fallback_pct'])}%. "
            f"**{name(most)}** led the most individual subsets ({shortest[most]} of 204). "
            f"The default **{name(DEFAULT)}** used the fewest tokens on Romanian and English in this panel."
        ),
        "",
        (
            f"Across all subsets, {short(DEFAULT)} used {all_flores[DEFAULT]['tokens']:,} tokens with "
            f"{percent(all_flores[DEFAULT]['fallback_pct'])}% flagged, compared with {all_flores[UNICODE]['tokens']:,} "
            f"and {percent(all_flores[UNICODE]['fallback_pct'])}% for {short(UNICODE)}. The default’s rate was "
            f"{percent(flores['ron_Latn'][DEFAULT]['fallback_pct'])}% on Romanian and "
            f"{percent(flores['Deva'][DEFAULT]['fallback_pct'])}% across the Devanagari subsets."
        ),
        "",
        "![Bytes per token above the fallback rate for each script group and tokenizer](domains-languages.svg)",
        "",
        (
            "This comparison includes the five models in the [RAI coverage study](../coverage/domains.md) "
            "and all eleven external references. The dev and devtest splits supply the same 997 and 1,012 positions per subset. "
            "Romanian and English appear separately. The other 125 Latin, 22 Arabic, 12 Cyrillic, "
            "10 Devanagari and 33 remaining subsets follow the script tags in FLORES. "
            "All 204 subsets enter the pool exactly once. Longer encodings carry more weight in the pooled "
            "fallback percentage. **Shortest** counts subsets where the tokenizer used the fewest tokens, "
            "crediting every tie."
        ),
        "",
        "| Tokenizer | Romanian | English | All subsets | Tokens | Shortest | Changed / remaining / UNK |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *leaders(flores, ("ron_Latn", "eng_Latn", "all"), summary["shortest_subsets"]),
        "",
        "## What the rates measure",
        "",
        (
            "- **Compression** divides UTF-8 bytes supplied to the tokenizer by total content IDs. "
            "The held-out reader applies NFC and Romanian normalization uniformly. FLORES sentences have "
            "edge whitespace trimmed before each tokenizer applies its own rules. The numerator stays fixed "
            "across models. UTF-8 width varies by script, so compare tokenizers on the same text."
        ),
        (
            f"- **Round trips** use full sequences without inserted controls. RAI normalization changes "
            f"{all_flores[DEFAULT]['changed']:,} FLORES sentences, including non-Romanian text. A match after "
            "normalization does not guarantee literal fidelity. The counts measure tokenization only."
        ),
        (
            "- **Fallback** counts occurrences of non-UNK IDs that decode to a string containing U+FFFD in "
            "isolation, divided by all IDs. One split character can contribute several flags yet decode "
            "perfectly in context. A literal U+FFFD can also trigger a flag. The inputs include 261 such "
            "characters in math and two in Marathi. Zero flags alone cannot establish losslessness."
        ),
        (
            "- **Source data.** We use the five RAI models’ verified byte-boundary counts and reconstruction checks "
            "from [the original evidence](../coverage/domains.csv) where there is no literal U+FFFD. "
            "We reran math and Marathi for these models using the same isolated-ID test as the references. "
            f"On {name(DEFAULT)}, intact replacement characters added {literals['maths'][DEFAULT]} flags "
            f"in math and {literals['mar_Deva'][DEFAULT]} in Marathi relative to the byte-boundary test."
        ),
        "",
        "## Reproduce on CPU",
        "",
        (
            "The [CSV](domains.csv) contains per-subset and per-domain counts, rates and SHA-256 digests of "
            "ordered (token count, flagged count) pairs as little-endian unsigned 32-bit integers. "
            "The [summary](domains.json) records the script groups, pooled counts and input locks. "
            "Neither includes text. Check the tables and charts offline with the repository’s `[analysis]` extra."
        ),
        "",
        "```sh",
        "python -m benchmarks.compare_domains --check",
        "```",
        "",
        (
            "For a [full replay](../../benchmarks/compare_domains.py) install `[parallel]`. Place the "
            "[external tokenizers](../../src/rai_superbpe/external.json) at `external/<id>/tokenizer.json` and "
            "the [pinned archive and references](../../data/parallel.json) at `out/parallel-inputs` "
            "(`flores.tgz`, `gemma4.json`, `deepseek.json`, `o200k.tiktoken`). Supply the four JSONL files "
            "matching [the heldout locks](../experiment/input_hashes.json). The replay checks fresh Romanian "
            "and English FLORES lengths against the [parallel counts](../parallel/counts.json.gz) sentence "
            "by sentence and checks available historical RAI document counts."
        ),
        "",
        "```sh",
        "python -m benchmarks.compare_domains --extra-domains /path/to/eval --output out/leaderboards/domains",
        "```",
        "",
        "Use `--check` in place of `--output out/leaderboards/domains` to compare a replay with the saved files.",
    ]
    return "\n".join(lines) + "\n"

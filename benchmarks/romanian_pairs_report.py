"""Rebuild the English tables and SVG figures from archived paired counts."""

import csv
from html import escape

from rai_superbpe import DEFAULT, display_name
from rai_superbpe.names import RELEASE, label_for

from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel_figures import dot, line, whisker
from .romanian_pairs import BYTE, LITERAL
from .romanian_pairs_stats import analyse

DEFAULT_TITLE = label_for(DEFAULT).title

TOPICS = {
    "ocr": "Simulated OCR",
    "names": "Proper names",
    "regional": "Regional forms",
    "numbers": "Numbers",
    "mixed": "Romanian + English / code",
    "chat": "Forum, chat and SMS",
    "cedilla": "Legacy cedillas",
    "diacritics": "Diacritics in context",
    "legal": "Legal references",
    "dates": "Dates and times",
    "punctuation": "Punctuation",
    "abbreviations": "Chat abbreviations",
    "contractions": "Contractions",
    "currency": "Currency",
    "all": "All equivalent pairs",
}


def header(bottom, title, caption):
    c = Chart(bottom + 105, title, caption)
    c.label(25, 38, title, 26, INK, 700)
    c.label(1015, 37, "RAI SuperBPE", 20, PINE, 700, "end")
    c.label(25, 68, caption, 16, MUTED)
    return c


def axis(c, x, ticks, bottom):
    for value in ticks:
        line(c, x(value), 116, x(value), bottom, MUTED if value == 0 else "#ccd9e1")
        c.label(x(value), bottom + 21, f"{value}%", 13, MUTED, anchor="middle")


def overhead(rows):
    by_topic = {r["phenomenon"]: r for r in rows if r["tokenizer"] == DEFAULT}
    overall = by_topic.pop("all")
    ordered = [*sorted(by_topic.values(), key=lambda r: -r["raw_change_pct"]), overall]
    bottom = 117 + 38 * len(ordered)
    c = header(
        bottom,
        "When shorter wording costs more per word",
        f"{DEFAULT_TITLE}    /    {overall['pairs']} synthetic pairs    /    "
        f"{overall['families']} families    /    Variant versus standard, pooled by topic",
    )
    c.label(25, 101, "Change in wording", 15, MUTED, 600)
    c.label(270, 101, "Pairs", 15, MUTED, 600, "end")
    for pos, title, color in [(330, "Total tokens", BLUE), (511, "Tokens per word", GOLD)]:
        dot(c, pos, 96, color, color == GOLD)
        c.label(pos + 12, 101, title, 15, color, 650)
    for pos, title in [(819, "Tokens"), (920, "Raw"), (1013, "TO")]:
        c.label(pos, 101, title, 15, MUTED, 600, "end")

    def x(v):
        return 307 + (v + 10) * 13.2

    axis(c, x, range(-10, 21, 5), bottom)
    for i, row in enumerate(ordered):
        y = 136 + 38 * i
        if row is overall:
            c.box(12, y - 18, 1016, 36, "#d5eee7")
        a, b = row["raw_change_pct"], row["to_pct"]
        c.label(25, y + 5, TOPICS[row["phenomenon"]], 16, INK, 700 if row is overall else 500)
        c.label(270, y + 5, row["pairs"], 15, MUTED, 600, "end")
        line(c, x(a), y, x(b), y, "#97a9b5", 2)
        dot(c, x(a), y - 3, BLUE, r=4.5)
        dot(c, x(b), y + 3, GOLD, True)
        c.label(819, y + 5, f"{row['standard_tokens']} → {row['variant_tokens']}", 14, INK, 500, "end")
        c.label(920, y + 5, f"{a:+.1f}%", 16, BLUE, 600, "end")
        c.label(1013, y + 5, f"{b:+.1f}%", 16, GOLD, 600, "end")
    c.label(
        25,
        bottom + 54,
        "Raw compares total token counts. TO compares tokens per word, recounting words on each side.",
        16,
        INK,
        600,
    )
    c.label(
        25,
        bottom + 81,
        "Negative values indicate a reduction. The word rule counts a hyphenated expression as one word.",
        15,
        MUTED,
    )
    return c.svg()


def triplet(row, key):
    return [row[key + suffix] for suffix in ("", "_lo95", "_hi95")]


def savings(rows, bands):
    metric = "default_saved_both_pct"
    ordered = sorted(
        (
            r
            for r in rows
            if r["phenomenon"] == "all" and r["tokenizer"] != BYTE and not r["tokenizer"].endswith("-literal")
        ),
        key=lambda r: (r[metric], r["tokenizer"]),
    )
    bottom = 117 + 42 * len(ordered)
    c = header(
        bottom,
        f"Token savings with {DEFAULT_TITLE}",
        f"Both sides of {ordered[0]['pairs']} synthetic pairs    /    "
        "Positive savings mean the default uses fewer tokens than the row.",
    )
    for pos, title in [(25, "Tokenizer"), (298, "Savings for the default and 95% interval")]:
        c.label(pos, 101, title, 15, MUTED, 600)
    for pos, title in [(790, "Savings"), (900, "Standard"), (1013, "Variant")]:
        c.label(pos, 101, title, 15, MUTED, 600, "end")

    def x(v):
        return 298 + (v + 5) * 8.05

    axis(c, x, [-5, 0, 10, 20, 30, 40, 45], bottom)
    for i, row in enumerate(ordered):
        y = 138 + 42 * i
        name = row["tokenizer"]
        item = label_for(name)
        estimate = triplet(bands[name], metric)
        c.items.append(
            f"<g><title>{escape(item.text)} · {estimate[0]:+.2f}% "
            f"[{estimate[1]:+.2f}, {estimate[2]:+.2f}]</title>"
        )
        color = PINE if name in (DEFAULT, RELEASE) else (BLUE if estimate[0] > 0 else GOLD)
        if name == DEFAULT:
            c.box(12, y - 20, 1016, 40, "#d5eee7")
        c.label(25, y - 2 if item.detail else y + 5, item.title, 16, INK, 650)
        if item.detail:
            c.label(25, y + 15, item.detail, 13, MUTED)
        whisker(c, x, y, estimate, color)
        c.label(790, y + 5, f"{estimate[0]:+.2f}%", 16, color, 650, "end")
        for pos, key in [(900, "standard_tokens"), (1013, "variant_tokens")]:
            c.label(pos, y + 5, f"{row[key]:,}", 16, INK, 500, "end")
        c.items.append("</g>")
    c.label(
        25,
        bottom + 55,
        "Whiskers resample whole template families within each phenomenon, with paired sides and tokenizers.",
        16,
        INK,
        600,
    )
    c.label(
        25,
        bottom + 81,
        "Counts are content tokens. Intervals describe sensitivity to the selected templates. No model was scored.",
        15,
        MUTED,
    )
    return c.svg()


def table(rows):
    lines = [
        "| Tokenizer | Standard | Variant | Raw Δ | TO | CR, S → V | FR, S → V | Partial, S → V | Same IDs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda r: r["standard_tokens"] + r["variant_tokens"]):
        name = row["tokenizer"]
        label = "UTF-8 bytes" if name == BYTE else display_name(name.removesuffix("-literal"))
        if name.endswith("-literal"):
            label += " · literal"
        if name == DEFAULT:
            label = f"**{label}**"
        lines.append(
            f"| {label} | {row['standard_tokens']:,} | {row['variant_tokens']:,} | "
            f"{row['raw_change_pct']:+.2f}% | {row['to_pct']:+.2f}% | "
            f"{row['standard_cr']:.3f} → {row['variant_cr']:.3f} | "
            f"{row['standard_fr']:.3f} → {row['variant_fr']:.3f} | "
            f"{row['standard_partial']} → {row['variant_partial']} | {row['same_ids']} |"
        )
    return "\n".join(lines)


def report(data, rows, out):
    out.mkdir(exist_ok=True, parents=True)
    summary, intervals, tests = analyse(data, rows)
    for filename, records in (("summary", summary), ("intervals", intervals), ("tests", tests)):
        with (out / f"{filename}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)

    def equivalent(r):
        return r["origin"] == "synthetic" and r["relation"] == "equivalent"

    subset = [r for r in summary if equivalent(r)]
    bands = {r["tokenizer"]: r for r in intervals if equivalent(r) and r["phenomenon"] == "all"}
    for filename, svg in (("overhead", overhead(subset)), ("savings", savings(subset, bands))):
        (out / f"{filename}.svg").write_bytes((svg + "\n").encode())
    lines = [
        "# Romanian paired tokenizer counts",
        "",
        (
            "[Interpretation and methods](README.md) · "
            "[All slices](summary.csv) · [Family intervals](intervals.csv) · [Sign tests](tests.csv)"
        ),
        "",
        (
            "S and V stand for standard and variant. Raw Δ compares pooled token counts. TO compares "
            "pooled tokens per word (FR). CR counts characters per token. Partial counts IDs decoding "
            "to a replacement character in isolation. Same IDs counts pairs encoded identically. "
            f"The bold row marks the default, {DEFAULT_TITLE}."
        ),
        "",
    ]
    for title, origin, topic in [
        ("Synthetic equivalent pairs", "synthetic", "all"),
        ("Original PR #4 pilot", "pr4", "all"),
        ("Legacy cedilla control", "synthetic", "cedilla"),
    ]:
        section = [
            r
            for r in summary
            if r["origin"] == origin
            and r["phenomenon"] == topic
            and r["relation"] == "equivalent"
            and (topic == "cedilla" or not r["tokenizer"].endswith("-literal"))
        ]
        if topic == "cedilla":
            section = [r for r in section if r["tokenizer"].removesuffix("-literal") in LITERAL]
        lines.extend([f"## {title} ({section[0]['pairs']})", "", table(section), ""])
    (out / "tables.md").write_bytes("\n".join(lines).encode())

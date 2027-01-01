"""FLORES+ figures. Only the length comparison includes local extensions."""

from html import escape

from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .flores_plus import EURO, REGIONAL, REUSE, UNICODE, B
from .parallel_figures import dot, line, whisker

A65 = "rai-superbpe-ro65-dh-a"
A70 = "rai-superbpe-ro70-dh-a"
C70 = "rai-superbpe-ro70-dh-c"
ENT = "roen-ent-sb-128k"
RAI = "rai-bpe-96k"
EN = "roen-en-sb-200k"
LABELS = {
    A65: "SuperBPE A · 65% RO",
    A70: "SuperBPE A · 70% RO",
    C70: "SuperBPE C · 70% RO",
    B: "SuperBPE B · 96k",
    REUSE: "SuperBPE B Reuse",
    UNICODE: "SuperBPE B Unicode",
    REGIONAL: "SuperBPE B Unicode + regional",
    ENT: "ROEN Ent SB 128k",
    EN: "ROEN EN SB 200k",
    "roen-sb80m-128k": "ROEN SB80M 128k",
    "roen-sb-128k": "ROEN SB 128k",
    RAI: "RAI BPE 96k",
    "roen-96k": "ROEN 96k",
    "llmic": "llmic",
    "salamandra": "Salamandra",
    EURO: "EuroLLM 9B · local",
}


def signed(value):
    return f"{value:+.2f}%".replace("-", "−")


def panel(size, k, title, caption):
    chart = Chart(size, title, caption)
    chart.label(32, 38, "RAI    /    FLORES+ DEVTEST", 16, PINE, 700)
    chart.label(
        1008, 38, f"1,012 translation pairs    /    281 articles    /    {k} tokenizers", 16, MUTED, 500, "end"
    )
    chart.label(32, 83, title, 31, INK, 700)
    chart.label(32, 116, caption, 17, MUTED)
    chart.box(18, 139, 1004, size - 236, "#ffffff", 10)
    return chart


def axis(chart, x, ticks, end, suffix=""):
    for tick in ticks:
        line(chart, x(tick), 188, x(tick), end, MUTED if tick == 0 else "#d7e2ea")
        chart.label(x(tick), end + 23, f"{tick}{suffix}".replace("-", "−"), 14, MUTED, 500, "middle")


def translation(data):
    rows = data["models"]
    focus = data["focus"]
    names = [ENT, "roen-sb80m-128k", "roen-sb-128k", A65, REGIONAL, UNICODE, B, REUSE, A70, "llmic", RAI, EURO, EN]
    bottom = 188 + 45 * len(names)
    chart = panel(
        bottom + 140,
        len(rows),
        "Romanian and English token counts",
        "Selected tokenizers ranked by the combined total. The dots show mean tokens per sentence.",
    )
    chart.label(34, 171, "Rank", 15, MUTED, 600)
    chart.label(91, 171, "Tokenizer", 15, MUTED, 600)
    for start, label, color in [(376, "Romanian", BLUE), (516, "English", GOLD)]:
        dot(chart, start, 165, color, color == GOLD)
        chart.label(start + 14, 171, label, 16, color, 650)
    for x0, label in [(765, "RO tokens"), (876, "EN tokens"), (999, "Combined")]:
        chart.label(x0, 171, label, 15, MUTED, 600, "end")

    def x(v):
        return 376 + (v - 20) * 8.5

    names.sort(key=lambda name: rows[name]["both_tokens"])
    chart.box(20, 188 + 45 * names.index(focus), 1000, 45, "#e1f4ef")
    axis(chart, x, range(20, 51, 5), bottom)
    for i, name in enumerate(names):
        y = 211 + 45 * i
        row = rows[name]
        r, e = row["ro_mean"], row["en_mean"]
        color = PINE if name == focus else INK
        chart.items.append(f"<g><title>{escape(name)} · RO {r[0]:.3f} · EN {e[0]:.3f} tokens per sentence</title>")
        chart.label(68, y + 6, row["both_rank"], 17, color, 650, "end")
        chart.label(91, y + 6, LABELS[name], 16, color, 700 if name == focus else 500)
        line(chart, x(r[0]), y - 5, x(e[0]), y + 5, "#a9bac5", 1.5)
        whisker(chart, x, y - 5, r, BLUE)
        whisker(chart, x, y + 5, e, GOLD, True)
        for x0, key, fill in [(765, "ro", BLUE), (876, "en", GOLD), (999, "both", color)]:
            chart.label(x0, y + 6, f"{row[key + '_tokens']:,}", 17, fill, 650, "end")
        chart.items.append("</g>")
    chart.label(
        32, bottom + 79, "Whiskers show 95% article bootstrap intervals. Tied totals share a rank.", 17, INK, 600
    )
    chart.label(
        32,
        bottom + 111,
        "Three local SuperBPE profiles extend the 55 PR rows. The highlighted row is the v1.4.0 default.",
        16,
        MUTED,
    )
    return chart.svg() + "\n"


def overhead(data):
    rows, totals = data["models"], data["totals"]
    names = [A70, C70, A65, B, "roen-sb-128k", ENT, RAI, "llmic", "roen-96k", "salamandra", EURO]
    bottom = 188 + 45 * len(names)
    extra = 100 * (totals["ro"]["words"] / totals["en"]["words"] - 1)
    chart = panel(
        bottom + 140,
        len(rows),
        "Why totals and tokens per word can disagree",
        f"The Romanian translations have {extra:.2f}% more words than the English texts under the G2 word rule.",
    )
    chart.label(36, 171, "Selected tokenizer", 16, MUTED, 600)
    for start, label, color in [(267, "Total tokens", BLUE), (458, "Tokens per word", PINE)]:
        dot(chart, start, 165, color, color == PINE)
        chart.label(start + 14, 171, label, 16, color, 650)
    for x0, label, color in [(860, "Raw gap", BLUE), (999, "Per word (TO)", PINE)]:
        chart.label(x0, 171, label, 16, color, 650, "end")

    def x(v):
        return 351 + v * 8.6

    names.sort(key=lambda name: rows[name]["gap_pct"][0])
    chart.box(20, 188 + 45 * names.index(B), 1000, 45, "#e1f4ef")
    axis(chart, x, (-10, 0, 10, 20, 30, 40), bottom, "%")
    for i, name in enumerate(names):
        y = 211 + 45 * i
        row = rows[name]
        gap, to = row["gap_pct"], row["to_pct"]
        chart.label(36, y + 6, LABELS[name], 17, INK, 700 if name == B else 500)
        line(chart, x(gap[0]), y - 4, x(to[0]), y + 4, "#a9bac5", 2)
        whisker(chart, x, y - 4, gap, BLUE)
        whisker(chart, x, y + 4, to, PINE, True)
        chart.label(860, y + 6, signed(gap[0]), 17, BLUE, 650, "end")
        chart.label(999, y + 6, signed(to[0]), 17, PINE, 650, "end")
    chart.label(
        32,
        bottom + 79,
        "Negative values mean Romanian uses fewer tokens than English for that measure.",
        17,
        INK,
        600,
    )
    chart.label(
        32,
        bottom + 111,
        "Frozen PR roster with a local EuroLLM control. Whiskers show 95% article bootstrap intervals.",
        16,
        MUTED,
    )
    return chart.svg() + "\n"

"""English SVGs for the expanded G2 comparison."""
from math import log10

from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .g2_audit import DEFAULT_B, PROFILES, RELEASE, REUSE, UNICODE

FOCUS = {DEFAULT_B: ("Default B", INK), REUSE: ("B Reuse*", BLUE),
         UNICODE: ("B Unicode*", PINE), RELEASE: ("RAI BPE 96k", GOLD)}
DOMAINS = {"legal": "Legal texts", "wiki": "Wikipedia", "books": "Books", "news": "News", "forums": "Forums"}
SELECTED = {
    "rai-superbpe-ro65-dh-a": "SuperBPE A", UNICODE: "SuperBPE B Unicode", REUSE: "SuperBPE B Reuse",
    DEFAULT_B: "SuperBPE B · default", "rai-superbpe-ro65-dh-c": "SuperBPE C", "rai-bpe-128k": "RAI BPE 128k",
    "roen-96k": "ROEN 96k", "roen-code-math-96k": "ROEN Code Math 96k", RELEASE: "RAI BPE 96k",
    "neurograf-80k": "Neurograf 80k", "gemma-2": "Gemma 2", "qwen3": "Qwen 3",
}


def figure(spaces):
    """Align the same four models on every row, including the spacing control."""
    title = "Byte fallback in Romanian text"
    description = "Partial tokens by domain, plus the mean before and after replacing nonbreaking spaces."
    chart = Chart(681, title, description)
    chart.label(32, 38, "RAI    /    SuperBPE B     •     G2 CORPUS v0", 16, PINE, 700)
    chart.label(1006, 38, "3,806 documents     /     5 domains     /     All bars use a 0–0.6% scale", 16, MUTED, 500, "end")
    chart.label(32, 87, title, 34, INK, 700)
    chart.label(32, 121, "Each bar shows the percentage of tokens that split a UTF-8 character.", 18, MUTED)
    chart.box(18, 147, 1004, 309, "#ffffff", 10)
    chart.box(18, 465, 1004, 111, "#e5edf2", 10)
    chart.label(32, 180, "Source", 17, MUTED, 600)
    labels = [*DOMAINS.values(), "Domain mean", "Spaces replaced"]
    for i, label in enumerate(labels):
        y = 220 + 52 * i + (15 if i >= 5 else 0)
        chart.label(32, y + 6, label, 18, INK, 650 if i >= 5 else 500)
    for j, (key, (name, color)) in enumerate(FOCUS.items()):
        x = 212 + j * 202
        chart.label(x + 89, 180, name, 18, color, 700, "middle")
        model = spaces["models"][key]
        rates = [model["normalised"]["domain_pct"][d][0] for d in DOMAINS]
        rates.extend(model[k]["fallback_macro_pct"][0] for k in ("normalised", "space"))
        for i, rate in enumerate(rates):
            y = 220 + 52 * i + (15 if i >= 5 else 0)
            if not 0 <= rate <= 0.6:
                raise ValueError(f"{name} outside the chart scale")
            chart.box(x, y - 6, 90, 12, "#d4e0e8", 3)
            chart.box(x, y - 6, 90 * rate / .6, 12, color, 3)
            chart.label(x + 178, y + 6, f"{rate:.4f}%", 17, color, 650, "end")
    chart.label(32, 610, "The last row repeats the equal-domain mean after replacing only U+00A0 with ordinary spaces.", 17, INK)
    chart.label(32, 646, "* Reuse and Unicode are local additions. Unicode uses 96,512 entries. The other three use 96,000.", 16, MUTED)
    return chart.svg() + "\n"


def _short(name):
    if name == DEFAULT_B:
        return "SuperBPE B (default)"
    if name in PROFILES:
        return "SuperBPE " + FOCUS[name][0]
    if name in FOCUS:
        return FOCUS[name][0]
    if name.startswith("rai-superbpe-"):
        mix, rule, stage = name.removeprefix("rai-superbpe-").split("-")
        rules = "digits + hyphens" if rule == "dh" else "standard"
        return f"SuperBPE {stage.upper()} · {mix[2:]}% · {rules}"
    return name


def spelling(rows):
    """Signed changes in fertility for the same selected candidates as in the report."""
    title = "How spelling changes token counts"
    desc = "Mean token overhead after removing Romanian diacritics or substituting legacy cedillas."
    chart = Chart(775, title, desc)
    chart.label(32, 38, "RAI    /    G2     •     CORPUS v0", 16, PINE, 700)
    chart.label(1008, 38, "3,806 documents     /     5 equally weighted domains", 16, MUTED, 500, "end")
    chart.label(32, 84, title, 34, INK, 700)
    chart.label(32, 119, "The same documents were encoded three ways. Positive values mean more tokens than on normalised text.",
                17, MUTED)
    chart.box(18, 140, 1004, 540, "#ffffff", 10)
    chart.label(32, 174, "Tokenizer", 16, MUTED, 600)
    chart.label(846, 174, "No diacritics", 16, PINE, 700, "end")
    chart.label(997, 174, "Cedillas", 16, BLUE, 700, "end")
    for i, key in enumerate(SELECTED):
        if key in PROFILES:
            chart.box(19, 186 + i * 41, 1002, 41, "#e5f4f0", 3)
    for tick in (-5, 0, 5, 10, 15):
        x = 430 + tick * 18
        chart.label(x, 174, f"{tick}%" if tick <= 0 else f"+{tick}%", 15, MUTED, 500, "middle")
        chart.box(x, 184, 1, 494, MUTED if tick == 0 else "#d3dfe7", 0)
    data = {r["tokenizer"]: r for r in rows}
    for i, (key, label) in enumerate(SELECTED.items()):
        y = 206 + i * 41
        chart.label(32, y + 6, label + ("*" if key in PROFILES else ""), 17, INK, 700 if key in FOCUS else 450)
        for field, offset, edge, color in (("stripped", -6, 846, PINE), ("cedilla", 6, 997, BLUE)):
            value = data[key][f"macro_to_{field}_pct"]
            if not -8 <= value <= 15:
                raise ValueError(f"{key} outside the overhead scale")
            if value:
                chart.box(round(430 + min(value, 0) * 18, 2), y + offset - 4, abs(value) * 18, 8, color, 2)
            else:
                chart.items.append(f'<circle cx="430" cy="{y + offset}" r="3" fill="{color}"/>')
            number = f"{value:+.3f}%".replace("-", "−") if value else "0%"
            chart.label(edge, y + 6, number, 17, color, 650, "end")
    chart.label(32, 714, "* Local profiles. All five SuperBPE configurations shown use 65% Romanian and split digits and hyphens.", 16, INK)
    chart.label(32, 745, "A shorter sequence after removing diacritics can still lose meaning. This test measures length only.", 16, MUTED)
    return chart.svg() + "\n"


def leaderboard(rows):
    """Sort by fallback. Log marks span five orders of magnitude, with a separate zero lane."""
    ordered = sorted(rows, key=lambda r: (r["fallback_rank"], r["macro_fr"], r["tokenizer"]))
    title = "Romanian byte fallback and fertility"
    desc = "Lower rates mean fewer partial tokens. Lower fertility means fewer tokens per word."
    bottom = 190 + 30 * len(rows)
    chart = Chart(bottom + 116, title, desc)
    chart.label(32, 38, "RAI    /    G2     •     CORPUS v0", 16, PINE, 700)
    chart.label(1008, 38, f"{len(rows)} candidates    /    3,806 documents    /    5 equally weighted domains", 16, MUTED, 500, "end")
    chart.label(32, 84, title, 34, INK, 700)
    chart.label(32, 118, "Dots show the partial-token rate on a logarithmic scale. Zero has a separate column. Lower is better.", 17, MUTED)
    chart.box(18, 138, 1004, bottom - 138, "#ffffff", 10)
    for i, row in enumerate(ordered):
        if row["tokenizer"] in FOCUS or i % 2:
            color = "#def2ef" if row["tokenizer"] in FOCUS else "#f2f6f8"
            chart.box(19, 183 + 30 * i, 1002, 30, color, 3)
    for x, label in ((59, "Rank"), (811, "Fallback"), (919, "Tok/word"), (1005, "FR rank")):
        chart.label(x, 168, label, 15, MUTED, 600, "end")
    chart.label(77, 168, "Tokenizer", 15, MUTED, 600)
    for i, tick in enumerate(("0", ".001%", ".01%", ".1%", "1%", "10%")):
        x = 397 + 54 * i
        chart.label(x, 168, tick, 14, MUTED, 500, "middle")
        chart.box(x, 179, 1, bottom - 186, "#d3dfe7", 0)
    for i, row in enumerate(ordered):
        name = row["tokenizer"]
        y = 198 + i * 30
        rate = row["macro_fallback_pct"]
        x = 397 if rate == 0 else 451 + 54 * (log10(rate) + 3)
        if rate and not 424 < x < 703:
            raise ValueError(f"{name} outside the log scale")
        color = FOCUS[name][1] if name in FOCUS else INK
        weight = 700 if name in FOCUS else 450
        label = _short(name)
        if row["unk_normalised"] or row["lossy_docs"]:
            label += "  †"
        chart.label(59, y + 6, row["fallback_rank"], 16, color, weight, "end")
        chart.label(77, y + 6, label, 16, color, weight)
        dot = color if name in FOCUS else "#627f94"
        radius = 6 if name in FOCUS else 4
        chart.items.append(f'<circle cx="{x:.2f}" cy="{y}" r="{radius}" fill="{dot}"/>')
        for col, value in ((811, f"{rate:.5f}%"), (919, f"{row['macro_fr']:.4f}"), (1005, row["fr_rank"])):
            chart.label(col, y + 6, value, 16, color, weight, "end")
    chart.label(32, bottom + 29, "* Local additions to the 54 registered candidates. The three highlighted B profiles use 65% Romanian.", 16, INK, 600)
    chart.label(32, bottom + 59, "† Unknown IDs or text lost on decoding. A zero fallback rate can hide lost characters.", 16, INK, 500)
    chart.label(32, bottom + 89, "FR ranks tokens per word. Ties share a rank. The separate JSON controls are excluded from both rankings.", 16, MUTED)
    return chart.svg() + "\n"

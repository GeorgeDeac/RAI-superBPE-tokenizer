"""English SVGs for the expanded G2 comparison."""
from math import log10

from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .g2_audit import DEFAULT_B, PROFILES, REGIONAL, RELEASE, REUSE, UNICODE

FOCUS = {REGIONAL: ("SuperBPE B Unicode + regional", PINE), UNICODE: ("SuperBPE B Unicode", BLUE),
         REUSE: ("SuperBPE B Reuse", "#71539b"), DEFAULT_B: ("SuperBPE B · 96k", INK), RELEASE: ("RAI BPE 96k", GOLD)}
DOMAINS = {"legal": "Legal", "wiki": "Wikipedia", "books": "Books", "news": "News", "forums": "Forums"}
SELECTED = {
    "rai-superbpe-ro65-dh-a": "SuperBPE A", REGIONAL: FOCUS[REGIONAL][0],
    UNICODE: "SuperBPE B Unicode", REUSE: "SuperBPE B Reuse",
    DEFAULT_B: "SuperBPE B · 96k", "rai-superbpe-ro65-dh-c": "SuperBPE C", "rai-bpe-128k": "RAI BPE 128k",
    "roen-96k": "ROEN 96k", "roen-code-math-96k": "ROEN Code Math 96k", RELEASE: "RAI BPE 96k",
    "neurograf-80k": "Neurograf 80k", "gemma-2": "Gemma 2", "qwen3": "Qwen 3",
}


def figure(spaces):
    """Compare each model across five domains and the two spacing conditions."""
    title = "Byte fallback in Romanian text"
    description = "Partial tokens by domain, plus the mean before and after replacing nonbreaking spaces."
    chart = Chart(626, title, description)
    chart.label(32, 38, "RAI    /    G2     •     CORPUS v0", 16, PINE, 700)
    chart.label(1006, 38, "3,806 documents     /     5 domains     /     All bars use a 0–0.6% scale", 16, MUTED, 500, "end")
    chart.label(32, 87, title, 34, INK, 700)
    chart.label(32, 121, "Each bar shows the percentage of tokens that split a UTF-8 character.", 18, MUTED)
    chart.box(18, 147, 1004, 371, "#ffffff", 10)
    chart.box(820, 147, 202, 371, "#e5edf2", 10)
    chart.label(32, 180, "Tokenizer", 16, MUTED, 600)
    for i, label in enumerate([*DOMAINS.values(), "Mean", "Replaced"]):
        chart.label(370 + 100 * i, 180, label, 16, INK, 650 if i >= 5 else 500, "middle")
    for j, (key, (name, color)) in enumerate(FOCUS.items()):
        y = 219 + j * 63
        chart.label(32, y + 12, _short(key), 16, color, 700)
        model = spaces["models"][key]
        rates = [model["normalised"]["domain_pct"][d][0] for d in DOMAINS]
        rates.extend(model[k]["fallback_macro_pct"][0] for k in ("normalised", "space"))
        for i, rate in enumerate(rates):
            x = 370 + 100 * i
            if not 0 <= rate <= 0.6:
                raise ValueError(f"{name} outside the chart scale")
            chart.box(x - 39, y + 10, 78, 8, "#d4e0e8", 3)
            chart.box(x - 39, y + 10, 78 * rate / .6, 8, color, 3)
            chart.label(x, y, f"{rate:.4f}%", 16, color, 650, "middle")
    chart.label(32, 556, "Replaced repeats the five-domain mean after changing only nonbreaking spaces to ordinary spaces.", 17, INK)
    chart.label(32, 590, "* Local additions to the original G2 registry. The v1.4.0 default is SuperBPE B Unicode + regional.", 16, MUTED)
    return chart.svg() + "\n"


def _short(name):
    if name in FOCUS:
        return FOCUS[name][0] + ("*" if name in PROFILES else "")
    if name.startswith("rai-superbpe-"):
        mix, rule, stage = name.removeprefix("rai-superbpe-").split("-")
        rules = "digits + hyphens" if rule == "dh" else "standard"
        return f"SuperBPE {stage.upper()} · {mix[2:]}% · {rules}"
    return name


def spelling(rows):
    """Signed changes in fertility for the same selected candidates as in the report."""
    title = "How spelling changes token counts"
    desc = "Mean token overhead after removing Romanian diacritics or substituting legacy cedillas."
    bottom = 188 + 41 * len(SELECTED)
    chart = Chart(bottom + 95, title, desc)
    chart.label(32, 38, "RAI    /    G2     •     CORPUS v0", 16, PINE, 700)
    chart.label(1008, 38, "3,806 documents     /     5 equally weighted domains", 16, MUTED, 500, "end")
    chart.label(32, 84, title, 34, INK, 700)
    chart.label(32, 119, "The same documents were encoded three ways. Positive values mean more tokens than on normalised text.",
                17, MUTED)
    chart.box(18, 140, 1004, bottom - 140, "#ffffff", 10)
    chart.label(32, 174, "Tokenizer", 16, MUTED, 600)
    chart.label(846, 174, "No diacritics", 16, PINE, 700, "end")
    chart.label(997, 174, "Cedillas", 16, BLUE, 700, "end")
    for i, key in enumerate(SELECTED):
        if key in PROFILES:
            chart.box(19, 186 + i * 41, 1002, 41, "#e5f4f0", 3)
    for tick in (-5, 0, 5, 10, 15):
        x = 485 + tick * 15
        chart.label(x, 174, f"{tick}%" if tick <= 0 else f"+{tick}%", 15, MUTED, 500, "middle")
        chart.box(x, 184, 1, bottom - 186, MUTED if tick == 0 else "#d3dfe7", 0)
    data = {r["tokenizer"]: r for r in rows}
    for i, (key, label) in enumerate(SELECTED.items()):
        y = 206 + i * 41
        chart.label(32, y + 6, label + ("*" if key in PROFILES else ""), 17, INK, 700 if key in FOCUS else 450)
        for field, offset, edge, color in (("stripped", -6, 846, PINE), ("cedilla", 6, 997, BLUE)):
            value = data[key][f"macro_to_{field}_pct"]
            if not -8 <= value <= 15:
                raise ValueError(f"{key} outside the overhead scale")
            if value:
                chart.box(round(485 + min(value, 0) * 15, 2), y + offset - 4, abs(value) * 15, 8, color, 2)
            else:
                chart.items.append(f'<circle cx="485" cy="{y + offset}" r="3" fill="{color}"/>')
            number = f"{value:+.3f}%".replace("-", "−") if value else "0%"
            chart.label(edge, y + 6, number, 17, color, 650, "end")
    chart.label(32, bottom + 34, "* Local profiles. All six SuperBPE tokenizers share a 65% Romanian base mix and split digits and hyphens.", 16, INK)
    chart.label(32, bottom + 65, "A shorter sequence after removing diacritics can still lose meaning. This test measures length only.", 16, MUTED)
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
    chart.label(32, bottom + 29, "* Local additions to the original 54 entries. The v1.4.0 default is SuperBPE B Unicode + regional.", 16, INK, 600)
    chart.label(32, bottom + 59, "† Unknown IDs or text lost on decoding. A zero fallback rate can hide lost characters.", 16, INK, 500)
    chart.label(32, bottom + 89, "FR ranks tokens per word. Ties share a rank. The separate JSON controls are excluded from both rankings.", 16, MUTED)
    return chart.svg() + "\n"

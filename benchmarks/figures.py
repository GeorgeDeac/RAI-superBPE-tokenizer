"""Dependency-free SVG figures for Git hosts, including the actual segmentation."""
from html import escape
import math

from .xvariants import X_KEYS, load_x

from rai_superbpe import DEFAULT, display_name, load, raw_batch
from rai_superbpe.names import BUDGETS, Label, RELEASE, initialization, label_for

INK = "#162f43"
MUTED = "#4b6477"
PLUM = "#79439c"
PINE = "#087462"
BLUE = "#3466af"
GOLD = "#a55a0c"
PAPER = "#f4f7f9"


class Chart:
    def __init__(self, height, title, description, color=PAPER):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" '
            f'viewBox="0 0 1040 {height}" role="img" aria-labelledby="name description">',
            f'<title id="name">{escape(title)}</title><desc id="description">{escape(description)}</desc>',
            '<style>text{font-family:Inter,Segoe UI,Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
        ]
        self.box(0, 0, 1040, height, color, 18)

    def label(self, x, y, value, size=17, fill=INK, bold=400, anchor="start"):
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                          f'font-weight="{bold}" fill="{fill}">{escape(str(value))}</text>')

    def box(self, x, y, width, height, fill, r=4):
        self.items.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" rx="{r}" fill="{fill}"/>')

    def svg(self):
        return "\n".join([*self.items, "</svg>"])


def budget_key():
    budgets = "     ·     ".join(f"{letter} = {a}k + {b}k" for letter, (a, b) in BUDGETS.items())
    return f"SuperBPE    {budgets}     (BPE prefix + learned entries)"


def segments():
    sentence = "Și-a luat o carte de la bibliotecă în 2026."
    chart = Chart(760, "Romanian token boundaries", sentence, "#102e40")
    chart.label(32, 38, "ROMANIAN    /    TOKEN BOUNDARIES", 15, "#89e3c9", 700)
    chart.label(32, 83, sentence, 31, "#ffffff", 600)
    chart.label(1005, 37, "·  marks a space inside a position", 16, "#c2d7e1", 400, "end")
    for j, name in enumerate((RELEASE, "quota-both", DEFAULT, *X_KEYS)):
        if name in X_KEYS:
            tok = load_x(name)
            parts = [tok.piece(pos).decode() for pos in tok.encode(sentence)]
        else:
            tok = load(name)
            parts = [tok.decode([i]) for i in raw_batch(tok, [sentence])[0]]
        if "".join(parts) != sentence:
            raise ValueError("Illustration needs byte-complete tokens")
        x, y = 32, 138 + j*91
        heading = display_name(name) + ("   (80k + 16k + 512)" if name == DEFAULT else "")
        chart.label(32, y-12, heading, 18, "#fff", 600)
        chart.label(1006, y-12, f"{len(parts)} positions", 18, "#fff", 600, "end")
        for i, piece in enumerate(parts):
            w = len(piece)*11 + 24
            colors = ["#9ae6cd", "#c5f5e5"] if name == DEFAULT else ["#c4d6e5", "#e7eff5"]
            if name in X_KEYS:
                colors = ["#d9bcef", "#eedafb"]
            chart.box(x, y, w, 39, colors[i % 2], 6)
            chart.label(x+w/2, y+25, piece.replace(" ", "·"), 17, INK, 500, "middle")
            x += w+5
    return chart.svg()


def bars(title, subtitle, entries, fmt, unit):
    # Tokenizers get a second line for their mix and split. CPU methods need one line.
    models = isinstance(entries[0][0], Label)
    start, step = (150, 51) if models else (108, 37)
    chart = Chart(start + step*len(entries), title, subtitle)
    chart.label(30, 43, title, 24, INK, 700)
    chart.label(30, 73, subtitle, 16, MUTED)
    chart.label(1008, 41, unit, 16, MUTED, 600, "end")
    if models:
        chart.label(30, 103, budget_key() + "     ·     B Reuse = 96k     ·     B Unicode = 96,512", 15, PINE, 600)
    maximum = max(v for _, v, _ in entries)
    for i, (name, value, color) in enumerate(entries):
        y = start+i*step
        if models:
            chart.label(30, y-2 if name.detail else y+6, name.title, 17, color, 650)
            if name.detail:
                chart.label(30, y+17, name.detail, 14, MUTED)
        else:
            chart.label(30, y+6, name, 17, INK, 600 if color == PINE else 400)
        chart.box(316, y-10, 560, 19, "#e0e8ed")
        chart.box(316, y-10, value*560/maximum, 19, color)
        chart.label(1006, y+6, format(value, fmt), 18, color, 700, "end")
    return chart.svg()


def encoding_speed(runtime):
    """The same five configurations on two CPU paths, with the original B controls."""
    chart = Chart(462, "CPU encoding · SuperBPE B Unicode and structured X",
                  "Decimal MB/s over the same mixed sample with and without Cython for B.")
    chart.label(30, 43, "CPU encoding · SuperBPE B Unicode and structured X", 24, INK, 700)
    chart.label(1008, 41, "MB/s ↑", 16, MUTED, 600, "end")
    chart.label(30, 73, "1.94 MB · six workers · five repetitions · X packs fields in Python on both paths", 16, MUTED)
    methods = ((310, "portable", "Portable"), (684, "current", "Cython for B"))
    for x, _, title in methods:
        chart.label(x, 115, title, 17, MUTED, 600)
    rates = {k: v["timing"]["encode_MBps"] for k, v in runtime.items()}
    ceiling = max(value for row in rates.values() for value in row.values())
    for i, key in enumerate((DEFAULT, *X_KEYS)):
        y = 152 + i*42
        color = PINE if key == DEFAULT else PLUM
        chart.label(30, y+5, label_for(key).title, 17, color, 650)
        for x, method, _ in methods:
            value = rates[key][method]
            chart.box(x, y-11, 250, 18, "#e0e8ed")
            chart.box(x, y-11, 250*value/ceiling, 18, color)
            chart.label(x+320, y+5, f"{value:.2f}", 18, color, 700, "end")
    chart.box(30, 355, 977, 1, "#ccd8de", 0)
    chart.label(30, 390, "B Unicode controls", 17, INK, 650)
    control = rates[DEFAULT]
    chart.label(310, 390, f'With offsets   {control["original"]:.2f} MB/s', 17, MUTED)
    chart.label(684, 390, f'Already normalized   {control["normalized"]:.2f} MB/s', 17, MUTED)
    chart.label(30, 430, "Adaptive and parallel share one encoder. The output head only affects model execution.", 16, MUTED)
    return chart.svg()


def quality(proxy):
    """Show the tokenizer, data mix, split and embedding choice as separate fields."""
    start, step = 217, 34
    bottom = start + step*len(proxy)
    chart = Chart(bottom+14, "Language-model loss across seeds",
                  "BPE, SuperBPE and SuperBPE+ X on the same passages. Each row has two seeds and their mean.")
    chart.label(26, 40, "Language-model loss across seeds", 26, INK, 700)
    chart.label(1014, 39, "Bits per UTF-8 byte ↓", 16, MUTED, 600, "end")
    chart.label(26, 70, "27.7–27.9M parameters · 1.57 MB training text · training mix refers to the tokenizer · lower BPB is better",
                16, MUTED)
    chart.label(26, 99, budget_key() + "     ·     B Unicode and X use 96,512 base IDs", 15, PINE, 600)
    for x, color, name in [(26, BLUE, "BPE"), (118, PINE, "SuperBPE"), (256, GOLD, "SuperBPE · composed"), (492, PLUM, "SuperBPE+ X")]:
        chart.box(x, 122, 13, 13, color)
        chart.label(x+21, 134, name, 15, INK, 600)

    def dot(x, y, color, filled):
        chart.items.append(f'<circle cx="{x}" cy="{y}" r="4" stroke="{color}" stroke-width="2" '
                           f'fill="{color if filled else PAPER}"/>')

    for pos, seed in [(773, 42), (901, 73)]:
        dot(pos, 129, INK, seed == 73)
        chart.label(pos+13, 134, f"Seed {seed}", 15, INK)

    for x, text in [(26, "Tokenizer"), (216, "Base mix"), (345, "Split rules"), (488, "Embeddings")]:
        chart.label(x, 180, text, 15, MUTED, 600)
    chart.label(1014, 180, "Mean BPB", 15, MUTED, 600, "end")

    values = [run["bpb"] for row in proxy.values() for run in row["runs"]]
    step_bpb = 0.04
    low, high = math.floor(min(values)/step_bpb), math.ceil(max(values)/step_bpb)

    def position(value):
        return round(619 + (value/step_bpb - low)*277/max(1, high-low), 2)

    for tick in range(low, high+1):
        x = position(tick*step_bpb)
        chart.box(x, 191, 1, bottom-209, "#d0dae2")
        chart.label(x, 180, f"{tick*step_bpb:.2f}", 14, MUTED, 400, "middle")
    for i, (name, row) in enumerate(sorted(proxy.items(), key=lambda item: item[1]["mean_bpb"])):
        y = start + step*i
        model, init = label_for(name), initialization(name)
        color = PLUM if name in X_KEYS else GOLD if init == "Composed" else (
            PINE if model.title.startswith("SuperBPE") else BLUE)
        base = label_for(DEFAULT) if name in X_KEYS else model
        chart.items.append(f'<g><title>{escape(model.text)} · {init.lower()} embeddings</title>')
        chart.label(26, y+5, model.title, 14, color, 700)
        chart.label(216, y+5, base.mixture, 15)
        chart.label(345, y+5, base.split, 15)
        chart.label(488, y+5, init, 15, color, 600)
        values = {r["seed"]: position(r["bpb"]) for r in row["runs"]}
        left, right = values[42], values[73]
        # Separate the marks vertically even when the loss values coincide.
        chart.items.append(f'<line x1="{left}" y1="{y-5}" x2="{right}" y2="{y+5}" '
                           f'stroke="{color}" stroke-width="2"/>')
        dot(left, y-5, color, False)
        dot(right, y+5, color, True)
        chart.label(1014, y+5, f"{row['mean_bpb']:.4f}", 16, INK, 650, "end")
        chart.items.append("</g>")
    return chart.svg()

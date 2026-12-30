"""Dependency-free SVG figures for Git hosts, including the actual segmentation."""
from html import escape

from rai_superbpe import DEFAULT, load, raw_batch

INK = "#162f43"
MUTED = "#4b6477"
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


def segments():
    sentence = "Și-a luat o carte de la bibliotecă în 2026."
    chart = Chart(306, "Romanian token boundaries", sentence, "#102e40")
    chart.label(32, 38, "ROMANIAN    /    TOKEN BOUNDARIES", 15, "#89e3c9", 700)
    chart.label(32, 83, sentence, 31, "#ffffff", 600)
    chart.label(1005, 37, "·  marks a space", 16, "#c2d7e1", 400, "end")
    for j, (name, label) in enumerate([("ro70-baseline", "Released BPE"), ("quota-both", "Quota BPE"),
                                        (DEFAULT, "SuperBPE B")]):
        tok = load(name)
        ids = raw_batch(tok, [sentence])[0]
        parts = [tok.decode([i]) for i in ids]
        if "".join(parts) != sentence:
            raise ValueError("Illustration needs byte-complete tokens")
        x, y = 185, 112 + j*61
        chart.label(32, y+26, label, 18, "#fff", 600)
        for i, piece in enumerate(parts):
            w = len(piece)*10 + 15
            colors = ["#9ae6cd", "#c5f5e5"] if j == 2 else ["#c4d6e5", "#e7eff5"]
            chart.box(x, y, w, 39, colors[i % 2], 6)
            chart.label(x+w/2, y+25, piece.replace(" ", "·"), 17, INK, 500, "middle")
            x += w+5
        chart.label(1006, y+26, f"{len(ids)} IDs", 18, "#fff", 600, "end")
    return chart.svg()


def bars(title, subtitle, entries, fmt, unit):
    height = 140 + 37*len(entries)
    chart = Chart(height, title, subtitle)
    chart.label(30, 43, title, 26, INK, 700)
    chart.label(30, 73, subtitle, 16, MUTED)
    chart.label(1008, 41, unit, 16, MUTED, 600, "end")
    maximum = max(v for _, v, _ in entries)
    for i, (name, value, color) in enumerate(entries):
        y = 108+i*37
        chart.label(30, y+6, name, 17, INK, 600 if color == PINE else 400)
        chart.box(304, y-10, 572, 19, "#e0e8ed")
        chart.box(304, y-10, value*572/maximum, 19, color)
        chart.label(1006, y+6, format(value, fmt), 18, color, 700, "end")
    return chart.svg()


def quality(proxy):
    chart = Chart(730, "Two-seed language-model screen", "Bits per UTF-8 byte on the same passages. Lower is better.")
    chart.label(30, 43, "Language-model loss across seeds", 26, INK, 700)
    chart.label(30, 72, "27.7M parameters · 1.57 MB training text · each dot is one run · lower is better", 16, MUTED)
    def x(v):
        return round(330 + (v - 2.70)*3250, 2)
    for tick in range(270, 289, 3):
        q = x(tick/100)
        chart.box(q, 109, 1, 592, "#d0dae2")
        chart.label(q, 101, f"{tick/100:.2f}", 14, MUTED, 400, "middle")
    chart.label(1006, 101, "Mean BPB", 14, MUTED, 600, "end")
    for i, (name, row) in enumerate(sorted(proxy.items(), key=lambda item: item[1]["mean_bpb"])):
        y = 125 + 26.6*i
        color = BLUE if name.endswith("BPE") else (GOLD if "composed" in name else PINE)
        chart.label(30, y+5, name.replace("-composed", " + composition"), 15, color, 600)
        left, right = sorted(x(run["bpb"]) for run in row["runs"])
        chart.box(left, y-1, right-left, 2, color)
        for pos in (left, right):
            chart.items.append(f'<circle cx="{pos}" cy="{y}" r="5" fill="{color}"/>')
        chart.label(1006, y+5, f"{row['mean_bpb']:.4f}", 15, INK, 600, "end")
    return chart.svg()

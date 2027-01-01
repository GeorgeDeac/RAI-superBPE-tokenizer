"""Regenerate the two English SVGs from the measured JSON, using only the standard library."""

import json
from html import escape
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1] / "reports/domain"
INK = "#162e44"
MUTED = "#4a6074"
TEAL = "#006c68"
RUST = "#ac4325"


def label(x, y, text, size=16, color=INK, bold=False, anchor="start"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(text)}</text>')


def chart(name, title, caption, body, height):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" viewBox="0 0 1040 {height}" '
        'role="img" aria-labelledby="title caption">',
        f'<title id="title">{escape(title)}</title><desc id="caption">{escape(caption)}</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Segoe UI, Arial, sans-serif">',
        label(32, 43, title, 26, bold=True), label(32, 74, caption, 17, MUTED),
        *body, "</g></svg>",
    ]
    (HERE / name).write_text("\n".join(svg) + "\n", encoding="utf-8", newline="\n")


def bpb():
    runs = json.loads((HERE / "rai150m.json").read_bytes())["runs"]
    rows = (("rai", "Rai BPE"), ("plus7", "Rai BPE + 7"), ("unicode", "B Unicode"), ("domain", "B Domain + 7"))
    body = []
    for group, x, heading in (("technical", 200, "Technical · 12 sentences"), ("general", 620, "General · 240 excerpts")):
        body.append(label(x, 123, heading, 18, bold=True))
        for tick in range(5):
            pos = x + tick * 76
            body.append(f'<path d="M{pos} 146v182" stroke="#d7e1e9"/>')
            body.append(label(pos, 352, f"{tick / 2:g}", 14, MUTED, anchor="middle"))
        for i, (arm, name) in enumerate(rows):
            value = mean(r["after"][group]["bpb"] for r in runs if r["arm"] == arm)
            y = 149 + i * 44 + (12 if i > 1 else 0)
            color = TEAL if i % 2 == 0 else RUST
            width = 152 * value
            if group == "technical":
                body.append(label(32, y + 20, name, 17, color, bold=True))
            body.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="26" fill="{color}"/>')
            body.append(label(x + width + 10, y + 20, f"{value:.4f}", 16, color, bold=True))
    body.append(label(32, 397, "Each model used the same original text, 240 updates and 245,760 padded positions per seed.", 16, MUTED))
    chart("bpb.svg", "Seven extra terms increased technical bits per byte",
          "Mean after continuation across seeds 12 and 42. Lower is better. Both B arms use transferred embeddings.",
          body, 423)


def savings():
    results = json.loads((HERE / "compression.json").read_bytes())["results"]
    groups = (("web", "Romanian web"), ("en", "English"), ("code", "Code"), ("maths", "Math"))
    budgets = (256, 512, 1024, 2048, 4096)
    body = [label(32, 125, "Added IDs", 16, MUTED, True)]
    for i, budget in enumerate(budgets):
        body.append(label(32, 172 + i * 51, f"{budget:,}", 18, bold=True))
    for j, (group, heading) in enumerate(groups):
        x = 170 + j * 218
        body.append(label(x, 125, heading, 17, bold=True))
        for i, budget in enumerate(budgets):
            value = results[f"domain{budget}"][group]["savings_pct"]
            y = 152 + i * 51
            body.append(f'<rect x="{x}" y="{y}" width="122" height="24" fill="#eef3f6"/>')
            body.append(f'<rect x="{x}" y="{y}" width="{305 * value:.2f}" height="24" fill="{TEAL}"/>')
            body.append(label(x + 131, y + 19, f"{value:.3f}%", 15, TEAL, bold=True))
    body.append(label(32, 421, "All bars share a 0–0.40% scale. These are token counts only. No language model used these fitted budgets.", 16, MUTED))
    chart("savings.svg", "Broader text saw less than 0.4% token savings",
          "Fewer tokens than B Unicode on held-out documents. Each match replaces at least two complete B Unicode pieces.",
          body, 448)


if __name__ == "__main__":
    bpb()
    savings()

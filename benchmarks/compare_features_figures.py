"""Compact views of full-panel ranks. The accompanying tables include every row."""

from html import escape

from rai_superbpe import DEFAULT, EXTERNAL, UNICODE
from rai_superbpe.names import RELEASE

from .compare_common import SHOW, name, short
from .compare_features_stats import rank
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel_figures import dot, line, path
from .parallel_inputs import REFS


def paint(key):
    if key == DEFAULT:
        return PINE
    if key == RELEASE:
        return GOLD
    return BLUE if key in EXTERNAL or key in REFS else MUTED


def bars(title, subtitle, table, metric, columns, *, highest=False, extra=()):
    """Order selected rows by their rank in the entire field. Each track starts at zero."""
    ranks = rank(table, metric, highest)
    selected = {k for k in (*SHOW, *extra) if k in table}
    keys = sorted(selected, key=lambda k: (ranks[k], k != DEFAULT, k))
    height = 151 + 30 * len(keys)
    c = Chart(height, title, subtitle)
    c.label(27, 38, title, 26, INK, 700)
    c.label(27, 66, subtitle, 16, MUTED)
    c.label(55, 102, "Rank", 14, MUTED, 600, "end")
    c.label(72, 102, "Tokenizer", 15, MUTED, 600)
    width = 664 / len(columns)
    for j, (label, _, _) in enumerate(columns):
        c.label(350 + width * j, 102, label, 15, MUTED, 600)
    for i, key in enumerate(keys):
        y = 124 + i * 30
        color = paint(key)
        c.box(18, y - 14, 1004, 28, "#d9f1ea" if key == DEFAULT else "white")
        c.label(54, y + 5, ranks[key], 15, color, 650, "end")
        c.label(72, y + 5, short(key), 15, color, 650 if key in (DEFAULT, RELEASE) else 500)
        for j, (_, field, fmt) in enumerate(columns):
            x = 350 + width * j
            length = width - 84
            c.box(x, y - 5, length, 10, "#e9eff4")
            value = table[key][field]
            if value:
                c.box(x, y - 5, length * value / max(r[field] for r in table.values()), 10, color)
            c.label(x + width - 14, y + 5, format(value, fmt), 15, INK, 550, "end")
    c.label(
        27,
        height - 14,
        f"Selected rows  ·  Ranks among {len(table)} tokenizers  ·  Ties share a rank"
        "  ·  Each column has its own scale",
        14,
        MUTED,
    )
    return c.svg()


def scatter(table):
    title = "Compression and sensitivity to Romanian rewrites"
    subtitle = f"{len(table)} tokenizers  ·  450 pairs  ·  Lower left is better"
    c = Chart(525, title, subtitle)
    c.label(28, 37, title, 26, INK, 700)
    c.label(28, 66, subtitle, 16, MUTED)
    c.label(28, 110, "Mean absolute change in tokens per pair", 16, INK, 600)

    def x(v):
        return 81 + (v - 11000) / 10

    def y(v):
        return round(426 - (v - 0.70) * 250, 2)

    for i in range(8, 19, 2):
        line(c, 81, y(i / 10), 981, y(i / 10))
        c.label(68, y(i / 10) + 5, f"{i / 10:.1f}", 15, MUTED, 500, "end")
    for n in range(11000, 20001, 1000):
        line(c, x(n), 135, x(n), 426, "#e4eaf0")
        c.label(x(n), 450, f"{n:,}", 15, MUTED, 500, "middle")
    c.label(530, 481, "Total tokens across both versions", 17, INK, 600, "middle")
    edge = sorted({(x(r["both"]), y(r["absolute"])) for r in table.values() if r.get("front")})
    path(c, edge, PINE)
    for k in sorted(table, key=lambda k: (table[k].get("front", False), k == DEFAULT)):
        r = table[k]
        color = PINE if r.get("front") else paint(k)
        label = f"{name(k)} · {r['both']:,} tokens · {r['absolute']:.3f} absolute change"
        c.items.append(f"<g><title>{escape(label)}</title>")
        dot(c, x(r["both"]), y(r["absolute"]), color, bool(r["loss"]), 6 if r.get("front") else 4)
        c.items.append("</g>")
    for key, lx, ly in (
        (DEFAULT, 369, 429),
        (UNICODE, 159, 310),
        (RELEASE, 326, 333),
        ("neurograf-80k", 304, 171),
        ("o200k", 739, 361),
        ("qwen3-152k", 950, 195),
    ):
        r = table[key]
        left = lx < x(r["both"])
        line(c, x(r["both"]), y(r["absolute"]), lx + (6 if left else -6), ly - 5, paint(key), 1.3)
        c.label(lx, ly, short(key), 15, paint(key), 650, "end" if left else "start")
    for key, color, pos in (
        ("Frontier", PINE, 552),
        ("Released RAI BPE", GOLD, 654),
        ("External", BLUE, 821),
        ("Other", MUTED, 931),
    ):
        dot(c, pos, 60, color)
        c.label(pos + 12, 65, key, 15, color, 550)
    c.label(
        28, 510, "Identical points overlap. The open square marks text loss and is excluded from the frontier.",
        14, MUTED,
    )
    return c.svg()

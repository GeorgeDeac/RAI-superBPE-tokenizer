"""Static English figures for paired Romanian rewrite costs."""

from html import escape
from itertools import pairwise

from rai_superbpe import DEFAULT, display_name
from rai_superbpe.names import RELEASE, label_for

from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel_figures import dot, line, whisker
from .romanian_pairs_report import DEFAULT_TITLE, TOPICS


def paired(r):
    c = Chart(
        540,
        "What changes when the wording changes?",
        "Counts on 450 Romanian rewrites, followed by paired estimates and 95% family intervals.",
    )
    c.label(32, 38, "RAI    /    ROMANIAN REWRITES    •    450 PAIRS", 15, PINE, 700)
    c.label(32, 83, "How often does rewriting a prompt cost extra tokens?", 30, INK, 700)
    colors = [BLUE, "#dce6ee", GOLD]
    for x, name, color in zip([334, 534, 758], ["Fewer tokens", "Same count", "More tokens"], colors, strict=True):
        c.box(x, 111, 14, 14, color, 3)
        c.label(x + 21, 124, name, 16, MUTED, 600)
    for i, key in enumerate([DEFAULT, RELEASE]):
        row = r["models"][key]
        y = 144 + 54 * i
        c.label(32, y + 26, DEFAULT_TITLE if i == 0 else "RAI BPE 96k", 17, INK, 650)
        left = 334
        for field, color in zip(["shorter", "same", "longer"], colors, strict=True):
            count = row[field]
            width = count * 668 / 450
            c.box(left, y, width - 2, 39, color, 4)
            c.label(left + width / 2, y + 26, count, 18, INK if field == "same" else "white", 700, "middle")
            left += width
    c.box(16, 260, 1008, 205, "white", 12)
    c.label(32, 294, f"{DEFAULT_TITLE} minus RAI BPE 96k", 21, INK, 700)
    c.label(1001, 293, "Tokens per rewrite  ·  95% interval", 16, MUTED, 600, "end")

    def x(v):
        return 290 + (v + 0.3) * 730

    for tick in [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]:
        line(c, x(tick), 314, x(tick), 419, MUTED if tick == 0 else "#d7e3ed")
        c.label(x(tick), 443, f"{tick:+.1f}" if tick else "0", 15, MUTED, anchor="middle")
    for i, (metric, name, color) in enumerate(
        [("net", "Mean net change", GOLD), ("absolute", "Mean absolute change", BLUE)]
    ):
        y = 342 + i * 53
        values = r["models"][RELEASE]["default_minus_row"][metric]
        c.label(32, y + 6, name, 18, INK, 600)
        whisker(c, x, y, values, color)
        c.label(1000, y + 6, "{:+.2f}  [{:+.2f}, {:+.2f}]".format(*values), 18, color, 650, "end")
    c.label(
        32,
        496,
        "Net change lets shorter prompts offset longer ones. Absolute change counts both directions equally.",
        17,
        INK,
    )
    c.label(32, 522, "Each draw keeps both wordings and all five members of a template family together.", 16, MUTED)
    return c.svg()


def topics(r):
    c = Chart(
        793,
        "Which rewrites change the comparison?",
        "Differences of paired changes in token counts on 14 topics with pointwise family intervals.",
    )
    c.label(30, 42, "Where does the token cost change most?", 29, INK, 700)
    c.label(
        30,
        78,
        f"{DEFAULT_TITLE} minus RAI BPE 96k   /   tokens per rewrite   /   95% family intervals",
        17,
        MUTED,
    )
    c.label(30, 123, "Topic", 16, INK, 650)
    c.label(285, 123, "Families", 16, MUTED, 650, "end")
    for i, title in enumerate(("Net change", "Absolute change")):
        x0 = 448 + 358 * i
        c.label(x0, 123, title, 17, INK, 650, "middle")
        for tick in (-1, 0, 1):
            x = x0 + 80 * tick
            line(c, x, 139, x, 673, MUTED if not tick else "#d7e3ed")
            c.label(x, 698, f"{tick:+d}" if tick else "0", 15, MUTED, anchor="middle")
    order = sorted(r["topics"], key=lambda t: -r["topics"][t]["models"][RELEASE]["default_minus_row"]["net"][0])
    for j, t in enumerate(order):
        row = r["topics"][t]
        y = 160 + j * 38
        c.label(30, y + 5, TOPICS[t], 16, INK, 600)
        c.label(285, y + 5, row["families"], 16, MUTED, 500, "end")
        for i, (metric, color) in enumerate([("net", GOLD), ("absolute", BLUE)]):
            values = row["models"][RELEASE]["default_minus_row"][metric]
            x0 = 448 + 358 * i
            whisker(c, lambda x, origin=x0: origin + x * 80, y, values, color)
            c.label(x0 + 197, y + 5, f"{values[0]:+.2f}", 16, color, 650, "end")
    c.label(
        30,
        741,
        "Right of zero means a larger change for the default. Topics contain 3 to 11 families each.",
        17,
        INK,
    )
    c.label(30, 770, "These exploratory intervals do not account for the number of topics inspected.", 16, MUTED)
    return c.svg()


def frontier(r):
    c = Chart(
        598,
        "Romanian compression and rewrite stability",
        "Total tokens and mean absolute change per pair. The frontier minimizes both metrics.",
    )
    c.label(32, 39, "RAI    /    15 SUPERBPE CONFIGURATIONS    •    900 PROMPTS", 15, PINE, 700)
    c.label(32, 83, "Which tokenizers keep counts low and stable?", 30, INK, 700)
    c.label(
        32,
        118,
        "Lower and farther left is better. The green line connects the observed Pareto frontier.",
        17,
        MUTED,
    )
    c.label(32, 164, "Mean absolute change  ·  tokens per pair", 16, INK, 650)
    c.box(74, 183, 516, 303, "white", 8)

    def xy(key):
        row = r["models"][key]
        return (
            74 + (row["standard"] + row["variant"] - 11100) * 0.39,
            486 - (row["estimates"]["absolute"][0] - 0.73) * 1650,
        )

    for t in (11200, 11500, 11800, 12100, 12400):
        x = 74 + (t - 11100) * 0.39
        line(c, x, 183, x, 486)
        c.label(x, 510, f"{t:,}", 15, MUTED, anchor="middle")
    for t in (0.74, 0.78, 0.82, 0.86, 0.90):
        y = 486 - (t - 0.73) * 1650
        line(c, 74, y, 590, y)
        c.label(63, y + 5, f"{t:.2f}", 15, MUTED, anchor="end")
    c.label(332, 540, "Total tokens across both wordings", 16, INK, 650, "middle")
    groups = {}
    for key in r["frontier"]:
        if label_for(key).title.startswith("SuperBPE"):
            groups.setdefault(xy(key), []).append(key)
    best = [p for p in sorted(groups) if r["frontier"][groups[p][0]]["front"]]
    for a, b in pairwise(best):
        line(c, *a, *b, PINE, 2.2)
    for (x, y), names in groups.items():
        c.items.append("<g><title>" + escape(" / ".join(map(display_name, names))) + "</title>")
        dot(c, x, y, PINE if (x, y) in best else MUTED, r=6)
        c.items.append("</g>")
    c.label(639, 164, "On the frontier", 18, INK, 700)
    for i, p in enumerate(best, 1):
        x, y = p
        key = DEFAULT if DEFAULT in groups[p] else groups[p][0]
        row = r["models"][key]
        cy = 213 + (i - 1) * 78
        c.label(x - 12, y + 20 if i > 1 else y - 10, i, 16, PINE, 700, "middle")
        dot(c, 652, cy - 5, PINE, r=13)
        c.label(652, cy, i, 15, "white", 700, "middle")
        item = label_for(key)
        share = item.mixture.replace(" Romanian", "")
        c.label(678, cy, f"{item.title} · {share}", 16, INK, 650)
        c.label(
            678,
            cy + 25,
            f"{row['standard'] + row['variant']:,} tokens   /   {row['estimates']['absolute'][0]:.3f} change",
            16,
            MUTED,
        )
    c.label(635, 505, "Percentages give the base mix’s Romanian share.", 16, MUTED)
    c.label(635, 530, "All four use digit and hyphen splitting.", 16, MUTED)
    c.label(
        32,
        578,
        "At point 4 the default used 20 fewer tokens than SuperBPE B Unicode, all on emoji-bearing variants.",
        16,
        INK,
    )
    return c.svg()


def pilot(data):
    """Plot aggregate pilot measurements without requiring the training corpus."""
    c = Chart(
        444,
        "What does robustness-aware training cost?",
        "Compared with frequency-only ranking, clean text used more tokens and stripped text used fewer.",
    )
    c.label(32, 38, "RAI    /    TRAINING PILOT    •    926 HELD-OUT EXAMPLES", 15, PINE, 700)
    c.label(32, 81, "Does rewarding merges that survive edits help?", 30, INK, 700)
    c.label(
        32,
        117,
        "Token cost of robustness-aware SuperBPE relative to frequency-only SuperBPE, at the same vocabulary size.",
        17,
        MUTED,
    )
    c.label(32, 162, "Input", 16, INK, 650)
    c.label(460, 162, "Change in total tokens", 16, INK, 650, "middle")
    c.label(1006, 162, "Change [95% interval]", 16, INK, 650, "end")

    def x(v):
        return 600 + 260 * v

    for v in (-1.25, -1, -0.75, -0.5, -0.25, 0, 0.25):
        line(c, x(v), 177, x(v), 350, MUTED if v == 0 else "#d7e3ed")
        c.label(x(v), 373, f"{v:+g}%" if v else "0%", 14, MUTED, anchor="middle")
    for i, (name, row) in enumerate(data["paired_changes"].items()):
        y = 201 + i * 42
        values = [row[k + "_percent"] for k in ("delta", "lower", "upper")]
        color = PINE if values[2] < 0 else GOLD if values[1] > 0 else MUTED
        c.label(32, y + 6, name, 18, INK, 600)
        whisker(c, x, y, values, color)
        c.label(1006, y + 6, "{:+.3f}%  [{:+.3f}, {:+.3f}]".format(*values), 17, color, 650, "end")
    c.label(
        32,
        416,
        "Negative values mean fewer tokens. Wikipedia accounted for 343 of 383 tokens saved with both edits.",
        17,
        INK,
    )
    return c.svg()

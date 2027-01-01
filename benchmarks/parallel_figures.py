"""Publication figures for the bilingual and vocabulary controls, in portable SVG."""
from html import escape
import math

from rai_superbpe import B96, DEFAULT
from rai_superbpe.names import COVERAGE, RELEASE, X_KEYS, label_for
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel_stats import ARMS, FOCUS, NEURO, PARENT, RAI128, REFS
from .pruning import GRID

GREY = "#ccd9e1"
PURPLE = "#8051a4"


def line(c, x1, y1, x2, y2, color=GREY, width=1, dash=""):
    c.items.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" fill="none" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')


def dot(c, x, y, color, square=False, r=4):
    if square:
        c.items.append(f'<rect x="{x-r:.2f}" y="{y-r:.2f}" width="{2*r}" height="{2*r}" '
                       f'fill="white" stroke="{color}" stroke-width="2.3"/>')
    else:
        c.items.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{color}"/>')


def whisker(c, x, y, triplet, color, square=False):
    value, low, high = triplet
    line(c, x(low), y, x(high), y, color, 2)
    for v in low, high:
        line(c, x(v), y-4, x(v), y+4, color, 1.5)
    dot(c, x(value), y, color, square, 4.5)


def name_at(c, name, y):
    if name in REFS:
        title, _, note = REFS[name]["name"].partition(" · ")
        if name == "mistral5":
            title, note = "NemoChonk Nano", "95B A7B Preview"
    else:
        item = label_for(name)
        title, note = item.title, item.detail
    if name == PARENT:
        title += " (parent)"
    color = PINE if name in (*ARMS, *COVERAGE) or name.startswith("ro70-both-") else INK
    if name in X_KEYS:
        color = PURPLE
    c.label(25, y-2 if note else y+5, title, 16, color, 700 if name == DEFAULT else 600)
    if note:
        c.label(25, y+15, note, 13, MUTED)


def parallel(data):
    src = data["corpora"]["flores"]
    models, layout = src["models"], data["layout"]["models"]
    names = sorted(FOCUS, key=lambda n: models[n]["ro"]["tokens"])
    bottom = 148+42*len(names)
    c = Chart(bottom+226, "Romanian and English on the same content",
              "Mean positions per translated sentence, language gap and separate document spacing experiment.")
    c.label(24, 39, "How many positions carry the same content?", 26, INK, 700)
    c.label(1016, 39, "RAI SuperBPE + X", 20, PINE, 700, "end")
    c.label(24, 69, f'FLORES-200   /   {src["n"]:,} pairs from {src["articles"]} articles', 17, MUTED)
    c.label(1014, 69, f'Spacing control   /   {data["layout"]["n"]:,} RO documents', 16, MUTED, 500, "end")
    c.label(25, 106, "Tokenizer", 15, MUTED, 600)
    for x0, lang, color in [(283, "Romanian", BLUE), (410, "English", GOLD)]:
        dot(c, x0, 100, color, color == GOLD)
        c.label(x0+13, 106, lang, 15, color, 650)
    for x0, title in [(609, "RO"), (670, "EN"), (747, "RO vs EN"), (1016, "Collapsing repeated spaces")]:
        c.label(x0, 106, title, 15, MUTED, 600, "end")

    def x(v):
        return 270 + (v-20)*9
    def z(v):
        return 779 + math.log2(v / 0.25)*23
    for v in range(20, 51, 5):
        line(c, x(v), 120, x(v), bottom)
        c.label(x(v), bottom+21, v, 14, MUTED, 400, "middle")
    for v in (0.25, 0.5, 1, 2, 4, 8, 16, 32):
        line(c, z(v), 120, z(v), bottom)
        if v != 0.25:
            c.label(z(v), bottom+21, v, 13, MUTED, 400, "middle")
    for i, name in enumerate(names):
        y = 141+i*42
        row = models[name]
        r, e = row["ro"]["mean"], row["en"]["mean"]
        s = layout[name]["saved"]
        c.items.append(f'<g><title>{escape(row["label"])} · RO {r[0]:.3f} · EN {e[0]:.3f} · '
                       f'gap {row["gap"][0]:+.2f}% · spacing {s[0]:.2f}%</title>')
        if name == DEFAULT:
            c.box(12, y-19, 1016, 40, "#d5eee7")
        name_at(c, name, y)
        line(c, x(r[0]), y, x(e[0]), y, "#97a9b5", 2)
        whisker(c, x, y-2, r, BLUE)
        whisker(c, x, y+2, e, GOLD, True)
        for cx, v, color in ((609, r[0], BLUE), (670, e[0], GOLD)):
            c.label(cx, y+6, f"{v:.3f}", 15, color, 600, "end")
        c.label(747, y+6, f'{row["gap"][0]:+.1f}%', 16, INK, 600, "end")
        whisker(c, z, y, s, MUTED)
        c.label(1016, y+6, f"{s[0]:.2f}%", 15, MUTED, 500, "end")
        c.items.append("</g>")
    c.label(270, bottom+45, "Mean positions per sentence", 16, INK, 600)
    c.label(1016, bottom+45, "Positions saved (%, log scale)", 16, INK, 600, "end")
    c.label(25, bottom+71, "Whiskers show paired 95% bootstrap intervals by article (translations) or document (spacing).", 15, MUTED)
    c.label(25, bottom+94, "One position holds a flat token or an X base ID with three modifiers. X adaptive and X parallel share an encoder.", 15, PURPLE)
    vs = models[RAI128]["default_vs_row"]
    c.box(18, bottom+113, 1004, 97, INK, 10)
    c.label(38, bottom+143, "SuperBPE B Unicode · 65% Romanian vs RAI BPE 128k   /   FLORES-200", 17, "#dce9ef", 600)
    for pos, value, note in [
            (38, vs["ro"]["saved"][0], "fewer RO tokens"),
            (342, vs["en"]["saved"][0], "fewer EN tokens"),
            (646, vs["ro"]["capacity_gain"][0], "more RO text per window")]:
        c.label(pos, bottom+188, f"{value:.2f}%", 26, "#8ce5cb", 700)
        c.label(pos+105, bottom+187, note, 17, "white", 500)
    return c.svg()


def percent_number(value, places):
    """Keep small measured differences visible at the scale of the paired comparisons."""
    if 0 < abs(value) < 0.001:
        return f"{value:.2g}"
    if 0 < abs(value) < 0.1:
        places = 3
    return f"{value:.{places}f}"


def savings(data):
    names = [*X_KEYS, B96, COVERAGE[0], PARENT, RELEASE, RAI128, NEURO, "ergo", "gemma4", "qwen4", "o200k", "mistral5",
             "inkling", "glm54", "deepseek", "llama-3-8b", "kimi"]
    bottom = 206 + 45*len(names)
    c = Chart(bottom+100, "Positions saved by X and SuperBPE B Unicode on two parallel corpora",
              "Savings against each named reference, separately for Romanian and English.")
    c.label(24, 40, "Does the advantage hold on news?", 26, INK, 700)
    c.label(24, 71, "Fewer input positions   /   a flat token or a structured X position   /   no price assumed", 17, MUTED)
    c.label(24, 114, "Comparison", 16, INK, 600)
    c.box(16, 130, 1008, 29, "#ebe5f2")
    c.label(25, 150, "Each X configuration against SuperBPE B Unicode", 16, PURPLE, 650)
    c.box(16, 342, 1008, 29, "#d5eee7")
    c.label(25, 362, "SuperBPE B Unicode · 65% Romanian · digits + hyphens against each reference", 16, PINE, 650)
    for offset, lang, title in [(248, "ro", "Romanian"), (647, "en", "English")]:
        c.label(offset, 113, title, 19, INK, 700)
        for j, (s, color) in enumerate((("FLORES", BLUE), ("WMT16", GOLD))):
            dot(c, offset+155+j*105, 107, color, j == 1)
            c.label(offset+166+j*105, 112, s, 14, color, 600)
        for v in (0, 10, 20, 30, 40, 50):
            line(c, offset+5*v, 160, offset+5*v, 341)
            line(c, offset+5*v, 372, offset+5*v, bottom)
            c.label(offset+5*v, bottom+21, f"{v}%", 13, MUTED, 400, "middle")
        for i, name in enumerate(names):
            mid = 181+i*45 + (0 if name in X_KEYS else 32)
            if lang == "ro":
                name_at(c, name, mid)
            for key, dy, color in (("flores", -8, BLUE), ("wmt", 8, GOLD)):
                comparison = "vs_default" if name in X_KEYS else "default_vs_row"
                models = data["corpora"][key]["models"]
                tied = models[name][lang]["tokens"] == models[DEFAULT][lang]["tokens"]
                value = models[name][comparison][lang]["saved"]
                y = mid+dy
                line(c, offset, y, offset+5*value[0], y, color+"44", 4)
                whisker(c, lambda a, x=offset: x+5*a, y, value, color, dy > 0)
                text = "Tie" if tied else percent_number(value[0], 1) + "%"
                c.label(offset+350, y+5, text, 14, color, 600, "end")
    c.label(24, bottom+43, "Paired 95% intervals resample whole articles. X adaptive and X parallel share an encoder.", 14, MUTED)
    c.label(24, bottom+64, "B Unicode and X normalize one sentence per language on FLORES and none on WMT16.", 14, MUTED)
    news = data["corpora"]["wmt"]
    c.label(24, bottom+85, f'Tie means equal totals in that language. WMT16 covers {news["n"]:,} pairs from {news["articles"]} articles.', 15, INK, 600)
    return c.svg()


def path(c, points, color, width=3, fill="none"):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
    c.items.append(f'<polyline points="{coords}" fill="{fill}" stroke-width="{width}" '
                   f'stroke="{color}" stroke-linejoin="round"/>')


def vocabulary(data):
    curves = data["sweep"]
    c = Chart(1045, "Matched base vocabulary budgets on WMT16",
              "Flat token counts, SuperBPE savings against BPE and X position savings against pruned SuperBPE B.")
    c.label(25, 41, "What changes at the same vocabulary size?", 26, INK, 700)
    c.label(25, 73, "WMT16 news   /   1,999 pairs   /   remove learned entries, retain the alphabet and exclude special IDs from the budget", 16, MUTED)
    c.label(25, 119, "A    Tokens per sentence", 20, INK, 700)
    c.label(542, 119, "B    Romanian savings over the parent", 20, INK, 700)
    c.label(25, 150, "Romanian ↓", 15, MUTED, 600)
    c.label(542, 150, "SuperBPE · 65% Romanian · digits + hyphens", 15, MUTED, 600)
    for i, size in enumerate((32000,80174)):
        dot(c, 281+i*115, 145, INK, not i)
        c.label(293+i*115, 150, f"{size:,}", 15, INK, 600)
    def x(v):
        return 57 + (v-21)*23.5
    def y(v):
        return 535 - (v-20)*11.25
    for v in (22, 26, 30, 34, 38):
        line(c, x(v), 175, x(v), 535)
        c.label(x(v), 558, v, 14, MUTED, 400, "middle")
    for v in range(20,51,5):
        line(c, 57, y(v), 504, y(v))
        c.label(44, y(v)+5, v, 14, MUTED, 400, "end")
    line(c, x(21), y(21), x(40), y(40), MUTED, 1, "5 5")
    c.label(446, 297, "RO = EN", 14, MUTED, 500, "middle")
    for name, title, color, tx, ty in [
            ("ergo","Amazon Ergo",GOLD,309,232),
            (NEURO,"Neurograf 80k",PURPLE,328,476),
            (RAI128,"RAI BPE 128k",BLUE,240,379),
            (ARMS[0],"SuperBPE A · 65%",PINE,109,529)]:
        rows = [curves[name][str(n)] for n in GRID if n <= 80174]
        path(c, [(x(s["en"]["mean"][0]),y(s["ro"]["mean"][0])) for s in rows], color)
        for i,row in enumerate((rows[0],rows[-1])):
            en, ro = row["en"]["mean"], row["ro"]["mean"]
            line(c, x(en[1]), y(ro[0]), x(en[2]), y(ro[0]), color, 1.4)
            line(c, x(en[0]), y(ro[1]), x(en[0]), y(ro[2]), color, 1.4)
            dot(c, x(en[0]), round(y(ro[0]),2), color, not i, 5)
        c.label(tx, ty, title, 15, color, 650)
    c.label(280, 586, "English tokens per sentence →", 16, INK, 600, "middle")

    def u(n):
        return 575 + (n-62000)*397/33872
    def v(p):
        return 535 - p*16.5
    for percent in (0, 5, 10, 15, 20):
        line(c, 575, v(percent), 972, v(percent))
        c.label(565, v(percent)+5, f"{percent}%", 14, MUTED, 400, "end")
    for count in (63872,71872,79872,87872,95872):
        line(c, u(count), 175, u(count), 535)
        c.label(u(count), 558, f"{count:,}", 13, MUTED, 400, "middle")
    sizes = [k for k in GRID if k >= 63872]
    for i, (name, color) in enumerate(zip(ARMS, (PINE,BLUE,PURPLE), strict=True)):
        saved = [curves[name][str(k)]["vs_parent"]["ro"]["saved"] for k in sizes]
        points = [[(u(k), v(vals[j])) for k,vals in zip(sizes,saved)] for j in range(3)]
        path(c, points[1]+points[2][::-1], "none", 0, color+"28")
        path(c, points[0], color, 2.6)
        for px, py in points[0]:
            dot(c, px, round(py,2), color, r=3)
        c.label(984, v(saved[-1][0])+5, name[-1], 17, color, 700)
    c.label(771, 586, "Content entries retained", 16, INK, 600, "middle")
    c.label(25, 618, "At 0%, the variant ties its parent. A, B and C share the first 63,872, 79,872 and 87,872 entries with it, respectively.", 15, INK)
    c.label(25, 641, "Whiskers and shading above show 95% article bootstrap intervals. Lines connect measured prefixes.", 14, MUTED)
    line(c, 25, 665, 1015, 665)
    c.label(25, 699, "C    Positions saved by X over the same 96k SuperBPE B prefix", 20, INK, 700)
    series = [("x-fixed", "X fixed", GOLD, 475), ("x-learned", "X learned", BLUE, 590),
              ("x-adaptive", "X adaptive = X parallel", PINE, 735)]
    for _, title, color, left in series:
        dot(c, left, 729, color)
        c.label(left+12, 734, title, 15, color, 650)
    for offset, lang, title in ((65, "ro", "Romanian"), (575, "en", "English")):
        c.label(offset, 762, title, 15, MUTED, 600)

        def x_base(size):
            return offset + (size-32000)*413/(95872-32000)

        def y_saved(value):
            return 941 - (value-6)*26

        for value in (6, 8, 10, 12):
            line(c, offset, y_saved(value), x_base(95872), y_saved(value))
            c.label(offset-10, y_saved(value)+5, f"{value}%", 14, MUTED, 400, "end")
        for size in (32000, 48000, 63872, 79872, 95872):
            px = x_base(size)
            line(c, px, 779, px, 941, MUTED if size == 79872 else GREY, 1, "4 4")
            c.label(px, 964, f"{size:,}", 13, MUTED, 400, "middle")
        for name, _, color, _ in series:
            pts = [(x_base(k), y_saved(curves[name][str(k)]["vs_b96"][lang]["saved"][0])) for k in GRID]
            path(c, pts, color, 2)
            for px, py in pts:
                dot(c, px, round(py, 2), color, r=2.2)
    c.label(520, 994, "Base content entries retained in B", 16, INK, 600, "middle")
    c.label(25, 1026, "X keeps only retained stems. Frozen modifiers are outside this budget. Each structured position includes three extra fields.", 14, MUTED)
    return c.svg()


def capacity(data):
    rows = data["corpora"]["flores"]["models"]
    names = [*X_KEYS, ARMS[0], B96, *COVERAGE, PARENT, RAI128, RELEASE, "ergo", "o200k", "llama-3-8b"]
    bottom = 170 + 46 * len(names)
    c = Chart(bottom+44, "Illustrative flat-token cost and nominal context capacity",
              "Romanian sentences in 8,192 positions with no assumed price for X.")
    c.label(25, 40, "How many Romanian sentences fit?", 26, INK, 700)
    c.label(25, 72, "FLORES-200   /   $1 per million flat input tokens   /   8,192 available positions   /   no prompt overhead", 16, MUTED)
    c.label(25, 116, "Tokenizer", 16, MUTED, 600)
    c.label(266, 116, "Cost per million sentences ↓", 17, INK, 650)
    c.label(663, 116, "Sentences per window ↑", 17, INK, 650)
    for i, name in enumerate(names):
        y = 154+i*46
        if name == DEFAULT:
            c.box(12, y-20, 1016, 42, "#d5eee7")
        name_at(c, name, y)
        row = rows[name]["ro"]
        a, b = row["usd_per_million_sentences"], row["sentences_per_window"]
        bars = [(663, b/400, f"{b:.2f}", PINE)]
        if a is None:
            c.label(266, y+5, "Structured position · unpriced", 16, PURPLE, 500)
        else:
            bars.append((266, a/50, f"${a:.3f}", GOLD))
        for x, w, text, color in bars:
            c.box(x, y-8, 262, 17, "#dee7ed")
            c.box(x, y-8, 262*w, 17, color)
            c.label(x+337, y+6, text, 17, color, 650, "end")
    c.label(25, bottom, "X packs a B Unicode ID and three modifiers into each position. X adaptive and X parallel use the same encoding.", 15, PURPLE)
    c.label(25, bottom+24, "Nominal capacity uses mean lengths. Actual prices, quality and usable context require separate evaluation.", 15, MUTED)
    return c.svg()


def plots(data):
    return {"parallel": parallel(data), "paired-savings": savings(data),
            "vocabulary": vocabulary(data), "capacity": capacity(data)}

"""English SVGs for matched lengths, early decoder loss and the native checkpoint test."""

from html import escape

from rai_superbpe import B96, DEFAULT, display_name
from rai_superbpe.names import RELEASE as NATIVE_BPE
from rai_superbpe.names import label_for

from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .g2_audit import DEFAULT_B, REGIONAL, RELEASE, REUSE, UNICODE
from .parallel_figures import dot, line, whisker
from .parallel_stats import NEURO, PARENT, RAI128
from .rai_context import WIDTHS

DEFAULT_TITLE = label_for(DEFAULT).title


def panel(height, tag, title, description):
    c = Chart(height, title, description)
    c.label(32, 36, "RAI    /    " + tag, 15, PINE, 700)
    c.label(32, 80, title, 30, INK, 700)
    c.label(32, 112, description, 17, MUTED)
    return c


def g2_rates(g2):
    c = panel(
        655,
        "G2    •    3,806 DOCUMENTS    /    5 DOMAINS",
        "How much Romanian text fits in a token?",
        "Each dot is the mean of five domain rates. Lines show 95% bootstrap intervals for the individual rates.",
    )
    names = {
        "rai-superbpe-ro70-dh-a": "SuperBPE A · 70% RO",
        "rai-superbpe-ro65-dh-a": "SuperBPE A · 65% RO",
        REGIONAL: DEFAULT_TITLE,
        UNICODE: "SuperBPE B Unicode",
        DEFAULT_B: "SuperBPE B · 96k",
        REUSE: "SuperBPE B Reuse",
        "rai-superbpe-ro65-dh-c": "SuperBPE C",
        "rai-bpe-128k": "RAI BPE 128k",
        RELEASE: "RAI BPE 96k",
        NEURO: "Neurograf 80k",
        "gemma-2": "Gemma 2",
        "qwen3": "Qwen 3",
    }
    c.box(18, 140, 1004, 450, "#fff", 10)
    c.label(35, 169, "Selected tokenizer", 16, MUTED, 600)
    keys = sorted(names, key=lambda k: float(g2[k]["macro_fr"]))
    for i, key in enumerate(keys):
        y = 201 + i * 31
        if key == REGIONAL:
            c.box(23, y - 15, 992, 30, "#daf1eb")
        c.label(35, y + 6, names[key], 15 if key == REGIONAL else 17, INK, 700 if key == REGIONAL else 500)
    for metric, title, left, ticks, color in (
        ("macro_cr", "Characters per token ↑", 309, (2.5, 3.5, 4.5, 5.5), PINE),
        ("macro_fr", "Tokens per word ↓", 684, (1.0, 1.5, 2.0, 2.5), BLUE),
    ):

        def x(v, left=left, ticks=ticks):
            if not ticks[0] <= v <= ticks[-1]:
                raise ValueError("G2 interval outside chart")
            return left + 227 * (v - ticks[0]) / (ticks[-1] - ticks[0])

        c.label(left, 169, title, 17, color, 650)
        for v in ticks:
            line(c, x(v), 183, x(v), 557, "#dce6ec")
            c.label(round(x(v)), 577, f"{v:.1f}", 14, MUTED, 400, "middle")
        for i, key in enumerate(keys):
            y = 201 + i * 31
            values = [float(g2[key][metric + suffix]) for suffix in ("", "_lo95", "_hi95")]
            whisker(c, x, y, values, color)
            c.label(left + 318, y + 5, f"{values[0]:.4f}", 16, color, 650, "end")
    c.label(
        32,
        615,
        "All SuperBPE rows use digit and hyphen splitting and 65% Romanian training text unless marked 70%.",
        16,
        INK,
    )
    c.label(32, 639, "For differences between tokenizers, use the paired tests on the same documents.", 16, MUTED)
    return c.svg()


def translation_rates(corpora, totals):
    c = panel(
        609,
        "TRANSLATIONS    •    FLORES-200 AND WMT16",
        "Romanian and English on the same content",
        "Each pair of bars compares the languages within one tokenizer. Rates pool all sentences on each side.",
    )
    names = {
        DEFAULT: DEFAULT_TITLE,
        PARENT: "BPE 96k · same training mix",
        NATIVE_BPE: "RAI BPE 96k · released",
        RAI128: "RAI BPE 128k",
        NEURO: "Neurograf 80k",
        "o200k": "OpenAI o200k_base",
    }
    for x, lang, color in ((32, "Romanian", PINE), (169, "English", BLUE)):
        c.box(x, 137, 17, 10, color)
        c.label(x + 25, 148, lang, 16, color, 650)
    c.label(1006, 148, "Romanian above  ·  English below", 16, MUTED, 500, "end")
    for j, (key, title) in enumerate((("flores", "FLORES-200"), ("wmt", "WMT16 news"))):
        rows = corpora[key]["models"]
        left = 20 + j * 504
        c.box(left, 170, 496, 378, "#fff", 10)
        c.label(left + 16, 200, f"{title}   ·   {corpora[key]['n']:,} pairs", 18, INK, 700)
        for x, metric in ((left + 20, "Characters / token ↑"), (left + 260, "Tokens / word ↓")):
            c.label(x, 228, metric, 15, MUTED, 600)
        for i, (name, title) in enumerate(names.items()):
            y = 253 + i * 50
            c.label(left + 18, y, title, 15, INK, 650 if name == DEFAULT else 500)
            for idx, (side, color) in enumerate((("ro", PINE), ("en", BLUE))):
                n = rows[name][side]["tokens"]
                data = totals[key][side]
                for x, value, limit in (
                    (left + 20, data["characters"] / n, 6.5),
                    (left + 260, n / data["words"], 2),
                ):
                    if not 0 < value <= limit:
                        raise ValueError("Translation rate outside chart")
                    bar_y = y + 5 + idx * 14
                    c.box(x, bar_y, 148, 8, "#e5edf2")
                    c.box(x, bar_y, 148 * value / limit, 8, color)
                    c.label(x + 206, bar_y + 9, f"{value:.3f}", 14, color, 650, "end")
    c.label(
        32,
        576,
        "Bars start at zero and use the same scales in both datasets. A word is a whitespace-delimited string.",
        16,
        MUTED,
    )
    return c.svg()


def prompt_savings(prompts, docs):
    c = panel(
        527,
        "PROMPT LENGTHS ONLY    •    72 DOCUMENTS",
        f"How much space does {DEFAULT_TITLE} save?",
        "Each dot compares one prompt with the released RAI BPE 96k. Negative values mean the default used more tokens.",
    )
    domains = {"wiki": ("Wikipedia", BLUE), "books": ("Books", PINE), "legal": ("Legal", GOLD)}
    for i, (title, color) in enumerate(domains.values()):
        dot(c, 39 + i * 130, 149, color, r=5)
        c.label(53 + i * 130, 154, title, 16, color, 600)
    c.label(991, 154, "72 prompts per length", 16, MUTED, 500, "end")
    c.box(18, 174, 1004, 285, "#fff", 10)
    c.label(37, 202, "Prompt", 16, MUTED, 600)
    c.label(879, 202, "Pooled saving", 16, MUTED, 600, "end")
    c.label(998, 202, "Shorter", 16, MUTED, 600, "end")

    def x(v):
        if not -5 <= v <= 30:
            raise ValueError("Prompt saving outside chart")
        return 143 + 16 * (v + 5)

    for v in range(-5, 31, 5):
        line(c, x(v), 213, x(v), 439, MUTED if v == 0 else "#dde5eb")
        c.label(x(v), 202, f"{v}%", 14, MUTED, 400, "middle")
    for i, width in enumerate(WIDTHS):
        y = 242 + i * 55
        c.label(37, y + 6, f"{width:,}", 18, INK, 600)
        a, b = (prompts["models"][k][str(width)] for k in (DEFAULT, NATIVE_BPE))
        shorter = 0
        for doc, new, ref in zip(docs, a, b, strict=True):
            domain = doc["domain"]
            shorter += new < ref
            dy = (list(domains).index(domain) - 1) * 11
            dot(c, x(100 * (1 - new / ref)), y + dy, domains[domain][1], r=3.1)
        c.label(879, y + 6, f"{100 * (1 - sum(a) / sum(b)):.2f}%", 18, PINE, 650, "end")
        c.label(998, y + 6, f"{shorter} / {len(a)}", 17, INK, 550, "end")
    c.label(
        32,
        487,
        "The prompt lengths refer to the native model input. Both tokenizers re-encode the decoded prompt text.",
        16,
        INK,
    )
    c.label(32, 511, "Pooled saving compares total tokens across all 72 prompts. The dots can overlap.", 16, MUTED)
    return c.svg()


def changes(lookup, g2):
    c = panel(
        589,
        "G2    •    MATCHED DOCUMENTS",
        "How often did the sequence get shorter?",
        "Each row compares a tokenizer or spelling with its reference on the same 3,806 Romanian documents.",
    )
    colors = [PINE, "#c8d6df", GOLD]
    for x, name, color in zip([795, 896, 1002], ["Shorter", "Same", "Longer"], colors):
        c.box(x - 87, 147, 11, 11, color, 2)
        c.label(x, 159, name, 16, MUTED, 600, "end")
    c.label(32, 159, "Tokenizer or spelling", 16, MUTED, 600)
    c.label(320, 159, "Share of documents", 16, MUTED, 600)
    rows = [
        (DEFAULT_TITLE, "vs RAI BPE 96k", lookup("g2", REGIONAL, RELEASE)),
        ("SuperBPE B Reuse", "vs SuperBPE B", lookup("g2", REUSE, DEFAULT_B)),
        ("SuperBPE B Unicode", "vs SuperBPE B", lookup("g2", UNICODE, DEFAULT_B)),
        (DEFAULT_TITLE, "vs SuperBPE B Unicode", lookup("g2", REGIONAL, UNICODE)),
        ("Diacritics removed", "vs standard spelling", lookup("spelling", "stripped", "normalised", REGIONAL)),
        ("Legacy cedillas", "vs standard spelling", lookup("spelling", "cedilla", "normalised", REGIONAL)),
    ]
    for j, (name, reference, row) in enumerate(rows):
        y = 201 + j * 50 + (16 if j >= 4 else 0)
        c.label(32, y - 2, name, 16, INK, 600)
        c.label(32, y + 16, reference, 15, MUTED)
        x = 320.0
        for key, color, tx in zip(("fewer", "equal", "more"), colors, (795, 896, 1002)):
            count = row[key]
            width = count * 355 / row["n"]
            c.box(round(x, 2), y - 10, width, 20, color, 0)
            x += width
            c.label(tx, y + 6, f"{count:,}", 18, MUTED if key == "equal" else color, 600, "end")
    c.box(32, 384, 970, 1, "#c8d6df")
    saved = int(g2[UNICODE]["normalised"]) - int(g2[REGIONAL]["normalised"])
    c.label(
        32,
        529,
        f"{DEFAULT_TITLE} saves {saved:,} tokens over SuperBPE B Unicode across all documents.",
        17,
        INK,
        600,
    )
    c.label(
        32,
        558,
        f"The last two rows use {DEFAULT_TITLE}, which normalizes Romanian cedillas before encoding.",
        16,
        MUTED,
    )
    return c.svg()


def scatter(data):
    c = panel(
        565,
        "SMALL DECODERS    •    256 TRAINING STEPS",
        "Shorter sequences did not predict lower early loss",
        "Each point represents one 96k tokenizer. Loss averages two seeds on the same 256 evaluation windows.",
    )
    colors = {"BPE": MUTED, "A": GOLD, "B": BLUE, "C": PINE}
    c.box(96, 165, 630, 306, "#fff")
    c.label(96, 150, "Bits per UTF-8 byte  ·  lower is better", 16, INK, 600)

    def xy(x, y):
        return round(96 + (x - 4.05) * 900, 2), round(471 - (y - 2.745) * 3400, 2)

    for i in range(5):
        val = 2.75 + 0.02 * i
        _, y = xy(4, val)
        c.box(96, y, 630, 1, "#dce6ec")
        c.label(81, y + 5, f"{val:.2f}", 15, MUTED, 400, "end")
    for i in range(7):
        val = 4.1 + 0.1 * i
        x, _ = xy(val, 2.8)
        c.label(x, 495, f"{val:.1f}", 15, MUTED, 400, "middle")
    for key, r in data["models"].items():
        x, y = xy(r["cr"], r["mean"])
        color = colors[key.split("-")[-1]]
        if not (96 < x < 726 and 165 < y < 471):
            raise ValueError(f"{key} outside plot")
        title = f"{display_name(key)} · CR {r['cr']:.4f} · BPB {r['mean']:.4f}"
        c.items.append(
            f'<circle cx="{x}" cy="{y}" r="5.6" fill="{color}" stroke="#fff" stroke-width="1.2">'
            f"<title>{escape(title)}</title></circle>"
        )
        if key == B96:
            c.items.append(f'<circle cx="{x}" cy="{y}" r="10" stroke="{BLUE}" fill="none" stroke-width="1.6"/>')
    c.label(410, 535, "Unicode characters per token  ·  higher compresses more", 16, INK, 600, "middle")
    for i, (name, color) in enumerate(colors.items()):
        y = 196 + i * 36
        c.box(765, y - 12, 12, 12, color, 6)
        c.label(790, y, "Single-stage BPE" if i == 0 else "SuperBPE " + name, 17, color, 600)
    c.label(765, 346, "Ring = SuperBPE B", 16, BLUE)
    c.label(765, 368, "65% RO · digits + hyphens", 16, BLUE)
    c.label(765, 412, f"Spearman ρ = {data['scores']['mean']['rho']:+.3f}", 20, INK, 700)
    c.label(765, 445, "Four training recipes", 16, MUTED)
    c.label(765, 469, "Random embeddings", 16, MUTED)
    c.label(765, 493, "Equal training text", 16, MUTED)
    return c.svg()


def intervals(context):
    c = panel(
        630,
        "RAI-150M-BASE    •    RELEASED BPE ONLY",
        "What changes when the model sees more of the document?",
        "Change from a 256-token prompt. Dots show estimates for 72 documents. Lines show paired 95% intervals.",
    )
    panels = [
        ("bpb", "Loss  ·  bits per byte ↓", -0.24, 0.04, PINE),
        ("accuracy", "Next-token accuracy  ·  points ↑", -2, 10, PINE),
        ("overlap", "Generated 4-gram overlap  ·  points ↑", -2, 8, BLUE),
        ("repeated", "Repeated 4-grams  ·  points ↓", -12, 6, BLUE),
    ]
    for i, (key, name, low, high, color) in enumerate(panels):
        left = 25 + i % 2 * 504
        top = 140 + i // 2 * 207
        c.box(left, top, 486, 195, "#fff", 10)
        c.label(left + 18, top + 32, name, 18, color, 650)

        def x(v, low=low, high=high, key=key, left=left):
            if not low <= v <= high:
                raise ValueError(f"{key} outside plot")
            return round(left + 97 + (v - low) / (high - low) * 275, 2)

        c.box(x(0), top + 49, 1.6, 112, "#91a6b6")
        for value in (low, 0, high):
            c.label(x(value), top + 181, f"{value:g}", 14, MUTED, 400, "middle")
        for j, width in enumerate(("1024", "2048", "3968")):
            estimate, lo, hi = context[width][key + "_delta"]
            y = top + 67 + j * 37
            c.label(left + 18, y + 5, f"{int(width):,}", 16, INK, 600)
            c.box(x(lo), y - 1.6, x(hi) - x(lo), 3.2, color, 1)
            c.box(x(estimate) - 5, y - 5, 10, 10, color, 5)
            c.label(left + 465, y + 5, f"{estimate:+.3f}" if i == 0 else f"{estimate:+.2f}", 16, color, 600, "end")
    c.label(
        32,
        581,
        "Top row uses the true preceding tokens. Bottom row scores greedy generation against one continuation.",
        16,
        INK,
    )
    c.label(
        32,
        607,
        "Every prompt ends at the same passage within its document. Percentage changes are in percentage points.",
        16,
        MUTED,
    )
    return c.svg()

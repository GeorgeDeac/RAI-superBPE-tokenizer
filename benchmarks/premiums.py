"""Compare FLORES-200 byte and token premiums against each tokenizer's English counts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import tarfile
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

import numpy as np

from rai_superbpe import DEFAULT, UNICODE, load, normalize

from . import compare_domains as board
from . import coverage_domains as coverage
from .common import ROOT, read, sha
from .compare_common import CONTROL, name
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel import identify, read_counts
from .parallel_inputs import LOCK, Pairs, member
from .parallel_stats import DRAWS, SEED, draws, estimate

DEST = ROOT / "reports/premiums"
COVERAGE = coverage.REPORT / "domains.csv"
LEADERBOARD = board.DEST / "domains.csv"
PARALLEL = board.PARALLEL / "counts.json.gz"
SAMPLES = "regional-counts.csv"
RO, EN = "ron_Latn", "eng_Latn"
REGION = coverage.REGIONAL_LANGUAGES
FOCUS = {RO: "Romanian", EN: "English", **REGION}
MODELS = board.MULTILINGUAL
FLORES_SHA = LOCK["archives"]["flores"]["sha256"]
SCRIPTS = {
    "Latn": "Latin", "Arab": "Arabic", "Cyrl": "Cyrillic", "Deva": "Devanagari", "Beng": "Bengali",
    "Ethi": "Ethiopic", "Hant": "Traditional Han", "Hebr": "Hebrew", "Mymr": "Myanmar",
    "Tfng": "Tifinagh", "Tibt": "Tibetan",
}


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def evidence():
    """Validate the shared FLORES panel, keeping the coverage study's normalized bytes separate."""
    rows = board.read_evidence(LEADERBOARD)
    languages = board.validate(rows)
    meta = read(board.DEST / "domains.json")
    if meta["csv_sha256"] != sha(LEADERBOARD) or meta["inputs_sha256"]["flores"] != FLORES_SHA:
        raise ValueError("Leaderboard evidence does not match the pinned inputs")
    original = board.original_rows()
    for lang in languages:
        for model in MODELS:
            row = rows[lang, model]
            if row["failures"] or row["unk"]:
                raise ValueError(f"Incomplete reconstruction on {lang} for {model}")
            if model in coverage.SIZES:
                local = original[lang, model]
                if (local["docs"] != row["docs"] or local["normalized_bytes"] < row["docs"]
                        or local["normalized_bytes"] != original[lang, DEFAULT]["normalized_bytes"]):
                    raise ValueError(f"Different normalized text on {lang} for {model}")
                # board.validate already checked the token counts and the ordered count digests.
                row["tokens"] = local["tokens"]
                row["normalized_bytes"] = local["normalized_bytes"]

    counts = read_counts(PARALLEL)
    info = counts["inputs"]["flores"]
    if (counts["archives"]["flores"] != FLORES_SHA
            or info["strata"] != [s for s, n in coverage.SPLITS.items() for _ in range(n)]
            or len(info["groups"]) != len(info["strata"]) or len(set(info["groups"])) != 562):
        raise ValueError("Unexpected FLORES sentence or article alignment")
    return languages, rows, counts


def measure(path, rows, info):
    """Only the five regional sides need fresh token lengths. Romanian and English are archived."""
    texts = coverage.flores(path)  # verifies the archive SHA-256, split roster and positions
    urls = []
    with tarfile.open(path) as archive:
        for split in coverage.SPLITS:
            lines = member(archive, f"./flores200_dataset/metadata_{split}.tsv")
            urls.extend(item["URL"] for item in csv.DictReader(lines, delimiter="\t"))
    if identify(Pairs(texts[RO], texts[EN], urls, info["strata"])) != info:
        raise ValueError("FLORES article ordering or parallel text differs")
    columns = {}
    for lang, docs in texts.items():
        sizes = [len(t.encode()) for t in docs]
        norm = [normalize(t) for t in docs]
        ref = rows[lang, DEFAULT]
        if (sum(sizes) != ref["input_bytes"] or sum(len(t.encode()) for t in norm) != ref["normalized_bytes"]
                or sum(a != b for a, b in zip(docs, norm, strict=True)) != ref["changed"]):
            raise ValueError(f"Different FLORES bytes or normalization on {lang}")
        if lang in FOCUS:
            columns[lang + "_bytes"] = sizes
    for model in (UNICODE, DEFAULT):
        tok = load(model)
        tables = coverage.piece_tables(tok)
        for lang in REGION:
            row, pairs = coverage.score(tok, tables, texts[lang], lang)
            if row[board.DIGEST] != rows[lang, model][board.DIGEST]:
                raise ValueError(f"Different ordered counts on {lang} for {model}")
            columns[f"{lang}_{model}"] = pairs[:, 0].tolist()
    return csv_text([dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)])


def intervals(samples, rows, counts):
    """Pair every byte and token series by position and resample whole source articles."""
    groups = counts["inputs"]["flores"]["groups"]
    data = list(csv.DictReader(io.StringIO(samples)))
    if len(data) != len(groups):
        raise ValueError("Wrong number of regional rows")
    columns = {}
    for lang in FOCUS:
        key = lang + "_bytes"
        columns[lang, "bytes"] = [int(row[key]) for row in data]
        for model in MODELS if lang in board.SIDES else (UNICODE, DEFAULT):
            if lang in board.SIDES:
                values = counts["models"][model]["flores"][board.SIDES[lang]]["counts"]
            else:
                values = [int(row[f"{lang}_{model}"]) for row in data]
            columns[lang, model] = values
    for (lang, key), values in columns.items():
        total = rows[lang, DEFAULT]["input_bytes"] if key == "bytes" else rows[lang, key]["tokens"]
        if len(values) != len(groups) or sum(values) != total:
            raise ValueError(f"Unmatched {key} totals on {lang}")

    matrix = draws(np.column_stack(list(columns.values())), groups)
    series = dict(zip(columns, matrix.T, strict=True))
    results = {}
    for lang in FOCUS:
        bp = series[lang, "bytes"] / series[EN, "bytes"]
        results[lang] = {
            "byte_premium": estimate(bp),
            "saved_vs_unicode_pct": estimate(100 * (1 - series[lang, DEFAULT] / series[lang, UNICODE])),
            "models": {},
        }
        for model in MODELS if lang in board.SIDES else (UNICODE, DEFAULT):
            tp = series[lang, model] / series[EN, model]
            results[lang]["models"][model] = {
                "token_premium": estimate(tp),
                "relative_tokens_per_byte": estimate(tp / bp),
            }
    return results


def premiums(rows, languages, model):
    """For a script, repeat the English denominator once per translated side."""
    en = rows[EN, model]
    n = len(languages)
    fields = ["docs", "input_bytes", "tokens", "changed"]
    if model in coverage.SIZES:
        fields.append("normalized_bytes")
    totals = {k: sum(rows[lang, model][k] for lang in languages) for k in fields}
    bp = totals["input_bytes"] / (n * en["input_bytes"])
    tp = totals["tokens"] / (n * en["tokens"])
    normalized = {}
    if "normalized_bytes" in totals:
        nbp = totals["normalized_bytes"] / (n * en["normalized_bytes"])
        normalized = {"normalized_byte_premium": nbp, "normalized_relative_tokens_per_byte": tp / nbp}
    return dict(model=model, **totals, byte_premium=bp, token_premium=tp,
                relative_tokens_per_byte=tp / bp, **normalized)


def table(items):
    return csv_text([{k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()} for row in items])


def summarize(index, languages, samples, paired):
    others = [lang for lang in languages if lang != EN]
    minima = {lang: min(index[lang, m]["tokens"] for m in MODELS) for lang in languages}
    models = {}
    for model in MODELS:
        all_rows = [index[lang, model] for lang in languages]
        models[model] = {
            "name": name(model),
            "total_tokens": sum(row["tokens"] for row in all_rows),
            "shortest": sum(row["tokens"] == minima[row["language"]] for row in all_rows),
            "changed": sum(row["changed"] for row in all_rows),
            "below_english_rate": sum(row["relative_tokens_per_byte"] < 1 for row in all_rows),
            "median_token_premium": round(median(index[lang, model]["token_premium"] for lang in others), 6),
        }
    return {
        "flores_sha256": FLORES_SHA,
        "sources_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in (COVERAGE, LEADERBOARD, PARALLEL)},
        "regional_counts_sha256": hashlib.sha256(samples.encode()).hexdigest(),
        "splits": coverage.SPLITS,
        "english": EN,
        "languages": len(languages),
        "scripts": len({lang.split("_")[-1] for lang in languages}),
        "normalized_byte_total_differs": sum(
            index[lang, DEFAULT]["input_bytes"] != index[lang, DEFAULT]["normalized_bytes"] for lang in languages
        ),
        "models": models,
        "bootstrap": {"articles": 562, "draws": DRAWS, "seed": SEED, "estimates": paired},
    }


def scatter(index, languages, models, leaders):
    """Same log scales for each panel. The diagonal is equal tokens per byte."""
    chart = Chart(664, "How translation length and token counts compare",
                  "Each panel shows 204 FLORES-200 sides relative to English. Above the dashed line, "
                  "a side takes more tokens per byte than English. Both axes use logarithmic scales.")
    chart.label(32, 38, "FLORES-200    /    204 LANGUAGE AND SCRIPT VARIANTS", 15, PINE, 700)
    chart.label(1008, 38, "2,009 sentences per point", 16, MUTED, 500, "end")
    chart.label(32, 83, "How much does tokenization add to the byte premium?", 30, INK, 700)
    chart.label(32, 118, "Above the dashed line, a translation takes more tokens per byte than English. "
                "Below it, fewer.", 18, MUTED)
    for left, color, label in [(32, GOLD, "Romanian"), (186, INK, "English"), (314, BLUE, "Other translations")]:
        chart.box(left, 141, 12, 12, color, 6)
        chart.label(left + 20, 153, label, 16, INK, 550)
    chart.label(1008, 153, "Ratios to English   /   logarithmic scales", 16, MUTED, 500, "end")
    top, bottom, width = 228, 532, 278

    def y(value):
        return round(bottom - (bottom - top) * math.log(value / 0.8, 24 / 0.8), 2)

    for i, model in enumerate((DEFAULT, *leaders)):
        left = 61 + i * 328

        def x(value, origin=left):
            return round(origin + width * math.log(value / 0.8, 4.3 / 0.8), 2)

        title, _, detail = name(model).partition(" · ")
        center = left + width // 2
        chart.label(center, 190, title, 17, PINE if model == DEFAULT else INK, 700, "middle")
        if detail:
            chart.label(center, 211, detail, 13, MUTED, 500, "middle")
        chart.box(left, top, width, bottom - top, "#ffffff", 8)
        for tick in (1, 2, 4, 8, 16):
            chart.box(left, y(tick), width, 1, "#dce6ec")
            chart.label(left - 9, y(tick) + 5, f"{tick}×", 14, MUTED, 500, "end")
        for tick in (1, 1.5, 2, 3, 4):
            chart.box(x(tick), top, 1, bottom - top, "#dce6ec")
            chart.label(x(tick), bottom + 22, f"{tick}×", 14, MUTED, 500, "middle")
        chart.items.append(f'<path d="M{left} {bottom} L{left + width} {y(4.3)}" '
                           f'stroke="{PINE}" stroke-width="2" stroke-dasharray="6 4"/>')
        for lang in sorted(languages, key=lambda code: code in board.SIDES):
            row = index[lang, model]
            bp, tp = row["byte_premium"], row["token_premium"]
            if not (left <= x(bp) <= left + width and top <= y(tp) <= bottom):
                raise ValueError(f"{lang} outside figure bounds")
            color = {RO: GOLD, EN: INK}.get(lang, BLUE)
            attrs = 'r="6" stroke="white" stroke-width="1.5"' if lang in board.SIDES else 'r="3.3" opacity=".56"'
            label = (f"{name(model)} · {lang} · {bp:.3f}× bytes · {tp:.3f}× tokens · "
                     f"{row['relative_tokens_per_byte']:.3f}× tokens/byte")
            chart.items.append(f'<circle cx="{x(bp)}" cy="{y(tp)}" fill="{color}" {attrs}>'
                               f'<title>{escape(label)}</title></circle>')
        below = models[model]["below_english_rate"]
        chart.label(center, 587, f"{below} of {len(languages) - 1} below the line", 16, PINE, 650, "middle")
    chart.box(32, 607, 976, 1, "#c9d8e0")
    chart.label(32, 639, "Horizontal axis   /   UTF-8 bytes relative to English", 16, INK, 600)
    chart.label(1008, 639, "Vertical axis   /   content tokens relative to English", 16, INK, 600, "end")
    return chart.svg() + "\n"


def regional_figure(paired):
    chart = Chart(537, "Bytes and tokens relative to English",
                  "The default on Romanian and the five other regional training languages. "
                  "Circles show input bytes and squares show token counts, relative to English.")
    chart.label(32, 40, "FLORES-200    /    REGIONAL COMPARISON", 15, PINE, 700)
    chart.label(1008, 40, "2,009 aligned sentences   ·   English = 1×", 16, MUTED, 500, "end")
    chart.label(32, 83, "Similar byte lengths can lead to different token counts", 30, INK, 700)
    chart.label(32, 118, name(DEFAULT), 17, MUTED, 500)
    for left, color, label, radius in [(32, BLUE, "Input bytes", 6), (176, PINE, "Content tokens", 1)]:
        chart.box(left, 146, 12, 12, color, radius)
        chart.label(left + 22, 158, label, 16, color, 650)
    for right, label, color in [(796, "Bytes", BLUE), (887, "Tokens", PINE), (1006, "Tokens/byte", INK)]:
        chart.label(right, 158, label, 15, color, 650, "end")

    def x(value):
        return round(211 + (value - 1) * 207, 2)

    chart.box(20, 177, 1000, 47, "#ffffff", 8)
    for tick in (1, 1.5, 2, 2.5, 3, 3.5):
        chart.box(x(tick), 178, 1, 293, "#bacdd7" if tick == 1 else "#d7e3ea")
        chart.label(x(tick), 493, f"{tick}×", 15, MUTED, 500, "middle")
    for i, (lang, label) in enumerate({RO: "Romanian", **REGION}.items()):
        row = paired[lang]
        bp = row["byte_premium"][0]
        tp = row["models"][DEFAULT]["token_premium"][0]
        rate = row["models"][DEFAULT]["relative_tokens_per_byte"][0]
        y = 201 + 49 * i
        chart.label(32, y + 6, label, 17, INK, 650 if lang == RO else 500)
        chart.box(x(min(bp, tp)), y - 2, abs(x(bp) - x(tp)), 4, "#a4b9c9")
        chart.box(x(bp) - 7, y - 7, 14, 14, BLUE, 7)
        chart.box(x(tp) - 7, y - 7, 14, 14, PINE, 1)
        for right, value, color in [(796, bp, BLUE), (887, tp, PINE), (1006, rate, INK)]:
            chart.label(right, y + 6, f"{value:.3f}×", 17, color, 650, "end")
    chart.label(32, 522, "Tokens/byte divides the token ratio by the byte ratio. "
                "Values below 1× mean fewer tokens per byte.", 16, MUTED)
    return chart.svg() + "\n"


def interval(values, unit="×"):
    point, low, high = values
    return f"{point:.3f}{unit} [{low:.3f}, {high:.3f}]"


def language_table(index, languages):
    lines = [
        "# FLORES-200 by language and script",
        "",
        "[Overview](README.md) · [All 16 tokenizers](premiums.csv) · [Definitions](../../docs/premiums.md)",
        "",
        (f"**{name(DEFAULT)}** on 2,009 sentences per row. Ratios compare each total with English. "
        "The rate is tokens per input byte relative to English. The last two columns give the shortest "
        "external encoding per row among eleven references. Different rows can have different winners."),
        "",
        "| FLORES tag | Input bytes | Tokens | Bytes vs EN | Tokens vs EN | Rate vs EN | Best external | Tokens |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for lang in languages:
        row = index[lang, DEFAULT]
        best = min(index[lang, m]["tokens"] for m in CONTROL)
        names = ", ".join(name(m) for m in CONTROL if index[lang, m]["tokens"] == best)
        lines.append(f"| `{lang}` | {row['input_bytes']:,} | {row['tokens']:,} | {row['byte_premium']:.3f}× | "
                     f"{row['token_premium']:.3f}× | {row['relative_tokens_per_byte']:.3f}× | {names} | {best:,} |")
    return "\n".join(lines) + "\n"


def markdown(index, scripts, summary, leaders):
    models = summary["models"]
    paired = summary["bootstrap"]["estimates"]
    ro, en = index[RO, DEFAULT], index[EN, DEFAULT]
    best_external = min(CONTROL, key=lambda k: index[RO, k]["tokens"])
    reference = index[RO, best_external]
    fewest, most = leaders
    lines = [
        "# Byte and token premiums on FLORES-200",
        "",
        ("[All 204 variants](languages.md) · [Language CSV](premiums.csv) · [Script CSV](scripts.csv) · "
        "[Intervals and totals](summary.json) · [Method and replay](../../docs/premiums.md)"),
        "",
        (f"Romanian takes **{ro['byte_premium'] - 1:.2%} more UTF-8 bytes** than English for the same 2,009 "
        f"sentences ({ro['input_bytes']:,} vs {en['input_bytes']:,}). With the v1.4 default, **{name(DEFAULT)}**, "
        f"it takes **{ro['token_premium'] - 1:.2%} more tokens** ({ro['tokens']:,} vs {en['tokens']:,}). "
        f"That works out to **{1 - ro['relative_tokens_per_byte']:.2%} fewer tokens per byte**."),
        "",
        ("Divide the translation’s total input bytes by English bytes for the **byte premium**. Do the same "
        "with content tokens for the **token premium**, using each tokenizer’s own English total. "
        "Dividing the second ratio by the first gives **relative tokens per byte**. At 1× the rates match."),
        "",
        "![Byte and token ratios for Romanian and five regional languages](regional.svg)",
        "",
        "## Romanian and the five other languages in the regional fit",
        "",
        ("The first three ratios compare translations with English under the default. The last column "
        f"compares absolute counts on each language with **{name(UNICODE)}**. The default adds both "
        "[Unicode coverage and regional merges](../../docs/regional.md). Brackets give pointwise 95% "
        "intervals from 10,000 paired resamples of 562 source articles."),
        "",
        "| Language | Byte premium | Token premium | Relative tokens/byte | Tokens saved vs previous profile |",
        "|---|---:|---:|---:|---:|",
    ]
    for lang, label in FOCUS.items():
        row = paired[lang]
        current = row["models"][DEFAULT]
        lines.append(f"| {label} | {interval(row['byte_premium'])} | {interval(current['token_premium'])} | "
                     f"{interval(current['relative_tokens_per_byte'])} | "
                     f"{interval(row['saved_vs_unicode_pct'], '%')} |")
    de = index["deu_Latn", DEFAULT]
    lines += [
        "",
        (f"German and Romanian differ by only {abs(de['input_bytes'] - ro['input_bytes']):,} input bytes, "
        f"yet German uses {de['tokens'] / ro['tokens']:.2f}× as many tokens. The biggest saving among these "
        "languages is on Serbian Cyrillic. Even there, the default still needs over three tokens for "
        "each English token on average."),
        "",
        "## Romanian counts and multilingual coverage",
        "",
        (f"The default uses the fewest tokens on both Romanian and English in this panel. **{name(fewest)}** "
        f"uses the fewest overall ({models[fewest]['total_tokens']:,}). **{name(most)}** is shortest on "
        f"the most variants ({models[most]['shortest']} of 204). The chart compares those two references with "
        "the default. Romanian is the only non-English point below the default’s equal-rate line."),
        "",
        "![Byte and token premiums for the default and two external leaders](premiums.svg)",
        "",
        (f"**{name(best_external)}** uses the fewest Romanian tokens among external references. "
        f"Its Romanian token premium is {reference['token_premium']:.3f}× because English takes "
        f"{index[EN, best_external]['tokens']:,} tokens. The default still uses "
        f"{1 - ro['tokens'] / reference['tokens']:.2%} fewer Romanian tokens. Compare both totals."),
        "",
        ("Rows are ordered by Romanian tokens. The median gives each of the 203 non-English variants one vote. "
        "The last column counts the variants among all 204 with the fewest tokens, including ties."),
        "",
        ("| Tokenizer | RO tokens | EN tokens | RO token premium | RO relative tokens/byte | "
        "Median token premium | Shortest |"),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in sorted(MODELS, key=lambda k: index[RO, k]["tokens"]):
        ro_m = index[RO, m]
        lines.append(f"| {name(m)} | {ro_m['tokens']:,} | {index[EN, m]['tokens']:,} | "
                     f"{ro_m['token_premium']:.3f}× | {ro_m['relative_tokens_per_byte']:.3f}× | "
                     f"{models[m]['median_token_premium']:.3f}× | {models[m]['shortest']} |")
    lines += [
        "",
        "## How the rate varies by script",
        "",
        ("The last three columns compare tokens per byte with each tokenizer’s English rate. "
        "Each script pools its variants and repeats the English reference once per variant. "
        "Latin includes Romanian and English. The table covers every script with multiple variants. "
        "The [full table](scripts.csv) includes singletons and all 16 tokenizers."),
        "",
        (f"| Script | Variants | Byte premium | Default token premium | Default rate | "
        f"{name(fewest)} rate | {name(most)} rate |"),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (script, model), row in scripts.items():
        if model == DEFAULT and row["variants"] > 1:
            rates = " | ".join(f"{scripts[script, m]['relative_tokens_per_byte']:.3f}×" for m in (DEFAULT, *leaders))
            lines.append(f"| {SCRIPTS[script]} (`{script}`) | {row['variants']} | {row['byte_premium']:.3f}× | "
                         f"{row['token_premium']:.3f}× | {rates} |")
    devanagari = scripts["Deva", DEFAULT]
    lines += [
        "",
        (f"Across the ten Devanagari variants, translations take {devanagari['byte_premium']:.2f}× "
        f"the bytes of English. The same text takes {devanagari['token_premium']:.2f}× the English tokens "
        f"with the default and {scripts['Deva', fewest]['token_premium']:.2f}× with {name(fewest)}."),
        "",
        ("Script labels come from FLORES. The variants differ in language, translation and training exposure. "
        "These totals cannot isolate a script effect or predict model quality."),
        "",
        "## Scope and verification",
        "",
        ("We adapt [Liang et al., TOFU, figure 5](https://arxiv.org/html/2612.35311v1) to the combined "
        "[FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) "
        "dev and devtest splits. "
        "Each tokenizer sees the same trimmed sentences. We divide by input bytes before tokenizer-specific "
        f"normalization. In {summary['normalized_byte_total_differs']} variants, the "
        "[coverage study](../coverage/domains.md) "
        "records different byte totals after normalization. The CSV files also give those ratios for the five "
        "local tokenizers. The [leaderboard](../leaderboards/domains.md) records no unknown IDs or remaining "
        "reconstruction failures on this panel after normalization. Some decoded strings differ from the input."),
        "",
        ("Run the following command from the checkout with the `[bench]` extra installed. "
        "The [replay guide](../../docs/premiums.md) also covers verification against the pinned archive."),
        "",
        "```sh",
        "python -m benchmarks.premiums --check",
        "```",
    ]
    return "\n".join(lines) + "\n"


def render(path=None):
    languages, rows, counts = evidence()
    samples = (measure(path, rows, counts["inputs"]["flores"]) if path is not None
               else (DEST / SAMPLES).read_bytes().decode())
    paired = intervals(samples, rows, counts)
    groups = defaultdict(list)
    index, scripts = {}, {}
    for lang in languages:
        script = lang.split("_")[-1]
        groups[script].append(lang)
        for model in MODELS:
            index[lang, model] = dict(language=lang, script=script, **premiums(rows, [lang], model))
    for script, langs in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        for model in MODELS:
            scripts[script, model] = dict(script=script, variants=len(langs), **premiums(rows, langs, model))
    summary = summarize(index, languages, samples, paired)
    models = summary["models"]
    leaders = (min(CONTROL, key=lambda k: models[k]["total_tokens"]), max(CONTROL, key=lambda k: models[k]["shortest"]))
    return {
        SAMPLES: samples,
        "premiums.csv": table(index.values()),
        "scripts.csv": table(scripts.values()),
        "summary.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "premiums.svg": scatter(index, languages, models, leaders),
        "regional.svg": regional_figure(paired),
        "languages.md": language_table(index, languages),
        "README.md": markdown(index, scripts, summary, leaders),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flores", type=Path, help="Rebuild regional lengths and audit bytes from the pinned archive")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify reports/premiums without writing")
    mode.add_argument("--output", type=Path, default=ROOT / "out/premiums")
    args = parser.parse_args(argv)
    for file, text in render(args.flores).items():
        if args.check:
            if (DEST / file).read_bytes() != text.encode():
                raise ValueError(f"{file} differs from the saved evidence")
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / file).write_bytes(text.encode())
    print("Matched the saved measurements." if args.check else f"Wrote {args.output}")


if __name__ == "__main__":
    main()

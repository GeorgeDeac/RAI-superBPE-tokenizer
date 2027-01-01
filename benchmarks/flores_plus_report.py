"""Rebuild both FLORES+ reports from the checked-in text-free counts."""

import argparse
import csv
from io import StringIO

from .flores_plus import (
    EURO,
    LANGS,
    OUT,
    PR,
    REGIONAL,
    REPORT,
    REUSE,
    UNICODE,
    B,
    reference,
)
from .flores_plus_figures import (
    A65,
    A70,
    C70,
    EN,
    ENT,
    LABELS,
    RAI,
    overhead,
    signed,
    translation,
)
from .flores_plus_stats import study
from .parallel import read_counts, save

TITLES = {
    "ro_fr": "RO fertility",
    "en_fr": "EN fertility",
    "ro_cr": "RO compression",
    "en_cr": "EN compression",
    "gap_pct": "Raw gap",
    "to_pct": "Overhead (TO)",
}


def csv_text(records):
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


def audit(data):
    _, published = reference()
    records = []
    for name, ref in published.items():
        row = data["models"][name]
        rec = {"tokenizer": name, "pr_status": ref["status"], "source": row["source"]}
        keys = ("ro_tokens", "en_tokens", "ro_en", "ci95_low", "ci95_high")
        replay = [row["ro_tokens"], row["en_tokens"], *row["pair_ro_en"]]
        for key, value in zip(keys, replay, strict=True):
            rec["pr_" + key] = ref[key]
            rec["local_" + key] = value
        rec["match"] = all(float(ref[key]) == rec["local_" + key] for key in keys)
        records.append(rec)
    return csv_text(records)


def ordered(data):
    return sorted(data["models"].items(), key=lambda item: (item[1]["ro_rank"], item[0]))


def aggregate(data):
    records = []
    for name, row in ordered(data):
        rec = {
            "tokenizer": name,
            "source": row["source"],
            "vocab_size": row["vocab_size"],
            "pairs": data["pairs"],
            "articles": data["articles"],
            "focus": data["focus"],
        }
        for lang, values in data["totals"].items():
            rec.update({f"{lang}_{key}": val for key, val in values.items()})
        for key, value in row.items():
            if isinstance(value, list):
                rec[key], rec[key + "_lo"], rec[key + "_hi"] = value
            else:
                rec[key] = value
        for key, tests in data["languages"].items():
            for field in ("fewer", "equal", "more", "rank_biserial", "p_adj"):
                rec[f"ro_minus_en_{key}_{field}"] = tests[name][field]
        records.append(rec)
    return csv_text(records)


def interval(triplet):
    point, low, high = triplet
    digits = 3 if min(abs(low), abs(high), abs(point)) < 0.005 else 2
    return f"{signed(point)} [{low:+.{digits}f}, {high:+.{digits}f}]".replace("-", "−")


def effect(test, sign=1):
    r = test["rank_biserial"]
    value = "—" if r is None else f"{sign * r:+.3f}".replace("-", "−")
    return f"{value} / {test['p_adj']:.3g}"


def focus_effect(tests, focus, name):
    if name == focus:
        return "—"
    test = next(t for t in tests if {t["first"], t["second"]} == {focus, name})
    return effect(test, 1 if test["first"] == focus else -1)


def table(tag, data, tests):
    k = len(data["models"])
    title = "Frozen PR roster" if tag == "frozen" else "Extended roster"
    note = (
        "All 55 names come from [PR #5](pr-check.csv)."
        if tag == "frozen"
        else "We added three local profiles to the 55 PR rows. SuperBPE B Unicode + regional is the v1.4.0 default. "
        "SuperBPE B Reuse and SuperBPE B Unicode are the earlier additions."
    )
    lines = [
        f"# {title} · {k} tokenizers",
        "",
        (
            f"[Overview](README.md) · [Download CSV]({tag}.csv) · [All tests]({tag}-tests.json.gz) · "
            "[Methods](../../docs/flores-plus.md)"
        ),
        "",
        (
            f"{note} EuroLLM-9B uses a verified local control in this replay. "
            "Each rank is one plus the number of smaller totals. Ties share a rank. The combined total includes both translations."
        ),
        "",
        "## Length and efficiency",
        "",
        (
            "RO and EN denote Romanian and English. FR counts tokens per G2 word. CR counts Unicode characters per token. "
            "Each language has fixed denominators, so lower FR and higher CR both yield the same ordering as fewer tokens."
        ),
        "",
        "| Tokenizer | RO rank | RO tokens | EN rank | EN tokens | Combined rank | Combined tokens | RO FR | EN FR | RO CR | EN CR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in ordered(data):
        cells = [f"{row[s + '_' + field]:,}" for s in ("ro", "en", "both") for field in ("rank", "tokens")]
        cells += [f"{row[key][0]:.4f}" for key in ("ro_fr", "en_fr", "ro_cr", "en_cr")]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Romanian relative to English",
        "",
        (
            "The first two columns of results give pooled percentage changes with 95% article bootstrap intervals. "
            "Raw gap uses total tokens. TO uses tokens per word. "
            "Tokens and FR give the rank-biserial effect and Bonferroni-adjusted p for paired Romanian minus English "
            "article differences. The last column compares article TO between tokenizers. "
            f"A negative effect means {LABELS[data['focus']]} tends to have lower signed overhead than the listed row. "
            "The dash marks the focus row or an undefined effect when every difference is zero."
        ),
        "",
        "| Tokenizer | Raw gap % [95%] | TO % [95%] | Tokens r / p | FR r / p | Focus − row TO r / p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in ordered(data):
        cells = [interval(row[key]) for key in ("gap_pct", "to_pct")]
        cells += [effect(data["languages"][key][name]) for key in ("tokens", "fr")]
        cells.append(focus_effect(tests["to_pct"], data["focus"], name))
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def comparisons(data, tests, controls):
    focus = data["focus"]
    lines = [
        "| Reference | RO saved % [95%] | FR r / p | EN saved % [95%] | FR r / p |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in controls:
        cells = []
        for lang in LANGS:
            cells += [
                interval(data["models"][name][lang + "_saved_pct"]),
                focus_effect(tests[lang + "_fr"], focus, name),
            ]
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def inference(data, tests):
    lines = ["| Metric | Friedman χ² | Kendall’s W | Adjusted p | Significant pairs |", "|---|---:|---:|---:|---:|"]
    for key, result in data["friedman"].items():
        significant = sum(t["significant"] for t in tests[key])
        lines.append(
            f"| {TITLES[key]} | {result['chi2']:,.2f} | {result['kendall_w']:.3f} | "
            f"{result['p_adj']} | {significant:,} / {len(tests[key]):,} |"
        )
    return "\n".join(lines)


def overview(frozen, ft, extended, et):
    base, rows = frozen["models"], extended["models"]
    b, u, regional = base[B], rows[UNICODE], rows[REGIONAL]
    k = len(rows)
    article_tests = {
        lang: next(t for t in et[lang + "_fr"] if (t["first"], t["second"]) == (UNICODE, REGIONAL))
        for lang in LANGS
    }
    reversals = sum(r["gap_pct"][0] * r["to_pct"][0] < 0 for r in base.values())
    words = frozen["totals"]
    langs = frozen["languages"]
    return f"""# Romanian and English on FLORES+ devtest

[All 55 PR rows](frozen.md) · [{k} with local profiles](extended.md) · [PR verification](pr-check.csv) · [Methods and replay](../../docs/flores-plus.md)

**SuperBPE B Unicode + regional, the v1.4.0 default, used {regional["both_tokens"]:,} tokens across the 1,012 translation pairs.** Its combined total ranked {regional["both_rank"]}th among {k} tokenizers. It saved {u["both_tokens"] - regional["both_tokens"]} tokens compared with the previous default, SuperBPE B Unicode. The [extended comparison](extended.md) keeps these local measurements separate from the published results.

Romanian took more tokens overall but fewer tokens per word for {reversals} of the 55 original tokenizers. Under the G2 word rule, the pairs contain {words["ro"]["words"]:,} Romanian words and {words["en"]["words"]:,} English words. In the frozen comparison SuperBPE B uses {b["ro_tokens"]:,} Romanian tokens and {b["en_tokens"]:,} English tokens, a **{signed(b["gap_pct"][0])} raw gap**. Dividing by words gives {b["ro_fr"][0]:.4f} versus {b["en_fr"][0]:.4f} tokens per word, or **{signed(b["to_pct"][0])} overhead**.

We adapt [Alostad and Almutairi’s method](https://doi.org/10.3390/bdcc10100356) to these translations. Fertility (FR) counts tokens per word and compression rate (CR) counts characters per token. Token overhead (TO) measures the percentage change in FR from English to Romanian.

## Frozen comparison · 55 tokenizers

The local replay matches [tokenizer-bakeoff PR #5](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/5) on **{frozen["verified"]}/55** rows, including both token totals, RO/EN ratio and both endpoints of the paired 95% interval at six decimals. We used 54 registry adapters and an authorized local EuroLLM-9B tokenizer from ModelScope. Its counts match the gated row. This replay does not establish file identity with the gated Hub release.

![Raw token gap and word-adjusted overhead for eleven of the frozen tokenizers, with article bootstrap intervals](overhead.svg)

- **Translation length.** EuroLLM-9B has a {signed(base[EURO]["gap_pct"][0])} raw gap and {signed(base[EURO]["to_pct"][0])} overhead per word. SuperBPE C at 70% Romanian comes closest to equal token totals ({signed(base[C70]["gap_pct"][0])}), yet its overhead per word is {signed(base[C70]["to_pct"][0])}.
- **Efficiency.** SuperBPE A at 70% Romanian uses the fewest Romanian tokens ({base[A70]["ro_tokens"]:,}). ROEN EN SB 200k uses the fewest English tokens ({base[EN]["en_tokens"]:,}) and {base[EN]["ro_tokens"]:,} Romanian tokens. ROEN Ent SB 128k has the lowest combined total ({base[ENT]["both_tokens"]:,}) and the closest per-word parity ({signed(base[ENT]["to_pct"][0])}).
- **Paired direction.** For SuperBPE B, Romanian needs more tokens in {langs["tokens"][B]["more"]} of 281 articles and fewer tokens per word in {langs["fr"][B]["fewer"]}. The corresponding rank-biserial effects and adjusted p-values are {effect(langs["tokens"][B])} for totals and {effect(langs["fr"][B])} for fertility.

### How much does SuperBPE B save?

SuperBPE B ranks {b["ro_rank"]}th on Romanian, {b["en_rank"]}th on English and {b["both_rank"]}th on the combined total. Positive savings mean SuperBPE B uses fewer tokens than the reference. Intervals use 10,000 paired article draws. Each adjacent r / p column gives the rank-biserial effect of **candidate minus reference** on article fertility and the adjusted two-sided Wilcoxon p-value. Negative r favors the candidate.

{comparisons(frozen, ft, [A70, A65, ENT, RAI, EURO])}

### Differences across the frozen roster

Each Friedman test uses 281 matched articles and 54 degrees of freedom. Bonferroni adjustment covers six omnibus tests, all 8,910 between-tokenizer signed-rank tests together, and separately the 110 within-tokenizer language tests. At adjusted p < 0.05, {sum(t["significant"] for t in langs["tokens"].values())} tokenizers differ across languages in article token count and {sum(t["significant"] for t in langs["fr"].values())} in fertility.

{inference(frozen, ft)}

Within each article, multiplying every tokenizer’s RO/EN ratio by the same word factor preserves ranks. FR and CR reverse the ordering within a language. These relationships explain the repeated Friedman statistics. Wilcoxon also uses the magnitudes of differences, so its counts can differ.

**Which differences hold up?** At 65% Romanian, SuperBPE B uses more tokens in both languages than SuperBPE A. Their overhead difference is inconclusive after correction (SuperBPE B minus SuperBPE A, r / p = {focus_effect(ft["to_pct"], B, A65)}). SuperBPE B has lower signed overhead than RAI BPE 96k (r / p = {focus_effect(ft["to_pct"], B, RAI)}), although RAI BPE is closer to zero. See [all SuperBPE B overhead contrasts](frozen.md#romanian-relative-to-english).

## Extended comparison · {k} tokenizers

**SuperBPE B Unicode + regional ranks {regional["ro_rank"]}th in Romanian and {regional["en_rank"]}th in English.** It uses {regional["ro_tokens"]:,} Romanian and {regional["en_tokens"]:,} English tokens. Its raw gap is {interval(regional["gap_pct"])} and its per-word overhead is {interval(regional["to_pct"])}. Both intervals resample complete articles.

![Selected tokenizers ranked on combined tokens, with translation means and 95% article intervals](translation.svg)

All three local profiles share the SuperBPE B base fit. Only SuperBPE B Unicode + regional uses a [separate Wikipedia sample](../../docs/training-data.md#regional-pair-training) for its final 512 merges. SuperBPE B Reuse matches SuperBPE B on all 2,024 sequence lengths. SuperBPE B Unicode adds 512 entries and saves six tokens in each language. SuperBPE B Unicode + regional adds another {regional["vocab_size"] - u["vocab_size"]:,} entries. Relative to SuperBPE B Unicode, it saves {u["ro_tokens"] - regional["ro_tokens"]} tokens in {u["ro_fewer"]} Romanian sentences and {u["en_tokens"] - regional["en_tokens"]} tokens in {u["en_fewer"]} English sentences. No sentence gets longer.

Only {article_tests["ro"]["more"]} Romanian and {article_tests["en"]["more"]} English articles change length between the two defaults. The exact fertility tests give p = {article_tests["ro"]["p"]} and {article_tests["en"]["p"]} before correction. Both adjusted p-values are 1. The large signed effects reflect very few nonzero differences, so this sample gives little evidence of a general length advantage.

<a id="how-much-does-b-unicode-save"></a>

### How much does SuperBPE B Unicode + regional save?

{comparisons(extended, et, [UNICODE, REUSE, B, A70, A65, ENT, RAI, EURO])}

On this sample, SuperBPE B Unicode + regional uses fewer tokens than RAI BPE 96k in both languages. Compared with the v1.4.0 default, SuperBPE A at 70% Romanian uses fewer Romanian tokens and more English ones. ROEN Ent SB 128k uses fewer tokens on both sides. The combined total counts each translation once, so an application’s language mix can change its preferred choice.

### Differences across the extended roster

The extension uses the same article blocks with {k - 1} degrees of freedom. It has its own Bonferroni families of six omnibus tests, {sum(map(len, et.values())):,} between-tokenizer tests and {2*k} language tests. The 55 shared rows overlap the primary analysis.

{inference(extended, et)}

### Scope and data

The tokenizers vary in vocabulary, training mix and normalization. These measurements cover sequence length on translated text. They cannot establish decoding fidelity, runtime or downstream model quality. [G2 diagnostics](../g2-bakeoff/README.md) cover other properties. The [wider translation study](../parallel/README.md) includes the same devtest pairs, so the two studies overlap.

[55-row CSV](frozen.csv) · [55-row tests](frozen-tests.json.gz) · [{k}-row CSV](extended.csv) · [{k}-row tests](extended-tests.json.gz) · [Original counts](../../data/flores-plus/) · [Regional counts](regional-counts.json.gz) · [Definitions, sources and commands](../../docs/flores-plus.md)
"""


def build():
    frozen, ft = study(False)
    extended, et = study(True)
    outputs = {
        "pr-check.csv": audit(frozen),
        "overhead.svg": overhead(frozen),
        "translation.svg": translation(extended),
        "README.md": overview(frozen, ft, extended, et),
    }
    for tag, data, tests in (("frozen", frozen, ft), ("extended", extended, et)):
        outputs[tag + ".md"] = table(tag, data, tests)
        outputs[tag + ".csv"] = aggregate(data)
        outputs[tag + "-tests.json.gz"] = {
            "pr_commit": PR,
            "pairs": data["pairs"],
            "articles": data["articles"],
            "pair_bootstrap": data["pair_bootstrap"],
            "article_bootstrap": data["article_bootstrap"],
            "friedman": data["friedman"],
            "languages": data["languages"],
            "wilcoxon": tests,
        }
    return outputs


def render(outputs, check=False):
    for name, content in outputs.items():
        path = REPORT / name
        compressed = name.endswith(".gz")
        if check:
            actual = read_counts(path) if compressed else path.read_text(encoding="utf-8")
            if actual != content:
                raise ValueError(f"Stale {name}")
        elif compressed:
            save(path, content)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and compare without editing the report")
    parser.add_argument("--png", action="store_true", help="Export both SVGs to out/flores-plus at 2×")
    args = parser.parse_args()
    outputs = build()
    render(outputs, args.check)
    if args.png:
        import resvg_py

        OUT.mkdir(parents=True, exist_ok=True)
        for name in ("overhead", "translation"):
            png = resvg_py.svg_to_bytes(svg_path=str(REPORT / f"{name}.svg"), zoom=2, background="#ffffff")
            (OUT / f"{name}.png").write_bytes(png)
    print("Verified 55 PR rows. Recomputed both the frozen and extended comparisons.")


if __name__ == "__main__":
    main()

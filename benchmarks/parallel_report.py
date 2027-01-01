"""Render the parallel-corpus report and calculator from archived estimates."""
import json
from pathlib import Path

from rai_superbpe import B96, DEFAULT
from rai_superbpe.names import COVERAGE, RELEASE, label_for
from .common import ROOT, read
from .efficiency_figures import translation_rates
from .parallel_figures import percent_number, plots
from .parallel_stats import ARMS, FOCUS, NEURO, PARENT, RAI128, label
from .pruning import GRID


def interval(values, signed=False):
    x, lo, hi = values
    return (f"{x:+.2f}" if signed else f"{x:.2f}") + f"% [{lo:.2f}, {hi:.2f}]"


def savings_interval(values, row, reference, lang):
    """Only equal counts tie. A tie can still have a nonzero bootstrap interval."""
    x, lo, hi = values
    tied = row[lang]["tokens"] == reference[lang]["tokens"]
    if tied and lo == hi == 0:
        return "Tie"
    point = "Tie" if tied else percent_number(x, 2) + "%"
    return f"{point} [{percent_number(lo, 2)}, {percent_number(hi, 2)}]"


def count_delta(row, reference, lang):
    delta = row[lang]["tokens"] - reference[lang]["tokens"]
    return f"{delta:,}" if delta else "Tie"


def headline(data, table):
    rows = []
    for key, title in (("flores", "FLORES-200"), ("wmt", "WMT16 news")):
        src = data["corpora"][key]
        b = src["models"][DEFAULT]
        savings = b["vs_parent"]
        rows.append([title, f'{src["n"]:,}', f'{b["ro"]["tokens"]:,}', f'{b["en"]["tokens"]:,}',
                     f'{b["gap"][0]:+.2f}%', *(interval(savings[s]["saved"]) for s in ("ro","en"))])
    return table(["Corpus", "Pairs", "RO tokens", "EN tokens", "RO vs EN", "Saved vs parent · RO", "Saved vs parent · EN"], rows)


def names(src):
    return sorted(src["models"], key=lambda n: (src["models"][n]["ro"]["tokens"], label(n)))


def scores(src, table):
    rows = []
    for name in names(src):
        r = src["models"][name]
        ro, en = r["ro"], r["en"]
        rows.append([f"**{label(name)}**" if name == DEFAULT else label(name),
                     f'{ro["tokens"]:,}', f'{en["tokens"]:,}', f'{ro["mean"][0]:.2f}', f'{en["mean"][0]:.2f}',
                     interval(r["gap"], True), f'{r["per_char_gap"]:+.2f}%',
                     f'{ro["changed"]} / {en["changed"]}', f'{ro["failures"]} / {en["failures"]}'])
    return table(["Configuration", "RO IDs", "EN IDs", "RO mean", "EN mean", "RO vs EN [95%]",
                  "Per char", "Changed RO / EN", "Failed RO / EN"], rows)


def savings(src, table):
    rows = []
    for name in names(src):
        if name != DEFAULT:
            vs = src["models"][name]["default_vs_row"]
            row, default = src["models"][name], src["models"][DEFAULT]
            rows.append([label(name), *(savings_interval(vs[s][v], row, default, s)
                                        for v in ("saved", "capacity_gain") for s in ("ro", "en"))])
    return table(["Reference", "Fewer RO IDs", "Fewer EN IDs", "More RO text", "More EN text"], rows)


def rates(src, totals, table):
    for lang in ("ro", "en"):
        if totals[lang]["records"] != src["n"] or totals[lang]["characters"] != src[lang + "_chars"]:
            raise ValueError("Different text in translation denominators")
    rows = []
    for name in names(src):
        row = src["models"][name]
        tokens = [row[side]["tokens"] for side in ("ro", "en")]
        rows.append([label(name), *(f'{totals[s]["characters"]/n:.3f}' for s, n in zip(("ro", "en"), tokens)),
                     *(f'{n/totals[s]["words"]:.3f}' for s, n in zip(("ro", "en"), tokens))])
    return table(["Configuration", "RO chars/token ↑", "EN chars/token ↑", "RO tokens/word ↓",
                  "EN tokens/word ↓"], rows)


def main_report(data, table, totals):
    corpora = data["corpora"]
    primary, news, raw = (corpora[key] for key in ("flores","wmt","raw"))
    title_default = label_for(DEFAULT).title
    count = len(primary["models"])
    sections = [
        "# Romanian and English on the same content",
        "[Project](../../README.md) · [Method and replay](../../docs/parallel.md) · "
        "[Offline calculator](index.html) · [Matched vocabulary](vocabulary.md) · [Estimates](summary.json)",
        "How many input tokens do translations of the same sentence take? The paired tests encode each side "
        "separately, without a template or added control tokens. The table compares **" + label(DEFAULT) +
        "** (98,304 entries) with its single-stage parent, **" + label(PARENT) + "** (96,000 entries). "
        "They share the same base mix and splitting rules. The default also uses 512 merges learned "
        "from a [separate Wikipedia sample](../../docs/training-data.md#regional-pair-training).",
        headline(data, table),
        "The **RO vs EN** column holds the tokenizer fixed. The **saved** columns hold the language fixed. "
        "Brackets give 95% percentile intervals over 10,000 paired resamples of articles. "
        "A small language gap can also come from expensive English. Check both lengths.",
        "![Pooled character and word rates in Romanian and English on FLORES-200 and WMT16](../figures/translation-rates.svg)",
        f"[All {count} on FLORES-200](#flores-200-compression-and-fertility) · [All {count} on WMT16](#wmt16-news-compression-and-fertility)",
        '<a id="how-the-coverage-variants-compare-with-b"></a>',
        "## How the coverage variants compare with SuperBPE B",
        ("SuperBPE B Reuse rearranges pairs of partial UTF-8 tokens using existing IDs. SuperBPE B Unicode adds 512 IDs. "
         f"{title_default} extends the v1.3.0 vocabulary with 1,280 Unicode and 512 regional merges. "
         "The table gives the change in total token count from the 96k SuperBPE B fit on each side. Negative values mean fewer tokens. "
         "**Tie** means equal totals in that language. We omit the interval for a tie only when both bounds are zero."),
        table(["Configuration", "FLORES RO", "FLORES EN", "WMT16 RO", "WMT16 EN"], [
            [label(n), *(count_delta(src["models"][n], src["models"][B96], s)
                         for src in (primary, news) for s in ("ro", "en"))] for n in (*COVERAGE, DEFAULT)]),
        "![Selected translations and the separate spacing control](../figures/parallel.svg)",
        "## Reading the tables",
        "ID counts are totals and means are tokens per sentence. The language gap is "
        "`100 × (RO tokens / EN tokens − 1)`. **Per char** compares tokens per Unicode character in the same "
        "way. **Changed** counts decoded strings differing from their input. **Failed** counts differences "
        "that remain after NFC and Romanian cedilla mapping on both sides. Treat any row with failures as "
        "a diagnostic. No sentences were dropped. Ties can reflect shared vocabularies.",
        "Each **compression and fertility** table divides pooled Unicode characters by tokens (CR) and tokens "
        "by whitespace words (FR), separately per language. Translation changes both denominators. "
        "The [G2 spelling experiment](../efficiency/comparisons.md#spelling) instead keeps the words fixed.",
        f"![{title_default} savings against named references on each corpus](../figures/paired-savings.svg)",
        f"**Fewer IDs** compares the token count for {title_default} with each reference in that language, `100 × (1 − candidate / reference)`. "
        "**More text** is the corresponding increase in nominal capacity, `100 × (reference / candidate − 1)`. "
        "Negative numbers indicate a disadvantage for the default. These are ratios of pooled totals.",
    ]
    for key, title, src in (("flores", "FLORES-200", primary), ("wmt", "WMT16 news", news)):
        sections += [
            f"## {title}",
            f'{src["n"]:,} pairs from {src["articles"]} articles. The Romanian side has {src["ro_chars"]:,} '
            f'characters and the English side has {src["en_chars"]:,} '
            f'({100*(src["ro_chars"]/src["en_chars"]-1):+.2f}% for Romanian). Ordered by Romanian count.',
            scores(src, table),
            f"### {title} compression and fertility",
            f'{totals[key]["ro"]["words"]:,} Romanian words and {totals[key]["en"]["words"]:,} English words.',
            rates(src, totals[key], table),
            f"### {title_default} savings on {title}",
            savings(src, table)]
    sections += [
        "## Direction and whitespace controls",
        "Each cell is a within-tokenizer gap. The FLORES splits use trimmed input. The WMT columns use the "
        "original article language recorded in the archive. WMT is counted once. The last column preserves "
        "FLORES edge whitespace on both sides. These slices are descriptive.",
        table(["Configuration", "Dev · 997", "Devtest · 1,012", "RO source · 999", "EN source · 1,000",
               "FLORES untrimmed"], [
            [label(n), *(f'{src["models"][n]["strata"][part]["gap"]:+.2f}%'
                         for src, part in ((primary, "dev"), (primary, "devtest"), (news, "ro"), (news, "en"))),
             f'{raw["models"][n]["gap"][0]:+.2f}%'] for n in names(primary)]),
        "### FLORES with original edge whitespace",
        scores(raw, table),
        "### Untrimmed compression and fertility",
        rates(raw, totals["raw"], table),
        "### Repeated spaces in Romanian documents",
        "These are 3,126 separate Romanian documents from the [public comparison](../comparison.md). "
        "Collapsing repeated spaces, tabs and nonbreaking spaces removed 576,881 characters. "
        "Legal documents contributed 570,416 of them (98.88%). Intervals resample documents.",
        table(["Configuration", "Original IDs", "Collapsed IDs", "Saved [95%]"], [
            [label(n), f'{r["original"]:,}', f'{r["collapsed"]:,}', interval(r["saved"])]
            for n, r in sorted(data["layout"]["models"].items(), key=lambda p:p[1]["original"])]),
        "## What the token counts buy",
        "![Illustrative input cost and capacity](../figures/capacity.svg)",
        "At a common price of USD 1 per million input tokens the mean count equals the cost in USD per million "
        "sentences. Divide the available window by the mean count for nominal sentences per window. "
        "The [calculator](index.html) accepts other budgets and prices. It excludes output cost, cache "
        "discounts and per-request fees. Answer accuracy and recall require model evaluations.",
        "## Measurement files",
        "[Aligned sentence lengths](counts.json.gz) · [Document lengths](spacing.json.gz) · "
        "[Vocabulary sweep](sweep.json.gz) · [Statistics](summary.json) · [Source lock](../../data/parallel.json)",
    ]
    return "\n\n".join(sections)


def sweep_report(data, table):
    sweep = data["sweep"]
    sections = [
        "# Equal vocabulary budgets on WMT16",
        "[Full-size comparison](README.md) · [Protocol](../../docs/parallel.md#matching-vocabulary-sizes) · "
        "[Counts](sweep.json.gz) · [Intervals](summary.json)",
        "![WMT16 trajectories and marginal savings by allocation](../figures/vocabulary.svg)",
        "Each row keeps the indicated number of non-special vocabulary entries, including the alphabet. "
        "The RAI models reserve another 128 controls. We prune the learned vocabulary in order without "
        "retraining. The same 1,999 pairs are scored at every size. Use this to compare prefixes of existing "
        "fits. A separately trained model at that size may behave differently. "
        "The sweep uses the trained prefixes of SuperBPE A, SuperBPE B and SuperBPE C. The [full-size comparison](README.md#how-the-coverage-variants-compare-with-superbpe-b) "
        "measures SuperBPE B Reuse, SuperBPE B Unicode and SuperBPE B Unicode + regional separately. "
        "All three apply coverage rules after the learned merges of SuperBPE B.",
        "## Common budget of 80,174 entries",
        table(["Configuration", "RO mean", "EN mean", "RO vs EN", "Stage two entries"], [
            [label(n), f'{r["ro"]["mean"][0]:.2f}', f'{r["en"]["mean"][0]:.2f}', interval(r["gap"], True),
             f'{r.get("stage_two", 0):,}'] for n, r in sorted(
                 ((n, s["80174"]) for n, s in sweep.items()), key=lambda pair: pair[1]["ro"]["tokens"])]),
        "## Romanian tokens per sentence",
        "The first curves follow the three references and the 65% Romanian family. Neurograf ends at 80,174. "
        "Its missing entries are outside its vocabulary. The 128k RAI fit and Ergo extend beyond our grid.",
        table(["Entries", "RAI 128k", "Neurograf", "Ergo", "65% parent",
               *(label_for(key).title for key in ARMS)], [
            [f"{k:,}", *(f'{sweep[n][str(k)]["ro"]["mean"][0]:.3f}' if str(k) in sweep[n] else "—"
                         for n in (RAI128, NEURO, "ergo", PARENT, *ARMS))] for k in GRID]),
    ]
    for parent in (PARENT, "ro70-both"):
        sections += [
            "## Savings against " + label(parent),
            "Each SuperBPE variant uses the same first-stage split and training mix as the named parent. "
            "Savings are relative to its prefix at the same size, with paired 95% intervals. "
            "**Tie** means equal totals in that language. Before the first cross-word rule, both encoders "
            "use the same vocabulary and tie on every sentence.",
            table(["Content entries", "Variant", "Stage two", "RO mean", "EN mean", "Saved RO", "Saved EN"], [
                [f"{int(k):,}", label_for(parent + "-" + variant).title, f'{r["stage_two"]:,}',
                 f'{r["ro"]["mean"][0]:.3f}',
                 f'{r["en"]["mean"][0]:.3f}', *(savings_interval(r["vs_parent"][s]["saved"], r, sweep[parent][k], s)
                                               for s in ("ro", "en"))]
                for variant in "ABC" for k,r in sweep[parent+"-"+variant].items() if int(k)>=63872])]
    return "\n\n".join(sections)


def calculator(data):
    labels = dict.fromkeys([DEFAULT, PARENT, RAI128, RELEASE, *FOCUS, *names(data["corpora"]["flores"])])
    payload = dict(candidate=DEFAULT, reference=PARENT, labels={k: label(k) for k in labels}, corpora={})
    for key, src in data["corpora"].items():
        rows = {k: dict(gap=r["gap"][0], **{s: {f: r[s][f] for f in ("tokens","mean","failures")}
                                            for s in ("ro", "en")}) for k,r in src["models"].items()}
        payload["corpora"][key] = dict(n=src["n"], articles=src["articles"], rows=rows)
    template = Path(__file__).with_name("parallel_explorer.html").read_text(encoding="utf-8")
    template = template.replace("__COUNT__", str(len(labels)))
    return template.replace("__DATA__", json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<",r"\u003c"))


def outputs(data, directory, table):
    totals = read(ROOT / "reports/efficiency/denominators.json")["translations"]
    return {
        directory.parent / "figures/translation-rates.svg": translation_rates(data["corpora"], totals),
        directory / "README.md": main_report(data, table, totals),
        directory / "vocabulary.md": sweep_report(data, table),
        directory / "index.html": calculator(data),
        **{directory.parent / "figures" / (name+".svg"): svg for name, svg in plots(data).items()},
    }

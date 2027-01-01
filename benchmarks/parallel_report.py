"""Render the parallel-corpus report and calculator from archived estimates."""
import json
from pathlib import Path

from rai_superbpe import B96, DEFAULT
from rai_superbpe.names import COVERAGE, RELEASE, X_KEYS, label_for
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
        for name in (DEFAULT, *X_KEYS):
            row = src["models"][name]
            savings = row["vs_parent"]
            rows.append([title, label_for(name).title,
                         f'{row["ro"]["tokens"]:,}', f'{row["en"]["tokens"]:,}',
                         f'{row["gap"][0]:+.2f}%', *(interval(savings[s]["saved"]) for s in ("ro","en"))])
    return table(["Corpus", "Configuration", "RO", "EN", "RO vs EN", "Saved vs parent · RO", "Saved vs parent · EN"], rows)


def names(src):
    return sorted(src["models"], key=lambda n: (src["models"][n]["ro"]["tokens"], label(n)))


def scores(src, table):
    rows = []
    for name in names(src):
        r = src["models"][name]
        ro, en = r["ro"], r["en"]
        rows.append([f"**{label(name)}**" if name == DEFAULT else label(name),
                     f'{ro["tokens"]:,}', f'{en["tokens"]:,}', f'{ro["mean"][0]:.3f}', f'{en["mean"][0]:.3f}',
                     interval(r["gap"], True), f'{r["per_char_gap"]:+.2f}%',
                     f'{ro["changed"]} / {en["changed"]}', f'{ro["failures"]} / {en["failures"]}'])
    return table(["Configuration", "RO positions", "EN positions", "RO mean", "EN mean", "RO vs EN [95%]",
                  "Per char", "Changed RO / EN", "Failed RO / EN"], rows)


def savings(src, table, *, x_vs_b=False):
    rows = []
    for name in X_KEYS if x_vs_b else names(src):
        if name == DEFAULT:
            continue
        vs = src["models"][name]["vs_default" if x_vs_b else "default_vs_row"]
        row, default = src["models"][name], src["models"][DEFAULT]
        rows.append([label(name), *(savings_interval(vs[s][v], row, default, s)
                                    for v in ("saved", "capacity_gain") for s in ("ro", "en"))])
    return table(["Candidate" if x_vs_b else "Reference", "Fewer RO positions", "Fewer EN positions",
                  "More RO text", "More EN text"], rows)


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
    return table(["Configuration", "RO chars/position ↑", "EN chars/position ↑", "RO positions/word ↓",
                  "EN positions/word ↓"], rows)


def main_report(data, table, totals):
    corpora = data["corpora"]
    primary, news, raw = (corpora[key] for key in ("flores","wmt","raw"))
    count = len(primary["models"])
    removed = data["layout"]["removed"]
    total_removed = sum(removed.values())
    sections = [
        "# Romanian and English on the same content",
        "[Project](../../README.md) · [Method and replay](../../docs/parallel.md) · "
        "[Offline calculator](index.html) · [Matched vocabulary](vocabulary.md) · [Estimates](summary.json)",
        "How many input positions do translations of the same sentence take? The paired tests encode each side "
        "separately, without a template or added control tokens. The default **" + label(DEFAULT) +
        "** has 96,512 entries. Its single-stage parent **" + label(PARENT) + "** has 96,000.",
        "A flat token occupies one position. [SuperBPE+ X](../../docs/x-training.md) packs a B Unicode ID and "
        "three modifiers into one structured position. X uses fixed endings, X learned uses learned endings "
        "and X adaptive adds a fallback policy. X parallel changes the prediction head and shares X adaptive’s "
        f"encoding. We compare {count - len(X_KEYS)} flat tokenizers and {len(X_KEYS)} X configurations. "
        "X has no assumed token price.",
        headline(data, table),
        "The **RO vs EN** column holds the tokenizer fixed. The **saved** columns hold the language fixed. "
        "Brackets give 95% percentile intervals over 10,000 paired resamples of articles. "
        "A small language gap can also come from expensive English. Check both lengths.",
        "![Pooled character and word rates in Romanian and English on FLORES-200 and WMT16](../figures/translation-rates.svg)",
        f"[All {count} on FLORES-200](#flores-200-compression-and-fertility) · "
        f"[All {count} on WMT16](#wmt16-news-compression-and-fertility)",
        "## How the coverage variants compare with B",
        ("Reuse rearranges pairs of partial UTF-8 tokens using existing IDs. Unicode adds 512 IDs. "
         "The table gives the change in total token count from the 96k B fit on each side. Negative values mean fewer tokens. "
         "**Tie** means equal totals in that language. We omit the interval for a tie only when both bounds are zero."),
        table(["Configuration", "FLORES RO", "FLORES EN", "WMT16 RO", "WMT16 EN"], [
            [label(n), *(count_delta(src["models"][n], src["models"][B96], s)
                         for src in (primary, news) for s in ("ro", "en"))] for n in COVERAGE]),
        "![Selected translations and the separate spacing control](../figures/parallel.svg)",
        "## Reading the tables",
        "Counts are total positions and means are positions per sentence. The language gap is "
        "`100 × (RO positions / EN positions − 1)`. **Per char** compares positions per Unicode character in the same "
        "way. **Changed** counts decoded strings differing from their input. **Failed** counts differences "
        "that remain after NFC and Romanian cedilla mapping on both sides. Treat any row with failures as "
        "a diagnostic. No sentences were dropped. Ties can reflect shared vocabularies.",
        "Each **compression and fertility** table divides pooled Unicode characters by positions (CR) and positions "
        "by whitespace words (FR), separately per language. Translation changes both denominators. "
        "The [G2 spelling experiment](../efficiency/comparisons.md#spelling) instead keeps the words fixed.",
        "![X savings against B Unicode and B Unicode savings against other references](../figures/paired-savings.svg)",
        "**Fewer positions** measures `100 × (1 − candidate / reference)`. **More text** is the corresponding "
        "nominal capacity gain, `100 × (reference / candidate − 1)`. Negative values favor the reference. "
        "Both use pooled totals. Each X savings table uses B Unicode as the reference. Each B Unicode "
        "savings table uses it as the candidate. B Unicode and X normalize one sentence per side on FLORES "
        "and none on WMT16. The [X audit](../structured/coverage.json) also measures both tokenizers "
        "in literal mode.",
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
            f"### X savings against SuperBPE B Unicode on {title}",
            savings(src, table, x_vs_b=True),
            f"### SuperBPE B Unicode savings on {title}",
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
        f'These are {data["layout"]["n"]:,} separate Romanian documents from the [public comparison](../comparison.md). '
        f"Collapsing repeated spaces, tabs and nonbreaking spaces removed {total_removed:,} characters. "
        f'Legal documents contributed {removed["legal"]:,} of them ({removed["legal"]/total_removed:.2%}). '
        "Intervals resample documents.",
        table(["Configuration", "Original positions", "Collapsed positions", "Saved [95%]"], [
            [label(n), f'{r["original"]:,}', f'{r["collapsed"]:,}', interval(r["saved"])]
            for n, r in sorted(data["layout"]["models"].items(), key=lambda p:p[1]["original"])]),
        "## Nominal capacity and illustrative flat-token cost",
        "![Illustrative input cost and capacity](../figures/capacity.svg)",
        "At USD 1 per million flat input tokens the mean count equals the cost in USD per million sentences. "
        "Structured positions require a compatible model and have no price here. Divide the available "
        "positions by the mean count for nominal sentences per window. "
        "The [calculator](index.html) accepts other budgets and prices. It excludes output cost, cache "
        "discounts and per-request fees. Answer accuracy and recall require model evaluations.",
        "## Measurement files",
        "[Aligned sentence lengths](counts.json.gz) · [Document lengths](spacing.json.gz) · "
        "[Vocabulary sweep](sweep.json.gz) · [X sentences](x-counts.json.gz) · [X documents](x-spacing.json.gz) · "
        "[X sweep](x-sweep.json.gz) · [Statistics](summary.json) · [Source lock](../../data/parallel.json)",
    ]
    return "\n\n".join(sections)


def sweep_report(data, table):
    sweep = data["sweep"]
    sections = [
        "# Equal base vocabulary budgets on WMT16",
        "[Full-size comparison](README.md) · [Protocol](../../docs/parallel.md#matching-vocabulary-sizes) · "
        "[Flat counts](sweep.json.gz) · [X counts](x-sweep.json.gz) · [Intervals](summary.json)",
        "![WMT16 trajectories and marginal savings by allocation](../figures/vocabulary.svg)",
        "Each row keeps the indicated number of non-special vocabulary entries, including the alphabet. "
        "The RAI models reserve another 128 controls. We prune the learned vocabulary in order without "
        "retraining. The same 1,999 pairs are scored at every size. Use this to compare prefixes of existing "
        "fits. A separately trained model at that size may behave differently.",
        "The sweep uses prefixes of the 96k SuperBPE B fit. B Reuse and B Unicode apply coverage rules "
        "after the learned merges. The [full-size comparison](README.md#how-the-coverage-variants-compare-with-b) "
        "measures both coverage variants and runs X on B Unicode.",
        "Means count flat tokens or X structured positions per sentence. At every size X uses the pruned "
        "B sequence and only retained stems. Its endings and routing policy stay frozen. The horizontal "
        "budget excludes modifier fields and their model parameters. X adaptive and X parallel share counts.",
        "## Common budget of 80,174 entries",
        table(["Configuration", "RO mean", "EN mean", "RO vs EN", "Stage two entries"], [
            [label(n), f'{r["ro"]["mean"][0]:.2f}', f'{r["en"]["mean"][0]:.2f}', interval(r["gap"], True),
             f'{r.get("stage_two", 0):,}'] for n, r in sorted(
                 ((n, s["80174"]) for n, s in sweep.items()), key=lambda pair: pair[1]["ro"]["tokens"])]),
        "## Romanian positions per sentence",
        "The first curves follow the three references and the 65% Romanian family. Neurograf ends at 80,174. "
        "Its missing entries are outside its vocabulary. The 128k RAI fit and Ergo extend beyond our grid.",
        table(["Base entries", "RAI 128k", "Neurograf", "Ergo", "65% parent", "A", "B", "C",
               "X", "X learned", "X adaptive", "X parallel"], [
            [f"{k:,}", *(f'{sweep[n][str(k)]["ro"]["mean"][0]:.3f}' if str(k) in sweep[n] else "—"
                         for n in (RAI128, NEURO, "ergo", PARENT, *ARMS, *X_KEYS))] for k in GRID]),
        "## Positions saved by X against the same B prefix",
        "Both languages use the same pairs and base budget. Brackets give paired 95% article bootstrap intervals. "
        "The stage two column counts retained B rules. X can pack positions even before any of these rules are active.",
        table(["Base entries", "Configuration", "Stage two", "RO mean", "EN mean", "Saved RO", "Saved EN"], [
            [f"{k:,}", label(name), f'{r["stage_two"]:,}', f'{r["ro"]["mean"][0]:.3f}',
             f'{r["en"]["mean"][0]:.3f}', *(interval(r["vs_b96"][s]["saved"]) for s in ("ro", "en"))]
            for k in GRID for name in X_KEYS for r in [sweep[name][str(k)]]]),
    ]
    for parent in (PARENT, "ro70-both"):
        sections += [
            "## Savings against " + label(parent),
            "Each letter uses the same first-stage split and training mix as the named parent. "
            "Savings are relative to its prefix at the same size, with paired 95% intervals. "
            "**Tie** means equal totals in that language. Before the first cross-word rule, both encoders "
            "use the same vocabulary and tie on every sentence.",
            table(["Content entries", "Variant", "Stage two", "RO mean", "EN mean", "Saved RO", "Saved EN"], [
                [f"{int(k):,}", variant, f'{r["stage_two"]:,}', f'{r["ro"]["mean"][0]:.3f}',
                 f'{r["en"]["mean"][0]:.3f}', *(savings_interval(r["vs_parent"][s]["saved"], r, sweep[parent][k], s)
                                               for s in ("ro", "en"))]
                for variant in "ABC" for k,r in sweep[parent+"-"+variant].items() if int(k)>=63872])]
    return "\n\n".join(sections)


def calculator(data):
    labels = dict.fromkeys(["x-learned", DEFAULT, *X_KEYS, PARENT, RAI128, RELEASE, *FOCUS, *names(data["corpora"]["flores"])])
    payload = dict(candidate="x-learned", reference=DEFAULT, structured=data["structured"],
                   labels={k: label(k) for k in labels}, corpora={})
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

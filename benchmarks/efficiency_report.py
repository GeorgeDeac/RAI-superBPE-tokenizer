"""Render the paired study offline. Reading the archived tests needs neither SciPy nor a GPU."""

import csv

from rai_superbpe import DEFAULT, display_name
from rai_superbpe import UNICODE as PREVIOUS
from rai_superbpe.names import RELEASE

from . import efficiency_figures as figures
from .common import ROOT, read
from .g2_audit import DEFAULT_B, REGIONAL, REUSE, UNICODE
from .g2_audit import RELEASE as G2_BPE
from .g2_figures import SELECTED, _short
from .parallel import DEST, read_counts
from .parallel_stats import label
from .rai_context import REVISION, WIDTHS

REPORT = ROOT / "reports/efficiency"
G2 = ROOT / "reports/g2-bakeoff"
DEFAULT_TITLE = figures.DEFAULT_TITLE


def paired_index(data):
    index = {
        (study, r.get("tokenizer"), r["first"], r["second"], r["metric"]): r
        for study, pairs in data.items()
        for r in pairs
    }

    def lookup(study, a, b, tokenizer=None, metric="fr"):
        row = index.get((study, tokenizer, a, b, metric))
        if row:
            return row
        other = index[study, tokenizer, b, a, metric]
        return dict(
            other,
            first=a,
            second=b,
            fewer=other["more"],
            more=other["fewer"],
            w_plus=other["w_minus"],
            w_minus=other["w_plus"],
            median_delta=-other["median_delta"],
            rank_biserial=None if other["rank_biserial"] is None else -other["rank_biserial"],
        )

    return lookup


def prob(v):
    return "≤ 10⁻³⁰⁰" if isinstance(v, str) else f"{v:.3g}"


def g2_name(key):
    if key.startswith("rai-superbpe-"):
        return _short(key)
    return SELECTED.get(key, key)


def contrast(lookup, study, a, b, tokenizer=None):
    fr, cr = (lookup(study, a, b, tokenizer, metric) for metric in ("fr", "cr"))

    def effect(row):
        r = row["rank_biserial"]
        return ["—" if r is None else f"{r:+.3f}", prob(row["p_adj"])]

    return [*(f"{fr[k]:,}" for k in ("fewer", "equal", "more")), *effect(fr), *effect(cr)]


def comparisons(table, stats, lookup, g2):
    corpus = read(ROOT / "reports/public.json")["corpus"]
    chars, words = (sum(r[k] for r in corpus.values()) for k in ("chars", "words"))
    public = read(DEST / "summary.json")["layout"]["models"]
    headings = ["Shorter", "Same", "Longer", "r FR", "p FR", "r CR", "p CR"]
    header = ["Candidate", "Chars/token ↑", "Tokens/word ↓", *headings]
    sections = [
        "# Paired results by tokenizer",
        "[Findings and methods](README.md) · [All pairwise tests](pairs.json.gz) · [Friedman tests](statistics.json)",
        (
            f"Read each row as **candidate minus default {DEFAULT_TITLE}**. Shorter, same and longer count documents. "
            "Negative rank-biserial r for fertility (FR) and positive r for compression (CR) favor the candidate. "
            "The effect excludes ties. A dash means all lengths tied. Every p is two-sided and Bonferroni-adjusted. "
            "Each comparison omits the self-pair. A length tie can hide different token IDs."
        ),
        "## Romanian documents",
        (
            f"{DEFAULT_TITLE} on 3,126 documents uses {chars / public[DEFAULT]['original']:.4f} characters per token and "
            f"{public[DEFAULT]['original'] / words:.4f} tokens per whitespace word. Rates pool all text. "
            "See the [full leaderboard](../../README.md#romanian-leaderboard) for counts and round-trip caveats."
        ),
        table(
            header,
            [
                [
                    label(k),
                    f"{chars / r['original']:.4f}",
                    f"{r['original'] / words:.4f}",
                    *contrast(lookup, "public", k, DEFAULT),
                ]
                for k, r in sorted(public.items(), key=lambda p: p[1]["original"])
                if k != DEFAULT
            ],
        ),
        "## Shared G2 corpus",
        (
            f"{DEFAULT_TITLE} on 3,806 documents uses {float(g2[REGIONAL]['macro_cr']):.4f} characters per token and "
            f"{float(g2[REGIONAL]['macro_fr']):.4f} tokens per G2 word. Rates average the five domains equally. "
            "The tests pair individual documents. † marks unknown IDs or lossy decoding. "
            "[Rankings and fallback](../g2-bakeoff/table.md) · [95% intervals](../g2-bakeoff/summary.csv)"
        ),
    ]

    def title(k):
        flag = int(g2[k]["lossy_docs"]) or int(g2[k]["unk_normalised"])
        return g2_name(k) + (" †" if flag else "")

    sections.append(
        table(
            header,
            [
                [
                    title(k),
                    f"{float(r['macro_cr']):.4f}",
                    f"{float(r['macro_fr']):.4f}",
                    *contrast(lookup, "g2", k, REGIONAL),
                ]
                for k, r in g2.items()
                if k != REGIONAL
            ],
        )
    )
    sections.extend(
        [
            "## Spelling",
            (
                "Now each tokenizer is its own reference. The three-way Friedman test covers normalized, "
                "stripped and legacy spellings. W measures agreement in ranks from zero to one. "
                "Pairwise rows compare the modified spelling with the normalized text. "
                "TO averages the five domain overheads. Positive TO means the modified spelling costs more."
            ),
            table(
                ["Tokenizer", "Documents with a change", "Friedman χ² (2 df)", "W", "Adjusted p"],
                [
                    [
                        title(k),
                        f"{s['informative']:,}",
                        f"{s['chi2']:.3f}",
                        "—" if s["kendall_w"] is None else f"{s['kendall_w']:.3f}",
                        prob(s["p_adj"]),
                    ]
                    for k in g2
                    for s in [stats["spelling"][k]["fr"]]
                ],
            ),
        ]
    )
    for key, name in (("stripped", "Diacritics removed"), ("cedilla", "Legacy cedillas")):
        sections += [
            "### " + name,
            table(
                ["Tokenizer", "TO", *headings],
                [
                    [
                        title(k),
                        f"{float(r['macro_to_' + key + '_pct']):+.3f}%",
                        *contrast(lookup, "spelling", key, "normalised", k),
                    ]
                    for k, r in g2.items()
                ],
            ),
        ]
    return "\n\n".join(sections)


def proxy_sections(table, studies, inputs):
    results = []
    for key, name in (
        ("historical", "Four BPE and twelve SuperBPE"),
        ("superbpe", "SuperBPE only"),
        ("coverage", "Separate coverage experiment"),
    ):
        scores = studies[key]["scores"]
        results.append(
            [
                name,
                *(f"{scores[m]['rho']:+.3f}" for m in ("mean", "42", "73")),
                f"{scores['mean']['permutations']:,}",
                prob(scores["mean"]["p"]),
            ]
        )
    return [
        "## Compression and model loss",
        (
            "The [small decoder experiment](../experiments.md#language-model-screen) holds training text fixed. "
            "Across 16 distinct 96k tokenizers with random embeddings, more characters per token correlated with "
            "**higher early loss**. Lower bits per UTF-8 byte (BPB) means better prediction. "
            "The same direction appears in both seeds and within the twelve SuperBPE fits."
        ),
        "![Character compression against loss for four matched recipes](../figures/compression-loss.svg)",
        table(["Cohort", "ρ mean BPB", "ρ seed 42", "ρ seed 73", "Permutations", "p for mean"], results),
        (
            f"We re-encoded the exact {inputs['records']} clean evaluation windows from Wikipedia, books, law and web "
            f"({inputs['characters']:,} characters, {inputs['words']:,} whitespace words, {inputs['nbytes']:,} bytes). "
            "The score is Spearman correlation between pooled CR and mean test BPB over two seeds. "
            "FR reverses the sign because these windows are fixed. Each tokenizer contributes once. "
            "Composed embeddings reuse a tokenizer and are excluded."
        ),
        (
            "Within each combination of training mix and splitting rule, we enumerate all permutations of the mean "
            "scores and report the fraction with an absolute correlation at least as large as observed. The main test "
            "has four blocks of four. The SuperBPE subset has four blocks of three. The five coverage configurations "
            "form one small block and share fits with the main run. These exploratory p-values assume exchangeability "
            "within blocks. The subset and coverage checks are dependent sensitivity analyses."
        ),
        (
            "Each run lasted only 256 updates on 4,096 windows. More compression also means fewer prediction targets. "
            "The results cannot establish a causal effect or predict a fully trained model’s ranking. "
            "For the [coverage runs](../coverage/README.md#what-did-the-models-learn), SuperBPE B and SuperBPE B Reuse tie on length "
            "and the ordering of their losses switches between seeds. Those runs include SuperBPE B Unicode "
            "(the v1.3.0 default). They predate the regional extension."
        ),
        table(
            ["Tokenizer", "Eval tokens", "CR ↑", "FR ↓", "Mean BPB ↓"],
            [
                [display_name(k), f"{r['tokens']:,}", f"{r['cr']:.4f}", f"{r['fr']:.4f}", f"{r['mean']:.4f}"]
                for k, r in sorted(studies["historical"]["models"].items(), key=lambda p: p[1]["mean"])
            ],
        ),
    ]


def context_table(table, context, *, compact=False):
    header = ["Prompt tokens", "BPB ↓", "Top-1 ↑", "Overlap ↑", "Repetition ↓"]
    if not compact:
        header += ["Generated IDs", "EOS", "Exact"]
    rows = []
    for width in WIDTHS:
        row = context[str(width)]
        values = [
            f"{width:,}",
            f"{row['bpb']:.4f}",
            *(f"{row[k]:.2f}%" for k in ("accuracy", "overlap", "repeated")),
        ]
        if not compact:
            values += [f"{row['generated']:,}", row["eos"], row["exact"]]
        rows.append(values)
    return table(header, rows)


def context_sections(table, stats, prompts):
    full, reduced = stats["context"], stats["without_repeats"]

    def delta(r, metric):
        v, lo, hi = r[metric + "_delta"]
        return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    models = prompts["models"]
    totals = {k: [sum(r[str(w)]) for w in WIDTHS] for k, r in models.items()}
    saved = 100 * (1 - totals[DEFAULT][-1] / totals[RELEASE][-1])
    return [
        "## Rai-150M at four prompt lengths",
        (
            f"[Rai-150M-Base](https://huggingface.co/rai-llm/rai-150m-base/tree/{REVISION}) "
            "uses the released RAI BPE 96k. We verified its tokenizer, configuration and weights by SHA-256. "
            "**Only that native vocabulary was passed to the model.** This experiment measures the effect of "
            "providing earlier text to the same model. A SuperBPE generation comparison needs separately trained weights."
        ),
        (
            "We took 24 long documents each from Wikipedia, books and legal text. The same 64-token continuation "
            "is scored four times per document, with progressively more text visible before it. Each width thus "
            "predicts 4,608 target tokens covering 20,320 bytes. The longest sequence uses 4,032 of 4,096 positions."
        ),
        context_table(table, full),
        (
            "**Prediction** uses the correct preceding tokens. BPB divides the summed negative log₂ probability of the "
            "target by its UTF-8 bytes. Top-1 gives the fraction of target IDs predicted correctly. "
            "**Generation** starts from the prompt alone and greedily emits up to 64 tokens, stopping before EOS. "
            "Overlap is clipped token 4-gram precision against the single reference. Repetition counts occurrences "
            "beyond the first in each output. Both divide by the number of generated 4-grams pooled over outputs. "
            "EOS counts early stops and exact counts full matches."
        ),
        "![Paired changes in next-token prediction and greedy generation](../figures/rai-context.svg)",
        table(
            ["Change vs 256", "Δ BPB", "Δ top-1 (pp)", "Δ overlap (pp)", "Δ repetition (pp)"],
            [
                [name, *(delta(r, k) for k in ("bpb", "accuracy", "overlap", "repeated"))]
                for name, r in [
                    *((f"{int(w):,}", r) for w, r in full.items() if w != "256"),
                    ("3,968 · omit repeat", reduced["3968"]),
                ]
            ],
        ),
        (
            "The intervals are paired 95% percentiles from 10,000 document resamples within domains, seed 42. "
            "They are pointwise intervals. More context improved prediction. The interval for repetition includes "
            "zero. Reference overlap measures literal reuse, and says little about the plausibility of other continuations."
        ),
        (
            "The **one exact match** at each longer width comes from the same legal document (index 91, zero-based). "
            "Its full target occurs earlier in the visible prompt. Excluding that document at every width leaves "
            "71 documents and zero exact matches. The BPB improvement persists. This is a post hoc sensitivity check."
        ),
        table(
            [
                "Prompt tokens",
                "Wikipedia BPB",
                "Books BPB",
                "Legal BPB",
                "BPB omitting repeat",
                "Overlap omitting repeat",
            ],
            [
                [
                    f"{int(w):,}",
                    *(f"{r['domains'][d]:.4f}" for d in ("wiki", "books", "legal")),
                    f"{reduced[w]['bpb']:.4f}",
                    f"{reduced[w]['overlap']:.2f}%",
                ]
                for w, r in full.items()
            ],
        ),
        (
            "Documents must fit the largest prompt plus its target. Within each domain, sort by SHA-256 of normalized "
            "UTF-8 text. Use the first 64 hash bits modulo the number of possible target offsets to choose one per "
            "document. Skip cuts that break a Unicode character. Model runs used no template, BOS or padding, "
            "batch size four, BF16 and SDPA on an RTX 3090. Training overlap is unknown. This selected sample "
            "cannot measure factual correctness, reliable retrieval or an effective context limit."
        ),
        "### How much space would the same prompts need?",
        "![Prompt savings for each of the 72 documents at four lengths](../figures/prompt-savings.svg)",
        (
            f"Re-encoding the longest prompt texts with {DEFAULT_TITLE} took **{saved:.2f}% fewer tokens** than "
            "re-encoding them with the released BPE. These are counts only. We decoded each prompt and checked that "
            "every tokenizer recovered the text. A prompt cut out of a longer token stream can segment differently "
            "when encoded alone, so even the released BPE totals can differ slightly from 72 times the nominal width."
        ),
        table(
            ["Tokenizer", *(f"{w:,} prompt" for w in WIDTHS), "Saved at 3,968"],
            [
                [display_name(k), *(f"{v:,}" for v in ns), f"{100 * (1 - ns[-1] / totals[RELEASE][-1]):+.2f}%"]
                for k, ns in sorted(totals.items(), key=lambda p: p[1][-1])
            ],
        ),
        "### The same prompts across 29 tokenizers",
        (
            "The table above compares each row with released RAI BPE 96k. The chart below instead shows how "
            f"much {DEFAULT_TITLE} saves against each row at the longest setting. Salamandra 2B dropped a "
            "leading space on some prompts. The [full results](../leaderboards/context.md#four-views-of-each-document) "
            "also report averages on prompts that every tokenizer decoded exactly."
        ),
        "![Mean prompt lengths and paired intervals for savings at 3,968 tokens](../leaderboards/context.svg)",
    ]


def outputs(table):
    stats = read(REPORT / "statistics.json")
    inputs = read(REPORT / "denominators.json")
    pairs = read_counts(REPORT / "pairs.json.gz")
    lookup = paired_index(pairs)
    with (G2 / "summary.csv").open(encoding="utf-8") as f:
        g2 = {r["tokenizer"]: r for r in csv.DictReader(f)}
    tests = []
    for key, title in (
        ("public", "Romanian documents"),
        ("g2", "G2 normalized"),
        ("spelling", f"G2 spellings · {DEFAULT_TITLE}"),
    ):
        row = (stats[key][REGIONAL] if key == "spelling" else stats[key])["fr"]
        tests.append(
            [
                title,
                f"{row['n']:,}",
                row["k"],
                f"{row['chi2']:,.2f}",
                row["df"],
                f"{row['kendall_w']:.3f}",
                prob(row["p_adj"]),
            ]
        )
    public = lookup("public", DEFAULT, PREVIOUS)
    released = lookup("g2", REGIONAL, G2_BPE)
    stripped = lookup("spelling", "stripped", "normalised", REGIONAL)
    comparison = lookup("g2", REGIONAL, UNICODE)
    saved = 100 * (1 - int(g2[REGIONAL]["normalised"]) / int(g2[UNICODE]["normalised"]))
    fallback = 100 * (1 - float(g2[REGIONAL]["macro_fallback_pct"]) / float(g2[UNICODE]["macro_fallback_pct"]))
    sections = [
        "# Compression, spelling and language-model performance",
        (
            "[Paired comparisons](comparisons.md) · [G2 bake-off](../g2-bakeoff/README.md) · "
            "[Model loss](#compression-and-model-loss) · [Rai-150M](#rai-150m-at-four-prompt-lengths) · "
            "[Reproduction](../../docs/evaluation.md#paired-efficiency-and-continuation-tests)"
        ),
        (
            "How many tokens does the same text need? How well does a model predict the next passage? "
            "These experiments measure the two questions separately."
        ),
        "## Matched documents",
        (
            f"On the public Romanian set, {DEFAULT_TITLE} shortened **{public['fewer']:,} of {public['n']:,} documents** "
            f"compared with SuperBPE B Unicode (v1.3.0). The other {public['equal']:,} documents kept the same length."
        ),
        (
            f"In the shared G2 bake-off, {DEFAULT_TITLE} used fewer tokens than the released RAI BPE 96k "
            f"on **{released['fewer']:,} of {released['n']:,} documents**. Removing diacritics increased its length on "
            f"{stripped['more']:,} documents and reduced it on {stripped['fewer']:,}. Its mean domain overhead was "
            f"**{float(g2[REGIONAL]['macro_to_stripped_pct']):+.2f}%**. Legacy cedillas had zero cost "
            "because the tokenizer maps them to comma-below forms before encoding."
        ),
        "![Shorter, tied and longer sequences in the G2 bake-off](../figures/g2-paired.svg)",
        (
            "**Compression rate (CR)** divides Unicode characters by tokens. **Fertility (FR)** divides tokens "
            "by words. **Token overhead (TO)** is `100 × (FR_variant / FR_normalized − 1)`. The "
            "[public leaderboard](../../README.md#romanian-leaderboard) pools 3,126 documents and counts whitespace "
            "words. G2 uses its shared word rule, including hyphenated forms and formatted numbers, and averages "
            "five domain rates equally. The datasets overlap. Neither totals nor rankings should be pooled across them."
        ),
        (
            "The table below uses G2 domain means and 95% intervals from 1,000 paired document resamples within "
            "domains. The G2 run scored existing tokenizer files. Its results informed the coverage changes, "
            "so it measures progress on a known issue. [Training mix and documents](../../docs/training-data.md)"
        ),
        "![G2 compression and fertility with 95% intervals](../figures/g2-rates.svg)",
        table(
            ["G2 candidate", "CR ↑ [95%]", "FR ↓ [95%]", "TO stripped [95%]", "TO cedillas [95%]"],
            [
                [
                    g2_name(k),
                    *(
                        f"{float(g2[k][v]):.4f}{unit} [{float(g2[k][v + '_lo95']):.4f}, "
                        f"{float(g2[k][v + '_hi95']):.4f}]"
                        for v, unit in (
                            ("macro_cr", ""),
                            ("macro_fr", ""),
                            ("macro_to_stripped_pct", "%"),
                            ("macro_to_cedilla_pct", "%"),
                        )
                    ),
                ]
                for k in (
                    "rai-superbpe-ro65-dh-a",
                    DEFAULT_B,
                    REUSE,
                    UNICODE,
                    REGIONAL,
                    "rai-superbpe-ro65-dh-c",
                    "rai-bpe-96k",
                    "neurograf-80k",
                    "qwen3",
                )
            ],
        ),
        "### Paired tests",
        table(["Study", "Documents", "Conditions", "Friedman χ²", "df", "Kendall W", "Adjusted p"], tests),
        (
            "Friedman tests compare all conditions on each document, using average ranks for ties. "
            "Kendall W measures agreement in those rankings. CR reverses the FR ranks because a document’s "
            "characters and words are fixed. Both metrics give the same omnibus result. The spelling test "
            "compares three versions within each tokenizer. We adjust over both metrics per corpus "
            f"and over all {2 * len(g2)} spelling tests separately."
        ),
        (
            "For each pair we compute **two-sided Wilcoxon signed-rank tests** on document-level rate differences. "
            "We round to 12 decimals, drop zeros and average tied absolute ranks. Up to 50 nonzero differences "
            "we enumerate the conditional sign distribution by dynamic programming. Larger samples use the "
            "tie-adjusted normal approximation without continuity correction. All ties get p = 1 and no effect "
            "estimate. Rank-biserial r is the positive minus negative rank sum divided by their sum."
        ),
        (
            "Bonferroni correction includes both metrics and every pair in each family. There are "
            f"{len(pairs['public']):,} public, {len(pairs['g2']):,} G2 and {len(pairs['spelling']):,} spelling "
            "comparisons. The spelling family includes all three contrasts for every tokenizer. "
            "Tests give each document one vote, regardless of length or domain. They assess rank differences "
            "under the paired assumptions, including independent documents and symmetry for signed ranks. "
            "Related documents or duplicate sources can make uncertainty look too small."
        ),
        (
            f"On G2, {DEFAULT_TITLE} shortened {comparison['fewer']:,} documents relative to SuperBPE B Unicode. "
            f"Its FR effect is {comparison['rank_biserial']:+g} among changed documents "
            f"(adjusted p = {prob(comparison['p_adj'])}). "
            f"On {comparison['equal']:,} documents the lengths tied. The median change was zero and pooled tokens "
            f"fell **{saved:.4f}%**. Mean byte fallback fell **{fallback:.2f}%** relative to SuperBPE B Unicode."
        ),
        (
            "[See all candidates and both spelling changes](comparisons.md) · "
            "[Translation CR and FR](../parallel/README.md#flores-200-compression-and-fertility)"
        ),
        *proxy_sections(table, stats["correlations"], inputs["proxy"]),
        *context_sections(table, stats, inputs["prompts"]),
        "## Evidence and scope",
        (
            "The [Alostad and Almutairi study](https://doi.org/10.3390/bdcc10100356) motivates the efficiency metrics "
            "and rank tests. Their downstream outcome was classification macro-F1. We measure prediction loss "
            "and literal continuation overlap in Romanian. This work does not replicate the Arabic fine-tuning study."
        ),
        (
            "[G2 counts](../g2-bakeoff/paired-counts.json.gz) · [Public counts](../parallel/spacing.json.gz) · "
            "[Word, character and prompt counts](denominators.json) · [Signed ranks](pairs.json.gz) · "
            "[Test statistics and intervals](statistics.json) · [Rai-150M per-document scores](rai-context.json)"
        ),
    ]
    charts = REPORT.parent / "figures"
    return {
        REPORT / "README.md": "\n\n".join(sections),
        REPORT / "comparisons.md": comparisons(table, stats, lookup, g2),
        charts / "g2-paired.svg": figures.changes(lookup, g2),
        charts / "g2-rates.svg": figures.g2_rates(g2),
        charts / "prompt-savings.svg": figures.prompt_savings(
            inputs["prompts"], read(REPORT / "rai-context.json")["documents"]
        ),
        charts / "compression-loss.svg": figures.scatter(stats["correlations"]["historical"]),
        charts / "rai-context.svg": figures.intervals(stats["context"]),
    }

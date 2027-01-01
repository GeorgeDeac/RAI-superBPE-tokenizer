"""Build the GitHub tables, plots and offline explorer from the checked-in evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai_superbpe import B96, DEFAULT, EXTERNAL, available, display_name
from rai_superbpe.names import COVERAGE, RELEASE, initialization, label_for
from .common import ROOT, read, report_name
from .figures import bars, quality, segments, BLUE, PINE, MUTED
from . import efficiency_report, linguistic_report, parallel_report, training_data
from .parallel_inputs import REFS
from .parallel_stats import PARENT, RAI128, label
from .public import DOMAINS, EXTRA, PATCH, paired

REPORTS = ROOT / "reports"
FROZEN = RELEASE
A = "quota-both-A"
C = "quota-both-C"
SHORT = [A, B96, *COVERAGE, DEFAULT, C, "quota-both", "ro70-both", "bpe-128k-ro70", FROZEN,
         "bpe-64k-ro70", "neurograf-80k", "rai-300m-bpe-32k",
         "eurollm-9b", "gemma-3-4b-pt", "llama-3-8b", "qwen3-152k",
         "mistral-tekken-131k", "salamandra-2b-256k"]


COMPARISON = (
    f"The package loads **{display_name(DEFAULT)}** by default. "
    f"The released RAI reference is **{display_name(RELEASE)}**. "
    "The [base mix](../docs/training-data.md) excludes the separate Wikipedia sample used for the last 512 regional merges. "
    "[Architecture](../README.md#how-superbpe-works) · [Tokenizer files](../docs/model-index.md)"
)


def table(header, rows, *, left=1):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [
        header, ["---"] * left + ["---:"] * (len(header) - left), *rows])


def metric_rows(snapshot):
    g2, ud, cpu = [read(REPORTS / (s + ".json"))["models"] for s in (
        "linguistic/g2", "linguistic/syntax", "throughput")]
    experiments = read(REPORTS / "experiment/summary.json")
    questions = read(REPORTS / "rai108.json")["models"]
    rows, models = {}, snapshot["models"]
    expected = set(available()) | set(EXTRA) | set(EXTERNAL) | {PATCH}
    if not expected == set(models) == set(g2) == set(ud) == set(cpu) == set(questions):
        raise ValueError("Inconsistent tokenizer rosters")
    words, chars, nbytes = (sum(r[k] for r in snapshot["corpus"].values()) for k in ("words", "chars", "bytes"))
    for name in sorted(models, key=lambda n: (models[n]["tokens"], n)):
        r, g, u, c = models[name], g2[name], ud[name], cpu[name]
        if g["vocab_size"] != r["vocab"] or u["vocab_size"] != r["vocab"]:
            raise ValueError(f"Vocab mismatch for {name}")
        if report_name(name) in experiments:
            original = experiments[report_name(name)]
            for domain, result in r["domains"].items():
                if original["domains"][domain] != result["tokens"]:
                    raise ValueError(f"Count drift for {name} on {domain}")
                if r["kind"] == "SuperBPE":
                    previous = original["verification"]["domains"][domain]
                    if previous["ids_sha256"] != result["ids_sha256"]:
                        raise ValueError(f"ID drift for {name} on {domain}")
        rows[name] = dict(
            label=display_name(name), kind=r["kind"],
            group=("SuperBPE" if r["kind"] == "SuperBPE" else "Historical" if name in EXTRA else
                   "External" if name in EXTERNAL or name == PATCH else "RAI BPE"),
            vocab=r["vocab"], active=r["active"], tokens=r["tokens"], failures=r["failures"],
            **{d: r["domains"][d]["tokens"] for d in DOMAINS},
            collapsed=r["collapsed"], fertility=r["tokens"]/words, cr=chars/r["tokens"], bpt=nbytes/r["tokens"],
            window=256*words/r["tokens"], triples=r["triples"],
            g2=g["overall"]["tok_per_word"], stripped=g["overall"]["strip_diac_inflation_pct"],
            rai108=questions[name]["rai108"]["tokens"], plain108=questions[name]["rai108_plain"]["tokens"],
            cedilla=g["cedilla_exact_id_match_pct"], clitics=g["in_sentence"]["clitics_tok_per_form"],
            inflections=g["in_sentence"]["inflection_tok_per_form"], syntax=u["tokens"],
            p99=u["overall"]["p99"], encode=c["encode_MBps"], decode=c["decode_MBps"],
            vs_release=100*(1-r["tokens"]/models[FROZEN]["tokens"]), default_vs_row=paired(models[DEFAULT], r))
    return rows


def leaderboard(rows, names):
    data = []
    for name in names:
        d = rows[name]
        label = d["label"]
        if name in (DEFAULT, A):
            label = f"**{label}**"
        data.append([label, f"{d['vocab']:,}", f"{d['tokens']:,}", f"{d['fertility']:.3f}",
                     f"{d['cr']:.3f}", f"{d['bpt']:.2f}", f"{d['window']:.1f}", f"{d['g2']:.3f}", d["p99"],
                     f"{d['vs_release']:+.2f}%", d["failures"]])
    return table(["Tokenizer", "Vocab", "Public IDs ↓", "IDs/word ↓", "Chars/ID ↑", "Bytes/ID ↑", "W256 ↑",
                  "G2 ↓", "P99 ↓", "Saved", "Lossy docs"], data)


def extended(rows, models):
    changes = {k: paired(models[k], models[B96]) for k in (*COVERAGE, DEFAULT)}
    speed = read(REPORTS / "throughput.json")
    contents = ["# Matched Romanian evaluation", COMPARISON, """Every row uses the same original document boundaries, raw whitespace and RAI normalization. W256 is the number of whitespace words implied by the pooled fertility at 256 IDs. P99 measures dependency distance in tokens on Romanian RRT. G2 is tokens per word on 704 words. The saved column compares token counts with the released BPE reference above. A lossy document failed exact decoding against its normalized input.""",
                "Characters, words and UTF-8 bytes use pooled totals. "
                "[Paired tests for the full 68](efficiency/comparisons.md#romanian-documents) · "
                "[Separate 3,806-document G2 bake-off](g2-bakeoff/README.md)",
                leaderboard(rows, rows),
                "## Coverage variants of SuperBPE B",
                ("SuperBPE B Reuse replaces selected pairs of partial UTF-8 tokens with two complete tokens from the existing vocabulary. "
                 "SuperBPE B Unicode adds 512 IDs for complete UTF-8 sequences. SuperBPE B Unicode + regional extends it with 1,280 Unicode and 512 regional merges. All three are compared with the 96k SuperBPE B tokenizer. "
                 "Negative values mean fewer tokens. The last two columns count documents whose original text took "
                 "fewer or more tokens than SuperBPE B."),
                table(["Tokenizer", "Vocab", "Wiki", "Books", "Legal", "Total", "Collapsed", "Shorter", "Longer"], [
                    [display_name(k), f'{rows[k]["vocab"]:,}',
                     *(f'{rows[k][field] - rows[B96][field]:,}' for field in (*DOMAINS, "tokens", "collapsed")),
                     changes[k]["shorter"], changes[k]["longer"]] for k in (*COVERAGE, DEFAULT)]),
                ("SuperBPE B Reuse matched SuperBPE B’s token count on every document. Their [ordered ID digests](public.json) "
                 "differ in all three domains. Equal lengths do not imply identical token sequences."),
                "## Layout sensitivity and coverage",
                """Collapsed replaces every run of at least two spaces, tabs or nonbreaking spaces by one ASCII space. Active counts distinct IDs on the original documents. Triples counts standalone ASCII strings `000`–`999` encoded as one ID.""",
                table(["Tokenizer", "Wiki", "Books", "Legal", "Collapsed", "Active", "Triples", "UD tokens"],
                      [[display_name(k), *[f"{v[t]:,}" for t in (*DOMAINS, "collapsed", "active", "triples", "syntax")]]
                       for k, v in rows.items()]),
                "### Which tokenizers keep three digits together?",
                ("The [68-tokenizer ranking](leaderboards/numbers.md) extends the Triples column above. "
                 "Sixteen tokenizers kept every number in one token. All 68 decoded all 1,000 strings exactly."),
                "![Single-token triples and total IDs for isolated three-digit strings](leaderboards/numbers.svg)",
                "## RAI108 and Romanian spelling",
                """The first two columns compare 108 passage and question pairs before and after removing diacritics. G2 stripped shows the percent change on a different 24-paragraph sample. Cedilla gives exact ID agreement for the G2 legacy spellings. [RAI108 counts](rai108.json) · [G2 details](linguistic/g2.md#spelling)""",
                table(["Tokenizer", "RAI108", "Stripped", "G2 stripped", "Cedilla", "Clitics", "Inflections"],
                      [[display_name(k), v["rai108"], v["plain108"], f"{v['stripped']:+.2f}%", f"{v['cedilla']:.1f}%",
                        f"{v['clitics']:.2f}", f"{v['inflections']:.2f}"] for k, v in rows.items()]),
                "### Which tokenizers change least when diacritics disappear?",
                ("The [68-tokenizer RAI108 ranking](leaderboards/rai108.md) orders rows by stripped length. "
                 "The last column counts both increases and decreases, so changes on different prompts "
                 "cannot cancel. It covers the 108 questions and passages only."),
                "![Original and stripped lengths with mean absolute change per prompt](leaderboards/rai108.svg)",
                "## Paired savings for the default tokenizer",
                f"""The candidate is **{display_name(DEFAULT)}**. Savings equal `100 × (1 − candidate tokens / reference tokens)`. Positive values mean the default used fewer tokens. Intervals resample 3,126 paired documents with replacement 1,000 times using NumPy seed 42. Each row partitions the documents by the default tokenizer’s length relative to that tokenizer. These intervals describe document variation only.""",
                table(["Reference tokenizer", "Saved", "95% interval", "Shorter", "Tie", "Longer"],
                      [[display_name(k), f"{p['savings_pct']:+.2f}%", " to ".join(f"{n:+.2f}%" for n in p["ci95"]),
                        p["shorter"], p["same"], p["longer"]]
                       for k, p in ((n, v["default_vs_row"]) for n, v in rows.items())]),
                "## CPU throughput",
                (f"Decimal MB/s of original UTF-8 input. The mixed batch contains {sum(speed['documents'].values())} "
                 f"documents ({speed['source_bytes']:,} bytes). Each configuration used a fresh tokenizer, a warm-up "
                 f"and {speed['repeats']} repetitions in each direction with {speed['workers']} Rayon workers. "
                 "Timing excludes loading and includes materializing all outputs. Other CPU jobs ran concurrently. "
                 "The measurements exclude serialization and model inference. Rows with round-trip failures may spend less time decoding. "
                 "See [measurements](throughput.json) and [protocol](../docs/evaluation.md)."),
                table(["Tokenizer", "Backend", "Encode MB/s ↑", "Decode MB/s ↑", "Lossy sample docs"],
                      [[display_name(k), v["backend"], f"{v['encode_MBps']:.2f}", f"{v['decode_MBps']:.2f}",
                        v["roundtrip_failures"]] for k, v in sorted(
                            speed["models"].items(), key=lambda p:-p[1]["encode_MBps"])]),
                ("The chart shows selected rows from the same run in encoding order. "
                 "See [both speed rankings](leaderboards/throughput.md) for all 59 tokenizers."),
                "![Batch encoding and per-document decoding on 90 Romanian documents](leaderboards/throughput.svg)",
                "[G2 and UD breakdown](linguistic/README.md) · [Raw public evidence](public.json) · [All joined metrics](metrics.json)"]
    return "\n\n".join(contents)


def ranked(counts):
    """Rank the full field before selecting highlights. Equal counts share a rank."""
    previous = None
    for position, key in enumerate(sorted(counts, key=lambda n: (counts[n], label(n))), 1):
        if counts[key] != previous:
            rank, previous = position, counts[key]
        yield key, rank


def ranked_title(key, failures):
    title = label(key)
    if key == DEFAULT:
        title = f"**{title}**"
    return title + (" †" if failures else "")


def romanian_summary(rows, parallel, *, parallel_url="reports/parallel/README.md"):
    """Compare the default with released RAI BPE on the Romanian side of each study."""
    def result(title, reference, candidate, savings):
        point, low, high = savings
        return [title, f"{reference:,}", f"{candidate:,}", f"**{point:.2f}%**", f"{low:.2f}–{high:.2f}%"]

    doc = rows[RELEASE]["default_vs_row"]
    n = parallel["layout"]["n"]
    results = [result(f"[{n:,} Romanian documents](#romanian-documents)",
                      rows[RELEASE]["tokens"], rows[DEFAULT]["tokens"], (doc["savings_pct"], *doc["ci95"]))]
    for key, title, anchor in (("flores", "FLORES-200", "flores-200"), ("wmt", "WMT16 news", "wmt16-news")):
        corpus = parallel["corpora"][key]
        reference, candidate = (corpus["models"][k] for k in (RELEASE, DEFAULT))
        results.append(result(f'[{corpus["n"]:,} {title} sentences]({parallel_url}#{anchor})',
                              reference["ro"]["tokens"], candidate["ro"]["tokens"],
                              reference["default_vs_row"]["ro"]["saved"]))
    return table(["Romanian input", "RAI BPE 96k tokens", "SuperBPE B Unicode + regional tokens", "Tokens saved", "95% interval"],
                 results)


def readme_tables(rows, parallel, corpus):
    # The spacing study includes original lengths for nine extra references.
    # Keep CPU, linguistic and loss metrics confined to the runs that measured them.
    layout = parallel["layout"]
    counts = {k: v["original"] for k, v in layout["models"].items()}
    flores, news = (parallel["corpora"][c]["models"] for c in ("flores", "wmt"))
    if (not (set(counts) == set(flores) == set(news) == set(rows) | set(REFS))
            or layout["n"] != sum(d["docs"] for d in corpus.values())
            or any(counts[k] != r["tokens"] for k, r in rows.items())):
        raise ValueError("Inconsistent inputs for the README leaderboards")
    words = sum(d["words"] for d in corpus.values())
    chars = sum(d["chars"] for d in corpus.values())
    highlights = {A, B96, *COVERAGE, DEFAULT, C, "ro70-both-A", "ro70-both-B", "ro70-both-C",
                  PARENT, RAI128, RELEASE, "bpe-64k-ro70", "neurograf-80k",
                  "rai-300m-bpe-32k", "o200k", "gemma4", "eurollm-9b", "mistral-tekken-131k",
                  "deepseek", "llama-3-8b", "qwen3-152k"}
    header = ["Rank", "Tokenizer", "Tokens ↓", "Tokens / word ↓", "Chars / token ↑", "vs RAI 96k"]
    documents = {}
    for key, rank in ranked(counts):
        total = counts[key]
        delta = "Reference" if key == RELEASE else f"{100 * (total / counts[RELEASE] - 1):+.2f}%"
        title = ranked_title(key, rows.get(key, {}).get("failures"))
        documents[key] = [rank, title, f"{total:,}", f"{total / words:.3f}", f"{chars / total:.3f}", delta]
    translations = []
    for key, rank in ranked({k: r["ro"]["tokens"] for k, r in flores.items()}):
        title = ranked_title(key, any(study[key][lang]["failures"]
                                      for study in (flores, news) for lang in ("ro", "en")))
        translations.append([rank, title, *(f'{study[key][lang]["mean"][0]:.3f}'
                                            for study in (flores, news) for lang in ("ro", "en"))])
    return {
        "romanian-summary": romanian_summary(rows, parallel),
        "highlights": table(header, [row for key, row in documents.items() if key in highlights], left=2),
        "documents": table(header, list(documents.values()), left=2),
        "translations": table(["Rank", "Tokenizer", "FLORES RO ↓", "FLORES EN", "WMT16 RO", "WMT16 EN"],
                              translations, left=2),
    }


def matched_proxy():
    original = read(REPORTS / "experiment/proxy.json")
    coverage = read(REPORTS / "coverage/proxy.json")
    if original["inputs"] != coverage["inputs"] or coverage["pool"] != "public_web":
        raise ValueError("Coverage models used different evaluation windows")
    additions = {k: coverage["models"][k] for base in COVERAGE for k in (base, base + "-composed")}
    regional = read(REPORTS / "default/proxy.json")
    if (original["inputs"] != regional["inputs"] or regional["pool"] != "public_web"
            or regional["smoke"] or not regional["matches_historical_inputs"]):
        raise ValueError("Regional models used different evaluation windows")
    additions.update({k: regional["models"][k] for k in (DEFAULT, DEFAULT + "-composed")})
    return {**original["models"], **additions}


def loss_table(proxy):
    header = ["Tokenizer", "Embeddings", "Seed 42", "Seed 73", "Mean BPB ↓",
              "Stripped", "Δ vs same-run RAI BPE", "Training IDs"]
    keys = sorted(proxy, key=lambda k: proxy[k]["mean_bpb"])
    rows = []
    for key in keys:
        trial = proxy[key]
        seeds = {run["seed"]: run for run in trial["runs"]}
        row = [label_for(key).text, initialization(key),
               *(f"{seeds[s]['bpb']:.4f}" for s in (42, 73)), f"{trial['mean_bpb']:.4f}"]
        row.extend([f"{trial['mean_plain']:.4f}", f"{trial['vs_released']['delta_bpb']:+.4f}",
                    f"{seeds[42]['tokens']:,}"])
        rows.append(row)
    return table(header, rows)


def experiments():
    stats = read(REPORTS/"experiment/summary.json")
    proxy = matched_proxy()
    matrix = []
    for k, v in stats.items():
        name = k.removesuffix("-BPE")
        matrix.append([display_name(name)] + [f"{v['domains'][d]:,}" if d in v["domains"] else "—"
                                         for d in ("public", "web", "en", "code", "maths", "rai108", "rai108_plain")])
    timing, effects = [], []
    for k, v in stats.items():
        if "speed" not in v:
            continue
        s, parent = v["speed"], v["public_vs_parent"]
        timing.append([display_name(k), *[f"{s['encode'][a]:.2f}" for a in ("original", "portable", "current", "normalized")],
                       f"{s['decode']['current']:.2f}", f"{v['streaming']['speedup']:.2f}×",
                       f"{v['verification']['streaming']['reused_pct']:.3f}%"])
        effects.append([display_name(k), f"{parent['savings_pct']:.2f}%", "–".join(f"{n:.2f}" for n in parent["ci95"]),
                        parent["longer"], v["digits"]["3"]["single"], v["prompts"]["word"]["changed"],
                        f"{v['used_tail']:,}", f"{v['savings_multiword_share']:.1%}"])
    parts = ["# SuperBPE experiment record", COMPARISON,
             """The archived experiment extends beyond the three public corpora. Each column gives pooled token counts, lower is shorter. A dash means that the original run did not include that probe. Web and English use recovered split hashes. Code and maths match published sizes, with weaker overlap protection for the 70% Romanian mix. RAI108 pairs the passage and question, then repeats with accents stripped. Its token length is independent of task accuracy. The four single-rule controls did not undergo the full experiment.""",
             table(["Tokenizer", "Public", "Web", "English", "Code", "Maths", "RAI108", "Stripped"], matrix),
             ("Compare the same inputs across more tokenizers in the [four-domain study](leaderboards/domains.md) "
              "and the [RAI108 spelling study](leaderboards/rai108.md)."),
             "## What stage two changes",
             """Savings compare each configuration against its own 96k BPE. Longer counts documents where the parent wins. The word probe appends text to 500 prompts. Tail counts learned entries observed at least once on public data. Phrase share is the fraction of gross second-stage replacements attributable to tokens containing letters on both sides of whitespace.""",
             table(["Tokenizer", "Saved", "95% interval (%)", "Longer", "Triples", "Changed / 500", "Tail used", "Phrase share"], effects),
             ("[Three-digit grouping across 68 tokenizers](leaderboards/numbers.md) · "
              "[Rollback by append position across 29 tokenizers](leaderboards/context.md#rollback-rate-by-cut)"),
             "## CPU and cache behavior",
             "The [eight-domain timings](default/runtime.json) compare all four SuperBPE B profiles on the same input.",
             "![CPU encoding by profile and implementation](figures/runtime.svg)",
             "### Original 96k timing study",
             """Same-run encoding and direct decoding in MB/s. The original implementation retains offsets. Portable and compiled paths request IDs only. Normalized skips text normalization. Append compares a batch of 512 cached prompts against full re-encoding. Prefix reuse comes from a separate 14,633-word-continuation test. These are CPU operations.""",
             table(["Tokenizer", "Original", "Portable", "Compiled", "Normalized", "Decode", "Append", "Prefix reuse"], timing),
             "### CPU speed across 59 tokenizers",
             ("The [broader CPU comparison](leaderboards/throughput.md) uses a separate batch of 90 Romanian "
              "documents. Compare speeds within that batch. The [prefix study](leaderboards/context.md) "
              "measures how many IDs can be reused after a change."),
             "![Encoding and decoding speed on the same 90 documents](leaderboards/throughput.svg)",
             "## Language-model screen",
             """The chart and table rank 28 training configurations by mean bits per UTF-8 byte (BPB). Lower is better. Each has two runs, seeds 42 and 73, on the same text windows. All 4,096 decoder training windows came from FineWeb-2. See [training sources and shared documents](../docs/training-data.md#what-trained-the-small-language-models). The four blue rows use BPE. The fifteen green rows use SuperBPE with random embeddings. The nine orange rows repeat a SuperBPE tokenizer with composed embeddings. Composition changes the initial model weights and leaves the token IDs unchanged. The 44 original 96k runs scored zero exact copy and addition answers. The [coverage study](coverage/README.md) adds eight runs with the same windows and seeds. The [regional study](default/proxy.json) adds four SuperBPE runs and repeats the released RAI BPE control. The delta compares against the control from each study. Its mean varies slightly between runs. The chart shows the original control once. Token counts and padding vary. See the [training protocol](../docs/benchmarks.md#equal-byte-language-model-proxy).""",
             "![Two seeds for each BPE and SuperBPE tokenizer and embedding initialization](figures/quality.svg)",
             loss_table(proxy),
             "## Does better compression predict lower loss?",
             "Across the original 16 distinct tokenizers with random initialization, higher compression correlated with "
             "**higher** early loss. The [paired analysis](efficiency/README.md#compression-and-model-loss) "
             "uses the exact evaluation windows scored by the models. It keeps both seeds together.",
             "![Characters per token versus mean loss across four training recipes](figures/compression-loss.svg)",
             """[Detailed scores](experiment/summary.json) · [Paired comparisons](experiment/paired.json) · [Timing](experiment/runtime.json) · [GPU trials](experiment/cuda.json) · [Projections](experiment/projection.json) · [44 model results](experiment/proxy.json) · [Reproduction](../docs/benchmarks.md)"""]
    return "\n\n".join(parts)


def figures(rows):
    focused = sorted(SHORT, key=lambda n: rows[n]["tokens"])
    rates = read(REPORTS / "default/runtime.json")["runs"]
    def bar_group(names, key):
        return [(label_for(n), rows[n][key], PINE if rows[n]["group"] == "SuperBPE" else
                 BLUE if rows[n]["group"] == "RAI BPE" else MUTED) for n in names]
    return {
        "segmentation": segments(),
        "public": bars("Romanian text at its original spacing",
                       "3,126 complete documents · 1,601,151 whitespace words · selected configurations",
                       bar_group(focused, "tokens"), ",", "Token count ↓"),
        "layout": bars("After collapsing repeated horizontal spaces",
                       "Same 3,126 documents · runs of spaces, tabs and NBSP reduced to one space",
                       bar_group(sorted(focused, key=lambda n: rows[n]["collapsed"]), "collapsed"),
                       ",", "Token count ↓"),
        "g2": bars("G2 · four Romanian registers", "24 paragraphs · 704 words · content only",
                   bar_group(sorted([*focused, "ro70-both-A"], key=lambda n: rows[n]["g2"]), "g2"),
                   ".3f", "IDs per word ↓"),
        "ud": bars("Romanian RRT · syntactic distance",
                   "99th percentile of dependency distances · a proxy for local coverage",
                   bar_group(sorted([*focused, "ro70-both-A"], key=lambda n: rows[n]["p99"]), "p99"), ".0f", "Tokens ↓"),
        "runtime": bars("CPU encoding of four SuperBPE B profiles",
                        "1.94 MB batch · 6 workers · 5 repetitions per method · normalized skips input normalization",
                        [(f"{label_for(key).title} · {name}", rates[key]["encode_MBps"][method], color)
                         for method, name in (("original", "with offsets"), ("portable", "portable"),
                                              ("current", "Cython"), ("normalized", "Cython normalized"))
                         for key, color in ((B96, MUTED), (COVERAGE[0], BLUE), (COVERAGE[1], BLUE), (DEFAULT, PINE))],
                        ".2f", "MB/s ↑"),
        "quality": quality(matched_proxy()),
    }


def model_index(rows):
    proxy = matched_proxy()
    packaged = set(available())
    return "\n\n".join([
        "# Tokenizer names and stable IDs",
        "Use the ID column for commands, artifact paths and saved JSON keys. "
        f"The {len(packaged)} package entries load with `load(id)`. Historical controls live in `data/controls`. "
        "See [sources](../THIRD_PARTY.md) for external references. Both Neurograf variants use one file.",
        "The BPE reference and the SuperBPE default are different tokenizers. "
        f"**{display_name(RELEASE)}** is the reference for savings. "
        f"**{display_name(DEFAULT)}** loads by default. "
        f"Use **{display_name('quota-both')}** to compare the default with its own single-stage parent.",
        ("Three extensions share the 96k SuperBPE B fit. **SuperBPE B Reuse** keeps all 96,000 IDs. "
         "**SuperBPE B Unicode** appends 512 IDs for a total of 96,512. **SuperBPE B Unicode + regional** adds 1,280 Unicode rules and 512 regional merges for a total of 98,304. "
         "Its 65% Romanian label describes the base fit. The final 512 merges use a [separate Wikipedia sample](training-data.md#regional-pair-training). "
         "See the [document counts](../reports/comparison.md#coverage-variants-of-superbpe-b) "
         "and [translation counts](../reports/parallel/README.md#how-the-coverage-variants-compare-with-superbpe-b)."),
        table(["Tokenizer", "Stable ID", "Source"], [
            [v["label"], f"`{k}`", "Package" if k in packaged else v["group"]]
            for k, v in rows.items()
        ]),
        "## Additional paired references",
        f"These {len(REFS)} references expand the {len(rows)}-row document study to "
        f"[{len(rows) + len(REFS)} bilingual configurations](../reports/parallel/README.md). "
        "Use these IDs with `python -m benchmarks.parallel --models`. "
        "See the [source lock](../data/parallel.json) for exact revisions.",
        table(["Tokenizer", "Stable ID"], [[v["name"], f"`{k}`"] for k, v in REFS.items()]),
        "## Language-model run keys",
        "[The loss chart](../reports/experiments.md#language-model-screen) separates the tokenizer from the embedding initialization. "
        "Each run key has two seeds, 42 and 73. The archive adds `-BPE` to parent IDs and `-composed` "
        "to eight runs that change the embedding initialization. Use the plain tokenizer ID for encoding. "
        "The released BPE also accepts `bpe-96k-ro70`.",
        table(["Tokenizer", "Embeddings", "Archived key"], [
            [label_for(k).text, initialization(k), f"`{k}`"] for k in proxy
        ]),
    ])


def replace_section(text, section, content):
    start, end = f"<!-- {section} -->", f"<!-- /{section} -->"
    before, body = text.split(start)
    _, after = body.split(end)
    return before + start + "\n" + content + "\n" + end + after


def render():
    snapshot = read(REPORTS / "public.json")
    rows = metric_rows(snapshot)
    sources = read(REPORTS / "context/training-sources.json")
    training_data.validate(sources)
    guide = ROOT / "docs/training-data.md"
    training = guide.read_text(encoding="utf-8")
    for key, mix in sources["mixes"].items():
        counts = table(["Dataset", "Documents", "Characters", "UTF-8 bytes", "Character share"],
                       training_data.table_rows(mix["sources"]))
        training = replace_section(training, training_data.section(key), counts)
    metrics = json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    template = template.replace("__DEFAULT__", DEFAULT).replace("__COUNT__", str(len(rows)))
    page = template.replace("__DATA__", metrics.replace("<", r"\u003c"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    parallel = read(REPORTS / "parallel/summary.json")
    for section, content in readme_tables(rows, parallel, snapshot["corpus"]).items():
        readme = replace_section(readme, section, content)
    card = ROOT / "deployment/huggingface/model-card.md"
    summary = romanian_summary(
        rows, parallel,
        parallel_url="https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md",
    )
    hub_readme = replace_section(card.read_text(encoding="utf-8"), "romanian-summary", summary)
    components = table(["Component", "Training input", "New entries", "Running total"],
                       training_data.vocabulary_rows(), left=2)
    readme = replace_section(readme, "vocabulary-components", components)
    hub_readme = replace_section(hub_readme, "vocabulary-components", components)
    training = replace_section(training, "vocabulary-components", components)
    context = read(REPORTS / "efficiency/statistics.json")["context"]
    readme = replace_section(readme, "context-results", efficiency_report.context_table(table, context, compact=True))
    directory = REPORTS / "linguistic"
    data = {k: read(directory / f"{k}.json") for k in linguistic_report.PAGES}
    return {**linguistic_report.pages(directory, data),
            **efficiency_report.outputs(table),
            **parallel_report.outputs(parallel, REPORTS / "parallel", table),
            guide: training, REPORTS / "figures/training-mix.svg": training_data.chart(sources["mixes"]),
            ROOT / "docs/model-index.md": model_index(rows),
            ROOT / "README.md": readme, card: hub_readme,
            REPORTS / "metrics.json": metrics, REPORTS / "index.html": page,
            REPORTS / "comparison.md": extended(rows, snapshot["models"]), REPORTS / "experiments.md": experiments(),
            **{REPORTS / "figures" / (name+".svg"): svg for name, svg in figures(rows).items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale reports without overwriting them")
    args = parser.parse_args()
    for path, text in render().items():
        content = (text.rstrip() + "\n").encode()
        if args.check:
            if content != path.read_bytes():
                raise ValueError(f"{path.name} is out of date")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()

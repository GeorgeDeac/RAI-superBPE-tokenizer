"""Build the GitHub tables, plots and offline explorer from the checked-in evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai_superbpe import B96, DEFAULT, EXTERNAL, available, display_name
from rai_superbpe.names import COVERAGE, RELEASE, initialization, label_for
from .common import ROOT, read, report_name
from .figures import bars, encoding_speed, quality, segments, BLUE, PINE, PLUM, MUTED
from . import efficiency_report, linguistic_report, parallel_report, training_data
from .parallel_inputs import REFS
from .parallel_stats import PARENT, RAI128, label
from .xcomparison import DEST, with_aliases
from .xvariants import X_KEYS, coverage_key
from .public import DOMAINS, EXTRA, PATCH, paired

REPORTS = ROOT / "reports"
FROZEN = RELEASE
A = "quota-both-A"
C = "quota-both-C"
SHORT = [*X_KEYS, A, B96, *COVERAGE, C, "quota-both", "ro70-both", "bpe-128k-ro70", FROZEN,
         "bpe-64k-ro70", "neurograf-80k", "rai-300m-bpe-32k",
         "eurollm-9b", "gemma-3-4b-pt", "llama-3-8b", "qwen3-152k",
         "mistral-tekken-131k", "salamandra-2b-256k"]


COMPARISON = (
    f"The package loads **{display_name(DEFAULT)}** by default. "
    "One model position holds a token ID in the flat models or four fields in [SuperBPE+ X](../README.md#what-x-costs-in-training-and-inference). "
    f"The released RAI reference is **{display_name(RELEASE)}**. "
    "[Architecture](../README.md#how-superbpe-works) · [Tokenizer files](../docs/model-index.md)"
)


def table(header, rows, *, left=1):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [
        header, ["---"] * left + ["---:"] * (len(header) - left), *rows])


def matched_proxy():
    flat = read(REPORTS / "experiment/proxy.json")
    x = read(DEST / "proxy.json")
    if (flat["inputs"] != x["inputs"] or x["pool"] != "public_web"
            or set(x["models"]) != set(X_KEYS) or len(flat["models"]) != 22):
        raise ValueError("Mismatched language-model evaluation")
    coverage = read(REPORTS / "coverage/proxy.json")
    if coverage["inputs"] != flat["inputs"] or coverage["pool"] != x["pool"]:
        raise ValueError("Coverage controls use different windows")
    additions = {k: coverage["models"][k] for key in COVERAGE for k in (key, key+"-composed")}
    return {**flat["models"], **additions, **x["models"]}


def metric_rows(snapshot):
    g2, ud, cpu = [read(REPORTS / (s + ".json"))["models"] for s in (
        "linguistic/g2", "linguistic/syntax", "structured/throughput")]
    experiments = read(REPORTS / "experiment/summary.json")
    questions = read(REPORTS / "rai108.json")["models"]
    rows, models = {}, snapshot["models"].copy()
    expected = set(available()) | set(EXTRA) | set(EXTERNAL) | {PATCH}
    if (not expected == set(models) == set(g2) == set(ud) == set(questions)
            or (expected | set(X_KEYS)) != set(cpu)):
        raise ValueError("Inconsistent tokenizer rosters")
    structured = read(DEST / "public.json")
    coverage = read(DEST / "coverage.json")["models"]
    if structured["corpus"] != snapshot["corpus"] or set(with_aliases(structured)) != set(X_KEYS):
        raise ValueError("Mismatched X document counts")
    for key, row in with_aliases(structured).items():
        source = coverage[coverage_key(key)]
        for domain, result in row["domains"].items():
            if (source["domains"][domain]["ids_sha256"] != result["ids_sha256"]
                    or sum(result["counts"]) != source["domains"][domain]["positions"]):
                raise ValueError(f"{key} encoding differs on {domain}")
        models[key], g2[key], ud[key] = row, source["g2"], source["syntax"]
        questions[key] = {d: {"tokens": source["domains"][d]["positions"]}
                          for d in ("rai108", "rai108_plain")}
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
            group=(r["kind"] if r["kind"] in ("SuperBPE", "SuperBPE+ X") else "Historical" if name in EXTRA else
                   "External" if name in EXTERNAL or name == PATCH else "RAI BPE"),
            vocab=r["vocab"], active=r["active"], distinct=r.get("distinct_tuples", r["active"]), tokens=r["tokens"], failures=r["failures"],
            **{d: r["domains"][d]["tokens"] for d in DOMAINS},
            collapsed=r["collapsed"], fertility=r["tokens"]/words, cr=chars/r["tokens"], bpt=nbytes/r["tokens"],
            window=256*words/r["tokens"], triples=r["triples"],
            g2=g["overall"]["tok_per_word"], stripped=g["overall"]["strip_diac_inflation_pct"],
            rai108=questions[name]["rai108"]["tokens"], plain108=questions[name]["rai108_plain"]["tokens"],
            cedilla=g["cedilla_exact_id_match_pct"], clitics=g["in_sentence"]["clitics_tok_per_form"],
            inflections=g["in_sentence"]["inflection_tok_per_form"], syntax=u["tokens"],
            p99=u["overall"]["p99"], encode=c["encode_MBps"], decode=c["decode_MBps"],
            vs_release=100*(1-r["tokens"]/models[FROZEN]["tokens"]),
            default_vs_row=paired(models[DEFAULT], r), learned_vs_row=paired(models["x-learned"], r))
    return rows


def leaderboard(rows, names):
    data = []
    for name in names:
        d = rows[name]
        label = d["label"]
        if name in (DEFAULT, A, "x-learned"):
            label = f"**{label}**"
        data.append([label, f"{d['vocab']:,}", f"{d['tokens']:,}", f"{d['fertility']:.3f}",
                     f"{d['cr']:.3f}", f"{d['bpt']:.2f}", f"{d['window']:.1f}", f"{d['g2']:.3f}", d["p99"],
                     f"{d['vs_release']:+.2f}%", d["failures"]])
    return table(["Tokenizer", "Base vocab", "Positions ↓", "Pos/word ↓", "Chars/pos ↑", "Bytes/pos ↑", "W256 ↑",
                  "G2 ↓", "P99 ↓", "Saved", "Lossy docs"], data)


def savings(rows, field):
    return table(["Reference tokenizer", "Saved", "95% interval", "Shorter", "Tie", "Longer"],
                 [[display_name(k), f"{p['savings_pct']:+.2f}%", " to ".join(f"{n:+.2f}%" for n in p["ci95"]),
                   p["shorter"], p["same"], p["longer"]]
                  for k, p in ((n, v[field]) for n, v in rows.items())])


def extended(rows):
    models = read(REPORTS / "public.json")["models"]
    changes = {k: paired(models[k], models[B96]) for k in COVERAGE}
    contents = ["# Matched Romanian evaluation", COMPARISON,
                """Every row uses the same documents, spacing and RAI normalization. One position holds a token ID or, for X, a base ID plus ending, shape and punctuation. Base vocabulary excludes those three extra fields. X adaptive and parallel share segmentation and CPU measurements. W256 estimates words per 256 positions. P99 measures dependency distance in positions on Romanian RRT. G2 is positions per word across 704 words. Saved compares positions with the released BPE reference. A lossy document failed exact decoding against its normalized input.""",
                leaderboard(rows, rows),
                "## Coverage variants of SuperBPE B",
                ("Reuse replaces selected pairs of partial UTF-8 tokens with two complete tokens from the existing vocabulary. "
                 "Unicode adds 512 IDs for complete UTF-8 sequences. The token counts below show changes from the 96k B fit. "
                 "Negative values mean fewer tokens. The last two columns count documents whose original text took "
                 "fewer or more tokens than B."),
                table(["Tokenizer", "Vocab", "Wiki", "Books", "Legal", "Total", "Collapsed", "Shorter", "Longer"], [
                    [display_name(k), f'{rows[k]["vocab"]:,}',
                     *(f'{rows[k][field] - rows[B96][field]:,}' for field in (*DOMAINS, "tokens", "collapsed")),
                     changes[k]["shorter"], changes[k]["longer"]] for k in COVERAGE]),
                ("Reuse matched B’s length on every document, but its [ordered ID digests](public.json) differ "
                 "from B’s in all three domains. Equal lengths do not imply identical token sequences."),
                "## Layout sensitivity and coverage",
                """Collapsed replaces every run of at least two spaces, tabs or nonbreaking spaces by one ASCII space. Active counts distinct base IDs. Distinct also includes modifiers for X. Triples counts standalone ASCII strings `000`–`999` encoded in one position.""",
                table(["Tokenizer", "Wiki", "Books", "Legal", "Collapsed", "Active", "Distinct", "Triples", "UD positions"],
                      [[display_name(k), *[f"{v[t]:,}" for t in (*DOMAINS, "collapsed", "active", "distinct", "triples", "syntax")]]
                       for k, v in rows.items()]),
                "## RAI108 and Romanian spelling",
                """The first two columns compare 108 passage and question pairs before and after removing diacritics. G2 stripped shows the percent change on a different 24-paragraph sample. Cedilla gives exact ID agreement for the G2 legacy spellings. [RAI108 counts](rai108.json) · [G2 details](linguistic/g2.md#spelling)""",
                table(["Tokenizer", "RAI108", "Stripped", "G2 stripped", "Cedilla", "Clitics", "Inflections"],
                      [[display_name(k), v["rai108"], v["plain108"], f"{v['stripped']:+.2f}%", f"{v['cedilla']:.1f}%",
                        f"{v['clitics']:.2f}", f"{v['inflections']:.2f}"] for k, v in rows.items()]),
                "## Paired savings for SuperBPE+ X learned",
                """Savings equal `100 × (1 − candidate positions / reference positions)`. Positive values mean the candidate used fewer positions. Intervals resample 3,126 paired documents with replacement 1,000 times using NumPy seed 42. Each row partitions the documents by the candidate’s length relative to that reference. These intervals describe document variation only.""",
                savings(rows, "learned_vs_row"),
                "## Paired savings for the default SuperBPE B Unicode",
                savings(rows, "default_vs_row"),
                "## CPU throughput",
                """Decimal MB/s of original UTF-8 input. Warm-up followed by five repetitions in each direction on one mixed batch. Each method uses a fresh tokenizer instance per configuration. Timing excludes loading and includes materializing all outputs. Serialization, model inference and concurrency are outside this comparison. Rows with round-trip failures may spend less time decoding. See [measurements](structured/throughput.json) and [protocol](../docs/evaluation.md).""",
                table(["Tokenizer", "Backend", "Encode MB/s ↑", "Decode MB/s ↑", "Lossy sample docs"],
                      [[display_name(k), v["backend"], f"{v['encode_MBps']:.2f}", f"{v['decode_MBps']:.2f}",
                        v["roundtrip_failures"]] for k, v in sorted(
                            read(DEST/"throughput.json")["models"].items(), key=lambda p:-p[1]["encode_MBps"])]),
                "[G2 and UD breakdown](linguistic/README.md) · [Flat counts](public.json) · [X counts](structured/public.json) · [X probes](structured/coverage.json) · [All joined metrics](metrics.json)"]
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
    if key in (DEFAULT, "x-learned"):
        title = f"**{title}**"
    return title + (" †" if failures else "")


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
    chars = sum(d["chars"] for d in corpus.values())
    words = sum(d["words"] for d in corpus.values())
    highlights = {*X_KEYS, A, B96, *COVERAGE, C, "ro70-both-A", "ro70-both-B", "ro70-both-C",
                  PARENT, RAI128, RELEASE, "bpe-64k-ro70", "neurograf-80k",
                  "rai-300m-bpe-32k", "o200k", "gemma4", "eurollm-9b", "mistral-tekken-131k",
                  "deepseek", "llama-3-8b", "qwen3-152k"}
    header = ["Rank", "Tokenizer", "Positions ↓", "Positions / word ↓", "Chars / position ↑", "vs RAI 96k"]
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
        "highlights": table(header, [row for key, row in documents.items() if key in highlights], left=2),
        "documents": table(header, list(documents.values()), left=2),
        "translations": table(["Rank", "Tokenizer", "FLORES RO ↓", "FLORES EN", "WMT16 RO", "WMT16 EN"],
                              translations, left=2),
    }


def loss_table(proxy):
    header = ["Tokenizer", "Embeddings", "Seed 42", "Seed 73", "Mean BPB ↓",
              "Stripped", "Δ vs released", "Training positions"]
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


def experiments(rows):
    stats = read(REPORTS/"experiment/summary.json")
    proxy = matched_proxy()
    matrix = []
    for k, v in stats.items():
        name = k.removesuffix("-BPE")
        matrix.append([display_name(name)] + [f"{v['domains'][d]:,}" if d in v["domains"] else "—"
                                         for d in ("public", "web", "en", "code", "maths", "rai108", "rai108_plain")])
    coverage = read(DEST / "coverage.json")["models"]
    runtime = with_aliases(read(DEST / "runtime.json"))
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
    structured = with_aliases(read(DEST / "public.json"))
    bpe = read(REPORTS / "public.json")["models"][PARENT]
    matched = []
    for key in (DEFAULT, *X_KEYS):
        sample = runtime[key]
        speed, stream = sample["timing"], sample["stream"]
        if key == DEFAULT:
            reuse = coverage["B"]["prompts"]["extended"]["reused_pct"]
            domains = coverage["B"]["domains"]
            matrix.append([display_name(key), f"{rows[key]['tokens']:,}", *(f"{domains[d]['positions']:,}" for d in ("web", "en", "code", "maths", "rai108", "rai108_plain"))])
        else:
            rec = coverage[coverage_key(key)]
            counts = [rec["domains"][d]["positions"] for d in ("web", "en", "code", "maths", "rai108", "rai108_plain")]
            matrix.append([display_name(key), f"{rows[key]['tokens']:,}", *(f"{v:,}" for v in counts)])
            parent = paired(structured[key], bpe)
            effects.append([display_name(key), f"{parent['savings_pct']:.2f}%",
                            "–".join(f"{n:.2f}" for n in parent["ci95"]), parent["longer"], rows[key]["triples"],
                            rec["prompts"]["word"]["changed"], "—", "—"])
            reuse = rec["prompts"]["extended"]["reused_pct"]
        matched.append([display_name(key), *(f"{speed['encode_MBps'][m]:.2f}" for m in ("portable", "current")),
                        f"{speed['decode_MBps']['current']:.2f}", f"{stream['speedup']:.2f}×", f"{reuse:.3f}%"])
    parts = ["# SuperBPE experiment record", COMPARISON,
             """The archived experiment extends beyond the three public corpora. Each column gives pooled position counts. A position is one token ID or one four-field X tuple. Lower is shorter. X adaptive and parallel share an encoder. A dash means that the original run did not include that probe. Web and English use recovered split hashes. Code and maths match published sizes, with weaker overlap protection for the 70% Romanian mix. RAI108 pairs the passage and question, then repeats with accents stripped. Its token length is independent of task accuracy. The four single-rule controls did not undergo the full experiment.""",
             table(["Tokenizer", "Public", "Web", "English", "Code", "Maths", "RAI108", "Stripped"], matrix),
             "## What stage two changes",
             """Savings compare each configuration against its own 96k BPE. X starts from B Unicode, so the X rows include both stages and the structured extension. The last two columns describe flat merges only. [X field usage and savings over B](structured/mixed/README.md). Longer counts documents where the parent wins. The word probe appends text to 500 prompts. Tail counts learned entries observed at least once on public data. Phrase share is the fraction of gross second-stage replacements attributable to tokens containing letters on both sides of whitespace.""",
             table(["Tokenizer", "Saved", "95% interval (%)", "Longer", "Triples", "Changed / 500", "Tail used", "Phrase share"], effects),
             "## CPU and cache behavior",
             """The [matched sample](structured/runtime.json) compares B Unicode and X on the same 1.94 MB batch with six workers. The accelerated path uses Cython for B and Python for X packing. Decode uses that path. Append measures the speedup for extending 512 prompts by 80 characters. Reuse measures unchanged positions on 14,633 continuations. Adaptive and parallel share CPU work. [All 62 on 90 documents](comparison.md#cpu-throughput).""",
             table(["Tokenizer", "Portable MB/s", "Accelerated MB/s", "Decode MB/s", "Append", "Reuse"], matched),
             "### Earlier flat implementation study",
             """Same-run encoding and direct decoding in MB/s. The original implementation retains offsets. Portable and compiled paths request IDs only. Normalized skips text normalization. Append compares a batch of 512 cached prompts against full re-encoding. Reuse comes from a distinct 14,633-word-continuation test. These are CPU operations.""",
             table(["Tokenizer", "Original", "Portable", "Compiled", "Normalized", "Decode", "Append", "Reuse"], timing),
             "## Language-model screen",
             """The chart ranks 30 configurations by mean bits per UTF-8 byte (BPB). Lower is better. Both seeds saw the same 4,096 FineWeb-2 windows and 256 updates. [Sources and shared documents](../docs/training-data.md#what-trained-the-small-language-models). Four rows use BPE, fourteen use SuperBPE and eight repeat SuperBPE with composed initial embeddings. The four X models add 17,442 parameters over B Unicode and score all four fields jointly. Training positions and padding vary. See the [matched protocol](../docs/benchmarks.md#equal-byte-language-model-proxy). The separate [mixed-domain trials](structured/mixed/README.md) use different windows and budgets.""",
             "![Two seeds per BPE, SuperBPE and SuperBPE+ X configuration](figures/quality.svg)",
             loss_table(proxy),
             """[Detailed scores](experiment/summary.json) · [Paired comparisons](experiment/paired.json) · [Timing](experiment/runtime.json) · [GPU trials](experiment/cuda.json) · [Projections](experiment/projection.json) · [44 flat runs](experiment/proxy.json) · [Coverage runs](coverage/proxy.json) · [8 X runs](structured/proxy.json) · [Reproduction](../docs/benchmarks.md)"""]
    return "\n\n".join(parts)


def figures(rows):
    focused = sorted(SHORT, key=lambda n: rows[n]["tokens"])
    runtime = with_aliases(read(DEST / "runtime.json"))
    def bar_group(names, key):
        return [(label_for(n), rows[n][key], PLUM if n in X_KEYS else PINE if rows[n]["group"] == "SuperBPE" else
                 BLUE if rows[n]["group"] == "RAI BPE" else MUTED) for n in names]
    return {
        "segmentation": segments(),
        "public": bars("Romanian text at its original spacing",
                       "3,126 complete documents · 1,601,151 whitespace words · selected configurations",
                       bar_group(focused, "tokens"), ",", "Positions ↓"),
        "layout": bars("After collapsing repeated horizontal spaces",
                       "Same 3,126 documents · runs of spaces, tabs and NBSP reduced to one space",
                       bar_group(sorted(focused, key=lambda n: rows[n]["collapsed"]), "collapsed"),
                       ",", "Positions ↓"),
        "g2": bars("G2 · four Romanian registers", "24 paragraphs · 704 words · content only",
                   bar_group(sorted([*focused, "ro70-both-A"], key=lambda n: rows[n]["g2"]), "g2"),
                   ".3f", "Positions / word ↓"),
        "ud": bars("Romanian RRT · syntactic distance",
                   "99th percentile of dependency distances · a proxy for local coverage",
                   bar_group(sorted([*focused, "ro70-both-A"], key=lambda n: rows[n]["p99"]), "p99"), ".0f", "Positions ↓"),
        "runtime": encoding_speed(runtime),
        "quality": quality(matched_proxy()),
    }


def model_index(rows):
    proxy = matched_proxy()
    return "\n\n".join([
        "# Tokenizer names and stable IDs",
        "Use the ID column for commands, artifact paths and saved JSON keys. "
        "The 27 package entries load with `load(id)`. Load the X configurations from this checkout with `benchmarks.xvariants.load_x(id)`. Historical controls live in `data/controls`. "
        "See [sources](../THIRD_PARTY.md) for external references. Both Neurograf variants use one file.",
        "The BPE reference and the SuperBPE default are different tokenizers. "
        f"**{display_name(RELEASE)}** is the reference for savings. "
        f"**{display_name(DEFAULT)}** loads by default. "
        f"Use **{display_name('quota-both')}** to compare the default with its own single-stage parent.",
        table(["Tokenizer", "Stable ID", "Source"], [
            [v["label"], f"`{k}`", "Package" if k in available() else v["group"]]
            for k, v in rows.items()
        ]),
        "## Additional paired references",
        "These nine references expand the 62-row document study to [71 bilingual configurations](../reports/parallel/README.md). "
        "Use these IDs with `python -m benchmarks.parallel --models`. "
        "See the [source lock](../data/parallel.json) for exact revisions.",
        table(["Tokenizer", "Stable ID"], [[v["name"], f"`{k}`"] for k, v in REFS.items()]),
        "## Language-model run keys",
        "[The loss chart](../reports/experiments.md#language-model-screen) separates the tokenizer from the embedding initialization. "
        "Each run key has two seeds, 42 and 73. The archive adds `-BPE` to parent IDs and `-composed` "
        "to eight runs that change the embedding initialization. X uses separate base and modifier embeddings. Use the plain tokenizer ID for encoding. "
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
    context = read(REPORTS / "efficiency/statistics.json")["context"]
    readme = replace_section(readme, "context-results", efficiency_report.context_table(table, context, compact=True))
    directory = REPORTS / "linguistic"
    data = {k: read(directory / f"{k}.json") for k in linguistic_report.PAGES}
    return {**linguistic_report.pages(directory, data),
            **efficiency_report.outputs(table),
            **parallel_report.outputs(parallel, REPORTS / "parallel", table),
            guide: training, REPORTS / "figures/training-mix.svg": training_data.chart(sources["mixes"]),
            ROOT / "docs/model-index.md": model_index(rows),
            ROOT / "README.md": readme, REPORTS / "metrics.json": metrics, REPORTS / "index.html": page,
            REPORTS / "comparison.md": extended(rows), REPORTS / "experiments.md": experiments(rows),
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

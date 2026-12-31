# Reproduce the comparisons

Use the repository root. The installed package alone includes the model catalog. All evaluation inputs, comparison code and reports below live in the source checkout. The commands write fresh runs under `out/` unless you choose another path.

## Offline path

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.public --check
python -m benchmarks.xcomparison --check
python -m benchmarks.xlinguistic --check
python -m benchmarks.linguistic --check
python -m benchmarks.supplement --check
python -m benchmarks.throughput
python -m benchmarks.parallel_stats --check
python -m benchmarks.report --check
python -m experiments.plus.xreport --check
```

The first evaluation scores **44 local flat configurations**, including the 19 [historical controls](../data/controls/README.md). Use `--models ro70-baseline quota-both-B` to compare **BPE 96k (released) · 70% Romanian · standard** with **SuperBPE B · 65% Romanian · digits + hyphens**. The [model index](model-index.md) maps figure labels to command arguments. The X commands replay three distinct encodings for four configurations on the same documents and language probes. The parallel model shares the adaptive encoder. The linguistic command accepts primary package names for its subset mode. The supplement covers RAI108. The throughput command repeats the protocol and records new timings. Only deterministic outputs are checked for equality. The report command verifies the generated README tables, model index, comparison and experiment reports, five linguistic pages, [training data tables](training-data.md), [paired-corpus reports](parallel.md), twelve SVGs, both offline HTML tools and joined metrics against the complete saved evidence. The X report command checks the two mixed-study figures, tables and README excerpt. Omit `--check` on the two report commands to regenerate them.

For a new tokenizer from [training](training.md), run the following. New fits should use independent training data. The first command also scores the release and the package default and saves the document counts and confidence intervals. The second compares the bundled B and X encoders directly, checking the counts and ordered encodings against their archives.

```sh
python -m benchmarks.public --path out/super --output out/my-fit.json
python -m benchmarks.public --models quota-both-B x-fixed x-learned x-adaptive x-parallel --check
```

## Replaying the 69 bilingual configurations

The [parallel guide](parallel.md) covers FLORES-200, WMT16, the document spacing control and the matched vocabulary experiment. The [Romanian leaderboard](../README.md#romanian-leaderboard) ranks all 69 configurations by the original position totals in the [spacing study](../reports/parallel/README.md#repeated-spaces-in-romanian-documents). The report generator checks 56 flat and four X totals against public document measurements and uses the same word count across all 69. The statistics command above rebuilds the estimates using archived lengths. Re-encoding translations requires external corpora. The nine extra references have no entries in the 60-row speed and syntax reports or the 26-row loss chart.

## Replaying all 60 configurations on the public documents

The [external lock](../src/rai_superbpe/external.json) has 11 tokenizer JSONs. Obtain the files you have rights to use at the listed revisions. Set up `external/<key>/tokenizer.json`. **Neurograf 80k · Romanian normalization** uses the same file as **Neurograf 80k · original**. Each external file must match its SHA-256 digest. The repository excludes those files from Git.

```sh
python -m benchmarks.public --external-dir external --check
python -m benchmarks.linguistic --external-dir external --check
python -m benchmarks.supplement --external-dir external --check
python -m benchmarks.throughput --external-dir external
```

Use `--models` with `benchmarks.public` to score individual external files. The external references here use the Tokenizers JSON export. Other libraries, templates and native model implementations may split differently. Reference files are never imported as executable code.

## Evidence and definitions

See [what was held out](training-data.md#what-was-held-out) for the source snapshots, overlap tests and differences between the three fitting samples.

| Public corpus | Documents | Whitespace words | UTF-8 bytes |
|---|---:|---:|---:|
| Wikipedia | 2,759 | 758,588 | 5,254,853 |
| Books | 235 | 340,450 | 2,163,009 |
| Legal | 132 | 502,113 | 4,252,553 |
| Total | 3,126 | 1,601,151 | 11,670,415 |

- **Inputs.** Read the `text` field from [RAI’s original JSONL files](../data/public/manifest.json) in line order. Apply NFC and Romanian cedilla substitution. Preserve punctuation, case, line breaks and runs of whitespace. Each document is encoded separately without automatic special tokens or chat templates. Literal marker strings are content.
- **Fertility.** Pooled position count divided by the sum of Python `len(text.split())` across documents. Bytes per position divides the normalized UTF-8 byte total by all positions. One flat ID or a complete X tuple occupies one position. The X base table has 96,000 entries. The extra 20 ending, 6 shape and 8 punctuation classes have separate parameters. Estimated words per W256 divide 256 by fertility. Neither ratio estimates model quality. Ratios depend on whitespace conventions and domain weights.
- **Integrity.** Decode the complete sequence with special tokens retained and compare to the normalized document. Each ordered domain digest hashes a little-endian uint32 length followed by that document's little-endian uint32 IDs for every record. [Public JSON](../reports/public.json) retains all 175,056 document lengths. [X counts](../reports/structured/public.json) store three additional sets of lengths and one alias. For X the digest uses a position count and four little-endian uint32 values per position in base, ending, shape and mark order. Compression of lossy outputs is flagged.
- **Sensitivity.** The collapsed view replaces each run of at least two spaces, tabs or nonbreaking spaces with one space. Newlines remain. Compare [original](../reports/figures/public.svg) and [collapsed](../reports/figures/layout.svg). This control matters because legal layouts can dominate long-document totals.
- **Paired comparison.** Savings equal 100 × (1 − candidate positions / reference positions). Resample paired document indices with replacement, sum their counts in each arm, recompute the ratio and report the 2.5th and 97.5th percentiles over 1,000 draws. The [comparison table](../reports/comparison.md) uses NumPy seed 42 in wiki, books, legal order. The [curated gate](linguistic.md) preserves the separate upstream ordering, Python random generator and seed. Intervals describe document sampling variation. They exclude training variation and model selection effects.
- **Romanian behavior.** [G2](../reports/linguistic/g2.md) uses 24 paragraphs across four domains, context-sensitive morphology and paired spelling probes. [RRT](../reports/linguistic/syntax.md) measures the token distance between syntactic dependents and heads. Neither a short arc nor a single-token number establishes reasoning ability. RAI108 uses passage, one newline and question. Its stripped counterpart removes Romanian diacritics before tokenization. Answers never enter the length comparison.
- **CPU.** The [60-row timing](../reports/structured/throughput.json) uses the first whole documents reaching 100,000 bytes per domain, totalling 309,695 bytes across 90 records. The test uses one mixed batch and one warm-up, followed by five timed encode/decode pairs with a fixed model shuffle. Decimal MB/s uses source bytes and median elapsed time. The machine was a Ryzen 9 3900X on Windows, Python 3.12.8 with six Rayon workers. SuperBPE used the Cython build. X adds Python packing and decoding. The [earlier 56 timings](../reports/throughput.json) are retained for provenance. Measurements can reflect background load. Record your own before deployment. The older [eight-set timings](../reports/experiment/runtime.json) used a different input and control implementation.

The [extended throughput and append results](../reports/structured/runtime.json) use a different input. With the optional Cython extension built and `RAYON_NUM_THREADS=6`, run `python -m benchmarks.xcomparison --extra heldout` to replay them. Supply the [extra domain files](x-eval.md). The runner verifies the input digests before timing. The 512-prompt speedup is the median full-pass time divided by the median append time for the same encoder. The [portable whole-corpus rates](../reports/x2/README.md#cpu-encoding-and-decoding) use 11.67 MB and three repetitions.

The public sample has informed repeated development decisions. The historical fits used different filtering and holdouts. External pretraining overlap is unknown. For a final pretraining decision use a new source- and date-separated set, score all models on the same bytes, and repeat training with several seeds. The results here support a compression comparison on the named samples.

## Extended experiments

The [archived records](../reports/experiments.md) include all four parent BPEs, three stage budgets per parent, and separate digit and hyphen ablations. The earlier archives use a `-BPE` suffix for the four parents. Select a configuration folder in [experiment](../reports/experiment/) and use `0` for BPE 96k, `64000` for SuperBPE A, `80000` for SuperBPE B or `88000` for SuperBPE C. The four `gate.json` files also include web and English diagnostics. The offline gate checks the public portion only.

If the original supplemental data is available, the command below additionally verifies the **16** matrix rows against the archived per-document vectors. The optional JSONL directory must contain `web.jsonl`, `en.jsonl`, `code.jsonl` and `maths.jsonl`. The optional cleaned Wikipedia file contains one JSON string per article, in original extraction order. The sample takes the first 1,000 articles after a seed-42 shuffle. Omit either argument if that data is unavailable.

```sh
python -m benchmarks.supplement --check --extra-domains heldout --lab-wiki clean.jsonl
```

[Runtime and neural benchmarks](benchmarks.md) cover CPU, cached appends, a small model with fresh and composed embeddings, and output-head costs. The archived training runs retain metrics, learning curves and checkpoint hashes. Model binaries and generated completion text are excluded. [Historical studies](../reports/context/README.md) keep different evaluation protocols and units separate.

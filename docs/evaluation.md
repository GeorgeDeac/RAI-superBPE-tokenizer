# Reproduce the comparisons

Start with the [benchmark and test index](benchmark-index.md) to select a study. The [experiment guide](experiments.md) covers incremental runs against saved comparisons, including how to test a new checkpoint without rerunning the whole field.

Use the repository root. The installed package alone includes the model catalog. All evaluation inputs, comparison code and reports below live in the source checkout. The commands write fresh runs under `out/` unless you choose another path.

## Offline path

```sh
python -m pip install -e ".[test,analysis]"
python -m pytest -q
python -m benchmarks.public --check
python -m benchmarks.linguistic --check
python -m benchmarks.supplement --check
python -m benchmarks.throughput
python -m benchmarks.parallel_stats --check
python -m benchmarks.efficiency_stats --check
python -m benchmarks.report --check
```

The first evaluation scores **47 local configurations** from the 28 bundled tokenizers and 19 [historical controls](../data/controls/README.md). Use `--models ro70-baseline quota-both-B-unicode-regional` to compare **BPE 96k (released) · 70% Romanian · standard** with **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens**. Add `quota-both-B-unicode` for the previous default. The [model index](model-index.md) maps figure labels to command arguments.

The linguistic command accepts package names for its subset mode. The supplement covers RAI108. The throughput command repeats the protocol and records new timings. Only deterministic outputs are checked for equality. The report command verifies the generated README tables, model index, comparison and experiment reports, linguistic pages, [training data tables](training-data.md), [paired-corpus reports](parallel.md), figures, offline HTML tools and joined metrics against the complete saved evidence. Omit its `--check` to rebuild those files.

For a new tokenizer from [training](training.md), run the following. New fits should use independent training data. The command also scores the release and the package default and saves the document counts and confidence intervals.

```sh
python -m benchmarks.public --path out/super --output out/my-fit.json
```

## Comparing tokenizers by task

The [leaderboard guide](../reports/leaderboards/README.md) lists which tokenizers share a workload, where the original RAI observations are verified and how to rerun each comparison. The [68-tokenizer sensitivity ranking](../reports/leaderboards/rewrites.md) reports paired family intervals and a second ranking without the 45 legacy-spelling controls. The wider ranks are descriptive. The original significance tests retain their predefined comparisons.

| To investigate | Comparison | What the figure measures |
|---|---|---|
| Wording changes | [68 tokenizers](../reports/leaderboards/rewrites.md) | [Absolute and relative changes](../reports/leaderboards/rewrites.svg) · [Compression frontier](../reports/leaderboards/rewrites-frontier.svg) |
| Spelling, spacing and Unicode edits | [29 tokenizers](../reports/leaderboards/noise.md) | [Net growth](../reports/leaderboards/noise-curves.svg) · [Average increase](../reports/leaderboards/noise.svg) · [Fallback](../reports/leaderboards/noise-fallback.svg) |
| Romanian input conventions | [RAI108](../reports/leaderboards/rai108.md) · [Three digits](../reports/leaderboards/numbers.md) | [Stripped prompts](../reports/leaderboards/rai108.svg) · [Single-token numbers](../reports/leaderboards/numbers.svg) |
| Text type and writing system | [Domain and language results](../reports/leaderboards/domains.md) | [Four held-out domains](../reports/leaderboards/domains.svg) · [204 FLORES subsets](../reports/leaderboards/domains-languages.svg) |
| Technical vocabulary | [68 tokenizers](../reports/leaderboards/technical.md) | [Target terms and other technical text](../reports/leaderboards/technical.svg) |
| Prompt processing | [29 tokenizers](../reports/leaderboards/context.md) | [Four prompt lengths](../reports/leaderboards/context.svg) · [Prefix reuse and rollback](../reports/leaderboards/context-cache.svg) |
| CPU performance | [59 tokenizers](../reports/leaderboards/throughput.md) | [Encoding and decoding on the same 90 documents](../reports/leaderboards/throughput.svg) |

## Replaying the 68 bilingual configurations

The [parallel guide](parallel.md) covers FLORES-200, WMT16, the document spacing control and the matched vocabulary experiment. The [Romanian leaderboard](../README.md#romanian-leaderboard) ranks all 68 configurations by the original token totals in the [spacing study](../reports/parallel/README.md#repeated-spaces-in-romanian-documents). The report generator checks 59 totals against the public benchmark and uses the same word count across all 68. The statistics command above rebuilds the estimates using archived lengths. Re-encoding translations requires external corpora. The nine extra references have no entries in the 59-row speed and syntax comparisons.

The separate [FLORES+ study](flores-plus.md) reproduces the frozen 55-tokenizer comparison. Its extended roster of 58 adds SuperBPE B Reuse, SuperBPE B Unicode and SuperBPE B Unicode + regional.

<a id="replaying-all-58"></a>

## Replaying all 59

The full comparison adds 12 external configurations to the 28 bundled tokenizers and 19 historical controls. The [external lock](../src/rai_superbpe/external.json) lists 11 tokenizer JSONs because **Neurograf 80k · Romanian normalization** uses the same file as **Neurograf 80k · original**. Obtain the files you have rights to use at the listed revisions. Set up `external/<key>/tokenizer.json`. Each external file must match its SHA-256 digest. The repository and wheel exclude those files.

```sh
python -m benchmarks.public --external-dir external --check
python -m benchmarks.linguistic --external-dir external --check
python -m benchmarks.supplement --external-dir external --check
python -m benchmarks.throughput --external-dir external
```

Use `--models` with `benchmarks.public` to score individual external files. All rows use the Tokenizers JSON export. Other libraries, templates and native model implementations may split differently. Reference files are never imported as executable code.

## Evidence and definitions

See [what was held out](training-data.md#what-was-held-out) for the source snapshots, overlap tests and differences between the three fitting samples.

| Public corpus | Documents | Whitespace words | UTF-8 bytes |
|---|---:|---:|---:|
| Wikipedia | 2,759 | 758,588 | 5,254,853 |
| Books | 235 | 340,450 | 2,163,009 |
| Legal | 132 | 502,113 | 4,252,553 |
| Total | 3,126 | 1,601,151 | 11,670,415 |

- **Inputs.** Read the `text` field from [RAI’s original JSONL files](../data/public/manifest.json) in line order. Apply NFC and Romanian cedilla substitution. Preserve punctuation, case, line breaks and runs of whitespace. Each document is encoded separately without automatic special tokens or chat templates. Literal marker strings are content.
- **Fertility.** Pooled token count divided by the sum of Python `len(text.split())` across documents. Bytes per ID divides the normalized UTF-8 byte total by all IDs. Estimated words per W256 divide 256 by fertility. Neither ratio estimates model quality. Ratios depend on whitespace conventions and domain weights.
- **Integrity.** Decode the complete sequence with special tokens retained and compare to the normalized document. Each ordered domain digest hashes a little-endian uint32 length followed by that document's little-endian uint32 IDs for every record. [Public JSON](../reports/public.json) retains all 184,434 document lengths. Compression of lossy outputs is flagged.
- **Sensitivity.** The collapsed view replaces each run of at least two spaces, tabs or nonbreaking spaces with one space. Newlines remain. Compare [original](../reports/figures/public.svg) and [collapsed](../reports/figures/layout.svg). This control matters because legal layouts can dominate long-document totals.
- **Paired comparison.** Savings equal 100 × (1 − candidate tokens / reference tokens). Resample paired document indices with replacement, sum their counts in each arm, recompute the ratio and report the 2.5th and 97.5th percentiles over 1,000 draws. The [comparison table](../reports/comparison.md) uses NumPy seed 42 in wiki, books, legal order. The [curated gate](linguistic.md) preserves the separate upstream ordering, Python random generator and seed. Intervals describe document sampling variation. They exclude training variation and model selection effects.
- **Romanian behavior.** [G2](../reports/linguistic/g2.md) uses 24 paragraphs across four domains, context-sensitive morphology and paired spelling probes. [RRT](../reports/linguistic/syntax.md) measures the token distance between syntactic dependents and heads. Neither a short arc nor a single-token number establishes reasoning ability. RAI108 uses passage, one newline and question. Its stripped counterpart removes Romanian diacritics before tokenization. Answers never enter the length comparison.
- **CPU.** The [59-row timing](../reports/throughput.json) uses the first whole documents reaching 100,000 bytes per domain, totalling 309,695 bytes across 90 records. The test uses one mixed batch and one warm-up, followed by five timed encode/decode pairs with a fixed model shuffle. Decimal MB/s uses source bytes and median elapsed time. The machine was a Ryzen 9 3900X on Windows, Python 3.12.8 with six Rayon workers. SuperBPE used the Cython build. Measurements can reflect background load. Record your own before deployment. The separate [eight-domain run](../reports/default/runtime.json) and [streaming run](../reports/default/streaming.json) compare SuperBPE B Unicode + regional with its three predecessors. The [historical timing matrix](../reports/experiment/runtime.json) covers the original 96k fits.

The public sample has informed repeated development decisions. The historical fits used different filtering and holdouts. External pretraining overlap is unknown. For a final pretraining decision use a new source- and date-separated set, score all models on the same bytes, and repeat training with several seeds. The results here support a compression comparison on the named samples.

## Extended experiments

The [research suite](research.md) compares [token and byte premiums](premiums.md),
[vocabulary use](utilization.md), [Romanian word boundaries](morphology.md)
and [UTF-8 repair](repair.md). Its [joint tables](../reports/interactions/README.md)
follow the same 19 settings from token counts to decoder loss.
Use the [offline explorer](unicode-explorer.md) to inspect individual characters.

The [archived records](../reports/experiments.md) include all four parent BPEs, three stage budgets per parent, and separate digit and hyphen ablations. The earlier archives use a `-BPE` suffix for the four parents. Select a configuration folder in [experiment](../reports/experiment/) and use `0` for BPE 96k, `64000` for SuperBPE A, `80000` for SuperBPE B or `88000` for SuperBPE C. The four `gate.json` files also include web and English diagnostics. The offline gate checks the public portion only.

If the original supplemental data is available, the command below additionally verifies the **16** matrix rows against the archived per-document vectors. The optional JSONL directory must contain `web.jsonl`, `en.jsonl`, `code.jsonl` and `maths.jsonl`. The optional cleaned Wikipedia file contains one JSON string per article, in original extraction order. The sample takes the first 1,000 articles after a seed-42 shuffle. Omit either argument if that data is unavailable.

```sh
python -m benchmarks.supplement --check --extra-domains heldout --lab-wiki clean.jsonl
```

[Runtime and neural benchmarks](benchmarks.md) cover CPU, cached appends, a small model with fresh and composed embeddings, and output-head costs. The archived training runs retain metrics, learning curves and checkpoint hashes. Model binaries and generated completion text are excluded. [Historical studies](../reports/context/README.md) keep different evaluation protocols and units separate.

## Sensitivity to Romanian rewrites

The [sensitivity report](../reports/sensitivity/README.md) compares 24 tokenizers on pairs that should keep the same answer. Three tokenizers produced identical ID sequences, leaving 22 distinct results for the [statistical tests](../reports/sensitivity/README.md#statistical-methods). We separate average token growth from the magnitude of individual changes. See the [research on language variation](references.md#sensitivity-to-rewrites) and the [reproduction commands](../reports/sensitivity/README.md#reproduce) for the paired tests, merge traces, byte fallback curves and Rai-150M answer comparisons. These checks use bundled data. Only the [training pilot](../reports/sensitivity/pilot.md#reproduction) needs a separate local training split.

## Paired efficiency and continuation tests

The [study](../reports/efficiency/README.md) combines document-level length comparisons, a reanalysis of archived decoder runs and a separate generation test. The first check recomputes **8,090 signed-rank tests** from bundled inputs. These cover 4,556 public comparisons across 68 tokenizers, 3,192 G2 comparisons across 57 tokenizers and 342 within-tokenizer spelling comparisons. The G2 study combines the 54 original entries with the three profiles measured locally and [registered in PR #6](../reports/g2-bakeoff/README.md#registered-replay).

The check also recomputes Friedman statistics, including **114 omnibus spelling tests**, conditional Spearman permutation tests and paired bootstrap intervals. The second command regenerates the tables and figures in memory. Neither command needs model weights or network access.

```sh
python -m pip install -e ".[analysis]"
python -m benchmarks.efficiency_stats --check
python -m benchmarks.report --check
```

The Python 3.12 run used NumPy 2.6.0 and SciPy 1.18.1. [Ordered G2 counts](../reports/g2-bakeoff/paired-counts.json.gz) hold domain labels, character and shared word counts, token lengths for original, normalized, stripped and cedilla text, and partial-token counts for original and normalized text. The spelling tests compare the three forms derived from normalized text. [Public counts](../reports/parallel/spacing.json.gz) follow the document order in `data/public`. Each [pair record](../reports/efficiency/pairs.json.gz) uses first minus second. The fields `fewer` and `more` compare the named metric, so a higher CR means fewer tokens. Spelling pairs hold the tokenizer fixed. The [tables](../reports/efficiency/comparisons.md) orient the comparisons toward the candidate and always count sequence lengths.

### Regenerate from source

1. Follow the [G2 replay](../reports/g2-bakeoff/README.md#reproduce) in its own pinned environment. Compare the decompressed `out/g2/report/paired-counts.json.gz` with the archived counts. That replay uses existing tokenizers. It has no training step.
2. In the main environment, restore the pinned [translation archives](parallel.md) to `out/parallel-inputs` and the [supplemental web split](training-data.md#what-trained-the-small-language-models) to `heldout/web.jsonl`. Run the following to rebuild word, character, proxy and prompt counts. The script checks translation hashes, evaluation window order and archived target lengths. The web split is required only to replay these inputs.

```sh
python -m benchmarks.efficiency_inputs --extra-domains heldout --output out/denominators.json
```

3. For the separate generation run, install the model dependencies and fetch only the three pinned public files. The script verifies their hashes before inference. It uses the original BPE vocabulary and loads no remote model code. The archived run used PyTorch 2.8.0 with CUDA 12.6 and Transformers 5.27.1. On a CPU add `--device cpu` for float32. Accelerator, precision and library differences can change greedy outputs.

```sh
python -m pip install -e ".[lm]"
hf download rai-llm/rai-150m-base model.safetensors config.json tokenizer.json --revision 9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a --local-dir out/rai-150m-base
python -m benchmarks.rai_context --checkpoint out/rai-150m-base --output out/rai-context.json
```

Compare both outputs against [the archived inputs and scores](../reports/efficiency/). To rebuild the published study after a deliberate measurement change, use the matching `reports/efficiency/` output paths for those two files, then run `python -m benchmarks.efficiency_stats` and `python -m benchmarks.report`. Keep the same data locks and rerun the sensitivity check if the prompt set changes.

# Evaluate a tokenizer checkpoint

Use `rai-bench run` to evaluate one checkpoint against saved comparisons. Use `rai-bench replay` to repeat a published study with its original participants. The [benchmark and test index](benchmark-index.md) links each study to its evidence, input requirements and test modules.

Version 1.5.0 uses **SuperBPE B Unicode + regional** (98,304 IDs) for comparisons and validation. Its runner alias is `superBPE-regional`. The previous `superBPE-unicode` alias still loads **SuperBPE B Unicode** (96,512 IDs). Both work with `run` and `compare` without registration.

## Start with a local fit

From a source checkout with Python 3.11 or newer, train a [small SuperBPE tokenizer](training.md#train-and-load-a-small-model) or use your own directory. The CLI accepts the directory containing `manifest.json`, `stage1.json` and `rules.tsv`, or a BPE `tokenizer.json`. It records a local path without copying weights. Package IDs from the [model index](model-index.md) work without registration.

~~~sh
python -m pip install -e ".[analysis,test]"
rai-bench register newmix --path out/super --description "New training mixture"
rai-bench run newmix --preset smoke
rai-bench run newmix --preset quick
rai-bench run newmix --suite sensitivity context
rai-bench compare newmix --suite compression sensitivity
rai-bench status newmix
~~~

Use `python -m benchmarks.runner` in place of `rai-bench` if needed. The wheel alone omits the research datasets and drivers.

Open `out/bench/experiments/newmix/report/README.md`. Each suite has a table, JSON evidence and, where a reference field exists, a leaderboard and plot. The smoke sample has its own `smoke-report/` folder. Never use a toy fit or training examples as evidence of generalization.

## Compare boundary repair on the same fit

For a compatible 98,304-ID checkpoint, register two names for the same directory.
The [repair pass](repair.md) changes some ID sequences without changing vocabulary size.

~~~sh
rai-bench register ordinary --path out/regional --no-repair-boundaries
rai-bench register repaired --path out/regional --repair-boundaries
rai-bench run ordinary --suite compression integration
rai-bench run repaired --suite compression integration
rai-bench status repaired
~~~

Omit both flags to follow `repair_boundaries` in `tokenizer_config.json`.
Raw trainer folders default to ordinary encoding. Explicit flags pin the setting.
The runner keeps the two modes separate in the cache and preserves the selected
mode when exporting a Transformers tokenizer for the integration check.

## Choose a preset

| Preset | What runs | Additional requirements |
|---|---|---|
| `smoke` | Small public sample and short CPU workload | None beyond the install above |
| `quick` | Full `compression`, `linguistic` and `runtime` | Checkout data |
| `standard` | Quick plus `fallback`, `sensitivity`, `context` and `integration` | G2 corpus and `.[hf]` |
| `full` | Standard plus `parallel`, `multilingual`, `domains`, `quality` and `gpu` | Translation archives, held-out data, proxy training data, `.[lm]` and CUDA or an explicit timing archive |
| `release` | Full followed by validation across all 12 suites | Same as full. Promotion remains a separate command |

Leaving off both selectors runs `quick`. A suite list replaces the preset. Every measurement run refreshes the local report. `rai-bench run newmix --suite reports` refreshes just the report.

| Suite | Candidate measurements | Inputs outside the checkout |
|---|---|---|
| `compression` | 3,126 Romanian documents, fertility, normalized and collapsed spaces, paired savings intervals | None |
| `fallback` | G2 byte fragments, token counts, fertility, compression, diacritics and casing | `g2` corpus with manifest |
| `linguistic` | G2 probes, dependency distance, RAI108, numbers and technical vocabulary | None |
| `sensitivity` | 450 synthetic rewrites, 405 without legacy spellings, perturbation curves on 288 passages | None |
| `context` | Long prompts, rollback, branch changes and retokenization | None |
| `parallel` | Matched Romanian and English on FLORES-200, FLORES+ and WMT16 | `parallel` archives |
| `multilingual` | Pooled and per-subset results for 204 language and script subsets | `parallel/flores.tgz` |
| `domains` | Romanian web, English, code and mathematics | `heldout` |
| `runtime` | CPU encoding, decoding and SuperBPE streaming | None |
| `integration` | Local fast Transformers export and reload, IDs, offsets and decoding | Transformers. SuperBPE engine loaders run when installed |
| `quality` | Two fresh proxy training seeds, bits per byte, digit probes and paired loss differences on matching windows | `train`, `heldout/web.jsonl` and PyTorch. Requires compatible RAI control IDs |
| `gpu` | Synthetic training and decode throughput with candidate words-per-second projections | Live CUDA trials or `cuda` timing archive. Vocabulary must fit 98,304 padded rows |

Scores use the checkpoint’s Romanian normalization settings. Each ranking counts only references with that measure. For example, rewrite stability has 68 published entries and perturbations have 29. A new fit adds one entry. Equal scores share a rank. The arrows give the sorting direction. A lower rollback rate alone says little about total prompt cost. Check compression and prefill counts alongside it. Throughput varies with hardware, thread count and concurrent work.

**Paired tests.** The sensitivity report uses 90 rewrite families as blocks for signed and absolute changes. FLORES+ uses 281 articles for six rates. Friedman tests compare distinct score columns so a remeasured reference has no extra weight. Two-sided Wilcoxon tests compare the candidate with SuperBPE B Unicode + regional. The runner applies Bonferroni correction within each table separately for each test type. These focused comparisons have different correction families from the full published studies.

**Matched reference data.** The runner checks the [saved inputs](../reports/default/runner-inputs.json) against the [selection results](../reports/selection/counts.json). The 98,304-ID checkpoint is `append` in that study. Its `regional` arm has 97,024 IDs. CPU rates use the [90-document comparison](../reports/leaderboards/throughput.md). Streaming comparisons use 442 public prompts, and Transformers parity requires the same library version and sample.

The quality column uses matching windows and seeds with random embeddings. Its paired loss interval uses the released BPE 96k runs from the [original experiment](../reports/experiment/proxy.json). The [six-run regional replay](../reports/default/proxy.json) repeats the released control and tests both random and composed embeddings for SuperBPE B Unicode + regional. The [Rai-150M training study](scratch.md) uses a separate model and scores.

## Configure data once

Put optional settings in `out/bench/config.toml`. Relative paths in that file start at its directory. Set `--home` before the command to use another registry. Command-line `--input KEY=PATH` overrides use the current working directory and apply only to that invocation. Save overrides in the configuration to use them for later status checks and validation.

~~~toml
[inputs]
g2 = "../../../upstream/tokenizer-bakeoff/corpus"
parallel = "../parallel-inputs"
heldout = "../../../results/audit/recovery/eval"
train = "../../../results/audit/recovery/parts/ro.jsonl"
~~~

The [input index](benchmark-index.md#local-inputs) covers the original drivers too. A separate `bakeoff` root sets the default G2 corpus, FLORES+ harness and EuroLLM YAML. Use `g2_harness` for the separate pinned G2 checkout. Only point harness settings at trusted code.

~~~sh
rai-bench --input g2=../tokenizer-bakeoff/corpus run newmix --suite fallback
rai-bench --input cuda=reports/default/cuda.json run newmix --suite gpu --device cpu
rai-bench run newmix --preset full --dry-run
~~~

The second command projects speed from the [nine CUDA trials](../reports/default/cuda.json) used in the selection study. It performs no GPU timing. Other trial archives and live measurements produce their own projections. The runner shows reference word rates only when the trial hashes match. To keep the same trials for later comparisons and validation, set `cuda = "../../reports/default/cuda.json"` in the `[inputs]` section above.

A dry run checks cache keys, file availability and imports required for planning. It cannot certify GPU capacity or all optional integrations. Missing prerequisites produce a nonzero exit and leave other suites free to complete.

## Resume, check regressions and promote

~~~sh
rai-bench status
rai-bench history newmix
rai-bench run newmix --preset standard
rai-bench report --changed
rai-bench compare newmix superBPE-regional
rai-bench compare newmix superBPE-unicode --suite compression fallback
rai-bench validate newmix
~~~

- **Resume** by repeating the run. Each completed suite is saved independently. An interrupted suite restarts from its beginning. Add `--force` for new timings or another training run. `status --smoke` shows the separate small sample.
- **Trace a score** through its result JSON. Cache keys cover checkpoint contents including shared SuperBPE files, input and reference hashes, implementation files, normalization, versions and relevant device settings. History records the UTC time, checkpoint digest and result object. Keep each fit in its own directory to compare old and new mixtures.
- **Refresh outputs** after a reporting change with `report --changed`. It rebuilds from verified local objects and leaves identical files untouched. Stale or failed suites are excluded. Rerun those suites to restore their figures. An unchanged reference field requires no new encoding.
- **Compare** against the saved SuperBPE B Unicode + regional rows by omitting the second argument or using `superBPE-regional`. Use `superBPE-unicode` for the previous release or a second local name for a comparison with matching protocol hashes. Differences are candidate minus reference in the metric’s own units. Missing comparisons appear separately. Use `--suite` to require specific matches.
- **Validate** requires all standard suites, plus every other attempted full measurement to be current and successful. `--release` requires all 12. The default limits come from SuperBPE B Unicode + regional at [2,236,619 public tokens](../reports/comparison.md) and [0.02197735% mean G2 byte fallback](../reports/g2-bakeoff/summary.csv). Comparing with the previous release leaves these limits unchanged. A team can choose explicit nonnegative tolerances with `--max-token-increase` in percent and `--max-fallback-increase` in percentage points. Integrity failures cannot be waived.
- **Promote** with `rai-bench promote newmix` after reviewing the data. It repeats validation and writes a candidate scorecard, plots and an index under `reports/candidates/` plus comparison tables in the main README and [Hub card source](../deployment/huggingface/model-card.md). Use `--release` for the stricter check. The experiment name becomes public. Review `git diff` and the new files before committing. The command leaves the release tokenizer, prior study rosters and remote services unchanged.

## Replay the original studies

For the [four research stages](research.md), use `rai-bench replay --mode check --suite research`.
This verifies the local tables, charts and explorer and runs their focused tests. Use
`--mode render` to regenerate the reports. Preview the full rerun with
`rai-bench replay --mode measure --suite research --dry-run`. The joint comparison trains
38 decoders and needs the pinned data and a CUDA device. Study replays have their own
rosters, separate from the 12 candidate suites.

The [merge selection study](selection.md) builds a family of SuperBPE checkpoints from checked training counts. Its original control remains SuperBPE B Unicode. Run `python -m benchmarks.selection --work out/selection` to reuse its own registry and refresh five suites per candidate, or `python -m benchmarks.selection --check` to verify the report offline. The `sensitivity` replay includes this study. The `fallback` replay includes [Unicode extensions](unicode-upgrade.md), `multilingual` checks the [regional fits](regional.md), and `gpu` includes [eight training runs from scratch](scratch.md). Use a new replay directory for a fresh fit.

~~~sh
rai-bench inventory --check
rai-bench replay --mode check
rai-bench replay --mode check --suite fallback sensitivity
rai-bench replay --mode measure --suite parallel --dry-run
rai-bench replay --mode render --suite parallel reports
~~~

`check` runs offline evidence checks and tests. `measure` invokes the original encoders and training drivers. The complete plan includes large model jobs, external dependencies and multi-gigabyte scratch checkpoints. Preview it first.

Open `jobs/README.md` in the printed replay directory to see each job, its status and elapsed time. The linked local records include command arguments and may contain private paths. To resume a published replay, use its printed `--out` path and `--from-job` ID with the same mode, inputs and selected suites. This explicit restart assumes earlier jobs still have valid outputs.

`render` regenerates tracked outputs from the reviewed study data. Add `reports` for the shared tables, README and optional local Hub stage. Staging requires `hub_catalog`, the Hub export dependencies and `resvg-py`. It never uploads files. Run `rai-bench inventory --write` after changing the [study catalog](../benchmarks/runner/catalog.py).

The [Rai-150M transfer](domain.md), [G4 evaluation](g4.md) and [serving tests](../README.md#vllm-and-sglang) depend on particular trained weights or engine environments. A new vocabulary requires matching trained rows. Candidate proxy results cannot stand in for those experiments.

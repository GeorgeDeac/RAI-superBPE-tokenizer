# Benchmark and test index

Use a suite key to replay the published study from the repository root. The links open its evidence or reproduction guide. See the [experiment guide](experiments.md) to evaluate a new checkpoint.

```sh
rai-bench inventory
rai-bench replay --mode check --suite tests
rai-bench --input parallel=out/parallel-inputs replay --mode measure --suite parallel --dry-run
rai-bench replay --mode render --suite parallel reports
```

- **Check** verifies saved evidence offline and runs focused tests. Public and linguistic checks re-encode six packaged configurations. Some sensitivity checks also re-encode bundled inputs.
- **Measure** runs the original comparison drivers. It checks matching counts where supported and keeps new files separate from the published results. Timings and generated text can differ by machine.
- **Render** updates tracked outputs from saved data. Include `reports` last for shared figures, README tables and the model card. Review fresh measurements before replacing any saved evidence.

## Studies

The last column describes each study’s inputs. Selecting a suite runs its supported jobs together. Manual and archived studies are listed for reference. Use `--dry-run` to see the exact commands.

| Suite | Study and evidence | What was tested | Inputs or replay method |
| --- | --- | --- | --- |
| `compression` | [Romanian documents](../reports/comparison.md) | 59 tokenizers on 3,126 Wikipedia, book and legal documents. Fertility, bytes per ID, spacing, vocabulary use, ordered IDs and round trips. | `external` |
| `compression` | [RAI108 and historical holdouts](../docs/evaluation.md#extended-experiments) | Prompts with and without diacritics, four additional domains and the RAI Lab Wikipedia sample. | `external`, `heldout`, `lab_wiki` |
| `compression` | [Short probes](../reports/leaderboards/README.md) | 68 tokenizers on [rewrites](../reports/leaderboards/rewrites.md), [RAI108](../reports/leaderboards/rai108.md), [000–999](../reports/leaderboards/numbers.md) and [40 technical sentences](../reports/leaderboards/technical.md). | `parallel`, `external` |
| `compression` | [Training provenance](../docs/training-data.md) | Source shares, sampler order, overlap exclusions and training and evaluation window hashes. | Optional trace with `parts`, `capped`, `sample`, `heldout` |
| `compression` | [Split rules and vocabulary budgets](../docs/training.md#reproduce-the-split-rule-pilots) | Wikipedia pilots, digits and hyphens, 96k parent fits, second-stage cutoffs and [historical controls](../data/controls/README.md). | Manual training |
| `fallback` | [Unicode extensions](../docs/unicode-upgrade.md) | Four append-only budgets and two padded variants, training exposure and partial UTF-8. The separate Unicode 16 emoji inventory has its own replay instructions. | `sample`, `parallel`, `heldout` |
| `fallback` | [Coverage profiles](../reports/coverage/README.md) | Refit SuperBPE B Reuse and SuperBPE B Unicode. Include SuperBPE B Unicode + regional in byte recovery, old ID and portable versus native checks on 200,000 stress cases per profile. | `sample`, native build |
| `fallback` | [Shared G2 bake-off](../reports/g2-bakeoff/README.md) | Rank 57 tokenizers on 3,806 documents, including 54 original entries and three profiles measured locally. Audit spelling, whitespace, unknown IDs and partial UTF-8. Three other controls stay outside the ranking. | `g2_harness`, `external` |
| `fallback` | [G2 coverage audit](../reports/coverage/g2.md) | Five encoders, five domains and four spelling variants. Count split characters and verify document order against the shared run. | `g2_harness` |
| `fallback` | [G2 registry migration](../reports/g2-bakeoff/README.md#registered-replay) | Compare six spelling and case forms for the 56 entries in the archived replay. PR #6 later added SuperBPE B Unicode + regional as entry 57. | Manual [PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) checkout at `6a4d408` |
| `fallback` | [Coverage beyond Romanian](../reports/coverage/domains.md) | Five tokenizers across 204 FLORES language and script subsets, four holdouts, numeric, literal, emoji and mixed stress inputs. | `parallel`, `heldout` |
| `linguistic` | [Romanian G2 probes](../reports/linguistic/g2.md) | 59 tokenizers on clitics, inflections, spelling and minimal pairs in the small linguistic set. | `external` |
| `linguistic` | [Early G2 control audit](../reports/context/g2-specials.json) | Isolated forms and automatic special tokens affected the early counts. Current rankings use the corrected Romanian G2 probes. | Archive |
| `linguistic` | [Romanian-RRT](../reports/linguistic/syntax.md) | Dependency distances, syntactic words and missed arcs in sliding windows. | `external` |
| `linguistic` | [Merge and robustness diagnostics](../reports/linguistic/diagnostics.md) | Ranked merge replay, stage-one expansion, cross-word savings, append rollback, numbers and literal controls on packaged models. | Bundled |
| `linguistic` | [Curated compression gate](../reports/linguistic/gate.md) | Paired savings against three references, exact reconstruction, diacritics and reserved IDs. Measure also rebuilds the reference counts in scratch space. | `external` |
| `sensitivity` | [Full-size merge selection](../reports/selection/README.md) | Fixed-size and extended vocabularies, paired compression, edit survival, inflection families, byte fallback and [deferred prefill](../docs/selection.md#deferred-prefill). | Archived training evidence, `external`, `g2`, joined pairs |
| `sensitivity` | [Romanian pairs](../reports/romanian-pairs/README.md) | 631 synthetic pairs and a separate 26-pair pilot. Compare 24 tokenizers, five literal runs and UTF-8 bytes. Includes [review and export tests](../data/romanian_pairs/README.md). | Joined pairs, `external` |
| `sensitivity` | [Paired rewrite statistics](../reports/sensitivity/README.md) | 450 intended equivalents in 90 families. Absolute and relative movement, intervals, equivalence, recipe effects and compression trade-offs. | Saved pair counts |
| `sensitivity` | [Merge survival](../reports/sensitivity/merges.md) | Track individual merges, changed words, aligned boundaries and prefix invalidation for 15 SuperBPE configurations. | Bundled |
| `sensitivity` | [Controlled noise](../reports/sensitivity/noise.md) | Five edit types at five doses on 288 passages. Compare the six-model study with the [29-tokenizer ranking](../reports/leaderboards/noise.md). | `parallel`, `external` |
| `sensitivity` | [Robustness training pilot](../reports/sensitivity/pilot.md) | Refit two small vocabularies and compare frequency and edit survival across 926 held-out rows. | `g2`, `wiki` |
| `sensitivity` | [Answer stability](../reports/sensitivity/downstream.md) | Relate rewrite costs to answer changes across seven Rai-150M runs. Score 100 contrasts separately. | Saved G4 scores |
| `parallel` | [Romanian–English pairs](../reports/parallel/README.md) | 68 configurations on 2,009 FLORES-200 and 1,999 WMT16 translation pairs. Resample whole articles. | `parallel`, `external` |
| `parallel` | [Matched vocabulary](../reports/parallel/vocabulary.md) | Prune vocabulary prefixes on WMT16 and compare equal non-special budgets. | `parallel`, `external` |
| `parallel` | [Document spacing](../reports/parallel/README.md#repeated-spaces-in-romanian-documents) | Score original and collapsed Romanian layout across all 68 configurations. | `parallel`, `external` |
| `multilingual` | [Regional vocabulary](../docs/regional.md) | Mixed and Romanian-only Wikipedia training with 512 and 1,024 new pairs. Check 204 FLORES subsets and Romanian domains. | `parallel`, `heldout` |
| `multilingual` | [FLORES+ bake-off](../reports/flores-plus/README.md) | Replay 55 original rows and compare 58 tokenizers on 1,012 Romanian–English devtest pairs in 281 articles. Compare fertility, compression and translation overhead. | `parallel`, `flores_harness`, `flores_plus` |
| `domains` | [Mixed domains and FLORES-200](../reports/leaderboards/domains.md) | 29 tokenizers on 2,250 held-out documents and 16 on 409,836 sentences across 204 language and script subsets. Compare token counts and partial UTF-8. | `parallel`, `external`, `heldout` |
| `domains` | [SuperBPE B Domain](../docs/domain.md) | Fit up to 4,096 terms. Compare guarded, forced, frequency, random and source ablations on technical and general text. | `g2`, `wiki`, `sample`, `heldout` |
| `context` | [Prompt lengths and cache reuse](../reports/leaderboards/context.md) | 29 tokenizers on 72 documents at four lengths, 2,500 appends, 900 branches and 450 rewrites. Measure rollback and IDs to process after reuse. | `parallel`, `external` |
| `context` | [Paired efficiency](../reports/efficiency/README.md) | G2, translations, byte denominators, prompt lengths and correlations with model loss. Rebuild [matched tests](../reports/efficiency/comparisons.md) from saved observations. | `parallel`, `heldout` |
| `runtime` | [Native CPU optimization](../docs/encoding-optimization.md) | Interleaved Cython and Rust encoding trials, all-ID parity and the original 58-tokenizer comparison. | Manual native builds, `external` for the leaderboard |
| `runtime` | [CPU throughput](../reports/leaderboards/throughput.md) | Encode and decode the same 90 documents with 59 tokenizers. Check token totals before reporting median speed. | `external` |
| `runtime` | [Exact appends and batch timing](../docs/benchmarks.md#cpu-and-streaming) | Time the original 16 configurations and four SuperBPE B profiles. Compare portable, native, normalized and offset paths, full re-encoding and stream reuse. | `heldout`, native build |
| `runtime` | [Fast adapter speed](../reports/native-fast/README.md) | Compare ID-only, aligned and decoding paths for the original 12 fits and [two coverage profiles](../reports/coverage/fast-speed.json). The replay also times SuperBPE B Unicode + regional. | Transformers |
| `integration` | [Transformers and ecosystem](../docs/transformers.md) | All 15 fits through Python, registered fast and standalone fast exports. Tests include chat, alignment, Datasets, Trainer, generation, cache, ONNX and optional tensor libraries. | Transformers |
| `integration` | [Single-stage export](../reports/native-json/README.md) | Boundary compilation, [initial split](../reports/native-json/earlier.md), exact verification, 23 input groups, 200,000 stress inputs per fit, CPU timing and in-sample calibration diagnostic. | Transformers, `heldout`, `lab_wiki`, `parallel` |
| `integration` | [Earlier compiler](../reports/native-json/first-compiler.md) | Historical stock reload errors, ID and alignment differences and CPU trials. | Archive |
| `integration` | [Two-stage Rust prototype](../docs/native-fast.md#test-the-transformers-source-patch) | The [native Rust experiment](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native) uses a custom Tokenizers build for both stages. | Separate experimental branch |
| `integration` | [Gateway and live engines](../docs/serving.md#what-we-verified) | Offline HTTP, streaming and tool tests. Live vLLM and SGLang loader and cache checks use separate Linux environments and a scripted checkpoint. | Manual live servers |
| `integration` | [Release compatibility](../docs/native-fast.md) | Wheel and source distributions, isolated imports, upstream Transformers patch and Hub loading with and without remote code. | Manual or [CI](../.github/workflows/test.yml) |
| `quality` | [Matched training from scratch](../docs/scratch.md) | Compare four tokenizers at 98,304 rows across two seeds. The eight runs start from identical weights within each seed. Check per-window bits per byte and short answers. The GPU suite repeats training. | Saved counts for checks. Training needs `train`, `heldout`, `rai150m`, joined pairs and CUDA. |
| `quality` | [Equal-byte decoder proxy](../reports/experiments.md#language-model-screen) | Check training and evaluation windows for 22 configurations plus the coverage experiment. Compare random and composed embeddings across two seeds. | `train`, `heldout` |
| `quality` | [G4 reference and grading](../reports/g4/README.md) | Audit 82 reference traces. Recompute grammar, short-answer and retrieval summaries for the released model and six adapted checkpoints. | G4 inputs |
| `quality` | [RAI Experiment 2](../reports/context/exp2.md) | Compare 64k, 96k and 128k vocabularies across domains, seeds and legal spacing controls. | Archive |
| `quality` | [RAI and Neurograf checkpoints](../reports/context/README.md) | Compare released model loss on Wikipedia, books and two legal document layouts. | Archive |
| `quality` | [RAI Lab Wikipedia](../reports/context/lab-models.json) | Eight BPE and Unigram trials, diacritic augmentation and the [Rai-300M estimator comparison](../reports/context/rai300m.json). | Archive |
| `quality` | [H-Net v2](../reports/context/hnet.json) | Compare dynamic, fixed and whitespace pooling with BPE under spelling and marker changes. | Archive |
| `quality` | [SuperBPE+ experimental variants](../docs/benchmarks.md#experimental-branch) | Compare structured token fields, occupied context positions and decoder timings for four experimental variants. | Separate experimental branch |
| `gpu` | [Vocabulary cost](../reports/context/vocab.json) | Earlier output-head timings across five vocabulary sizes and three decoder sizes. | Archive |
| `gpu` | [CUDA and word-rate projections](../docs/benchmarks.md#cuda-and-projections) | Train and decode at 150M, 500M and 1B with three seeds. Convert token rates using measured fertility for the original matrix and four SuperBPE B profiles. The [selection trials](../reports/default/cuda.json) support offline checkpoint comparisons. | BF16 CUDA |
| `gpu` | [Regional decoder proxy](../reports/default/proxy.json) | Six runs with seeds 42 and 73. Compare SuperBPE B Unicode + regional with random and composed embeddings against the released BPE 96k. The original matrix and coverage replays keep their own rosters. | `train`, `heldout` |
| `gpu` | [Proxy training and repeatability](../reports/experiment/replay.csv) | 44 matrix runs and 16 coverage runs. Compare bits per byte, seed, padding, tokens and weight hashes with the [training protocol](benchmarks.md#repeating-the-training-runs). | `train`, `heldout` |
| `gpu` | [Rai-150M continuation](../reports/efficiency/README.md#rai-150m-at-four-prompt-lengths) | Predict and generate at four prompt widths. Measure loss, accuracy, copied text and repetition. | `rai150m` |
| `gpu` | [Vocabulary transfer](../docs/domain.md#matched-rai-150m-continuation) | Continue training with four vocabulary choices at two seeds. Export six adapted checkpoints. | `rai150m`, `g2`, `wiki` |
| `gpu` | [G4 inference](../docs/g4.md) | Seven runs on grammatical minimal pairs, 1,152 short-answer prompts per run and controlled retrieval. | `rai150m`, adapted checkpoints, joined pairs, G4 inputs |
| `research` | [UTF-8 boundary repair](../reports/repair/README.md) | Use existing IDs to restore character boundaries. Compare byte fragments, length, reconstruction, offsets, streaming and Transformers compatibility. | `bakeoff`, `parallel`, `heldout` |
| `research` | [Translation premiums](../reports/premiums/README.md) | Separate UTF-8 length from token cost on 204 FLORES-200 language and script subsets. | `parallel` |
| `research` | [Vocabulary use](../reports/utilization/summary.md) | Rényi efficiency, effective vocabulary, unused IDs, imbalance, exposure and marginal savings. | `parallel`, `external`, `train`, `heldout` |
| `research` | [Unicode allocation](../reports/optimized-unicode/README.md) | Rank 1,280 additions by corpus support and byte fragments. Isolate the emoji diagnostic. | Training partitions beside `train`, `emoji`, `heldout` |
| `research` | [Targeted emoji and repair](../reports/repair-probe/README.md) | Cross the 80-character diagnostic with boundary repair at 98,304 IDs on three edit seeds. | Saved training evidence and public documents |
| `research` | [Regional allocation](../reports/adaptive-regional/README.md) | Compare five allocations of 512 merges under a common training sample and vocabulary budget. | `g2`, cached Wikipedia excerpts, `parallel`, `heldout` |
| `research` | [Romanian morphology](../reports/morphology/README.md) | Measure boundary precision, recall, F1 and segment coverage on annotated forms and clitics. | `parallel`, `external` |
| `research` | [ByteSpan-inspired fits](../reports/bytespan/README.md) | Train a byte predictor and compare five ways of choosing the last 16,000 merges. | Recovery data containing `train` and `heldout` |
| `research` | [Joint checkpoint comparison](../reports/interactions/README.md) | Cross two Unicode fits, three regional rankings and repair. Compare 96k refits separately. Train a decoder for each tokenizer at two seeds. | Preceding fits, `g2`, `parallel`, `train`, `heldout`, BF16 CUDA |
| `research` | [Unicode explorer](../docs/unicode-explorer.md) | Compare characters, byte fragments, token IDs and merge histories in an offline page. | `external` for fresh reference IDs |
| `reports` | [Tables, figures and explorers](../docs/evaluation.md#offline-path) | Generate README and model card sections, [model index](model-index.md), training mix, comparison and experiment pages, paired and linguistic reports, SVGs and HTML explorers. | Saved results |
| `reports` | [Hub release staging](../docs/native-fast.md#build-and-verify-the-python-distributions) | Stage the catalog, 15 bundles, model card and PNG assets locally. No upload. | Optional `hub_catalog` |
| `tests` | [Checkpoint runner](../benchmarks/runner) | Registration, matching input and checkpoint hashes, cache reuse, interrupted runs and candidate comparisons against archived measurements. | Included in pytest |
| `tests` | [Complete pytest suite](../tests) | All discovered tests, including training, runtime, integration, evidence, documentation and runner tests. Missing optional backends can cause skips. | Installed test extras |

## Replay modes and tests

Modes apply to the suite as a whole. A render job covers only the reports with a saved-data driver. For example, the sensitivity render rebuilds paired statistics and the wider noise ranking. Its merge and six-model noise drivers always re-encode text.

| Suite | Modes | Test modules |
| --- | --- | --- |
| `compression` | `check`, `render`, `measure` | [evidence](../tests/test_evidence.py), [compare_features](../tests/test_compare_features.py), [train](../tests/test_train.py), [train_mix](../tests/test_train_mix.py), [runner_romanian](../tests/test_runner_romanian.py) |
| `fallback` | `check`, `measure` | [unicode_upgrade](../tests/test_unicode_upgrade.py), [coverage](../tests/test_coverage.py), [coverage_g2](../tests/test_coverage_g2.py), [coverage_domains](../tests/test_coverage_domains.py), [g2_fallback](../tests/test_g2_fallback.py), [runner_romanian](../tests/test_runner_romanian.py) |
| `linguistic` | `check`, `render`, `measure` | [linguistic](../tests/test_linguistic.py), [runner_romanian](../tests/test_runner_romanian.py) |
| `sensitivity` | `check`, `render`, `measure` | [selection](../tests/test_selection.py), [romanian_pairs](../tests/test_romanian_pairs.py), [sensitivity](../tests/test_sensitivity.py), [sensitivity_merges](../tests/test_sensitivity_merges.py), [sensitivity_noise](../tests/test_sensitivity_noise.py), [sensitivity_downstream](../tests/test_sensitivity_downstream.py), [compare_noise](../tests/test_compare_noise.py), [robust_pilot](../tests/test_robust_pilot.py), [runner_panels](../tests/test_runner_panels.py) |
| `parallel` | `check`, `render`, `measure` | [parallel](../tests/test_parallel.py), [runner_panels](../tests/test_runner_panels.py) |
| `multilingual` | `check`, `render`, `measure` | [regional](../tests/test_regional.py), [flores_plus](../tests/test_flores_plus.py), [runner_panels](../tests/test_runner_panels.py) |
| `domains` | `check`, `render`, `measure` | [domain](../tests/test_domain.py), [compare_domains](../tests/test_compare_domains.py), [runner_panels](../tests/test_runner_panels.py), [runner_catalog](../tests/test_runner_catalog.py) |
| `context` | `check`, `render`, `measure` | [efficiency](../tests/test_efficiency.py), [compare_context](../tests/test_compare_context.py), [runner_panels](../tests/test_runner_panels.py) |
| `runtime` | `check`, `measure` | [runtime](../tests/test_runtime.py), [normalization](../tests/test_normalization.py), [stream](../tests/test_stream.py), [benchmarks](../tests/test_benchmarks.py), [runner_systems](../tests/test_runner_systems.py) |
| `integration` | `check`, `measure` | [transformers](../tests/test_transformers.py), [ecosystem](../tests/test_ecosystem.py), [serving](../tests/test_serving.py), [native_fast](../tests/test_native_fast.py), [native_json](../tests/test_native_json.py), [json_compiler](../tests/test_json_compiler.py), [verified](../tests/test_verified.py), [runner_systems](../tests/test_runner_systems.py) |
| `quality` | `check`, `render`, `measure` | [scratch](../tests/test_scratch.py), [coverage_report](../tests/test_coverage_report.py), [g4](../tests/test_g4.py), [benchmarks](../tests/test_benchmarks.py), [runner_systems](../tests/test_runner_systems.py) |
| `gpu` | `check`, `measure` | [benchmarks](../tests/test_benchmarks.py), [runner_systems](../tests/test_runner_systems.py) |
| `research` | `check`, `render`, `measure` | [repair](../tests/test_repair.py), [premiums](../tests/test_premiums.py), [utilization](../tests/test_utilization.py), [optimized_unicode](../tests/test_optimized_unicode.py), [adaptive_regional](../tests/test_adaptive_regional.py), [morphology](../tests/test_morphology.py), [bytespan](../tests/test_bytespan.py), [interactions](../tests/test_interactions.py), [unicode_explorer](../tests/test_unicode_explorer.py) |
| `reports` | `check`, `render` | [names](../tests/test_names.py), [training_data](../tests/test_training_data.py), [hub_release](../tests/test_hub_release.py), [runner](../tests/test_runner.py), [runner_catalog](../tests/test_runner_catalog.py) |
| `tests` | `check` | [All tests](../tests) |

## Local inputs

Start with `python -m pip install -e ".[test,analysis]"`. The [parallel](parallel.md), [native](runtime.md#acceleration), [Transformers](transformers.md#verify-the-integration) and [GPU](benchmarks.md) studies have additional dependencies. The `gpu` measurement suite includes training and requires a BF16-capable CUDA device. Its offline check uses saved trials.

Set paths with `--input KEY=PATH` before `replay` or add them to `[inputs]` in `out/bench/config.toml`. Relative paths in that file start at its directory. To resume, repeat the same replay with `--out DIR --from-job ID` using the printed directory and job ID.

| Input key | Expected path or preparation |
| --- | --- |
| `external` | Directory of [pinned tokenizer files](../src/rai_superbpe/external.json), one `<id>/tokenizer.json` each. |
| `parallel` | Directory with `flores.tgz`, `wmt.tgz` and [pinned references](parallel.md#re-encode-the-text). |
| `heldout` | Directory with [locked](../reports/experiment/input_hashes.json) `web.jsonl`, `en.jsonl`, `code.jsonl` and `maths.jsonl`. |
| `train` | Independent Romanian proxy training file, `ro.jsonl`. |
| `emoji` | Pinned Unicode 16.0 [emoji-test.txt](https://unicode.org/Public/emoji/16.0/emoji-test.txt). |
| `cuda` | Optional [nine-trial timing archive](../reports/default/cuda.json) for `rai-bench run` projections. The GPU study replay takes fresh timings. |
| `sample` | The 65% Romanian base mix, `sample.jsonl` in training order. Excludes the separate regional Wikipedia sample. |
| `lab_wiki` | The full RAI Lab cleaned Wikipedia file, `clean.jsonl`. |
| `parts` | Optional [training partitions](training-data.md#verify-the-counts) for the source trace. |
| `capped` | Capped Parquet directory. The optional source trace runs when both `parts` and `capped` are set. |
| `g2` | Prepared bake-off `corpus/` directory for [proxy preparation](domain.md#reproduction). |
| `wiki` | First Romanian Wikipedia Parquet shard from `20231101.ro`. Requires PyArrow. |
| `g2_harness` | The [G2 checkout](../reports/g2-bakeoff/README.md#reproduce) at `cc28cd6` with its own prepared corpus, LF registry and cached adapters. |
| `flores_harness` | The [FLORES+ checkout](flores-plus.md#re-encode-the-corpus) at `1ad383a`. Use the matching harness dependencies. |
| `flores_plus` | Local YAML registry with the authorized EuroLLM control, typically `artifacts/local.yaml`. |
| `bakeoff` | Base checkout for `g2`, `flores_harness` and `flores_plus` unless set individually. |
| `rai150m` | The [pinned Rai-150M directory](evaluation.md#regenerate-from-source) with weights, config and tokenizer. |
| `hub_catalog` | Existing release `catalog.json`. Local staging requires Transformers, `resvg-py` and a fresh destination. |

The [joined pairs](../data/romanian_pairs/README.md) and [G4 inputs](g4.md#reproduce) require an explicit download before measuring them. The original drivers read `out/romanian-pairs/pairs.jsonl` and `out/g4/inputs/`. The FLORES+ encoder writes its replay to `out/flores-plus/`.

Generated by `rai-bench inventory --write` from the [catalog](../benchmarks/runner/catalog.py) and [replay commands](../benchmarks/runner/catalog_jobs.py).

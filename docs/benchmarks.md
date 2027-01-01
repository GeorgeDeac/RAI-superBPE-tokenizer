# Runtime and language-model benchmarks

See the [benchmark and test index](benchmark-index.md) for all published studies and the [experiment guide](experiments.md) for CPU, Transformers, proxy training and CUDA measurements on new checkpoints.

The [joint decoder experiment](research.md#what-the-decoder-sees) trains two seeds for each of 19 tokenizer settings. It also tests what happens when [boundary repair](repair.md) changes the input IDs for a decoder trained without it. Use [the paired loss tables](../reports/interactions/README.md#equal-byte-decoder-training) for those comparisons. They use their own training windows.

Run these commands from the repository root with Python 3.11 or newer. The checkout
contains the drivers, tokenizer bundles and public Romanian documents. The drivers
do not download data or weights.

```sh
python -m pip install -e ".[bench]"
python -m benchmarks.runtime cpu streaming --smoke
python -m benchmarks.runtime project --models ro70-baseline quota-both-B-unicode-regional --cuda-json reports/default/cuda.json
```

The first benchmark checks encoding, decoding and incremental appends. The
second compares **BPE 96k (released) · 70% Romanian · standard** with
**SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens**. It recounts tokens on all
3,126 public documents and combines them with [saved GPU timings](../reports/default/cuda.json).
Both run without PyTorch. The optional Cython backend can be built
with a C++ compiler, `python -m pip install -e ".[native]"` and
`python -m rai_superbpe._native.build`. The timing report records the selected
backend. Without the extension, SuperBPE uses the portable implementation.

For the proxy, install a PyTorch build for your platform and Safetensors. The
CUDA benchmark needs a BF16-capable NVIDIA GPU and a compatible PyTorch build.

```sh
python -m pip install "torch>=2.6" "safetensors>=0.5"
python -m benchmarks.proxy --smoke --compose
python -m benchmarks.runtime cuda --smoke
python -m benchmarks.proxy --smoke --compose --device cuda --out out/smoke-gpu
```

The first proxy command runs on CPU. It uses two built-in training texts, one
step, one decoder layer, 64-byte windows and seed 42. The GPU smoke test times
one tiny shape. Smoke results check execution and have no model-quality or
throughput interpretation. To run the regression tests, install `.[test]` and
run `python -m pytest -q tests/test_benchmarks.py`. The proxy integration test
skips when the optional model dependencies are missing.

For the earlier SuperBPE B Reuse and SuperBPE B Unicode profiles, the [byte coverage report](../reports/coverage/README.md)
compares both seeds, CPU throughput, streaming, Transformers and CUDA estimates.
It includes separate commands for replaying this experiment alongside the original matrix.

## What the reports cover

Fresh results go under `out/benchmarks/` or `out/smoke/`. Use `--out DIR` to
keep runs separate. [reports/experiment](../reports/experiment/) contains the
historical experiment. Its CPU results used six Rayon workers and the Cython
backend for SuperBPE. Its CUDA trials ran on an RTX 3090 with PyTorch
2.8.0+cu126. The original training documents, web, English, code and maths
samples and proxy checkpoints are absent from this distribution. File names
in the historical proxy report identify the original runs.

The default public domains are `wiki`, `books` and `legal`. Text goes through
the package's Romanian normalization. The optional `--extra-domains DIR`
reads local UTF-8 JSONL files named `web.jsonl`, `en.jsonl`, `code.jsonl` and
`maths.jsonl` when present. Each line needs a nonempty `text` or `t` string.
Streaming and the proxy use only the web supplement. Input order matters.
Changing the corpus changes the sampled windows and aggregate rates.

## CPU and streaming

The [eight-domain run](../reports/default/runtime.json) measured **14.92 MB/s encoding** and **28.09 MB/s decoding** for SuperBPE B Unicode + regional with Cython and six Rayon workers. On [512 prompts](../reports/default/streaming.json), full encoding took **4.20×** as long as appending to a prepared prefix. That comparison excludes prefix preparation and model inference. The [Cython and Rust study](encoding-optimization.md) and [deferred prefill experiment](selection.md#deferred-prefill) used earlier fits.

```sh
python -m benchmarks.runtime cpu streaming --models quota-both quota-both-B-unicode quota-both-B-unicode-regional
python -m benchmarks.runtime cpu streaming --models quota-both-B quota-both-B-reuse quota-both-B-unicode quota-both-B-unicode-regional --extra-domains data/local/eval --out out/extended
```

The first command compares the parent and the last two defaults on the bundled text. The second reproduces the four-way comparison above with the [supplemental inputs](../reports/experiment/input_hashes.json).

| Tokenizer | Stable ID | Measurements |
|---|---|---|
| BPE 96k · 65% Romanian · digits + hyphens | `quota-both` | CPU |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | `quota-both-B-unicode` | CPU and streaming |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | `quota-both-B-unicode-regional` | CPU and streaming |

Without `--models`, full runs use the historical four BPE parents and their 12 SuperBPE variants.
Smoke runs select the current default and its BPE parent.
Report keys retain the historical `-BPE` suffix for those four parents.
SuperBPE A, SuperBPE B and SuperBPE C retain 64k, 80k and 88k stage-one IDs
respectively. See the [split rules](training.md#documents-and-vocabulary),
[training mixes](training-data.md) and [IDs for command arguments](model-index.md).

* **CPU** takes complete documents through the first 200,000 UTF-8 bytes
  per domain and adds a legal-text view with repeated horizontal spaces
  collapsed. It shuffles model order with seed 42 and method order with
  seed 277, discards one warm-up and keeps five measurements per method.
  Every timed result must equal the reference IDs or decoded input.
  `cpu.json` holds per-domain summaries. `runtime.json` keeps the timing traces and divides total decimal MB
  by the sum of domain median seconds. Set `RAYON_NUM_THREADS` before launch
  to override the default of six workers.
* **Methods** compare the active backend with the portable offset-tracking
  encoder and expansion decoder (`original`), portable raw IDs (`portable`)
  and raw IDs with normalization skipped on pre-normalized inputs
  (`normalized`). The historical BPE control uses `encode_batch` with
  literal control strings. For the package's fast batch API across the
  broader model catalog, see `python -m benchmarks.throughput --help`.
* **Streaming** selects up to 512 documents of at least 4,176 characters
  after a seeded shuffle (232). The public set supplies 442. For each
  SuperBPE, it compares appending 80 characters to a cached 4,096-character
  prefix with full encoding. It alternates order, verifies every ID and
  excludes stream preparation from the timer. `streaming.json` reports
  median full time divided by median append time, previous and reusable
  token counts, and median characters re-encoded. This measures tokenizer
  work only. It does not time transformer KV-cache updates.

### Comparing tokenizers on shared inputs

The [59-tokenizer CPU ranking](../reports/leaderboards/throughput.md) uses 90 Romanian documents. SuperBPE B Unicode + regional measured [13.12 MB/s batch encoding and 33.72 MB/s per-document decoding](../reports/throughput.json). The eight-domain measurements above use different inputs.

![Encoding and decoding throughput across tokenizer families](../reports/leaderboards/throughput.svg)

For a separate measure of cache behavior, the [29-tokenizer prefix study](../reports/leaderboards/context.md#prefix-reuse-on-public-text) counts replaced IDs and the number of new IDs to process after reuse on 2,500 short appends. The [long-prompt comparison](../reports/leaderboards/context.md#four-views-of-each-document) measures the input budget for the same 72 documents at four lengths.

## CUDA and projections

```sh
python -m benchmarks.runtime cuda project --models ro70-baseline quota-both-B-unicode quota-both-B-unicode-regional --out out/local-gpu
```

`cuda.json` records three seeds for each fixed shape (150M, 500M and 1B)
at a padded vocabulary of 98,304. The synthetic BF16 training step uses a
1,024-token sequence, batch sizes 4, 2 and 1, fused AdamW, two warm-ups and
12 timed steps. Decode uses a 512-position KV cache, concurrency 1, 4 and 16,
four warm-ups and 32 timed steps. CUDA events measure the step and head
forward pass. The historical peak training allocation was 9.3 GB for the
largest shape. Allow extra device memory for the CUDA runtime and allocator.

The shapes use random IDs and tied weights. Each trial is shared by all
tokenizers. `project` requires nine successful trials and divides median
tokens/s by each tokenizer's tokens per whitespace-delimited word. The
`lab` ratio uses eight fixed paragraphs and four-decimal rounding. The
`public` ratio uses full-precision pooled counts. `projection-inputs.json`
records the GPU, timing file hash and ratios. `projection.json` contains
**estimated words/s**, excluding tokenizer time. Use `--cuda-json` to choose
an existing timing file explicitly. For projections from the original 96k
study, supply `--cuda-json reports/experiment/cuda.json`.

## Equal-byte language-model proxy

The [selection experiment](../reports/selection/README.md#translation-held-out-text-and-proxy-training) reports SuperBPE B Unicode + regional separately, with random embeddings and seeds 42 and 73. Its 98,304 rows add 458,752 tied parameters at width 256 compared with SuperBPE B Unicode.

The [historical loss chart](../reports/experiments.md#language-model-screen) includes the original 44 runs and eight additional SuperBPE B Unicode and SuperBPE B Reuse runs from the [coverage study](../reports/coverage/README.md). SuperBPE B Unicode uses 96,512 rows, so at width 256 it adds 131,072 tied parameters to the 96,000-row model. All rows use the same training and evaluation windows.

The archived runs used the first 4,096 eligible windows from the Romanian
partition. All came from FineWeb-2. Of those source documents, 2,300 also
trained the 65% tokenizer family and 4,096 trained the 70% family. See
[training data and overlap](training-data.md#what-trained-the-small-language-models).
Use the historical `parts/ro.jsonl` and the matching `web.jsonl` for `--check-inputs`.

For new experiments, provide an independent Romanian training JSONL file with at least 4,096
usable, unique windows. Keep training documents disjoint from evaluation.
The sampler rejects exact window duplicates and exact held-out matches,
but cannot detect all document overlap. A full run defaults to CUDA.
`--device cpu` uses FP32 and can be slow.

```sh
python -m benchmarks.proxy --train data/local/train.jsonl --models quota-both quota-both-B-unicode-regional --compose --out out/pair
python -m benchmarks.proxy --train data/local/train.jsonl --extra-domains data/local/eval --check-inputs
python -m benchmarks.proxy --train data/local/train.jsonl --extra-domains data/local/eval --matrix --out out/matrix
```

The first command compares **BPE 96k · 65% Romanian · digits + hyphens**
with **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** on the public domains.
It repeats SuperBPE B Unicode + regional with composed embeddings. This is a new
comparison. Use `--models quota-both quota-both-B` for the original 96k pair.
See the [run index](model-index.md#language-model-run-keys) for the historical
archive keys. Use `--models` and `--seeds` to select another subset.
The second command checks the sampled counts, byte totals
and SHA-256 digests against [the original inputs](../reports/experiment/proxy.json)
and exits before building a model. It only succeeds with matching historical
training and web inputs. The last command starts **44 training runs** by
default, using seeds 42 and 73 for each of the original 22 rows in the
[loss chart](../reports/experiments.md#language-model-screen). Four BPE and twelve
SuperBPE tokenizers use random embeddings. The six SuperBPE tokenizers with
digits + hyphens also run with composed embeddings. The chart separates these
initializations because the token sequences stay identical in each pair.
Allow about 5 GB for checkpoints.

### Repeating the training runs

In the [repeat measurements](../reports/experiment/replay.csv), all 44 main and 16 coverage runs matched the archived input hashes, token counts, seeds and padded positions. The coverage runs include eight repeats of shared controls, leaving 52 distinct settings across both experiments. Loss matched exactly in 40 of 44 and 14 of 16 runs respectively. The largest absolute difference was 0.00486 bits per byte or less. All three SuperBPE B profiles reproduced their archived loss. SuperBPE C with 65% Romanian and standard splitting again had the lowest mean at 2.7518. The next closest model was within 0.0002 in the replay. Treat differences this small cautiously.

The [sensitivity study](../reports/sensitivity/README.md#how-repeatable-are-the-model-scores) adds a [second replay](../reports/sensitivity/proxy-replay.csv). It reproduced 47 of 60 losses exactly. With random embeddings the small difference between SuperBPE B Reuse and SuperBPE B changed direction.

We keep the original two-seed results in the plots and publish the repeat scores alongside them. The CSV includes a digest for each temporary checkpoint. Use the same input paths as for the matrix run and keep the weights until verification finishes.

```sh
python -m benchmarks.proxy --train data/local/train.jsonl --extra-domains data/local/eval --models quota-both-B quota-both-B-reuse quota-both-B-unicode ro70-baseline quota-both --compose --out out/coverage-matrix
python -m benchmarks.proxy_replay --matrix out/matrix --coverage out/coverage-matrix
```

### Training protocol

1. Seed 127 selects 64 documents per domain and a character offset per
   document. Each window is capped at 384 UTF-8 bytes, dropping an incomplete
   trailing character. The plain view strips Romanian diacritics. Training
   takes the first 4,096 accepted windows of at least 350 bytes. All variants
   receive the same windows in the same order. Their token counts can differ.
2. Each original 96k decoder has 27,724,544 parameters, a 96,000-row tied embedding,
   four layers, width 256, four query heads, two KV heads and a 768-wide
   SwiGLU. It uses RoPE, RMSNorm and query/key normalization. Composition
   initializes a merged row as 0.8 times the sum of its stage-one rows divided
   by the square root of the part count, plus 0.6 times its random row.
   The proxy uses the original fit IDs.
3. AdamW runs 256 batches of 16 with a 20-step warm-up, peak learning rate
   0.002, 64-step decay, weight decay 0.1 and gradient clipping at 1. CUDA
   uses BF16 autocast. BOS predicts the first content token. Cross-entropy
   ignores padding and includes no EOS. Evaluation reloads the Safetensors
   checkpoint and restores the tied output head.
4. `proxy.json` reports total held-out bits divided by total UTF-8 bytes
   (BPB, lower is better), plain-text BPB, and greedy digit-copy and addition
   probes. Each probe has 64 prompts and six unconstrained generation steps.
   Per-run summaries retain the rows, sampled-input hashes, training curve
   and checkpoint digest. Re-running verifies the checkpoint and settings
   before reuse. Choose a new output directory after changing inputs or code.
5. Paired comparisons average each window's bits across seeds, then resample
   matched windows 1,000 times with seed 42. A negative delta favors the
   candidate. The 95% interval describes variation across windows. It does
   not measure training-seed uncertainty. Comparisons appear when the
   corresponding reference is present. In the archived JSON, `vs_improved`
   always uses BPE 96k with the same base mix and digits + hyphens. For standard
   splits, use the standard BPE row to compare with the matching parent.
   `vs_released` uses the released BPE. `vs_uncomposed` uses the same
   tokenizer with random embeddings.
   This short screen cannot establish downstream quality or full-scale BPB.

## Experimental branch

The historical `experimental/superbpe-plus` comparison used SuperBPE B Unicode (96,512 IDs) as its reference. **SuperBPE+ X learned** represents
`Cărților!` in one context position by combining a base ID with an ending,
a spelling pattern for capitalization and spacing, and punctuation. SuperBPE B Unicode
uses four IDs for the same text.

On the [Romanian documents](../README.md#romanian-leaderboard), SuperBPE+ X learned used
2,037,968 positions versus 2,240,189 for SuperBPE B Unicode. The Transformer still runs once per
generated position, but the model must also predict the three extra fields.
See the [SuperBPE B Unicode timing comparison](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/experimental/superbpe-plus/reports/structured/mixed/README.md) for the two decoder sizes. Measure end-to-end speed on your workload
before choosing SuperBPE+ X.

See the [experimental branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) for all four variants and their matched results.
The [tokenizer specifications](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus) accompany the branch.
SuperBPE+ X parallel uses the SuperBPE+ X adaptive tokenizer and changes the model’s output head.

## Attribution

The [CUDA helper](../benchmarks/cuda.py) and [proxy decoder](../benchmarks/model.py)
adapt the timing routine, eight paragraphs and model code from
[RAI Lab](https://github.com/ursuciprian/rai-lab/tree/e4485c861e30e808355e2a3860c5dc68e41a0b99).
The literal BPE control and horizontal whitespace rule follow
[RAI](https://github.com/pax-k/rai/tree/16431bd151066d091f3fdf2b36875141c19779f5)
(Copyright 2026-2027 rai contributors). Both code sources use the
[Apache License 2.0](../LICENSE). The [public documents](../data/public/manifest.json)
come from Romanian Wikipedia and Wikisource contributors under
[CC BY-SA 4.0](../data/public/LICENSE).

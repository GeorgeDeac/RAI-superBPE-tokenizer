# Training SuperBPE+ X on mixed text

[Results](../reports/structured/mixed/README.md) · [Position format](plus-x.md) · [Text benchmarks](x-eval.md) · [Streaming](x-stream.md) · [Transformers](x-hf.md) · [vLLM and SGLang](x-serving.md)

The [matched 60-run comparison](benchmarks.md#equal-byte-language-model-proxy) trains all four X configurations on the same Romanian windows as the flat models. This guide covers the separate mixed trial.

The first X study trained the decoder on Romanian. At 117.5M parameters, it saved positions on other inputs, yet its loss rose on English, code and maths. Here every decoder, including the flat B control, sees a mixture of all four sources. We also fit a suffix list, test a more selective encoder and try predicting three fields together. These are small, from-scratch training runs.

## What changes in each model

1. **SuperBPE B Unicode** emits ordinary IDs from a 96,512-entry vocabulary. The new runs reuse the two modifier policies fitted with 96k B to isolate the base change. Each model trains from scratch. Use `--base quota-both-B` for 96k reproduction with separate output folders.
2. **SuperBPE+ X** converts spans of those IDs to `(base, ending, shape, mark)`. For example, `Cărților!` can use the base `" cărți"`, the ending `lor`, a shape that capitalizes the word and removes the leading space, and the mark `!`. The [first X study](plus-x.md) explains the written rules.
3. **SuperBPE+ X learned** keeps the same format and fits [19 endings](../reports/x2/learned.json). For each lowercase word, the learner tries suffixes of one to six letters. At least three letters must remain in a known B stem. If the full word is known, the stem must have an earlier B ID. A suffix needs eight distinct stems. Its score is `(1 + 0.15 × length) × Σ log₂(1 + frequency per stem)`. The encoder tries endings in descending score order, then tries the whole word. These are spelling patterns, with no linguistic labels. English `ing` and `ed` occur alongside Romanian `ul`, `lor` and `ului`.
4. **SuperBPE+ X adaptive** fits [a table](../reports/x2/adaptive.json) from a second fold. For a modifier triple seen `n` times among `N` positions and `K` distinct triples, the information estimate is `−log₂((n + 1)/(N + K))` bits. A spelling conversion must save one position if it occurs with at least eight different bases and costs at most 11 bits. Rare and unseen combinations must save two. The zero triple needs no saving. When a conversion is rejected, the tokenizer retains B pieces and can still attach the final mark to an eligible piece.
5. **SuperBPE+ X parallel** uses the adaptive tokenizer unchanged. Instead of making each modifier depend on all preceding fields, one projection emits 20 ending logits, 6 shape logits and 8 mark logits from the hidden state and normalized base embedding. Its initial weights concatenate the serial heads. Predicting the base ID still comes first. The comparison with adaptive isolates the head change.

The [codec](../experiments/plus/xcodec.py) always preserves the input bytes. A span without a usable analysis falls back to B pieces. The field indices are local to the tokenizer spec. For example, `lor` is ending 4 in X and 8 in X learned. Never swap specs between checkpoints. Casting a tuple to its base ID discards information.

## Data and boundaries

The [parent sample](training-data.md#65-romanian) has 515,238 documents. Its mixture is measured in characters. The following counts are specific to X. The first two folds allocate documents by source and retain up to 4,096 UTF-8 bytes per document. The decoder training fold allocates **bytes**. Each row is a separate document.

| Source bucket | Suffix fit | Adaptive fit | Decoder windows | Decoder bytes | Byte share |
| --- | ---: | ---: | ---: | ---: | ---: |
| FineWeb-2 and HPLT 2.0, Romanian | 1,300 | 1,300 | 2,662 | 1,011,712 | 65% |
| FineWeb-Edu, English | 400 | 400 | 819 | 311,296 | 20% |
| CodeParrot-clean, Python | 200 | 200 | 410 | 155,648 | 10% |
| FineMath | 100 | 100 | 205 | 77,824 | 5% |
| **Total** | **2,000** | **2,000** | **4,096** | **1,556,480** | **100%** |

[Preparation](../experiments/plus/xdata.py) checks the source sample against the [65% Romanian sample manifest](../reports/context/quota.json) and verifies evaluation hashes. It applies NFC and Romanian cedilla normalization and selects folds in file order within each source. It rejects duplicate normalized documents and exact document matches to held-out inputs. A seeded draw (127) takes one valid UTF-8 window of 379–381 bytes per accepted decoder document. Duplicate training windows and exact held-out window matches are excluded. This does not detect every repeated substring, near duplicate or prior exposure during B vocabulary training. See the [fold digests, suffix counts and policies](../reports/x2/data.json). The raw sample, external evaluation files and private training windows are excluded from Git.

## Checking existing checkpoints

The original training folds already used Romanian normalization. The [replay](../reports/structured/replay.json) checked the B IDs that feed X in both modes on every training and evaluation window, including plain-text controls. No IDs changed. We reloaded and scored all **30 mixed-domain and 8 Romanian-only checkpoints** on the RTX 3090. Every domain and pooled BPB value matched the training archive exactly. The trained weights, vocabulary and historical training digests are unchanged. This check covers the recorded folds. New text with cedillas or decomposed accents can produce different IDs.

Run this after the training commands below with the same recovered inputs. Put the Romanian-only proxy outputs under `out/x-unicode/x-proxy`.

```sh
python -m experiments.plus.xrescore --source out/x-unicode --train data/local/train.jsonl --extra data/local/eval --output out/replay.json
```

## Decoder and loss

Both sizes use causal grouped-query attention, rotary positions, QK normalization, tied input/output weights, a 384-position limit and no dropout. The 4-layer decoder has width 256, four query heads and two KV heads. The 12-layer decoder has width 640, ten query heads and five KV heads. X adds 17,442 or 43,554 parameters for field embeddings and classification heads.

For each of seeds 42 and 73 we run 256 AdamW updates of 16 windows, with gradient clipping at 1, weight decay 0.1 and betas 0.9 and 0.95. Peak learning rates are 0.002 and 0.001. The rate ramps up for 20 steps and falls to a tenth of peak near the end. Training uses BF16 autocast on CUDA. We evaluate the saved FP16 tensors after loading into an FP32 model with BF16 autocast. See the [optimizer](../experiments/plus/xtrain.py) and [checkpoint format](../experiments/plus/xmodel.py).

- **Equal bytes** gives all models the same complete windows in the same order. Position counts and padding vary.
- **Equal targets** caps each window at the minimum of 96 and the shortest encoded length across all candidates. All models see 259,164 content positions and 393,216 padded slots. The text prefixes and bytes vary. Extra heads still cost compute, so this controls decoder shapes without claiming identical FLOPs.
- **Scoring** uses 64 windows per source across Romanian Wikipedia, books, legislation and web, English, code and maths. Each model sees the same complete held-out windows under every budget. BOS predicts the first item. The loss sums base and all three modifier negative log probabilities for X, including zero choices. Padding and EOS are excluded. Bits per byte (BPB) divides the total bits by the UTF-8 byte count. The headline pools the seven sources by bytes, then averages seeds. Additional `_plain` scores remove diacritics and are excluded from the pool.
- **Uncertainty** uses 1,000 paired resamples of the 448 windows after averaging seeds. This measures sensitivity to evaluation text. Two seeds give limited evidence about training variance. The historical comparison also changes training windows and execution details, so it cannot isolate the effect of the data mix alone.

## Reproduce

Run from the checkout root. The X modules are available from the source tree. The ordinary package defaults to B Unicode. The CPU smoke run needs no external data.

```sh
python -m pip install -e ".[test,lm,hf,bench]"
python -m experiments.plus.xtrain --smoke
python -m pytest -q tests/test_xtraining.py tests/test_xstream.py tests/test_xhf.py
```

For the full runs use the [pinned source files](training-data.md) and [evaluation inputs](x-eval.md). The defaults below assume the local data layout used in this study. Supply `--mix` and `--extra` to relocate inputs. Use a fresh checkout for refitting, since the default commands regenerate the reports. The [training source](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/d4171f1219c5263c9b2c9c1b5ce8bfc4f8ad168e/experiments/plus/xtrain.py) records the version used for these checkpoints. Later CLI changes keep the 96k archive separate. The fold cache stays under `out/x2/`. The commands below put Unicode decoder weights and per-window measurements under `out/x-unicode/`. The trainer verifies the settings and hashes before reusing a completed run.

```sh
python -m experiments.plus.xdata --mix ../results/audit/quota/sample.jsonl --extra ../results/audit/recovery/eval
python -m experiments.plus.xtrain --out out/x-unicode/proxy
python -m experiments.plus.xtrain --size large --out out/x-unicode/large
python -m experiments.plus.xtrain --fixed --out out/x-unicode/proxy-fixed
python -c "from pathlib import Path; import shutil; [shutil.copyfile(Path('out/x-unicode') / tag / 'results.json', Path('reports/structured/mixed') / (tag+'.json')) for tag in ('proxy', 'large', 'proxy-fixed')]"
python -m experiments.plus.xeval --extra ../results/audit/recovery/eval --archives ../rai-superbpe/out/parallel-inputs --output reports/structured/coverage.json
python -m experiments.plus.xbench --source out/x-unicode --reports reports/structured/mixed --output reports/structured/mixed/runtime.json
python -m experiments.plus.xreport
python -m experiments.plus.xreport --check
```

The checked-in measurements suffice for `python -m experiments.plus.xreport --check`. Add `--reports-only` to regenerate or check just the X report and charts.

### Replay earlier checkpoints

The [historical replay](../reports/x2/historical.json) covers the 44 [base checkpoints](../reports/plus/replay-proxy.json) and eight [first B and X checkpoints](plus-x.md). It requires the earlier weights in `out/plus/original/proxy`, `out/plus/x-small` and `out/plus/x-large`, plus the pinned evaluation files. Set `--source` to relocate the checkpoint root and `--extra` for the evaluation directory.

```sh
python -m experiments.plus.xreplay --verify-only
python -m experiments.plus.xreplay --output out/x2/historical.json
```

The first command checks the input windows and weight hashes on CPU without writing a report. The second requires BF16 CUDA. It verifies that each original domain score differs by less than 0.00001 BPB and scores the eight B and X checkpoints on the mixed study's English, code and maths windows.

## Load a trained X model

Use the directory containing `config.json` and `model.safetensors`. Replace the path with `out/x2/smoke/parallel-42` to check the interface after the CPU example.

```python
from experiments.plus.xmodel import load_checkpoint
from experiments.plus.xstream import greedy_batch

model, codec = load_checkpoint("out/x-unicode/proxy/learned-42")
prompt = codec.encode("În fiecare dimineață,")
steps = greedy_batch(model, [prompt], 8)
print(codec.decode([row[0] for row in steps]))
```

These short experiments test compression and next-position prediction. The models are too lightly trained to use as assistants. Greedy generation restricts content bases to complete UTF-8 pieces. Likelihood evaluation covers the full input vocabulary, including split bytes. The [runtime measurements](../reports/structured/mixed/README.md) distinguish CPU text conversion from model decoding.

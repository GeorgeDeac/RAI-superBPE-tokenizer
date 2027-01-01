# SuperBPE+ X · original 96k study

For the current 96,512-row tokenizer and checkpoints, use the [Unicode study](../reports/structured/mixed/README.md) and [training guide](x-training.md). This page describes the historical 96k experiment.

[Mixed training results](../reports/x2/README.md) · [Learned, adaptive and parallel variants](x-training.md) · [CPU evaluation](x-eval.md)

The original SuperBPE+ X tokenizer and decoder use the frozen 96k SuperBPE B
(`quota-both-B`). Each transformer position carries one B base ID and three small
integer fields. X requires its own model. Existing checkpoints expect plain B IDs.

**On 3,126 Romanian documents, X saved 8.20% of B's positions.** In a separate
two-seed, equal-byte Romanian language-model experiment, mean held-out bits per byte (BPB)
fell from 2.7989 to 2.7223 at 27.7M parameters and from 2.7787 to 2.7363
at 117.5M. Each X position requires up to three additional
conditional decisions. Position counts alone cannot predict throughput, storage
or model quality.

## How a position works

`Cărților!` takes four B IDs and one X position. The base is B ID 7821
(`" cărți"`, including the space). Append `lor`, remove the space, capitalize the
first letter, and append `!`. The same base also encodes `" cărți"`, `" cărțile"`
and `" CĂRȚILOR?"`. The `lor` modifier also applies to `" orașe"`.

```python
from experiments.plus.compositional import CompositionalTokenizer

tok = CompositionalTokenizer()
row = tok.encode("Cărților!")
assert tuple(row[0]) == (7821, 4, 4, 5)
assert tok.decode(row) == "Cărților!"
```

The [implementation](../experiments/plus/compositional.py) keeps B's 96,000
original fit IDs and byte-level segmentation. It bypasses normalization and
treats control strings as literal text. A position consumes one or more complete
B pieces. The encoder attempts a lexical analysis on contiguous Romanian or
ASCII letter pieces, with an optional leading space. It looks up lowercase
space-prefixed bases in the existing B vocabulary. It tries 19 written endings
in a fixed order, requiring a stem of at least three letters with an earlier B
rank if the full lowercase word exists. Otherwise it tries the whole lowercase
word. These rules guess spelling patterns and can also fire on English.

The shape field combines three cases with presence or absence of the leading
space. One of seven standalone punctuation marks may attach to a piece ending
in a letter or digit. Each field includes an unchanged value. Unmatched spans
retain the SuperBPE B pieces, including any incomplete UTF-8 bytes. Decoding
concatenates bytes before decoding UTF-8 and needs no input text or offset map.

## Coverage and reversibility

The [coverage report](../reports/plus/x-coverage.json) verifies the default
counts for every input against the archived benchmarks. The public documents
use the usual benchmark normalization. Parallel text uses the pinned FLORES and
WMT inputs. The raw FLORES sensitivity check covers the same pairs as the
trimmed view and is reported separately in JSON. This historical comparison
uses normalized B and literal X on parallel text. See the [matched literal
comparison](x-eval.md#parallel-text) for all variants on identical bytes.

| Input | Documents or sentences | B positions | X positions | Fewer positions |
| --- | ---: | ---: | ---: | ---: |
| Wikipedia | 2,759 | 1,090,105 | 1,010,159 | 7.33% |
| Books | 235 | 426,974 | 391,385 | 8.34% |
| Legal | 132 | 724,832 | 656,488 | 9.43% |
| **Romanian documents** | **3,126** | **2,241,911** | **2,058,032** | **8.20%** |
| FLORES Romanian | 2,009 | 47,984 | 43,590 | 9.16% |
| FLORES English | 2,009 | 46,006 | 42,564 | 7.48% |
| WMT Romanian | 1,999 | 43,938 | 40,468 | 7.90% |
| WMT English | 1,999 | 44,980 | 41,830 | 7.00% |

On the public documents, 346,834 X positions (16.85%) used at least one modifier.
Written endings appeared 111,811 times. Of 183,879 positions saved, 68,237 came
from lexical packing and 115,642 from punctuation. All 19 endings were reused
across at least 59 different bases in the combined audit. The Romanian/English
position gap changed from +4.30% to +2.41% on FLORES and from −2.32% to −3.26%
on WMT. B normalization changed one sentence on each side of FLORES. X preserves
the original bytes, so the report also gives literal B counts before packing.

Every X sequence decoded exactly. Every individual tuple reproduced the bytes
of its source B span. Across the public and parallel data, **zero** of 128,400
distinct tuples mapped to conflicting bytes. In the reverse direction, 3,845
distinct byte strings had multiple representations. For example, a complete B
piece and a stem with an ending can represent the same string. Evaluation
scores the encoding chosen by the encoder and does not sum over alternatives.

## Neural model and matched training

The input is the sum of the base embedding and three learned modifier
embeddings. Unchanged modifiers contribute zero. A causal decoder predicts the
base from history using the tied B embedding table. Three small heads then
predict the ending, shape and mark in that order. Each head sees the decoder
state plus the layer-normalized sum of embeddings for fields already selected
at this position. The base determines legal modifier families. The joint loss
adds all four negative log probabilities, including unchanged decisions.
Teacher forcing supplies only previous fields to each conditional head.

```python
import torch
from experiments.plus.compositional import CompositionalLM, ModelConfig, Position

# A randomly initialized API example. Proxy weights stay in the local run directory.
net = CompositionalLM(ModelConfig(), tok)
target = torch.tensor([row])
inputs = torch.tensor([[Position(0), *row[:-1]]])
loss = net(inputs, target).mean()
loss.backward()
generated = net.eval().generate(row, steps=3)
text = tok.decode(generated)
```

Greedy generation chooses a content base and then its legal modifiers. It
restricts new bases to complete UTF-8 pieces so any generated suffix decodes
cleanly. Training and scoring retain the full B softmax, including byte pieces.

The [proxy report](../reports/plus/x-proxy.json) compares fresh B and X runs
with seeds 42 and 73. All input hashes and byte counts match the
[historical protocol](benchmarks.md#equal-byte-language-model-proxy). Each
run used the same 4,096 windows (1,571,728 training bytes) and 256 evaluation
windows (93,176 bytes) across Wikipedia, books, legal text and web text. A
separate plain view removes Romanian diacritics. BPB divides total held-out
bits by the UTF-8 byte count of the corresponding view.

| Held-out BPB | B | X | X minus B |
| --- | ---: | ---: | ---: |
| Seed 42 | 2.8027 | 2.7350 | −0.0677 |
| Seed 73 | 2.7951 | 2.7096 | −0.0855 |
| **Two-seed mean** | **2.7989** | **2.7223** | **−0.0766** |
| Plain mean | 2.9179 | 2.8444 | −0.0735 |

All four runs used the four-layer, width-256 proxy decoder. Within each seed,
shared weights started from the same random initialization. X adds 17,442
parameters to B's 27,724,544.
Training covered 269,180 B positions and 249,458 X positions. Each of 256
AdamW updates used 16 windows, BF16 autocast on CUDA, and four microbatches
of four windows. Each microbatch's summed loss was divided by the full batch's
unpadded position count. Gradient clipping and the optimizer step occurred
once per full batch. BOS predicts the first position. Padding and EOS carry no
loss. Before evaluation, each run saves its weights to a local safetensors
checkpoint and reloads them into a newly initialized model. The JSON records
the checkpoint digest. Weights stay under `out/plus/x-small` and
`out/plus/x-large` and are excluded from Git.

The paired 95% bootstrap interval for X minus B was **−0.0928 to −0.0620 BPB**.
It uses 1,000 resamples of matched windows after averaging across seeds. It
measures window variation only. This small screen cannot establish downstream
quality, training-seed robustness or a speed advantage. A controlled ablation
would be needed to separate the contributions of spelling and punctuation.

## Larger decoder

The [second screen](../reports/plus/x-proxy-large.json) repeats the comparison
with 12 layers, width 640 and peak learning rate 0.001. X has 117,534,370
parameters, an extra 43,554 over its B control. Both use the same windows,
four-example microbatches and update count as the smaller pair.

| Held-out BPB | B | X | X minus B |
| --- | ---: | ---: | ---: |
| Seed 42 | 2.7761 | 2.7335 | −0.0426 |
| Seed 73 | 2.7813 | 2.7391 | −0.0422 |
| **Two-seed mean** | **2.7787** | **2.7363** | **−0.0424** |
| Plain mean | 2.8950 | 2.8591 | −0.0359 |

The paired 95% window interval was **−0.0571 to −0.0295 BPB**. The gain
over the matched control narrowed at this size. Use the B control in this table for the
matched comparison. The [mixed training study](../reports/x2/README.md)
measures the cost of decoding the extra fields on one GPU prompt.

## Reproduction

Run from the checkout root with `src` and the repository root on
`PYTHONPATH`. Use the test and LM dependencies, and a BF16-capable CUDA build
of PyTorch for the recorded proxy. Supply the pinned parallel archives and
the separately recovered JSONL inputs. The proxy checks all window hashes
before training. The coverage and proxy commands replace their respective
JSON summaries. Regenerating the coverage archive also changes its checksum
if the recorded backend changes. Rerun the [CPU evaluation](x-eval.md) after
updating any reference files.

```powershell
$env:PYTHONPATH = "src;."
python -m experiments.plus.compositional coverage --inputs ../rai-superbpe/out/parallel-inputs
python -m experiments.plus.compositional proxy --train ../results/audit/recovery/parts/ro.jsonl --extra-domains ../results/audit/recovery/eval --device cuda --seeds 42 73
python -m experiments.plus.compositional proxy --train ../results/audit/recovery/parts/ro.jsonl --extra-domains ../results/audit/recovery/eval --device cuda --seeds 42 73 --large
python -m pytest -q tests/test_plus_x.py
```

# SuperBPE+ X and B Unicode on mixed text

[Protocol and source data](../../../docs/x-training.md) · [Position counts](../coverage.json) · [Earlier 96k experiments](../../x2/README.md) · [Romanian-only runs](../../experiments.md#language-model-screen)

All 30 decoders were trained from scratch with **96,512** base IDs. We kept the ending lists and routing rules fixed across the move from 96k B. FLORES figures use the same normalized [paired inputs](../../parallel/README.md) as the leaderboard. The position-count archive also records literal text before normalization. The four X variants predict a base ID, an ending, a shape and a punctuation mark. A position in the flat control holds one ID.

X learned shortened English by **7.62%**, code by **5.98%** and maths by **6.21%** relative to B Unicode. On the larger decoder, pooled loss fell from **2.9133** to **2.8120** bits per byte. These two-seed trials measure early prediction after 256 steps. They cannot establish final model quality.

| Model | RO positions | Saved vs B | FLORES RO | FLORES EN | Small BPB ↓ | Large BPB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE+ X learned** | 2,037,968 | 9.03% | 43,205 | 42,006 | 2.8025 | 2.8120 |
| SuperBPE+ X | 2,056,297 | 8.21% | 43,580 | 42,552 | 2.8340 | 2.8318 |
| SuperBPE+ X adaptive | 2,046,606 | 8.64% | 43,300 | 42,106 | 2.9159 | 2.8803 |
| SuperBPE+ X parallel | 2,046,606 | 8.64% | 43,300 | 42,106 | 2.9109 | 2.8806 |
| SuperBPE B Unicode | 2,240,189 | — | 47,976 | 45,998 | 2.9522 | 2.9133 |

![Positions by domain](savings.svg)

## What changes with original spelling

On the same 2,009 [FLORES pairs](../../parallel/README.md), NFC and Romanian cedilla conversion affect one sentence per side. Literal mode preserves the source and costs two more positions in Romanian and four in English. The modes agree on WMT16 and the public Romanian documents.

| Model | Default RO | Default EN | Literal RO | Literal EN |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode | 47,976 | 45,998 | 47,978 | 46,002 |
| SuperBPE+ X | 43,580 | 42,552 | 43,582 | 42,556 |
| SuperBPE+ X learned | 43,205 | 42,006 | 43,207 | 42,010 |
| SuperBPE+ X adaptive | 43,300 | 42,106 | 43,302 | 42,110 |
| SuperBPE+ X parallel | 43,300 | 42,106 | 43,302 | 42,110 |

The [checkpoint replay](../replay.json) verified the original training and evaluation inputs for X. All 30 mixed-domain and eight Romanian-only checkpoints reproduced every recorded BPB value with the default normalizer. [Replay instructions](../../../docs/x-training.md#checking-existing-checkpoints)

## Training budgets and loss

Small models use four layers of width 256 and large models use twelve layers of width 640. Each uses tied input and output weights. X adds 17,442 or 43,554 parameters respectively. The equal-byte runs see 1,556,480 bytes with 65% Romanian, 20% English, 10% code and 5% maths. The equal-target run shortens each window to match the number of predictions. Padded positions count decoder slots, including padding. Additional field predictions still cost compute.

| Model | Equal-byte positions | Padded positions | Fixed positions | Fixed bytes |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode | 283,435 | 455,552 | 259,164 | 1,439,160 |
| SuperBPE+ X | 264,957 | 429,568 | 259,164 | 1,535,430 |
| SuperBPE+ X learned | 262,566 | 427,776 | 259,164 | 1,545,942 |
| SuperBPE+ X adaptive | 263,351 | 429,184 | 259,164 | 1,542,623 |
| SuperBPE+ X parallel | 263,351 | 429,184 | 259,164 | 1,542,623 |

![Differences in joint negative log likelihood](loss.svg)

Scores include all four fields for X. We pool by UTF-8 bytes over 448 held-out windows from seven sources, then average seeds 42 and 73. The 95% paired window interval for large X learned minus B Unicode is **-0.1139 to -0.0897 BPB**. It describes variation across windows. Two seeds give limited evidence about training variance.

### [27.9M · equal bytes](proxy.json)

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7245 | 2.4198 | 3.1304 | 3.1603 | 2.8025 | 2.8013 | 2.8038 |
| SuperBPE+ X | 2.7581 | 2.4506 | 3.1618 | 3.1842 | 2.8340 | 2.8417 | 2.8262 |
| SuperBPE+ X parallel | 2.7969 | 2.5799 | 3.2781 | 3.3145 | 2.9109 | 2.9289 | 2.8928 |
| SuperBPE+ X adaptive | 2.7975 | 2.5883 | 3.2944 | 3.3219 | 2.9159 | 2.9439 | 2.8878 |
| SuperBPE B Unicode | 2.8216 | 2.5807 | 3.3557 | 3.4244 | 2.9522 | 2.9479 | 2.9566 |

### [117.9M · equal bytes](large.json)

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7334 | 2.4242 | 3.1483 | 3.1687 | 2.8120 | 2.8137 | 2.8102 |
| SuperBPE+ X | 2.7469 | 2.4528 | 3.1706 | 3.2012 | 2.8318 | 2.8325 | 2.8311 |
| SuperBPE+ X adaptive | 2.7734 | 2.5467 | 3.2419 | 3.2655 | 2.8803 | 2.8736 | 2.8870 |
| SuperBPE+ X parallel | 2.7712 | 2.5453 | 3.2460 | 3.2730 | 2.8806 | 2.8678 | 2.8933 |
| SuperBPE B Unicode | 2.7937 | 2.5646 | 3.3176 | 3.3199 | 2.9133 | 2.9164 | 2.9102 |

### [27.9M · equal targets](proxy-fixed.json)

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7264 | 2.4235 | 3.1353 | 3.1692 | 2.8061 | 2.8055 | 2.8068 |
| SuperBPE+ X | 2.7682 | 2.4628 | 3.1742 | 3.2065 | 2.8465 | 2.8487 | 2.8443 |
| SuperBPE+ X adaptive | 2.7933 | 2.5749 | 3.2761 | 3.3299 | 2.9100 | 2.9365 | 2.8836 |
| SuperBPE+ X parallel | 2.8037 | 2.5872 | 3.2818 | 3.3247 | 2.9178 | 2.9493 | 2.8863 |
| SuperBPE B Unicode | 2.8199 | 2.5835 | 3.3483 | 3.4310 | 2.9516 | 2.9530 | 2.9502 |

## CPU encoding and decoding

| Model | Modified positions | Encode MB/s | Decode MB/s | Prefix reuse |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode | — | 1.82 | 16.02 | 99.620% |
| SuperBPE+ X | 16.85% | 0.53 | 4.22 | 99.587% |
| SuperBPE+ X learned | 23.78% | 0.63 | 3.95 | 99.581% |
| SuperBPE+ X adaptive | 8.66% | 0.53 | 5.19 | 99.584% |
| SuperBPE+ X parallel | 8.66% | 0.53 | 5.19 | 99.584% |

Medians over three full passes on Romanian text. Prefix reuse covers 14,633 continuations. Adaptive and parallel use the same tokenizer. The [eight-domain benchmark](../../experiments.md#cpu-and-cache-behavior) uses a separate sample and implementations.

On one CPU thread with the default normalization, cached decoding reproduced all 32 generated positions for each small model tested. It ran **2.32×** as fast for [fixed X](cache-serial.json) and **2.24×** for [X parallel](cache-parallel.json) as recomputing the full prefix.

## Decoding and small task probes

| Model | Small first (ms) | Step (ms) | Bytes | Large first (ms) | Step (ms) | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode | 9.72 | 8.83 | 32 | 25.23 | 24.51 | 32 |
| SuperBPE+ X | 12.24 | 11.41 | 107 | 29.92 | 28.61 | 199 |
| SuperBPE+ X learned | 12.30 | 10.94 | 43 | 27.95 | 26.73 | 125 |
| SuperBPE+ X adaptive | 13.00 | 11.72 | 32 | 28.23 | 26.39 | 36 |
| SuperBPE+ X parallel | 10.27 | 9.57 | 32 | 26.36 | 27.36 | 32 |

The [single-stream RTX 3090 run](runtime.json) uses one [prompt](../../../data/toy.txt) and seed 42. First measures time through the first position and step measures cached time per subsequent position. Both are medians of five synchronized trials after warm-up. Output bytes vary over 32 generated positions. These timings exclude tokenization. Training and CPU measurements were collected on a shared machine and should only be used as rough speed estimates.

Across 30 checkpoints, four-digit copy and two-digit addition produced **0 exact answers out of 3,840**. These are research models with no instruction tuning.

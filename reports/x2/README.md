# SuperBPE+ X on mixed training data · 96k archive

This page records the [96k B implementation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/86030cf07c0e16095d03dc280bfd6aa0ac1a62c8). See [the B Unicode rerun](../structured/mixed/README.md) for the current checkpoints.

[Main guide](../../README.md) · [How to reproduce](../../docs/x-training.md) · [Detailed text evaluation](../../docs/x-eval.md) · [First B and X study](../../docs/plus-x.md)

**SuperBPE+ X learned used 9.02% fewer positions than SuperBPE B** on 3,126 Romanian documents. It shortened 3,068, tied on 58 and lengthened 0. It also shortened English by 7.62%, code by 5.98% and maths by 6.20% on the separate evaluation sets.

| Model | RO positions | Saved vs B | FLORES RO | FLORES EN | Small BPB ↓ | Large BPB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE+ X learned** | 2,039,676 | 9.02% | 43,215 | 42,018 | 2.8021 | 2.8126 |
| SuperBPE+ X | 2,058,032 | 8.20% | 43,590 | 42,564 | 2.8202 | 2.8308 |
| SuperBPE+ X parallel | 2,048,338 | 8.63% | 43,310 | 42,118 | 2.8784 | 2.8808 |
| SuperBPE+ X adaptive | 2,048,338 | 8.63% | 43,310 | 42,118 | 2.8609 | 2.8897 |
| SuperBPE B | 2,241,911 | — | 47,986 | 46,010 | 2.9459 | 2.9179 |

The public set contains Wikipedia, books and legislation. The two FLORES columns count literal, trimmed translations in 2,009 pairs. The model loss uses different data. See [position counts, prompt stability and CPU results](coverage.json) and the [training fold digests](data.json).

**Compute overhead.** Every X position adds an ending, a shape and a mark. All four X variants took longer to encode the public text and longer per cached 117.5M step than B. See the [CPU measurements](#cpu-encoding-and-decoding) and [GPU timings](#decoding-and-small-task-probes) before estimating a speedup or a storage budget.

![Savings by source](savings.svg)

## Loss by source

Each value is bits per UTF-8 byte, including modifier decisions. Lower is better. Romanian pools four sources. The overall score pools 448 windows across seven sources by byte count. The last two columns separate the two seeds. The JSON files contain individual source results, stripped-diacritic checks, training curves and paired comparisons.

### [27.7M · equal bytes](proxy.json)

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7233 | 2.4189 | 3.1296 | 3.1635 | 2.8021 | 2.8078 | 2.7963 |
| SuperBPE+ X | 2.7428 | 2.4420 | 3.1488 | 3.1703 | 2.8202 | 2.8166 | 2.8238 |
| SuperBPE+ X adaptive | 2.7647 | 2.5138 | 3.2035 | 3.2376 | 2.8609 | 2.8623 | 2.8595 |
| SuperBPE+ X parallel | 2.7719 | 2.5451 | 3.2329 | 3.2686 | 2.8784 | 2.8820 | 2.8747 |
| SuperBPE B | 2.8177 | 2.5793 | 3.3494 | 3.4036 | 2.9459 | 2.9489 | 2.9429 |

### [117.5M · equal bytes](large.json)

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7323 | 2.4208 | 3.1460 | 3.1825 | 2.8126 | 2.8132 | 2.8120 |
| SuperBPE+ X | 2.7459 | 2.4481 | 3.1731 | 3.2004 | 2.8308 | 2.8411 | 2.8204 |
| SuperBPE+ X parallel | 2.7706 | 2.5544 | 3.2450 | 3.2684 | 2.8808 | 2.8730 | 2.8885 |
| SuperBPE+ X adaptive | 2.7714 | 2.5654 | 3.2677 | 3.2929 | 2.8897 | 2.8776 | 2.9018 |
| SuperBPE B | 2.7982 | 2.5704 | 3.3187 | 3.3268 | 2.9179 | 2.9155 | 2.9202 |

### [27.7M · equal targets](proxy-fixed.json)

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7287 | 2.4223 | 3.1411 | 3.1857 | 2.8105 | 2.8177 | 2.8034 |
| SuperBPE+ X | 2.7378 | 2.4361 | 3.1473 | 3.1867 | 2.8187 | 2.8163 | 2.8212 |
| SuperBPE+ X adaptive | 2.7688 | 2.5491 | 3.2425 | 3.2859 | 2.8812 | 2.8894 | 2.8730 |
| SuperBPE+ X parallel | 2.7749 | 2.5436 | 3.2342 | 3.2777 | 2.8814 | 2.8862 | 2.8766 |
| SuperBPE B | 2.8260 | 2.5821 | 3.3571 | 3.4282 | 2.9557 | 2.9563 | 2.9550 |

At 117.5M, X learned minus B is -0.1053 BPB (95% paired interval -0.1171 to -0.0938). The interval resamples windows after averaging seeds. Each seed favored X learned over B on all seven sources in all three trials. The 27.7M adaptive and parallel comparison changes direction at 117.5M. Their small difference deserves more seeds.

![Differences from B with paired intervals](loss.svg)

## What happened to English, code and maths?

The table shows mean BPB on the same English, code and maths windows. Compare each model with SuperBPE B at the same size and training mix. The earlier Romanian-only run tested just B and the original X. The mixed runs use the equal-byte budget.

| Decoder | Training | Model | English ↓ | Code ↓ | Maths ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 27.7M | Romanian | SuperBPE B | 3.0139 | 3.8714 | 4.0680 |
| 27.7M | Romanian | SuperBPE+ X | 3.0376 | 3.8714 | 4.0447 |
| 27.7M | Mixed | SuperBPE B | 2.5793 | 3.3494 | 3.4036 |
| 27.7M | Mixed | SuperBPE+ X | 2.4420 | 3.1488 | 3.1703 |
| 27.7M | Mixed | SuperBPE+ X learned | 2.4189 | 3.1296 | 3.1635 |
| 27.7M | Mixed | SuperBPE+ X adaptive | 2.5138 | 3.2035 | 3.2376 |
| 27.7M | Mixed | SuperBPE+ X parallel | 2.5451 | 3.2329 | 3.2686 |
| 117.5M | Romanian | SuperBPE B | 3.0059 | 3.8571 | 4.0085 |
| 117.5M | Romanian | SuperBPE+ X | 3.0537 | 3.9137 | 4.0722 |
| 117.5M | Mixed | SuperBPE B | 2.5704 | 3.3187 | 3.3268 |
| 117.5M | Mixed | SuperBPE+ X | 2.4481 | 3.1731 | 3.2004 |
| 117.5M | Mixed | SuperBPE+ X learned | 2.4208 | 3.1460 | 3.1825 |
| 117.5M | Mixed | SuperBPE+ X adaptive | 2.5654 | 3.2677 | 3.2929 |
| 117.5M | Mixed | SuperBPE+ X parallel | 2.5544 | 3.2450 | 3.2684 |

At 117.5M, the original X scored higher loss than B on all three sources after Romanian-only training and lower loss on all three after mixed training. At 27.7M, the earlier trial already favored X on maths, with code nearly tied. The training texts, batching and checkpoint precision also changed. The evidence supports testing the mixed recipe at larger budgets. It cannot establish how much each change contributed or rule out regressions in untested languages.

## Training budgets

| Model | Equal-byte positions | Equal-byte padded | Fixed positions | Fixed bytes |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B | 283,506 | 456,064 | 259,194 | 1,439,058 |
| SuperBPE+ X | 265,028 | 429,952 | 259,194 | 1,535,307 |
| SuperBPE+ X learned | 262,637 | 428,288 | 259,194 | 1,545,822 |
| SuperBPE+ X adaptive | 263,422 | 429,824 | 259,194 | 1,542,504 |
| SuperBPE+ X parallel | 263,422 | 429,824 | 259,194 | 1,542,504 |

All models in the two equal-byte trials see the same 1,556,480 bytes. Position counts depend on the encoding and stay constant across model sizes. The fixed-target trial has 393,216 padded slots for each model and takes the longest common target count up to 96 positions per window. It exposes more text to X. The extra prediction heads have a computational cost in both designs.

## CPU encoding and decoding

| Model | Modified positions | Encode MB/s | Decode MB/s | Prefix reuse |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B | — | 4.12 | 34.96 | 99.620% |
| SuperBPE+ X | 16.85% | 1.04 | 8.07 | 99.587% |
| SuperBPE+ X learned | 23.78% | 1.24 | 6.86 | 99.582% |
| SuperBPE+ X adaptive | 8.65% | 1.13 | 10.21 | 99.584% |
| SuperBPE+ X parallel | 8.65% | 1.13 | 10.21 | 99.584% |

The [portable CPU benchmark](coverage.json) takes the median of three passes over the normalized public documents. Modified positions use at least one nonzero field. Prefix reuse counts unchanged positions over 14,633 continuations. SuperBPE+ X parallel uses the adaptive encoder, so both rows share one measurement. The GPU measurements below time the separate decoder heads.

## Decoding and small task probes

| Model | Small first (ms) | Step (ms) | Bytes | Large first (ms) | Step (ms) | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B | 10.77 | 10.27 | 32 | 29.66 | 23.09 | 38 |
| SuperBPE+ X | 11.21 | 10.35 | 82 | 23.13 | 27.83 | 94 |
| SuperBPE+ X learned | 11.29 | 10.76 | 43 | 32.03 | 25.34 | 127 |
| SuperBPE+ X adaptive | 9.97 | 10.06 | 50 | 25.56 | 25.88 | 32 |
| SuperBPE+ X parallel | 9.41 | 9.96 | 42 | 23.21 | 25.57 | 32 |

The [RTX 3090 measurements](runtime.json) use a single [Romanian prompt](../../data/toy.txt), batch size one and seed 42. The first column for each size is prefill through the first generated position in milliseconds. Step is milliseconds per subsequent position with a KV cache. Both use the median of five synchronized trials after warm-up. Bytes counts the UTF-8 output for 32 generated positions. These continuations differ, so milliseconds per position cannot determine time to solve a task. Measurements exclude tokenization and run on a shared host.

Across all 30 checkpoints, the copy and addition probes returned **0 exact answers in 3,840 attempts**. Each seed and model saw 64 four-digit copies and 64 two-digit additions. We compared the first integer after optional whitespace within six greedy positions. None of the loss scores are evidence of useful arithmetic or instruction following.

[CPU cache experiment](../../docs/x-stream.md) · [Serial measurements](cache-serial.json) · [Parallel measurements](cache-parallel.json) · [Transformers integration](../../docs/x-hf.md)

## Live engine checks

The [local adapters](../../docs/x-serving.md) stream structured positions. Each trained checkpoint generated eight positions on seven requests per engine. The controlled serial fixture forced all three modifiers on three requests. Counts show exact position matches against PyTorch.

| Checkpoint | vLLM 0.36.0 | SGLang 1.0.1 |
| --- | ---: | ---: |
| SuperBPE+ X learned | [56/56](vllm-learned.json) | [56/56](sglang-learned.json) |
| SuperBPE+ X parallel | [56/56](vllm-parallel.json) | [56/56](sglang-parallel.json) |
| Controlled fixture | [24/24](vllm-fixture.json) | [24/24](sglang-fixture.json) |

## Earlier results

The [matched Romanian leaderboard](../experiments.md#language-model-screen) adds eight new full-batch X runs to the 44 flat controls. Those new runs use the same Romanian windows as the controls. The mixed training rows above and the first B and X study each use their own protocol.

The [historical replay](historical.json) covers 44 checkpoints from the [base comparison](../plus/replay-proxy.json) and 8 from the first B and X trials at [27.7M](../plus/x-proxy.json) and [117.5M](../plus/x-proxy-large.json). After checking weight hashes and rescoring the original windows, the largest absolute difference was 8.9e-16 BPB.

The [base tokenizer replay](replay/) includes [CPU throughput](replay/throughput.json), [extended text](replay/cpu.json), [runtime backends](replay/runtime.json), [appends](replay/streaming.json), [synthetic CUDA trials](replay/cuda.json) and [word-rate estimates](replay/projection.json). The projections assume flat IDs and exclude the cost of X modifier heads. Use the measured X timings above for comparisons.

# RAI Experiment 2 · bits per byte

Tables excerpted from [pax-k/rai](https://github.com/pax-k/rai/blob/16431bd151066d091f3fdf2b36875141c19779f5/reports/exp2/bpb.md), Apache-2.0. The tokenizer labels follow the [naming guide](../../README.md#how-to-read-a-tokenizer-name). The measurements are unchanged. The sample counts differ by vocabulary. The 96k release is seed 0. None of these checkpoints uses SuperBPE.

## Seed averages

| Tokenizer | vocab | seeds | web | wiki | legal_ws_collapsed | legal (rep) | books (rep) | en (rep) | code (rep) | maths (rep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BPE 64k · 70% Romanian · standard | 64,000 | 2 | 0.9748 | 1.1006 | 0.7372 | 0.6522 | 1.3327 | 0.9821 | 0.9575 | 0.8708 |
| BPE 96k (released) · 70% Romanian · standard | 96,000 | 2 | 0.9689 | 1.0996 | 0.7376 | 0.6480 | 1.3311 | 0.9760 | 0.9561 | 0.8679 |
| BPE 128k · 70% Romanian · standard | 128,000 | 1 | 0.9653 | 1.0957 | 0.7354 | 0.6466 | 1.3260 | 0.9712 | 0.9555 | 0.8646 |

## Per-seed BPB

| Tokenizer | seed | web | wiki | legal_ws_collapsed | legal | books | en | code | maths |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPE 64k · 70% Romanian · standard | s0 | 0.9739 | 1.0989 | 0.7352 | 0.6513 | 1.3323 | 0.9806 | 0.9557 | 0.8692 |
| BPE 64k · 70% Romanian · standard | s1 | 0.9756 | 1.1023 | 0.7393 | 0.6531 | 1.3331 | 0.9835 | 0.9593 | 0.8725 |
| BPE 96k (released) · 70% Romanian · standard | s0 | 0.9673 | 1.0950 | 0.7332 | 0.6458 | 1.3272 | 0.9740 | 0.9533 | 0.8646 |
| BPE 96k (released) · 70% Romanian · standard | s1 | 0.9706 | 1.1042 | 0.7420 | 0.6503 | 1.3349 | 0.9780 | 0.9590 | 0.8711 |
| BPE 128k · 70% Romanian · standard | s0 | 0.9653 | 1.0957 | 0.7354 | 0.6466 | 1.3260 | 0.9712 | 0.9555 | 0.8646 |

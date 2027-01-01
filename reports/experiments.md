# SuperBPE experiment record

The package loads **SuperBPE B Unicode · 65% Romanian · digits + hyphens** by default. One model position holds a token ID in the flat models or four fields in [SuperBPE+ X](../README.md#what-x-costs-in-training-and-inference). The released RAI reference is **BPE 96k (released) · 70% Romanian · standard**. [Architecture](../README.md#how-superbpe-works) · [Tokenizer files](../docs/model-index.md)

The archived experiment extends beyond the three public corpora. Each column gives pooled position counts. A position is one token ID or one four-field X tuple. Lower is shorter. X adaptive and parallel share an encoder. A dash means that the original run did not include that probe. Web and English use recovered split hashes. Code and maths match published sizes, with weaker overlap protection for the 70% Romanian mix. RAI108 pairs the passage and question, then repeats with accents stripped. Its token length is independent of task accuracy. The four single-rule controls did not undergo the full experiment.

| Tokenizer | Public | Web | English | Code | Maths | RAI108 | Stripped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BPE 96k · 70% Romanian · digits | 2,554,769 | 1,057,792 | 217,479 | 282,839 | 299,479 | — | — |
| BPE 96k · 70% Romanian · hyphens | 2,636,909 | 1,066,852 | 222,562 | 291,037 | 314,817 | — | — |
| BPE 96k · 65% Romanian · digits | 2,547,233 | 1,060,216 | 214,233 | 282,259 | 285,458 | — | — |
| BPE 96k · 65% Romanian · hyphens | 2,629,904 | 1,069,269 | 219,299 | 290,355 | 300,652 | — | — |
| BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 1,049,579 | 217,406 | 282,942 | 299,894 | 3,865 | 3,882 |
| SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 863,281 | 189,229 | 268,816 | 270,633 | 3,280 | 3,334 |
| SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 872,851 | 190,441 | 267,735 | 270,471 | 3,318 | 3,354 |
| SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 893,088 | 193,741 | 268,999 | 272,995 | 3,387 | 3,414 |
| BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1,074,951 | 222,652 | 290,931 | 314,774 | 4,127 | 4,146 |
| SuperBPE A · 70% Romanian · standard | 2,336,254 | 880,230 | 194,247 | 276,153 | 285,367 | 3,534 | 3,588 |
| SuperBPE B · 70% Romanian · standard | 2,341,885 | 890,662 | 195,753 | 275,440 | 285,719 | 3,580 | 3,620 |
| SuperBPE C · 70% Romanian · standard | 2,373,149 | 911,649 | 199,050 | 276,855 | 288,115 | 3,647 | 3,675 |
| BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1,052,030 | 214,126 | 282,301 | 285,319 | 3,871 | 3,893 |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 869,332 | 181,419 | 268,514 | 242,158 | 3,298 | 3,374 |
| SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 878,970 | 183,407 | 266,468 | 245,446 | 3,340 | 3,398 |
| SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 898,765 | 187,026 | 267,719 | 250,527 | 3,407 | 3,436 |
| BPE 96k · 65% Romanian · standard | 2,645,566 | 1,077,439 | 219,351 | 290,232 | 300,777 | 4,126 | 4,155 |
| SuperBPE A · 65% Romanian · standard | 2,332,905 | 886,310 | 186,490 | 275,686 | 257,122 | 3,553 | 3,631 |
| SuperBPE B · 65% Romanian · standard | 2,342,521 | 896,951 | 188,546 | 274,319 | 260,774 | 3,595 | 3,648 |
| SuperBPE C · 65% Romanian · standard | 2,371,093 | 917,079 | 192,346 | 275,756 | 266,031 | 3,677 | 3,704 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 2,240,189 | 878,875 | 183,361 | 266,288 | 245,118 | 3,340 | 3,398 |
| SuperBPE+ X | 2,056,297 | 812,781 | 171,227 | 251,740 | 230,933 | 3,025 | 3,093 |
| SuperBPE+ X learned | 2,037,968 | 804,528 | 169,391 | 250,361 | 229,895 | 2,997 | 3,036 |
| SuperBPE+ X adaptive | 2,046,606 | 807,044 | 169,791 | 251,189 | 230,373 | 2,999 | 3,043 |
| SuperBPE+ X parallel | 2,046,606 | 807,044 | 169,791 | 251,189 | 230,373 | 2,999 | 3,043 |

## What stage two changes

Savings compare each configuration against its own 96k BPE. X starts from B Unicode, so the X rows include both stages and the structured extension. The last two columns describe flat merges only. [X field usage and savings over B](structured/mixed/README.md). Longer counts documents where the parent wins. The word probe appends text to 500 prompts. Tail counts learned entries observed at least once on public data. Phrase share is the fraction of gross second-stage replacements attributable to tokens containing letters on both sides of whitespace.

| Tokenizer | Saved | 95% interval (%) | Longer | Triples | Changed / 500 | Tail used | Phrase share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 11.79% | 10.74–12.85 | 164 | 515 | 84 | 18,736 | 70.0% |
| SuperBPE B · 70% Romanian · digits + hyphens | 11.67% | 10.73–12.60 | 93 | 824 | 72 | 10,383 | 70.9% |
| SuperBPE C · 70% Romanian · digits + hyphens | 10.54% | 9.75–11.32 | 55 | 950 | 54 | 5,555 | 68.6% |
| SuperBPE A · 70% Romanian · standard | 11.92% | 10.89–12.99 | 146 | 0 | 84 | 18,788 | 69.0% |
| SuperBPE B · 70% Romanian · standard | 11.71% | 10.79–12.62 | 86 | 0 | 73 | 10,448 | 69.2% |
| SuperBPE C · 70% Romanian · standard | 10.53% | 9.75–11.30 | 57 | 0 | 55 | 5,596 | 66.5% |
| SuperBPE A · 65% Romanian · digits + hyphens | 11.70% | 10.64–12.76 | 174 | 798 | 82 | 17,940 | 69.4% |
| SuperBPE B · 65% Romanian · digits + hyphens | 11.43% | 10.53–12.35 | 96 | 1000 | 72 | 9,803 | 70.1% |
| SuperBPE C · 65% Romanian · digits + hyphens | 10.35% | 9.54–11.14 | 50 | 1000 | 55 | 5,256 | 67.9% |
| SuperBPE A · 65% Romanian · standard | 11.82% | 10.76–12.83 | 158 | 0 | 84 | 17,988 | 68.4% |
| SuperBPE B · 65% Romanian · standard | 11.45% | 10.53–12.35 | 102 | 0 | 72 | 9,863 | 68.4% |
| SuperBPE C · 65% Romanian · standard | 10.37% | 9.60–11.13 | 53 | 0 | 57 | 5,302 | 65.8% |
| SuperBPE+ X | 18.77% | 17.84–19.58 | 6 | 1000 | 72 | — | — |
| SuperBPE+ X learned | 19.49% | 18.59–20.29 | 5 | 1000 | 72 | — | — |
| SuperBPE+ X adaptive | 19.15% | 18.24–19.97 | 6 | 1000 | 72 | — | — |
| SuperBPE+ X parallel | 19.15% | 18.24–19.97 | 6 | 1000 | 72 | — | — |

## CPU and cache behavior

The [matched sample](structured/runtime.json) compares B Unicode and X on the same 1.94 MB batch with six workers. The accelerated path uses Cython for B and Python for X packing. Decode uses that path. Append measures the speedup for extending 512 prompts by 80 characters. Reuse measures unchanged positions on 14,633 continuations. Adaptive and parallel share CPU work. [All 62 on 90 documents](comparison.md#cpu-throughput).

| Tokenizer | Portable MB/s | Accelerated MB/s | Decode MB/s | Append | Reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 3.30 | 3.81 | 29.65 | 5.86× | 99.620% |
| SuperBPE+ X | 0.83 | 0.86 | 6.23 | 10.82× | 99.587% |
| SuperBPE+ X learned | 1.00 | 1.02 | 5.29 | 12.82× | 99.581% |
| SuperBPE+ X adaptive | 0.72 | 0.92 | 7.01 | 11.61× | 99.584% |
| SuperBPE+ X parallel | 0.72 | 0.92 | 7.01 | 11.61× | 99.584% |

### Earlier flat implementation study

Same-run encoding and direct decoding in MB/s. The original implementation retains offsets. Portable and compiled paths request IDs only. Normalized skips text normalization. Append compares a batch of 512 cached prompts against full re-encoding. Reuse comes from a distinct 14,633-word-continuation test. These are CPU operations.

| Tokenizer | Original | Portable | Compiled | Normalized | Decode | Append | Reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 3.51 | 4.16 | 4.76 | 5.53 | 32.21 | 7.10× | 99.529% |
| SuperBPE B · 70% Romanian · digits + hyphens | 3.28 | 4.00 | 4.62 | 5.19 | 34.68 | 6.84× | 99.601% |
| SuperBPE C · 70% Romanian · digits + hyphens | 3.00 | 3.65 | 4.53 | 5.42 | 36.85 | 6.53× | 99.681% |
| SuperBPE A · 70% Romanian · standard | 3.43 | 3.97 | 4.50 | 5.35 | 36.75 | 6.82× | 99.547% |
| SuperBPE B · 70% Romanian · standard | 3.36 | 3.95 | 4.56 | 5.39 | 27.51 | 6.71× | 99.619% |
| SuperBPE C · 70% Romanian · standard | 3.53 | 4.05 | 4.69 | 5.24 | 40.47 | 6.33× | 99.695% |
| SuperBPE A · 65% Romanian · digits + hyphens | 3.54 | 4.20 | 4.85 | 5.50 | 35.12 | 7.49× | 99.542% |
| SuperBPE B · 65% Romanian · digits + hyphens | 3.52 | 4.10 | 4.95 | 5.67 | 40.23 | 7.02× | 99.620% |
| SuperBPE C · 65% Romanian · digits + hyphens | 3.13 | 3.82 | 4.73 | 5.56 | 36.96 | 7.21× | 99.697% |
| SuperBPE A · 65% Romanian · standard | 3.44 | 4.02 | 4.57 | 5.36 | 36.93 | 7.44× | 99.562% |
| SuperBPE B · 65% Romanian · standard | 2.87 | 3.52 | 3.76 | 4.64 | 27.50 | 7.43× | 99.637% |
| SuperBPE C · 65% Romanian · standard | 3.26 | 3.86 | 4.68 | 5.48 | 37.69 | 7.18× | 99.709% |

## Language-model screen

The chart ranks 30 configurations by mean bits per UTF-8 byte (BPB). Lower is better. Both seeds saw the same 4,096 FineWeb-2 windows and 256 updates. [Sources and shared documents](../docs/training-data.md#what-trained-the-small-language-models). Four rows use BPE, fourteen use SuperBPE and eight repeat SuperBPE with composed initial embeddings. The four X models add 17,442 parameters over B Unicode and score all four fields jointly. Training positions and padding vary. See the [matched protocol](../docs/benchmarks.md#equal-byte-language-model-proxy). The separate [mixed-domain trials](structured/mixed/README.md) use different windows and budgets.

![Two seeds per BPE, SuperBPE and SuperBPE+ X configuration](figures/quality.svg)

| Tokenizer | Embeddings | Seed 42 | Seed 73 | Mean BPB ↓ | Stripped | Δ vs released | Training positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | Structured | 2.6931 | 2.7053 | 2.6992 | 2.8154 | -0.0590 | 246,852 |
| SuperBPE+ X | Structured | 2.7304 | 2.7218 | 2.7261 | 2.8482 | -0.0321 | 249,420 |
| SuperBPE C · 65% Romanian · standard | Random | 2.7557 | 2.7479 | 2.7518 | 2.8686 | -0.0064 | 281,174 |
| SuperBPE C · 70% Romanian · standard | Random | 2.7475 | 2.7568 | 2.7521 | 2.8724 | -0.0061 | 279,694 |
| SuperBPE+ X parallel | Structured | 2.7562 | 2.7483 | 2.7523 | 2.8731 | -0.0059 | 247,743 |
| BPE 96k · 65% Romanian · standard | Random | 2.7690 | 2.7436 | 2.7563 | 2.8719 | -0.0019 | 330,254 |
| BPE 96k (released) · 70% Romanian · standard | Random | 2.7551 | 2.7614 | 2.7582 | 2.8755 | +0.0000 | 329,772 |
| BPE 96k · 65% Romanian · digits + hyphens | Random | 2.7699 | 2.7512 | 2.7605 | 2.8740 | +0.0023 | 322,196 |
| SuperBPE+ X adaptive | Structured | 2.7690 | 2.7579 | 2.7634 | 2.8838 | +0.0052 | 247,743 |
| SuperBPE C · 70% Romanian · digits + hyphens | Composed | 2.7654 | 2.7664 | 2.7659 | 2.8878 | +0.0077 | 273,830 |
| SuperBPE B · 70% Romanian · standard | Random | 2.7655 | 2.7671 | 2.7663 | 2.8876 | +0.0081 | 273,146 |
| SuperBPE B · 65% Romanian · standard | Random | 2.7804 | 2.7646 | 2.7725 | 2.8904 | +0.0143 | 274,830 |
| SuperBPE B · 70% Romanian · digits + hyphens | Composed | 2.7742 | 2.7760 | 2.7751 | 2.8961 | +0.0169 | 267,520 |
| BPE 96k · 70% Romanian · digits + hyphens | Random | 2.7890 | 2.7692 | 2.7791 | 2.8974 | +0.0209 | 321,647 |
| SuperBPE C · 65% Romanian · digits + hyphens | Composed | 2.7847 | 2.7758 | 2.7802 | 2.8983 | +0.0220 | 275,355 |
| SuperBPE A · 70% Romanian · standard | Random | 2.7824 | 2.7781 | 2.7803 | 2.9047 | +0.0220 | 269,871 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | Composed | 2.7975 | 2.7693 | 2.7834 | 2.9018 | +0.0256 | 269,180 |
| SuperBPE B · 65% Romanian · digits + hyphens | Composed | 2.8028 | 2.7670 | 2.7849 | 2.9036 | +0.0267 | 269,180 |
| SuperBPE C · 70% Romanian · digits + hyphens | Random | 2.7914 | 2.7804 | 2.7859 | 2.9071 | +0.0277 | 273,830 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | Composed | 2.7753 | 2.8020 | 2.7887 | 2.9084 | +0.0308 | 269,142 |
| SuperBPE C · 65% Romanian · digits + hyphens | Random | 2.7874 | 2.7987 | 2.7931 | 2.9106 | +0.0349 | 275,355 |
| SuperBPE B · 70% Romanian · digits + hyphens | Random | 2.7921 | 2.8002 | 2.7961 | 2.9195 | +0.0379 | 267,520 |
| SuperBPE A · 65% Romanian · standard | Random | 2.8041 | 2.7965 | 2.8003 | 2.9238 | +0.0421 | 271,498 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | Random | 2.8042 | 2.7968 | 2.8005 | 2.9196 | +0.0427 | 269,180 |
| SuperBPE B · 65% Romanian · digits + hyphens | Random | 2.7957 | 2.8067 | 2.8012 | 2.9211 | +0.0430 | 269,180 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | Random | 2.8148 | 2.7920 | 2.8034 | 2.9235 | +0.0456 | 269,142 |
| SuperBPE A · 65% Romanian · digits + hyphens | Random | 2.8175 | 2.8194 | 2.8185 | 2.9432 | +0.0603 | 266,154 |
| SuperBPE A · 65% Romanian · digits + hyphens | Composed | 2.8241 | 2.8212 | 2.8227 | 2.9480 | +0.0645 | 266,154 |
| SuperBPE A · 70% Romanian · digits + hyphens | Composed | 2.8228 | 2.8228 | 2.8228 | 2.9506 | +0.0646 | 264,484 |
| SuperBPE A · 70% Romanian · digits + hyphens | Random | 2.8250 | 2.8322 | 2.8286 | 2.9567 | +0.0704 | 264,484 |

[Detailed scores](experiment/summary.json) · [Paired comparisons](experiment/paired.json) · [Timing](experiment/runtime.json) · [GPU trials](experiment/cuda.json) · [Projections](experiment/projection.json) · [44 flat runs](experiment/proxy.json) · [Coverage runs](coverage/proxy.json) · [8 X runs](structured/proxy.json) · [Reproduction](../docs/benchmarks.md)

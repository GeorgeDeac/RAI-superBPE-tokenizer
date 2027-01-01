# SuperBPE merge selection at production vocabulary sizes

**SuperBPE B Unicode + regional became the default in v1.4.0.** It preserved all 96,512 existing ID meanings and shortened 807 documents without lengthening any. The balanced refit reduced the public token total at the same vocabulary size. The Unicode-only extension gave the lowest G2 fallback. The balanced refit with both extensions saved the most tokens overall, but lengthened some documents and changed existing IDs.

[How we trained and tested](../../docs/selection.md) · [Paired counts](counts.json) · [From-scratch model quality](../../docs/scratch.md) · [Test index](../../docs/benchmark-index.md)

![Public savings, G2 fallback and the 10% emoji stress test](coverage.svg)

## Compression and fallback

Savings compare 3,126 paired documents against SuperBPE B Unicode. Intervals resample whole documents 1,000 times. G2 weights five domains equally over 3,806 documents. Its fallback proxy counts IDs that decode individually with U+FFFD. Stripped overhead compares tokens per word without diacritics to the standard spelling. The emoji column uses 10% substitutions on 288 passages.

| Tokenizer | IDs | Public tokens ↓ | Saved [95% interval] | Longer docs ↓ | G2 fallback ↓ | Stripped overhead ↓ | Emoji fallback ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode | 96,512 | 2,240,189 | +0.000% [+0.000, +0.000] | 0 | 0.04108% | +0.986% | 8.612% |
| SuperBPE B balanced refit | 96,512 | 2,238,571 | +0.072% [+0.010, +0.145] | 514 | 0.04107% | +0.869% | 8.611% |
| SuperBPE B edit survival | 96,512 | 2,242,223 | -0.091% [-0.102, -0.078] | 586 | 0.04104% | +0.843% | 8.604% |
| SuperBPE B suffix families | 96,512 | 2,239,688 | +0.022% [-0.006, +0.051] | 416 | 0.04109% | +1.008% | 8.607% |
| SuperBPE B word boundaries | 96,512 | 2,240,240 | -0.002% [-0.020, +0.015] | 326 | 0.04108% | +0.972% | 8.612% |
| SuperBPE B word forms | 96,512 | 2,241,523 | -0.060% [-0.067, -0.052] | 566 | 0.04106% | +0.983% | 8.606% |
| SuperBPE B hybrid | 96,512 | 2,239,166 | +0.046% [-0.018, +0.117] | 573 | 0.04106% | +0.865% | 8.610% |
| SuperBPE B compact | 96,512 | 2,242,232 | -0.091% [-0.119, -0.064] | 691 | 0.03123% | +0.868% | 4.984% |
| SuperBPE B regional +512 | 97,024 | 2,237,193 | +0.134% [+0.111, +0.164] | 0 | 0.04042% | +1.000% | 8.619% |
| SuperBPE B Unicode +1,792 | 98,304 | 2,239,829 | +0.016% [+0.009, +0.025] | 0 | 0.02128% | +0.986% | 0.043% |
| SuperBPE B Unicode + regional | 98,304 | 2,236,619 | +0.159% [+0.132, +0.193] | 0 | 0.02198% | +1.006% | 1.563% |
| SuperBPE B balanced + extensions | 98,304 | 2,235,001 | +0.232% [+0.163, +0.304] | 372 | 0.02197% | +0.889% | 1.563% |
| SuperBPE B hybrid + extensions | 98,304 | 2,235,596 | +0.205% [+0.135, +0.278] | 416 | 0.02196% | +0.885% | 1.563% |
| RAI BPE 96k | 96,000 | 2,652,516 | — | — | 0.20520% | +0.298% | 8.023% |
| Neurograf 80k | 80,192 | 3,189,656 | — | — | 0.78485% | +0.730% | 7.043% |

Compared with the published [SuperBPE A leader](../../README.md#romanian-leaderboard), SuperBPE B balanced + extensions saved 0.012% of tokens (paired 95% interval -0.175% to +0.234%). The interval includes zero.

## Wording and prefix reuse

For 450 synthetic rewrites, movement is the mean absolute token change and survival tracks applied rules at aligned byte spans. The separate 414-sentence Romanian-RRT test strips diacritics and attempts one adjacent transposition. It counts final fitted merges at unchanged character positions. RAI108 movement uses stripped prompts. Word rollback covers 500 cuts and prefill averages all 2,500 appends.

| Tokenizer | Rewrite tokens ↓ | Movement ↓ | Rules kept ↑ | RRT roots kept ↑ | RAI108 movement ↓ | Word rollback ↓ | Prefill IDs ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode | 11,633 | 0.771 | 68.81% | 58.83% | 0.778 | 14.4% | 9.406 |
| SuperBPE B balanced refit | 11,613 | 0.762 | 69.06% | 60.03% | 0.713 | 14.4% | 9.401 |
| SuperBPE B edit survival | 11,637 | 0.776 | 68.42% | 59.52% | 0.750 | 14.4% | 9.407 |
| SuperBPE B suffix families | 11,596 | 0.769 | 69.24% | 59.36% | 0.722 | 14.2% | 9.412 |
| SuperBPE B word boundaries | 11,633 | 0.771 | 68.81% | 59.00% | 0.778 | 14.2% | 9.399 |
| SuperBPE B word forms | 11,633 | 0.771 | 68.81% | 58.93% | 0.769 | 14.4% | 9.409 |
| SuperBPE B hybrid | 11,629 | 0.776 | 68.80% | 60.14% | 0.713 | 14.0% | 9.403 |
| SuperBPE B compact | 11,624 | 0.787 | 68.80% | 60.15% | 0.713 | 14.0% | 9.414 |
| SuperBPE B regional +512 | 11,633 | 0.771 | 68.81% | 58.83% | 0.778 | 14.4% | 9.383 |
| SuperBPE B Unicode +1,792 | 11,613 | 0.749 | 68.81% | 58.83% | 0.778 | 14.4% | 9.396 |
| SuperBPE B Unicode + regional | 11,613 | 0.749 | 68.81% | 58.83% | 0.778 | 14.4% | 9.372 |
| SuperBPE B balanced + extensions | 11,593 | 0.740 | 69.06% | 60.03% | 0.713 | 14.4% | 9.367 |
| SuperBPE B hybrid + extensions | 11,609 | 0.753 | 68.80% | 60.14% | 0.713 | 14.0% | 9.369 |
| RAI BPE 96k | 13,155 | 0.824 | — | — | 0.435 | 0.0% | 10.864 |
| Neurograf 80k | 12,901 | 1.700 | — | — | 0.472 | 0.0% | 10.865 |

## Inflected words

Each Romanian-RRT lemma and part of speech contributes its distinct lowercase forms. We score 2,349 forms in 869 families, alone and after one space. The interval estimates the change in tokens per isolated form against SuperBPE B Unicode with 2,000 paired family resamples. The separate G2 columns use its 48 inflected forms and its clitic probes.

| Tokenizer | RRT alone ↓ | 95% change interval | RRT after space ↓ | G2 alone ↓ | G2 in context ↓ | G2 clitics ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B balanced refit | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B edit survival | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B suffix families | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B word boundaries | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B word forms | 2.079 | [-0.113, -0.084] | 1.137 | 2.38 | 1.35 | 1.50 |
| SuperBPE B hybrid | 2.116 | [-0.073, -0.049] | 1.137 | 2.44 | 1.35 | 1.50 |
| SuperBPE B compact | 2.116 | [-0.073, -0.049] | 1.137 | 2.44 | 1.35 | 1.50 |
| SuperBPE B regional +512 | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B Unicode +1,792 | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B Unicode + regional | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B balanced + extensions | 2.178 | [+0.000, +0.000] | 1.137 | 2.52 | 1.35 | 1.50 |
| SuperBPE B hybrid + extensions | 2.116 | [-0.073, -0.049] | 1.137 | 2.44 | 1.35 | 1.50 |
| RAI BPE 96k | 2.090 | [-0.107, -0.067] | 1.098 | 2.48 | 1.31 | 2.20 |
| Neurograf 80k | 2.012 | [-0.194, -0.137] | 1.084 | 2.19 | 1.23 | 2.20 |

![Isolated and space-prefixed forms](forms.svg)

## Deferred prefill

![How delaying one or two tokens affects unfinished prompts](prefill.svg)

Each row uses SuperBPE B Unicode + regional. The total includes initial prefill and the final update. Delaying work leaves the tokenizer output unchanged. It can reduce the work discarded and increase the work left when the final chunk arrives. These are token counts.

| Deferred IDs | Rollbacks ↓ | Discarded IDs ↓ | Final prefill IDs ↓ | Total processed IDs ↓ |
|---:|---:|---:|---:|---:|
| 0 | 546 | 682 | 23,430 | 68,887 |
| 1 | 128 | 136 | 25,384 | 68,341 |
| 2 | 6 | 8 | 27,732 | 68,213 |

## Translation, held-out text and proxy training

The same checkpoints ran through [all 12 suites](../../docs/experiments.md). Romanian totals use 2,009 FLORES-200 and 1,999 WMT16 sentences. The regional column sums German, Hungarian, Ukrainian, Serbian and Bulgarian on FLORES-200 and compares against SuperBPE B Unicode. The four held-out domains contain 2,250 documents. Positive savings mean fewer tokens.

| Tokenizer | FLORES-200 ↓ | WMT16 ↓ | Regional savings ↑ | Held-out tokens ↓ | Proxy BPB 42 ↓ | Proxy BPB 73 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode | 47,976 | 43,938 | +0.000% | 1,573,642 | 2.81478 | 2.79197 |
| SuperBPE B balanced refit | 48,083 | 43,963 | +0.013% | 1,574,147 | 2.80318 | 2.77232 |
| SuperBPE B edit survival | 48,065 | 44,003 | +0.007% | 1,573,552 | 2.80482 | 2.78335 |
| SuperBPE B suffix families | 47,913 | 43,867 | -0.009% | 1,574,147 | 2.80954 | 2.80033 |
| SuperBPE B word boundaries | 48,042 | 43,961 | +0.019% | 1,573,882 | 2.80522 | 2.80971 |
| SuperBPE B word forms | 48,044 | 44,003 | -0.003% | 1,575,406 | 2.80175 | 2.79837 |
| SuperBPE B hybrid | 48,109 | 43,991 | +0.013% | 1,575,014 | 2.78045 | 2.78224 |
| SuperBPE B compact | 48,140 | 44,025 | +1.716% | 1,575,385 | 2.80087 | 2.77746 |
| SuperBPE B regional +512 | 47,965 | 43,934 | +15.555% | 1,573,258 | 2.79156 | 2.78135 |
| SuperBPE B Unicode +1,792 | 47,976 | 43,938 | +1.803% | 1,571,727 | 2.78675 | 2.78760 |
| SuperBPE B Unicode + regional | 47,965 | 43,934 | +15.876% | 1,571,683 | 2.79138 | 2.79182 |
| SuperBPE B balanced + extensions | 48,072 | 43,959 | +15.887% | 1,572,188 | 2.80640 | 2.79677 |
| SuperBPE B hybrid + extensions | 48,098 | 43,987 | +15.887% | 1,573,055 | 2.77887 | 2.78339 |

**7 of 12 candidates** met both [v1.3.0 limits](../../docs/experiments.md#resume-check-regressions-and-promote). Neither public token count nor G2 fallback could increase relative to SuperBPE B Unicode. These limits do not test model quality or ID compatibility.

Each [small decoder](../../docs/benchmarks.md#equal-byte-language-model-proxy) started with random embeddings. Equal input bytes leave different token counts, and changing vocabulary size changes parameter count. The Rai-150M study is separate. The [machine-readable results](counts.json) also include integration, CPU timing, FLORES+, all-subset totals and GPU projections from one shared set of nine CUDA trials. Individual CPU runs used two OpenMP workers under concurrent load. Use the matched [six-worker comparison](../leaderboards/throughput.md) for rankings.

## CPU encoding

[![Selected results from the 58-tokenizer replay](cpu.svg)](cpu.md)

The [current 59-tokenizer ranking](../leaderboards/throughput.md) includes the regional default. The [earlier timing study](../../docs/encoding-optimization.md) used SuperBPE B Unicode and a new optional encoder. It includes a [58-tokenizer table](cpu.md) and a separate comparison against the experimental Rust implementation.

## Interpretation

These exploratory intervals describe the sampled items. They do not adjust for choosing among multiple recipes. Some candidate changes improve one set and regress on another. The [Rai-150M screen](../../docs/scratch.md) covers both Unicode tokenizers, the balanced refit and released RAI BPE 96k. Other refits and extensions have no equivalent downstream result.

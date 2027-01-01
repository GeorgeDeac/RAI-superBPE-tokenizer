# Romanian and English on FLORES+ devtest

[All 55 PR rows](frozen.md) · [57 with coverage profiles](extended.md) · [PR verification](pr-check.csv) · [Methods and replay](../../docs/flores-plus.md)

**Romanian took more tokens overall but fewer tokens per word for 10 of the 55 tokenizers.** The 1,012 pairs contain 23,777 Romanian words and 22,165 English words under the G2 rule. SuperBPE B uses 24,581 Romanian tokens and 23,573 English tokens, a **+4.28% raw gap**. Dividing by words gives 1.0338 versus 1.0635 tokens per word, or **−2.79% overhead**.

We adapt [Alostad and Almutairi’s method](https://doi.org/10.3390/bdcc10100356) to these translations. Fertility (FR) counts tokens per word and compression rate (CR) counts characters per token. Token overhead (TO) measures the percentage change in FR from English to Romanian.

## Frozen comparison · 55 tokenizers

The local replay matches [tokenizer-bakeoff PR #5](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/5) on **55/55** rows, including both token totals, RO/EN ratio and both endpoints of the paired 95% interval at six decimals. We used 54 registry adapters and an authorized local EuroLLM-9B tokenizer from ModelScope. Its counts match the gated row. This replay does not establish file identity with the gated Hub release.

![Raw token gap and word-adjusted overhead for eleven of the frozen tokenizers, with article bootstrap intervals](overhead.svg)

- **Translation length.** EuroLLM-9B has a +43.74% raw gap and +34.00% overhead per word. SuperBPE C at 70% Romanian comes closest to equal token totals (+0.29%), yet its overhead per word is −6.51%.
- **Efficiency.** SuperBPE A at 70% Romanian uses the fewest Romanian tokens (24,020). ROEN EN SB 200k uses the fewest English tokens (19,855) and 50,997 Romanian tokens. ROEN Ent SB 128k has the lowest combined total (46,717) and the closest per-word parity (+0.07%).
- **Paired direction.** For SuperBPE B, Romanian needs more tokens in 194 of 281 articles and fewer tokens per word in 168. The corresponding rank-biserial effects and adjusted p-values are +0.617 / 2.34e-16 for totals and −0.339 / 9.93e-05 for fertility.

### How much does SuperBPE B save?

SuperBPE B ranks 8th on Romanian, 7th on English and 5th on the combined total. Positive savings mean SuperBPE B uses fewer tokens than the reference. Intervals use 10,000 paired article draws. Each adjacent r / p column gives the rank-biserial effect of **candidate minus reference** on article fertility and the adjusted two-sided Wilcoxon p-value. Negative r favors the candidate.

| Reference | RO saved % [95%] | FR r / p | EN saved % [95%] | FR r / p |
|---|---:|---:|---:|---:|
| SuperBPE A · 70% RO | −2.34% [−2.68, −2.00] | +0.766 / 9.05e-22 | +3.39% [+3.06, +3.72] | −0.929 / 8.85e-34 |
| SuperBPE A · 65% RO | −1.52% [−1.85, −1.20] | +0.591 / 1.42e-11 | −0.87% [−1.17, −0.58] | +0.406 / 0.000826 |
| ROEN Ent SB 128k | −1.63% [−2.34, −0.91] | +0.443 / 6.96e-06 | −4.62% [−5.36, −3.88] | +0.775 / 1.89e-24 |
| RAI BPE 96k | +20.16% [+19.55, +20.78] | −1.000 / 6.95e-44 | +17.54% [+16.97, +18.12] | −1.000 / 6.95e-44 |
| EuroLLM 9B · local | +40.78% [+40.16, +41.41] | −1.000 / 6.95e-44 | +18.36% [+17.72, +19.00] | −1.000 / 7.26e-44 |

### Differences across the frozen roster

Each Friedman test uses 281 matched articles and 54 degrees of freedom. Bonferroni adjustment covers six omnibus tests, all 8,910 between-tokenizer signed-rank tests together, and separately the 110 within-tokenizer language tests. At adjusted p < 0.05, 51 tokenizers differ across languages in article token count and 49 in fertility.

| Metric | Friedman χ² | Kendall’s W | Adjusted p | Significant pairs |
|---|---:|---:|---:|---:|
| RO fertility | 14,633.49 | 0.964 | <1e-300 | 1,424 / 1,485 |
| EN fertility | 14,210.40 | 0.936 | <1e-300 | 1,435 / 1,485 |
| RO compression | 14,633.49 | 0.964 | <1e-300 | 1,429 / 1,485 |
| EN compression | 14,210.40 | 0.936 | <1e-300 | 1,436 / 1,485 |
| Raw gap | 12,748.58 | 0.840 | <1e-300 | 1,335 / 1,485 |
| Overhead (TO) | 12,748.58 | 0.840 | <1e-300 | 1,336 / 1,485 |

Within each article, multiplying every tokenizer’s RO/EN ratio by the same word factor preserves ranks. FR and CR reverse the ordering within a language. These relationships explain the repeated Friedman statistics. Wilcoxon also uses the magnitudes of differences, so its counts can differ.

**Which differences hold up?** At 65% Romanian, SuperBPE B uses more tokens in both languages than SuperBPE A. Their overhead difference is inconclusive after correction (SuperBPE B minus SuperBPE A, r / p = +0.192 / 1). SuperBPE B has lower signed overhead than RAI BPE 96k (r / p = −0.493 / 7.63e-09), although RAI BPE is closer to zero. See [all SuperBPE B overhead contrasts](frozen.md#romanian-relative-to-english).

## Extended comparison · 57 tokenizers

**SuperBPE B Unicode ranks 8th in Romanian, 7th in English and 5th on the combined total.** It uses 24,575 Romanian and 23,567 English tokens. Its raw gap is +4.28% [+3.42, +5.16] and its per-word overhead is −2.79% [−3.80, −1.81]. Both intervals resample complete articles.

![Selected tokenizers ranked on combined tokens, with translation means and 95% article intervals](translation.svg)

SuperBPE B Reuse matches SuperBPE B on all 2,024 sequence lengths. SuperBPE B Unicode adds 512 vocabulary entries and saves six tokens in each language, affecting four articles per side. The two-sided exact fertility tests against SuperBPE B give p = 0.125 before correction and 1 after correction. The large signed effects reflect only four nonzero differences among 281 articles. The small rank change gives little evidence of a general length advantage.

<a id="how-much-does-b-unicode-save"></a>

### How much does SuperBPE B Unicode save?

| Reference | RO saved % [95%] | FR r / p | EN saved % [95%] | FR r / p |
|---|---:|---:|---:|---:|
| SuperBPE B · 96k | +0.02% [+0.004, +0.056] | −1.000 / 1 | +0.03% [+0.004, +0.059] | −1.000 / 1 |
| SuperBPE B Reuse | +0.02% [+0.004, +0.056] | −1.000 / 1 | +0.03% [+0.004, +0.059] | −1.000 / 1 |
| SuperBPE A · 70% RO | −2.31% [−2.66, −1.97] | +0.760 / 1.96e-21 | +3.41% [+3.08, +3.74] | −0.930 / 7.8e-34 |
| SuperBPE A · 65% RO | −1.50% [−1.82, −1.18] | +0.586 / 3.03e-11 | −0.84% [−1.14, −0.55] | +0.395 / 0.00205 |
| ROEN Ent SB 128k | −1.61% [−2.32, −0.87] | +0.441 / 9.61e-06 | −4.60% [−5.34, −3.85] | +0.774 / 2.19e-24 |
| RAI BPE 96k | +20.18% [+19.57, +20.81] | −1.000 / 7.47e-44 | +17.56% [+16.99, +18.14] | −1.000 / 7.47e-44 |
| EuroLLM 9B · local | +40.79% [+40.17, +41.42] | −1.000 / 7.47e-44 | +18.38% [+17.74, +19.02] | −1.000 / 7.8e-44 |

On this sample, SuperBPE B Unicode uses fewer tokens than RAI BPE 96k in both languages. Compared with SuperBPE B Unicode, SuperBPE A at 70% Romanian uses fewer Romanian tokens and more English ones. ROEN Ent SB 128k uses fewer tokens on both sides. The combined total counts each translation once, so an application’s language mix can change its preferred choice.

### Differences across the extended roster

The extension uses the same article blocks with 56 degrees of freedom. It has its own Bonferroni families of six, 9,576 and 114 tests. The 55 shared rows overlap the primary analysis.

| Metric | Friedman χ² | Kendall’s W | Adjusted p | Significant pairs |
|---|---:|---:|---:|---:|
| RO fertility | 15,145.36 | 0.962 | <1e-300 | 1,524 / 1,596 |
| EN fertility | 14,765.42 | 0.938 | <1e-300 | 1,541 / 1,596 |
| RO compression | 15,145.36 | 0.962 | <1e-300 | 1,533 / 1,596 |
| EN compression | 14,765.42 | 0.938 | <1e-300 | 1,542 / 1,596 |
| Raw gap | 13,079.07 | 0.831 | <1e-300 | 1,433 / 1,596 |
| Overhead (TO) | 13,079.07 | 0.831 | <1e-300 | 1,434 / 1,596 |

### Scope and data

The tokenizers vary in vocabulary, training mix and normalization. These measurements cover sequence length on translated text. They cannot establish decoding fidelity, runtime or downstream model quality. [G2 diagnostics](../g2-bakeoff/README.md) cover other properties. The [wider translation study](../parallel/README.md) includes the same devtest pairs, so the two studies overlap.

[55-row CSV](frozen.csv) · [55-row tests](frozen-tests.json.gz) · [57-row CSV](extended.csv) · [57-row tests](extended-tests.json.gz) · [Text-free inputs](../../data/flores-plus/) · [Definitions, sources and commands](../../docs/flores-plus.md)

# How much do Romanian rewrites change token counts?

The same tokenizer can be stable in tokens and less stable in percentage terms. SuperBPE B Unicode tied for the smallest absolute change but ranked 29th relative to starting length. It used 11,633 tokens across both versions. Released RAI BPE 96k used 13,155. The paired interval for the difference in mean absolute change includes zero.

![Selected tokenizers ranked by mean absolute change with and without cedilla spelling](rewrites.svg)

The 450 [synthetic pairs](../../data/romanian_pairs/README.md) have the same intended meaning and await independent review. Changes in length can cancel in the signed mean. We report three measures.

- **Net** averages variant minus standard tokens. **Absolute** averages the magnitudes of these differences.
- **Relative** divides the sum of absolute changes by the sum of standard tokens, expressed as a percentage. A short starting length can inflate this measure. P95 is the nearest-rank 95th percentile of absolute changes.
- **Size** counts tokens across both sides. A point is on the frontier when no eligible tokenizer does at least as well on size and absolute change and strictly better on one.

![All 67 tokenizers on size and mean absolute change](rewrites-frontier.svg)

## Why include a second ranking?

The default maps ş/ţ to ș/ț, so all 45 legacy-spelling controls contribute zero. Neurograf 80k preserves those spellings. They account for 397 of its 765 absolute token changes. Omitting those pairs shifts its mean from 1.700 to 0.909 and the default’s from 0.771 to 0.857. The separate Neurograf row with Romanian normalization is a local control.

Lab Unigram 32,768 emitted unknown IDs and failed normalized decoding on 60 variants. Its observed lengths remain visible in the descriptive ranks, but it cannot qualify for the frontier. Ranks count strictly better rows plus one before rounding. Ties share rank.

We resample whole families within each phenomenon 5,000 times with seed 20270101. The full set has 90 families in 14 strata. Omitting legacy spelling leaves 81 in 13 strata. All tokenizers use each draw together. Frontier frequency is the fraction of resamples in which a point qualifies. These descriptive comparisons leave the [original corrected tests](../sensitivity/README.md) intact.

## All 450 pairs

| Abs. rank | Tokenizer | Total IDs | Size rank | Net | Absolute | Relative | Rel. rank | P95 | Frontier |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | SuperBPE B · 65% Romanian · digits + hyphens | 11,633 | 4 | +0.340 | 0.771 | 6.045% | 29 | 3 | Yes |
| 1 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 11,633 | 4 | +0.340 | 0.771 | 6.045% | 29 | 3 | Yes |
| 1 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 11,633 | 4 | +0.340 | 0.771 | 6.045% | 29 | 3 | Yes |
| 1 | BPE 96k · 70% Romanian · digits | 12,565 | 18 | +0.104 | 0.771 | 5.544% | 7 | 3 | No |
| 5 | SuperBPE C · 65% Romanian · digits + hyphens | 11,666 | 7 | +0.227 | 0.773 | 6.019% | 26 | 3 | No |
| 6 | Early BPE 128k · 70% Romanian · standard | 12,983 | 22 | +0.096 | 0.776 | 5.394% | 2 | 3 | No |
| 7 | BPE 128k · 70% Romanian · standard | 12,922 | 21 | +0.080 | 0.778 | 5.432% | 4 | 3 | No |
| 8 | BPE 96k · 65% Romanian · digits | 12,588 | 19 | +0.093 | 0.787 | 5.643% | 11 | 3 | No |
| 9 | SuperBPE B · 70% Romanian · digits + hyphens | 11,467 | 3 | +0.327 | 0.793 | 6.307% | 45 | 3 | Yes |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | 11,670 | 8 | +0.284 | 0.800 | 6.238% | 41 | 3 | No |
| 11 | Early BPE 64k · 70% Romanian · standard | 13,463 | 35 | +0.153 | 0.802 | 5.390% | 1 | 3 | No |
| 12 | Early BPE 96k · 47.5% Romanian · standard | 13,322 | 33 | +0.124 | 0.809 | 5.488% | 5 | 3 | No |
| 13 | BPE 96k · 47.5% Romanian · standard | 13,257 | 32 | +0.127 | 0.811 | 5.530% | 6 | 3 | No |
| 13 | SuperBPE A · 65% Romanian · digits + hyphens | 11,285 | 2 | +0.393 | 0.811 | 6.572% | 50 | 3 | Yes |
| 15 | BPE 64k · 47.5% Romanian · standard | 13,639 | 37 | +0.127 | 0.816 | 5.404% | 3 | 3 | No |
| 15 | Early BPE 96k · 70% Romanian · standard | 13,219 | 31 | +0.149 | 0.816 | 5.581% | 8 | 3 | No |
| 17 | Neurograf 80k · Romanian normalization | 12,504 | 15 | +0.129 | 0.818 | 5.914% | 24 | 3 | No |
| 18 | RAI BPE 96k (released) | 13,155 | 29 | +0.136 | 0.824 | 5.667% | 12 | 3 | No |
| 18 | SuperBPE A · 70% Romanian · digits + hyphens | 11,241 | 1 | +0.402 | 0.824 | 6.709% | 57 | 3 | Yes |
| 20 | BPE 128k · 47.5% Romanian · standard | 13,030 | 23 | +0.076 | 0.827 | 5.725% | 15 | 3 | No |
| 21 | BPE 64k · 70% Romanian · standard | 13,445 | 34 | +0.136 | 0.833 | 5.604% | 9 | 3 | No |
| 22 | SuperBPE B · 65% Romanian · standard | 12,238 | 12 | +0.404 | 0.836 | 6.238% | 40 | 3 | No |
| 22 | SuperBPE C · 65% Romanian · standard | 12,282 | 13 | +0.311 | 0.836 | 6.193% | 37 | 3 | No |
| 24 | BPE 96k · 65% Romanian · standard | 13,178 | 30 | +0.124 | 0.840 | 5.761% | 17 | 3 | No |
| 24 | BPE 96k · 70% Romanian · digits + hyphens | 12,522 | 16 | +0.013 | 0.840 | 6.040% | 27 | 3 | No |
| 26 | SuperBPE C · 70% Romanian · standard | 12,293 | 14 | +0.327 | 0.842 | 6.241% | 42 | 3 | No |
| 27 | Early BPE 128k · 47.5% Romanian · standard | 13,070 | 24 | +0.111 | 0.844 | 5.837% | 21 | 3 | No |
| 28 | Pilot BPE 96k · Wikipedia · digits | 13,113 | 27 | +0.136 | 0.851 | 5.869% | 22 | 3 | No |
| 29 | SuperBPE A · 65% Romanian · standard | 11,897 | 10 | +0.424 | 0.864 | 6.646% | 51 | 3 | No |
| 30 | BPE 96k · 65% Romanian · digits + hyphens | 12,532 | 17 | +0.013 | 0.867 | 6.227% | 39 | 3 | No |
| 31 | Pilot BPE 96k · Wikipedia · digits + hyphens | 13,090 | 25 | +0.111 | 0.876 | 6.043% | 28 | 3 | No |
| 31 | SuperBPE B · 70% Romanian · standard | 12,196 | 11 | +0.382 | 0.876 | 6.554% | 49 | 3 | No |
| 33 | SuperBPE A · 70% Romanian · standard | 11,843 | 9 | +0.438 | 0.896 | 6.921% | 59 | 3 | No |
| 34 | Pilot BPE 32k · Wikipedia · digits | 14,324 | 42 | +0.191 | 0.898 | 5.675% | 13 | 3 | No |
| 35 | Early BPE 64k · 47.5% Romanian · standard | 13,772 | 40 | +0.169 | 0.902 | 5.929% | 25 | 3 | No |
| 36 | BPE 96k · 70% Romanian · hyphens | 13,107 | 26 | +0.056 | 0.904 | 6.222% | 38 | 3 | No |
| 37 | Pilot BPE 32k · Wikipedia · digits + hyphens | 14,306 | 41 | +0.178 | 0.911 | 5.764% | 18 | 3 | No |
| 38 | Pilot BPE 96k · Wikipedia · standard | 13,708 | 39 | +0.178 | 0.916 | 6.046% | 32 | 3 | No |
| 39 | BPE 96k · 65% Romanian · hyphens | 13,122 | 28 | +0.044 | 0.920 | 6.320% | 46 | 3 | No |
| 40 | Pilot BPE 96k · Wikipedia · hyphens | 13,680 | 38 | +0.142 | 0.929 | 6.140% | 35 | 3 | No |
| 41 | Pilot BPE 32k · Wikipedia · standard | 14,855 | 48 | +0.216 | 0.953 | 5.814% | 19 | 3 | No |
| 42 | Pilot BPE 32k · Wikipedia · hyphens | 14,857 | 49 | +0.202 | 0.967 | 5.892% | 23 | 3 | No |
| 43 | OpenAI o200k_base | 17,159 | 54 | -0.638 | 1.087 | 5.606% | 10 | 3 | No |
| 44 | Qwen4 35B A3B · compat | 17,772 | 58 | -0.547 | 1.151 | 5.750% | 16 | 3 | No |
| 45 | Inkling 2 Mini | 17,806 | 59 | -0.502 | 1.169 | 5.834% | 20 | 3 | No |
| 46 | GLM 5.4 | 18,377 | 60 | -0.704 | 1.180 | 5.681% | 14 | 3 | No |
| 47 | Amazon Ergo | 16,908 | 51 | -0.364 | 1.218 | 6.420% | 48 | 3 | No |
| 48 | NemoChonk Nano 95B A7B Preview | 17,613 | 57 | -0.780 | 1.224 | 6.134% | 34 | 3 | No |
| 49 | Mistral Nemo · Tekken | 18,418 | 61 | -0.418 | 1.262 | 6.106% | 33 | 4 | No |
| 50 | RoGemma 2 9B · OpenLLM-Ro | 17,002 | 52 | -0.476 | 1.276 | 6.668% | 54 | 4 | No |
| 51 | EuroLLM 9B | 17,125 | 53 | -0.109 | 1.282 | 6.719% | 58 | 4 | No |
| 52 | Gemma 3 4B | 17,304 | 55 | -0.476 | 1.302 | 6.690% | 55 | 4 | No |
| 52 | Gemma 4 31B IT | 17,304 | 55 | -0.476 | 1.302 | 6.690% | 55 | 4 | No |
| 54 | Salamandra 2B | 15,262 | 50 | -0.040 | 1.342 | 7.906% | 60 | 3 | No |
| 55 | Kimi K3.1 Pro | 19,538 | 65 | -0.867 | 1.364 | 6.162% | 36 | 3 | No |
| 56 | DeepSeek V4.1 Flash | 19,304 | 62 | -0.876 | 1.391 | 6.356% | 47 | 3 | No |
| 57 | Qwen 2.5 7B | 19,949 | 66 | -0.896 | 1.420 | 6.279% | 43 | 3 | No |
| 57 | Qwen 3 8B | 19,949 | 66 | -0.896 | 1.420 | 6.279% | 43 | 3 | No |
| 59 | Llama 3 8B | 19,379 | 63 | -1.002 | 1.469 | 6.667% | 52 | 3 | No |
| 59 | RoLlama 3.1 8B · OpenLLM-Ro | 19,379 | 63 | -1.002 | 1.469 | 6.667% | 52 | 3 | No |
| 61 | Lab Unigram 32,768 · 5% stripped copies | 14,533 | 47 | +0.802 | 1.540 | 9.780% | 61 | 5 | Excluded |
| 62 | Neurograf 80k · original | 12,901 | 20 | +1.011 | 1.700 | 12.293% | 66 | 8 | No |
| 63 | Lab BPE 64,512 · 5% stripped copies | 13,567 | 36 | +1.073 | 1.793 | 12.336% | 67 | 8 | No |
| 63 | Lab BPE 32,768 · full Wikipedia refit | 14,339 | 43 | +1.073 | 1.793 | 11.648% | 62 | 8 | No |
| 63 | RAI Lab 300M · released BPE 32,768 | 14,339 | 43 | +1.073 | 1.793 | 11.648% | 62 | 8 | No |
| 66 | Lab BPE 32,768 · 5% stripped copies | 14,348 | 45 | +1.093 | 1.796 | 11.663% | 64 | 8 | No |
| 67 | Lab BPE 32,768 · no augmentation | 14,357 | 46 | +1.140 | 1.838 | 11.947% | 65 | 8 | No |

<details>
<summary><strong>Paired intervals, frontier frequency and decoding checks</strong></summary>

The difference is the row’s mean absolute change minus that of SuperBPE B Unicode. Positive values favor the default. Intervals are pointwise. The final three columns count texts with any raw change, differences after Romanian normalization, and at least one unknown ID. These counts can overlap.

| Rank | Tokenizer | Absolute 95% CI | Relative 95% CI (%) | Difference [95% CI] | Frontier draws | Changed | Loss | UNK |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | SuperBPE B · 65% Romanian · digits + hyphens | 0.624 to 0.922 | 4.87 to 7.26 | +0.000 [+0.000, +0.000] | 63.9% | 45 | 0 | 0 |
| 1 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 0.624 to 0.922 | 4.87 to 7.26 | +0.000 [+0.000, +0.000] | 63.9% | 45 | 0 | 0 |
| 1 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 0.624 to 0.922 | 4.87 to 7.26 | +0.000 [+0.000, +0.000] | 63.9% | 45 | 0 | 0 |
| 1 | BPE 96k · 70% Romanian · digits | 0.622 to 0.927 | 4.49 to 6.65 | +0.000 [-0.113, +0.118] | 32.9% | 45 | 0 | 0 |
| 5 | SuperBPE C · 65% Romanian · digits + hyphens | 0.624 to 0.927 | 4.87 to 7.25 | +0.002 [-0.071, +0.080] | 43.8% | 45 | 0 | 0 |
| 6 | Early BPE 128k · 70% Romanian · standard | 0.627 to 0.931 | 4.39 to 6.46 | +0.004 [-0.118, +0.131] | 15.8% | 45 | 0 | 0 |
| 7 | BPE 128k · 70% Romanian · standard | 0.622 to 0.942 | 4.37 to 6.57 | +0.007 [-0.111, +0.127] | 17.5% | 45 | 0 | 0 |
| 8 | BPE 96k · 65% Romanian · digits | 0.636 to 0.942 | 4.57 to 6.75 | +0.016 [-0.096, +0.131] | 5.0% | 45 | 0 | 0 |
| 9 | SuperBPE B · 70% Romanian · digits + hyphens | 0.636 to 0.956 | 5.03 to 7.62 | +0.022 [-0.031, +0.073] | 62.6% | 45 | 0 | 0 |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | 0.653 to 0.951 | 5.08 to 7.45 | +0.029 [-0.042, +0.102] | 10.8% | 45 | 0 | 0 |
| 11 | Early BPE 64k · 70% Romanian · standard | 0.660 to 0.951 | 4.42 to 6.40 | +0.031 [-0.078, +0.144] | 2.4% | 45 | 0 | 0 |
| 12 | Early BPE 96k · 47.5% Romanian · standard | 0.656 to 0.976 | 4.47 to 6.60 | +0.038 [-0.069, +0.147] | 0.2% | 45 | 0 | 0 |
| 13 | BPE 96k · 47.5% Romanian · standard | 0.651 to 0.978 | 4.46 to 6.68 | +0.040 [-0.069, +0.151] | 0.6% | 45 | 0 | 0 |
| 13 | SuperBPE A · 65% Romanian · digits + hyphens | 0.664 to 0.962 | 5.34 to 7.87 | +0.040 [-0.027, +0.109] | 72.1% | 45 | 0 | 0 |
| 15 | BPE 64k · 47.5% Romanian · standard | 0.660 to 0.982 | 4.38 to 6.52 | +0.044 [-0.069, +0.158] | 1.4% | 45 | 0 | 0 |
| 15 | Early BPE 96k · 70% Romanian · standard | 0.660 to 0.980 | 4.51 to 6.71 | +0.044 [-0.071, +0.160] | 0.7% | 45 | 0 | 0 |
| 17 | Neurograf 80k · Romanian normalization | 0.678 to 0.956 | 4.94 to 6.89 | +0.047 [-0.082, +0.180] | 14.1% | 45 | 0 | 0 |
| 18 | RAI BPE 96k (released) | 0.673 to 0.987 | 4.63 to 6.80 | +0.053 [-0.058, +0.169] | 0.0% | 45 | 0 | 0 |
| 18 | SuperBPE A · 70% Romanian · digits + hyphens | 0.673 to 0.978 | 5.46 to 8.01 | +0.053 [-0.009, +0.118] | 94.9% | 45 | 0 | 0 |
| 20 | BPE 128k · 47.5% Romanian · standard | 0.669 to 0.991 | 4.65 to 6.82 | +0.056 [-0.069, +0.182] | 0.4% | 45 | 0 | 0 |
| 21 | BPE 64k · 70% Romanian · standard | 0.678 to 1.000 | 4.58 to 6.72 | +0.062 [-0.040, +0.167] | 0.1% | 45 | 0 | 0 |
| 22 | SuperBPE B · 65% Romanian · standard | 0.678 to 1.000 | 5.04 to 7.49 | +0.064 [+0.004, +0.124] | 0.7% | 45 | 0 | 0 |
| 22 | SuperBPE C · 65% Romanian · standard | 0.678 to 1.004 | 5.01 to 7.48 | +0.064 [-0.027, +0.156] | 1.3% | 45 | 0 | 0 |
| 24 | BPE 96k · 65% Romanian · standard | 0.684 to 1.002 | 4.70 to 6.86 | +0.069 [-0.042, +0.182] | 0.0% | 45 | 0 | 0 |
| 24 | BPE 96k · 70% Romanian · digits + hyphens | 0.684 to 0.998 | 4.95 to 7.16 | +0.069 [-0.044, +0.189] | 2.2% | 45 | 0 | 0 |
| 26 | SuperBPE C · 70% Romanian · standard | 0.684 to 1.009 | 5.05 to 7.52 | +0.071 [-0.020, +0.160] | 0.1% | 45 | 0 | 0 |
| 27 | Early BPE 128k · 47.5% Romanian · standard | 0.698 to 1.004 | 4.83 to 6.92 | +0.073 [-0.047, +0.198] | 0.0% | 45 | 0 | 0 |
| 28 | Pilot BPE 96k · Wikipedia · digits | 0.707 to 1.002 | 4.88 to 6.92 | +0.080 [-0.058, +0.218] | 2.2% | 45 | 0 | 0 |
| 29 | SuperBPE A · 65% Romanian · standard | 0.711 to 1.024 | 5.41 to 7.96 | +0.093 [+0.016, +0.173] | 0.0% | 45 | 0 | 0 |
| 30 | BPE 96k · 65% Romanian · digits + hyphens | 0.713 to 1.022 | 5.15 to 7.32 | +0.096 [-0.018, +0.213] | 0.1% | 45 | 0 | 0 |
| 31 | Pilot BPE 96k · Wikipedia · digits + hyphens | 0.729 to 1.029 | 5.05 to 7.09 | +0.104 [-0.036, +0.249] | 0.5% | 45 | 0 | 0 |
| 31 | SuperBPE B · 70% Romanian · standard | 0.711 to 1.051 | 5.28 to 7.91 | +0.104 [+0.029, +0.182] | 0.0% | 45 | 0 | 0 |
| 33 | SuperBPE A · 70% Romanian · standard | 0.740 to 1.056 | 5.67 to 8.24 | +0.124 [+0.051, +0.200] | 0.0% | 45 | 0 | 0 |
| 34 | Pilot BPE 32k · Wikipedia · digits | 0.707 to 1.107 | 4.46 to 7.01 | +0.127 [-0.080, +0.347] | 2.8% | 45 | 0 | 0 |
| 35 | Early BPE 64k · 47.5% Romanian · standard | 0.751 to 1.064 | 4.91 to 7.01 | +0.131 [+0.009, +0.260] | 0.0% | 45 | 0 | 0 |
| 36 | BPE 96k · 70% Romanian · hyphens | 0.751 to 1.067 | 5.16 to 7.34 | +0.133 [+0.018, +0.249] | 0.0% | 45 | 0 | 0 |
| 37 | Pilot BPE 32k · Wikipedia · digits + hyphens | 0.720 to 1.122 | 4.55 to 7.13 | +0.140 [-0.069, +0.358] | 2.0% | 45 | 0 | 0 |
| 38 | Pilot BPE 96k · Wikipedia · standard | 0.767 to 1.071 | 5.06 to 7.11 | +0.144 [+0.009, +0.282] | 0.0% | 45 | 0 | 0 |
| 39 | BPE 96k · 65% Romanian · hyphens | 0.762 to 1.082 | 5.25 to 7.44 | +0.149 [+0.036, +0.262] | 0.0% | 45 | 0 | 0 |
| 40 | Pilot BPE 96k · Wikipedia · hyphens | 0.778 to 1.087 | 5.15 to 7.20 | +0.158 [+0.018, +0.300] | 0.0% | 45 | 0 | 0 |
| 41 | Pilot BPE 32k · Wikipedia · standard | 0.760 to 1.162 | 4.62 to 7.12 | +0.182 [-0.024, +0.393] | 0.0% | 45 | 0 | 0 |
| 42 | Pilot BPE 32k · Wikipedia · hyphens | 0.775 to 1.178 | 4.70 to 7.22 | +0.196 [-0.013, +0.409] | 0.0% | 45 | 0 | 0 |
| 43 | OpenAI o200k_base | 0.842 to 1.364 | 4.39 to 6.97 | +0.316 [+0.058, +0.607] | 0.0% | 0 | 0 | 0 |
| 44 | Qwen4 35B A3B · compat | 0.904 to 1.429 | 4.54 to 7.09 | +0.380 [+0.136, +0.653] | 0.0% | 0 | 0 | 0 |
| 45 | Inkling 2 Mini | 0.933 to 1.424 | 4.70 to 7.02 | +0.398 [+0.156, +0.662] | 0.0% | 0 | 0 | 0 |
| 46 | GLM 5.4 | 0.940 to 1.453 | 4.54 to 6.96 | +0.409 [+0.167, +0.687] | 0.0% | 0 | 0 | 0 |
| 47 | Amazon Ergo | 0.987 to 1.480 | 5.24 to 7.75 | +0.447 [+0.200, +0.709] | 0.0% | 0 | 0 | 0 |
| 48 | NemoChonk Nano 95B A7B Preview | 0.991 to 1.489 | 4.98 to 7.41 | +0.453 [+0.216, +0.720] | 0.0% | 0 | 0 | 0 |
| 49 | Mistral Nemo · Tekken | 1.000 to 1.556 | 4.85 to 7.51 | +0.491 [+0.227, +0.791] | 0.0% | 0 | 0 | 0 |
| 50 | RoGemma 2 9B · OpenLLM-Ro | 1.053 to 1.540 | 5.51 to 7.97 | +0.504 [+0.269, +0.764] | 0.0% | 0 | 0 | 0 |
| 51 | EuroLLM 9B | 1.038 to 1.551 | 5.48 to 8.07 | +0.511 [+0.247, +0.791] | 0.0% | 0 | 0 | 0 |
| 52 | Gemma 3 4B | 1.058 to 1.580 | 5.48 to 8.06 | +0.531 [+0.284, +0.811] | 0.0% | 0 | 0 | 0 |
| 52 | Gemma 4 31B IT | 1.058 to 1.580 | 5.48 to 8.06 | +0.531 [+0.284, +0.811] | 0.0% | 0 | 0 | 0 |
| 54 | Salamandra 2B | 1.156 to 1.529 | 6.85 to 8.97 | +0.571 [+0.400, +0.742] | 0.0% | 0 | 0 | 0 |
| 55 | Kimi K3.1 Pro | 1.098 to 1.664 | 5.00 to 7.48 | +0.593 [+0.336, +0.893] | 0.0% | 0 | 0 | 0 |
| 56 | DeepSeek V4.1 Flash | 1.144 to 1.667 | 5.28 to 7.55 | +0.620 [+0.384, +0.887] | 0.0% | 0 | 0 | 0 |
| 57 | Qwen 2.5 7B | 1.142 to 1.731 | 5.09 to 7.61 | +0.649 [+0.387, +0.962] | 0.0% | 0 | 0 | 0 |
| 57 | Qwen 3 8B | 1.142 to 1.731 | 5.09 to 7.61 | +0.649 [+0.387, +0.962] | 0.0% | 0 | 0 | 0 |
| 59 | Llama 3 8B | 1.189 to 1.787 | 5.45 to 8.03 | +0.698 [+0.429, +1.016] | 0.0% | 0 | 0 | 0 |
| 59 | RoLlama 3.1 8B · OpenLLM-Ro | 1.189 to 1.787 | 5.45 to 8.03 | +0.698 [+0.429, +1.016] | 0.0% | 0 | 0 | 0 |
| 61 | Lab Unigram 32,768 · 5% stripped copies | 1.322 to 1.771 | 8.27 to 11.42 | +0.769 [+0.531, +1.022] | Excluded | 60 | 60 | 60 |
| 62 | Neurograf 80k · original | 1.460 to 1.940 | 10.57 to 14.09 | +0.929 [+0.700, +1.167] | 0.0% | 0 | 0 | 0 |
| 63 | Lab BPE 64,512 · 5% stripped copies | 1.531 to 2.056 | 10.53 to 14.24 | +1.022 [+0.767, +1.280] | 0.0% | 0 | 0 | 0 |
| 63 | Lab BPE 32,768 · full Wikipedia refit | 1.513 to 2.078 | 9.77 to 13.59 | +1.022 [+0.724, +1.309] | 0.0% | 0 | 0 | 0 |
| 63 | RAI Lab 300M · released BPE 32,768 | 1.513 to 2.078 | 9.77 to 13.59 | +1.022 [+0.724, +1.309] | 0.0% | 0 | 0 | 0 |
| 66 | Lab BPE 32,768 · 5% stripped copies | 1.513 to 2.076 | 9.81 to 13.58 | +1.024 [+0.724, +1.316] | 0.0% | 0 | 0 | 0 |
| 67 | Lab BPE 32,768 · no augmentation | 1.556 to 2.122 | 10.06 to 13.92 | +1.067 [+0.767, +1.362] | 0.0% | 0 | 0 | 0 |

</details>

## 405 pairs without legacy spelling

| Abs. rank | Tokenizer | Total IDs | Size rank | Net | Absolute | Relative | Rel. rank | P95 | Frontier |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | SuperBPE B · 65% Romanian · digits + hyphens | 10,235 | 4 | +0.378 | 0.857 | 6.884% | 41 | 3 | Yes |
| 1 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 10,235 | 4 | +0.378 | 0.857 | 6.884% | 41 | 3 | Yes |
| 1 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 10,235 | 4 | +0.378 | 0.857 | 6.884% | 41 | 3 | Yes |
| 1 | BPE 96k · 70% Romanian · digits | 11,197 | 17 | +0.116 | 0.857 | 6.224% | 9 | 3 | No |
| 5 | SuperBPE C · 65% Romanian · digits + hyphens | 10,300 | 7 | +0.252 | 0.859 | 6.825% | 37 | 3 | No |
| 6 | Early BPE 128k · 70% Romanian · standard | 11,675 | 23 | +0.106 | 0.862 | 6.001% | 1 | 3 | No |
| 7 | BPE 128k · 70% Romanian · standard | 11,604 | 21 | +0.089 | 0.864 | 6.051% | 3 | 3 | No |
| 8 | BPE 96k · 65% Romanian · digits | 11,222 | 18 | +0.104 | 0.874 | 6.333% | 13 | 3 | No |
| 9 | SuperBPE B · 70% Romanian · digits + hyphens | 10,109 | 3 | +0.363 | 0.881 | 7.167% | 54 | 3 | Yes |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | 10,302 | 8 | +0.316 | 0.889 | 7.077% | 51 | 3 | No |
| 11 | Early BPE 64k · 70% Romanian · standard | 12,029 | 36 | +0.170 | 0.891 | 6.037% | 2 | 3 | No |
| 12 | Early BPE 96k · 47.5% Romanian · standard | 11,900 | 34 | +0.138 | 0.899 | 6.147% | 5 | 3 | No |
| 13 | BPE 96k · 47.5% Romanian · standard | 11,847 | 33 | +0.141 | 0.901 | 6.192% | 8 | 3 | No |
| 13 | SuperBPE A · 65% Romanian · digits + hyphens | 9,927 | 2 | +0.437 | 0.901 | 7.487% | 58 | 3 | Yes |
| 15 | BPE 64k · 47.5% Romanian · standard | 12,165 | 37 | +0.141 | 0.906 | 6.062% | 4 | 3 | No |
| 15 | Early BPE 96k · 70% Romanian · standard | 11,821 | 32 | +0.165 | 0.906 | 6.245% | 10 | 3 | No |
| 17 | Neurograf 80k · original | 11,236 | 19 | +0.143 | 0.909 | 6.584% | 26 | 3 | No |
| 17 | Neurograf 80k · Romanian normalization | 11,236 | 19 | +0.143 | 0.909 | 6.584% | 26 | 3 | No |
| 19 | RAI BPE 96k (released) | 11,765 | 27 | +0.151 | 0.916 | 6.340% | 14 | 3 | No |
| 19 | SuperBPE A · 70% Romanian · digits + hyphens | 9,921 | 1 | +0.447 | 0.916 | 7.618% | 64 | 3 | Yes |
| 21 | BPE 128k · 47.5% Romanian · standard | 11,662 | 22 | +0.084 | 0.919 | 6.398% | 18 | 3 | No |
| 22 | BPE 64k · 70% Romanian · standard | 12,013 | 35 | +0.151 | 0.926 | 6.275% | 11 | 3 | No |
| 23 | SuperBPE B · 65% Romanian · standard | 10,828 | 12 | +0.449 | 0.928 | 7.064% | 49 | 3 | No |
| 23 | SuperBPE C · 65% Romanian · standard | 10,894 | 13 | +0.346 | 0.928 | 6.993% | 47 | 3 | No |
| 25 | BPE 96k · 65% Romanian · standard | 11,780 | 29 | +0.138 | 0.933 | 6.448% | 20 | 3 | No |
| 25 | BPE 96k · 70% Romanian · digits + hyphens | 11,154 | 15 | +0.015 | 0.933 | 6.781% | 35 | 3 | No |
| 27 | SuperBPE C · 70% Romanian · standard | 10,903 | 14 | +0.363 | 0.936 | 7.047% | 48 | 3 | No |
| 28 | Early BPE 128k · 47.5% Romanian · standard | 11,702 | 24 | +0.123 | 0.938 | 6.522% | 23 | 3 | No |
| 29 | Pilot BPE 96k · Wikipedia · digits | 11,793 | 30 | +0.151 | 0.946 | 6.529% | 24 | 3 | No |
| 30 | SuperBPE A · 65% Romanian · standard | 10,507 | 10 | +0.472 | 0.960 | 7.542% | 59 | 3 | No |
| 31 | BPE 96k · 65% Romanian · digits + hyphens | 11,166 | 16 | +0.015 | 0.963 | 6.989% | 46 | 3 | No |
| 32 | Pilot BPE 96k · Wikipedia · digits + hyphens | 11,770 | 28 | +0.123 | 0.973 | 6.724% | 33 | 3 | No |
| 32 | SuperBPE B · 70% Romanian · standard | 10,796 | 11 | +0.425 | 0.973 | 7.417% | 57 | 3 | No |
| 34 | SuperBPE A · 70% Romanian · standard | 10,491 | 9 | +0.486 | 0.995 | 7.830% | 65 | 3 | No |
| 35 | Pilot BPE 32k · Wikipedia · digits | 12,750 | 47 | +0.212 | 0.998 | 6.380% | 16 | 3 | No |
| 36 | Early BPE 64k · 47.5% Romanian · standard | 12,304 | 38 | +0.188 | 1.002 | 6.640% | 29 | 3 | No |
| 37 | BPE 96k · 70% Romanian · hyphens | 11,707 | 25 | +0.062 | 1.005 | 6.968% | 44 | 3 | No |
| 38 | Pilot BPE 32k · Wikipedia · digits + hyphens | 12,732 | 46 | +0.198 | 1.012 | 6.481% | 21 | 3 | No |
| 39 | Pilot BPE 96k · Wikipedia · standard | 12,356 | 40 | +0.198 | 1.017 | 6.712% | 32 | 3 | No |
| 40 | BPE 96k · 65% Romanian · hyphens | 11,724 | 26 | +0.049 | 1.022 | 7.075% | 50 | 3 | No |
| 41 | Pilot BPE 96k · Wikipedia · hyphens | 12,328 | 39 | +0.158 | 1.032 | 6.817% | 36 | 3 | No |
| 42 | Pilot BPE 32k · Wikipedia · standard | 13,259 | 48 | +0.240 | 1.059 | 6.519% | 22 | 3 | No |
| 43 | Pilot BPE 32k · Wikipedia · hyphens | 13,261 | 49 | +0.225 | 1.074 | 6.606% | 28 | 3 | No |
| 44 | Lab BPE 64,512 · 5% stripped copies | 11,795 | 31 | +0.289 | 1.089 | 7.553% | 60 | 3 | No |
| 45 | Lab Unigram 32,768 · 5% stripped copies | 12,676 | 45 | +0.296 | 1.116 | 7.200% | 55 | 3 | Excluded |
| 46 | Lab BPE 32,768 · full Wikipedia refit | 12,470 | 41 | +0.351 | 1.151 | 7.560% | 61 | 3 | No |
| 46 | RAI Lab 300M · released BPE 32,768 | 12,470 | 41 | +0.351 | 1.151 | 7.560% | 61 | 3 | No |
| 48 | Lab BPE 32,768 · 5% stripped copies | 12,483 | 43 | +0.373 | 1.153 | 7.574% | 63 | 3 | No |
| 49 | OpenAI o200k_base | 15,199 | 54 | -0.709 | 1.183 | 6.186% | 7 | 3 | No |
| 50 | Lab BPE 32,768 · no augmentation | 12,492 | 44 | +0.425 | 1.200 | 7.890% | 66 | 3 | No |
| 51 | NemoChonk Nano 95B A7B Preview | 15,546 | 57 | -0.775 | 1.249 | 6.381% | 17 | 3 | No |
| 52 | Mistral Nemo · Tekken | 16,239 | 60 | -0.615 | 1.252 | 6.150% | 6 | 3 | No |
| 52 | Qwen4 35B A3B · compat | 15,705 | 58 | -0.600 | 1.252 | 6.358% | 15 | 3 | No |
| 54 | Inkling 2 Mini | 15,802 | 59 | -0.528 | 1.269 | 6.419% | 19 | 3 | No |
| 55 | Amazon Ergo | 15,013 | 51 | -0.452 | 1.281 | 6.831% | 38 | 3 | No |
| 56 | GLM 5.4 | 16,304 | 61 | -0.765 | 1.294 | 6.308% | 12 | 3 | No |
| 57 | EuroLLM 9B | 15,161 | 53 | -0.230 | 1.316 | 6.988% | 45 | 3 | No |
| 57 | Salamandra 2B | 13,409 | 50 | +0.131 | 1.316 | 7.981% | 67 | 4 | No |
| 59 | Gemma 3 4B | 15,341 | 55 | -0.585 | 1.365 | 7.100% | 52 | 4 | No |
| 59 | Gemma 4 31B IT | 15,341 | 55 | -0.585 | 1.365 | 7.100% | 52 | 4 | No |
| 61 | RoGemma 2 9B · OpenLLM-Ro | 15,077 | 52 | -0.565 | 1.380 | 7.304% | 56 | 4 | No |
| 62 | Kimi K3.1 Pro | 17,170 | 65 | -0.953 | 1.422 | 6.562% | 25 | 3 | No |
| 63 | DeepSeek V4.1 Flash | 16,985 | 62 | -0.901 | 1.444 | 6.744% | 34 | 4 | No |
| 64 | Llama 3 8B | 17,081 | 63 | -0.956 | 1.474 | 6.835% | 39 | 3 | No |
| 64 | RoLlama 3.1 8B · OpenLLM-Ro | 17,081 | 63 | -0.956 | 1.474 | 6.835% | 39 | 3 | No |
| 66 | Qwen 2.5 7B | 17,710 | 66 | -0.904 | 1.486 | 6.661% | 30 | 3 | No |
| 66 | Qwen 3 8B | 17,710 | 66 | -0.904 | 1.486 | 6.661% | 30 | 3 | No |

<details>
<summary><strong>Paired intervals, frontier frequency and decoding checks</strong></summary>

The difference is the row’s mean absolute change minus that of SuperBPE B Unicode. Positive values favor the default. Intervals are pointwise. The final three columns count texts with any raw change, differences after Romanian normalization, and at least one unknown ID. These counts can overlap.

| Rank | Tokenizer | Absolute 95% CI | Relative 95% CI (%) | Difference [95% CI] | Frontier draws | Changed | Loss | UNK |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | SuperBPE B · 65% Romanian · digits + hyphens | 0.696 to 1.022 | 5.57 to 8.26 | +0.000 [+0.000, +0.000] | 67.9% | 0 | 0 | 0 |
| 1 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 0.696 to 1.022 | 5.57 to 8.26 | +0.000 [+0.000, +0.000] | 67.9% | 0 | 0 | 0 |
| 1 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 0.696 to 1.022 | 5.57 to 8.26 | +0.000 [+0.000, +0.000] | 67.9% | 0 | 0 | 0 |
| 1 | BPE 96k · 70% Romanian · digits | 0.699 to 1.022 | 5.11 to 7.39 | +0.000 [-0.128, +0.128] | 34.9% | 0 | 0 | 0 |
| 5 | SuperBPE C · 65% Romanian · digits + hyphens | 0.699 to 1.025 | 5.53 to 8.18 | +0.002 [-0.084, +0.089] | 41.5% | 0 | 0 | 0 |
| 6 | Early BPE 128k · 70% Romanian · standard | 0.706 to 1.032 | 4.89 to 7.16 | +0.005 [-0.133, +0.146] | 15.2% | 0 | 0 | 0 |
| 7 | BPE 128k · 70% Romanian · standard | 0.699 to 1.037 | 4.90 to 7.26 | +0.007 [-0.128, +0.143] | 17.2% | 0 | 0 | 0 |
| 8 | BPE 96k · 65% Romanian · digits | 0.714 to 1.040 | 5.20 to 7.49 | +0.017 [-0.109, +0.143] | 4.4% | 0 | 0 | 0 |
| 9 | SuperBPE B · 70% Romanian · digits + hyphens | 0.711 to 1.059 | 5.76 to 8.65 | +0.025 [-0.035, +0.079] | 64.0% | 0 | 0 | 0 |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | 0.731 to 1.052 | 5.81 to 8.40 | +0.032 [-0.052, +0.114] | 10.1% | 0 | 0 | 0 |
| 11 | Early BPE 64k · 70% Romanian · standard | 0.738 to 1.052 | 4.99 to 7.12 | +0.035 [-0.091, +0.156] | 2.3% | 0 | 0 | 0 |
| 12 | Early BPE 96k · 47.5% Romanian · standard | 0.736 to 1.069 | 5.05 to 7.30 | +0.042 [-0.079, +0.163] | 0.2% | 0 | 0 | 0 |
| 13 | BPE 96k · 47.5% Romanian · standard | 0.733 to 1.081 | 5.05 to 7.41 | +0.044 [-0.081, +0.170] | 0.5% | 0 | 0 | 0 |
| 13 | SuperBPE A · 65% Romanian · digits + hyphens | 0.743 to 1.074 | 6.13 to 9.02 | +0.044 [-0.030, +0.121] | 82.7% | 0 | 0 | 0 |
| 15 | BPE 64k · 47.5% Romanian · standard | 0.738 to 1.081 | 4.93 to 7.25 | +0.049 [-0.079, +0.178] | 1.1% | 0 | 0 | 0 |
| 15 | Early BPE 96k · 70% Romanian · standard | 0.741 to 1.074 | 5.09 to 7.42 | +0.049 [-0.081, +0.178] | 0.5% | 0 | 0 | 0 |
| 17 | Neurograf 80k · original | 0.763 to 1.062 | 5.55 to 7.66 | +0.052 [-0.096, +0.200] | 7.1% | 0 | 0 | 0 |
| 17 | Neurograf 80k · Romanian normalization | 0.763 to 1.062 | 5.55 to 7.66 | +0.052 [-0.096, +0.200] | 7.1% | 0 | 0 | 0 |
| 19 | RAI BPE 96k (released) | 0.751 to 1.086 | 5.21 to 7.52 | +0.059 [-0.069, +0.188] | 0.0% | 0 | 0 | 0 |
| 19 | SuperBPE A · 70% Romanian · digits + hyphens | 0.753 to 1.086 | 6.20 to 9.12 | +0.059 [-0.010, +0.131] | 72.4% | 0 | 0 | 0 |
| 21 | BPE 128k · 47.5% Romanian · standard | 0.751 to 1.091 | 5.24 to 7.61 | +0.062 [-0.081, +0.207] | 0.3% | 0 | 0 | 0 |
| 22 | BPE 64k · 70% Romanian · standard | 0.760 to 1.099 | 5.14 to 7.45 | +0.069 [-0.047, +0.185] | 0.1% | 0 | 0 | 0 |
| 23 | SuperBPE B · 65% Romanian · standard | 0.763 to 1.106 | 5.76 to 8.50 | +0.072 [+0.005, +0.138] | 0.7% | 0 | 0 | 0 |
| 23 | SuperBPE C · 65% Romanian · standard | 0.758 to 1.106 | 5.67 to 8.39 | +0.072 [-0.030, +0.175] | 1.2% | 0 | 0 | 0 |
| 25 | BPE 96k · 65% Romanian · standard | 0.768 to 1.104 | 5.32 to 7.61 | +0.077 [-0.049, +0.202] | 0.0% | 0 | 0 | 0 |
| 25 | BPE 96k · 70% Romanian · digits + hyphens | 0.773 to 1.106 | 5.63 to 7.99 | +0.077 [-0.049, +0.205] | 3.5% | 0 | 0 | 0 |
| 27 | SuperBPE C · 70% Romanian · standard | 0.768 to 1.116 | 5.72 to 8.44 | +0.079 [-0.022, +0.180] | 0.1% | 0 | 0 | 0 |
| 28 | Early BPE 128k · 47.5% Romanian · standard | 0.783 to 1.106 | 5.44 to 7.66 | +0.081 [-0.057, +0.217] | 0.0% | 0 | 0 | 0 |
| 29 | Pilot BPE 96k · Wikipedia · digits | 0.785 to 1.111 | 5.44 to 7.65 | +0.089 [-0.064, +0.249] | 2.0% | 0 | 0 | 0 |
| 30 | SuperBPE A · 65% Romanian · standard | 0.793 to 1.146 | 6.17 to 9.06 | +0.104 [+0.020, +0.193] | 0.0% | 0 | 0 | 0 |
| 31 | BPE 96k · 65% Romanian · digits + hyphens | 0.805 to 1.131 | 5.86 to 8.15 | +0.106 [-0.022, +0.237] | 0.2% | 0 | 0 | 0 |
| 32 | Pilot BPE 96k · Wikipedia · digits + hyphens | 0.810 to 1.138 | 5.60 to 7.86 | +0.116 [-0.042, +0.277] | 0.5% | 0 | 0 | 0 |
| 32 | SuperBPE B · 70% Romanian · standard | 0.795 to 1.165 | 6.02 to 8.97 | +0.116 [+0.030, +0.200] | 0.0% | 0 | 0 | 0 |
| 34 | SuperBPE A · 70% Romanian · standard | 0.825 to 1.180 | 6.42 to 9.34 | +0.138 [+0.054, +0.225] | 0.0% | 0 | 0 | 0 |
| 35 | Pilot BPE 32k · Wikipedia · digits | 0.788 to 1.235 | 5.03 to 7.91 | +0.141 [-0.099, +0.390] | 3.1% | 0 | 0 | 0 |
| 36 | Early BPE 64k · 47.5% Romanian · standard | 0.837 to 1.178 | 5.54 to 7.78 | +0.146 [+0.010, +0.284] | 0.0% | 0 | 0 | 0 |
| 37 | BPE 96k · 70% Romanian · hyphens | 0.842 to 1.178 | 5.85 to 8.16 | +0.148 [+0.017, +0.277] | 0.0% | 0 | 0 | 0 |
| 38 | Pilot BPE 32k · Wikipedia · digits + hyphens | 0.802 to 1.247 | 5.13 to 8.02 | +0.156 [-0.086, +0.405] | 2.4% | 0 | 0 | 0 |
| 39 | Pilot BPE 96k · Wikipedia · standard | 0.857 to 1.188 | 5.64 to 7.86 | +0.160 [+0.007, +0.319] | 0.0% | 0 | 0 | 0 |
| 40 | BPE 96k · 65% Romanian · hyphens | 0.857 to 1.195 | 5.93 to 8.25 | +0.165 [+0.037, +0.294] | 0.0% | 0 | 0 | 0 |
| 41 | Pilot BPE 96k · Wikipedia · hyphens | 0.869 to 1.207 | 5.72 to 7.95 | +0.175 [+0.012, +0.336] | 0.0% | 0 | 0 | 0 |
| 42 | Pilot BPE 32k · Wikipedia · standard | 0.847 to 1.299 | 5.20 to 8.02 | +0.202 [-0.037, +0.452] | 0.0% | 0 | 0 | 0 |
| 43 | Pilot BPE 32k · Wikipedia · hyphens | 0.862 to 1.314 | 5.29 to 8.10 | +0.217 [-0.022, +0.467] | 0.0% | 0 | 0 | 0 |
| 44 | Lab BPE 64,512 · 5% stripped copies | 0.901 to 1.286 | 6.25 to 8.92 | +0.232 [+0.040, +0.442] | 0.0% | 0 | 0 | 0 |
| 45 | Lab Unigram 32,768 · 5% stripped copies | 0.936 to 1.296 | 6.04 to 8.37 | +0.259 [+0.049, +0.481] | Excluded | 15 | 15 | 15 |
| 46 | Lab BPE 32,768 · full Wikipedia refit | 0.916 to 1.400 | 6.02 to 9.19 | +0.294 [+0.037, +0.565] | 0.2% | 0 | 0 | 0 |
| 46 | RAI Lab 300M · released BPE 32,768 | 0.916 to 1.400 | 6.02 to 9.19 | +0.294 [+0.037, +0.565] | 0.2% | 0 | 0 | 0 |
| 48 | Lab BPE 32,768 · 5% stripped copies | 0.921 to 1.403 | 6.05 to 9.20 | +0.296 [+0.042, +0.568] | 0.1% | 0 | 0 | 0 |
| 49 | OpenAI o200k_base | 0.919 to 1.489 | 4.84 to 7.71 | +0.326 [+0.037, +0.649] | 0.1% | 0 | 0 | 0 |
| 50 | Lab BPE 32,768 · no augmentation | 0.963 to 1.454 | 6.35 to 9.55 | +0.343 [+0.079, +0.625] | 0.0% | 0 | 0 | 0 |
| 51 | NemoChonk Nano 95B A7B Preview | 0.990 to 1.543 | 5.10 to 7.81 | +0.393 [+0.128, +0.684] | 0.0% | 0 | 0 | 0 |
| 52 | Mistral Nemo · Tekken | 0.973 to 1.560 | 4.82 to 7.60 | +0.395 [+0.114, +0.701] | 0.0% | 0 | 0 | 0 |
| 52 | Qwen4 35B A3B · compat | 0.983 to 1.553 | 5.02 to 7.79 | +0.395 [+0.116, +0.694] | 0.0% | 0 | 0 | 0 |
| 54 | Inkling 2 Mini | 1.015 to 1.548 | 5.19 to 7.75 | +0.412 [+0.136, +0.714] | 0.0% | 0 | 0 | 0 |
| 55 | Amazon Ergo | 1.032 to 1.568 | 5.54 to 8.27 | +0.425 [+0.158, +0.721] | 0.0% | 0 | 0 | 0 |
| 56 | GLM 5.4 | 1.017 to 1.585 | 5.00 to 7.70 | +0.437 [+0.160, +0.738] | 0.0% | 0 | 0 | 0 |
| 57 | EuroLLM 9B | 1.062 to 1.590 | 5.72 to 8.37 | +0.459 [+0.180, +0.763] | 0.0% | 0 | 0 | 0 |
| 57 | Salamandra 2B | 1.136 to 1.511 | 6.89 to 9.15 | +0.459 [+0.279, +0.635] | 0.0% | 0 | 0 | 0 |
| 59 | Gemma 3 4B | 1.101 to 1.672 | 5.79 to 8.61 | +0.509 [+0.235, +0.827] | 0.0% | 0 | 0 | 0 |
| 59 | Gemma 4 31B IT | 1.101 to 1.672 | 5.79 to 8.61 | +0.509 [+0.235, +0.827] | 0.0% | 0 | 0 | 0 |
| 61 | RoGemma 2 9B · OpenLLM-Ro | 1.136 to 1.667 | 6.03 to 8.77 | +0.523 [+0.264, +0.830] | 0.0% | 0 | 0 | 0 |
| 62 | Kimi K3.1 Pro | 1.128 to 1.748 | 5.24 to 8.02 | +0.565 [+0.269, +0.891] | 0.0% | 0 | 0 | 0 |
| 63 | DeepSeek V4.1 Flash | 1.175 to 1.743 | 5.52 to 8.09 | +0.588 [+0.316, +0.894] | 0.0% | 0 | 0 | 0 |
| 64 | Llama 3 8B | 1.173 to 1.820 | 5.47 to 8.35 | +0.617 [+0.309, +0.965] | 0.0% | 0 | 0 | 0 |
| 64 | RoLlama 3.1 8B · OpenLLM-Ro | 1.173 to 1.820 | 5.47 to 8.35 | +0.617 [+0.309, +0.965] | 0.0% | 0 | 0 | 0 |
| 66 | Qwen 2.5 7B | 1.183 to 1.830 | 5.34 to 8.13 | +0.630 [+0.326, +0.968] | 0.0% | 0 | 0 | 0 |
| 66 | Qwen 3 8B | 1.183 to 1.830 | 5.34 to 8.13 | +0.630 [+0.326, +0.968] | 0.0% | 0 | 0 | 0 |

</details>

[Per-input counts and ID digests](features-counts.json.gz) · [Results](features.json) · [All comparisons and reproduction instructions](README.md)

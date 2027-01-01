# Compression and sensitivity to Romanian rewrites

[Overview and methods](README.md) · [All topic rows](summary.csv) · [All estimates and tests](statistics.json)

## Token counts and stability

Each row covers 450 synthetic pairs with the same intended answer. Total counts both sides once. Net is the mean of variant minus standard. Absolute is the mean magnitude of that change. P95 is the nearest-rank 95th percentile of the magnitude. All three are in tokens per pair. The three counts in the middle compare each variant with its own standard prompt.

![Compression and stability frontier for all 15 SuperBPE configurations](frontier.svg)

A tokenizer is on the frontier when no other tested tokenizer has both a lower or equal total and a lower or equal absolute change, with at least one strict improvement. The percentage is the share of 5,000 resamples in which the tokenizer qualifies among all 24. Ties stay together. This frequency describes stability under template resampling. Deployment traffic may have a different mix.

| Tokenizer | Total | Shorter | Same | Longer | Net | Absolute | P95 | Frontier | In draws |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 11,241 | 60 | 225 | 165 | +0.402 | 0.824 | 3 | Yes | 94.9% |
| SuperBPE A · 65% Romanian · digits + hyphens | 11,285 | 68 | 223 | 159 | +0.393 | 0.811 | 3 | Yes | 72.1% |
| SuperBPE B · 70% Romanian · digits + hyphens | 11,467 | 65 | 249 | 136 | +0.327 | 0.793 | 3 | Yes | 62.6% |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 11,613 | 72 | 246 | 132 | +0.296 | 0.749 | 3 | Yes | 80.5% |
| SuperBPE B · 65% Romanian · digits + hyphens | 11,633 | 67 | 246 | 137 | +0.340 | 0.771 | 3 | — | 9.9% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 11,633 | 67 | 246 | 137 | +0.340 | 0.771 | 3 | — | 9.9% |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 11,633 | 67 | 246 | 137 | +0.340 | 0.771 | 3 | — | 9.9% |
| SuperBPE C · 65% Romanian · digits + hyphens | 11,666 | 78 | 248 | 124 | +0.227 | 0.773 | 3 | — | 26.4% |
| SuperBPE C · 70% Romanian · digits + hyphens | 11,670 | 76 | 238 | 136 | +0.284 | 0.800 | 3 | — | 5.3% |
| SuperBPE A · 70% Romanian · standard | 11,843 | 62 | 213 | 175 | +0.438 | 0.896 | 3 | — | 0.0% |
| SuperBPE A · 65% Romanian · standard | 11,897 | 68 | 218 | 164 | +0.424 | 0.864 | 3 | — | 0.0% |
| SuperBPE B · 70% Romanian · standard | 12,196 | 61 | 236 | 153 | +0.382 | 0.876 | 3 | — | 0.0% |
| SuperBPE B · 65% Romanian · standard | 12,238 | 62 | 236 | 152 | +0.404 | 0.836 | 3 | — | 0.3% |
| SuperBPE C · 65% Romanian · standard | 12,282 | 68 | 238 | 144 | +0.311 | 0.836 | 3 | — | 0.7% |
| SuperBPE C · 70% Romanian · standard | 12,293 | 66 | 238 | 146 | +0.327 | 0.842 | 3 | — | 0.0% |
| BPE 96k · 65% Romanian · digits + hyphens | 12,532 | 132 | 205 | 113 | +0.013 | 0.867 | 3 | — | 0.6% |
| Neurograf 80k · original | 12,901 | 90 | 189 | 171 | +1.011 | 1.700 | 8 | — | 0.0% |
| BPE 128k · 70% Romanian · standard | 12,922 | 92 | 254 | 104 | +0.080 | 0.778 | 3 | — | 26.2% |
| RAI BPE 96k (released) | 13,155 | 90 | 240 | 120 | +0.136 | 0.824 | 3 | — | 0.1% |
| RAI Lab 300M · released BPE 32,768 | 14,339 | 80 | 139 | 231 | +1.073 | 1.793 | 8 | — | 0.0% |
| RoGemma 2 9B · OpenLLM-Ro | 17,002 | 216 | 103 | 131 | -0.476 | 1.276 | 4 | — | 0.0% |
| EuroLLM 9B | 17,125 | 160 | 120 | 170 | -0.109 | 1.282 | 4 | — | 0.0% |
| Llama 3 8B | 19,379 | 268 | 107 | 75 | -1.002 | 1.469 | 3 | — | 0.0% |
| Qwen 3 8B | 19,949 | 254 | 112 | 84 | -0.896 | 1.420 | 3 | — | 0.0% |

### Does the frontier change with more tokenizers?

The [68-tokenizer comparison](../leaderboards/rewrites.md) uses the same 450 pairs. The same four SuperBPE configurations remain on the frontier. The open square marks Lab Unigram, which lost text on 60 variants and cannot qualify for the frontier.

![Compression and absolute change across all 68 tokenizers](../leaderboards/rewrites-frontier.svg)

## What changed relative to each tokenizer?

Each cell subtracts the named row from SuperBPE B Unicode + regional. A negative net difference means a smaller increase or a larger decrease. A negative absolute difference means less movement in either direction. The intervals are paired, pointwise 95% bootstrap intervals. The signed-rank p-values use Holm correction over both metrics and all 21 distinct comparisons. SuperBPE B Unicode represents the three profiles with identical sequences here, including SuperBPE B and SuperBPE B Reuse with the same recipe.

| Reference | Net difference [95%] | Holm p | Absolute difference [95%] | Holm p |
|---|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | -0.107 [-0.198, -0.022] | 1 | -0.076 [-0.162, +0.007] | 1 |
| SuperBPE A · 65% Romanian · digits + hyphens | -0.098 [-0.184, -0.018] | 1 | -0.062 [-0.151, +0.024] | 1 |
| SuperBPE B · 70% Romanian · digits + hyphens | -0.031 [-0.118, +0.051] | 1 | -0.044 [-0.120, +0.027] | 1 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | -0.044 [-0.100, +0.000] | 1 | -0.022 [-0.078, +0.022] | 1 |
| SuperBPE C · 65% Romanian · digits + hyphens | +0.069 [-0.024, +0.158] | 1 | -0.024 [-0.116, +0.058] | 1 |
| SuperBPE C · 70% Romanian · digits + hyphens | +0.011 [-0.084, +0.104] | 1 | -0.051 [-0.138, +0.029] | 1 |
| SuperBPE A · 70% Romanian · standard | -0.142 [-0.242, -0.047] | 0.5469 | -0.147 [-0.238, -0.060] | 0.2256 |
| SuperBPE A · 65% Romanian · standard | -0.129 [-0.227, -0.040] | 0.6689 | -0.116 [-0.213, -0.020] | 1 |
| SuperBPE B · 70% Romanian · standard | -0.087 [-0.184, +0.011] | 1 | -0.127 [-0.222, -0.038] | 0.4563 |
| SuperBPE B · 65% Romanian · standard | -0.109 [-0.180, -0.038] | 0.6064 | -0.087 [-0.164, -0.009] | 1 |
| SuperBPE C · 65% Romanian · standard | -0.016 [-0.116, +0.084] | 1 | -0.087 [-0.189, +0.011] | 1 |
| SuperBPE C · 70% Romanian · standard | -0.031 [-0.131, +0.067] | 1 | -0.093 [-0.196, +0.007] | 1 |
| BPE 96k · 65% Romanian · digits + hyphens | +0.282 [+0.169, +0.393] | 0.003181 | -0.118 [-0.244, +0.002] | 1 |
| Neurograf 80k · original | -0.716 [-0.947, -0.480] | 1 | -0.951 [-1.193, -0.718] | 0.3141 |
| BPE 128k · 70% Romanian · standard | +0.216 [+0.089, +0.347] | 0.08644 | -0.029 [-0.164, +0.096] | 1 |
| RAI BPE 96k (released) | +0.160 [+0.044, +0.276] | 0.6023 | -0.076 [-0.204, +0.042] | 1 |
| RAI Lab 300M · released BPE 32,768 | -0.778 [-1.089, -0.476] | 0.8697 | -1.044 [-1.347, -0.738] | 0.01395 |
| RoGemma 2 9B · OpenLLM-Ro | +0.771 [+0.569, +0.973] | 0.0003146 | -0.527 [-0.780, -0.307] | 0.001736 |
| EuroLLM 9B | +0.404 [+0.144, +0.664] | 0.6064 | -0.533 [-0.813, -0.267] | 0.007283 |
| Llama 3 8B | +1.298 [+1.053, +1.556] | 8.749e-08 | -0.720 [-1.044, -0.444] | 0.001481 |
| Qwen 3 8B | +1.191 [+0.949, +1.447] | 2.904e-07 | -0.671 [-0.987, -0.404] | 0.001682 |

## Global and equivalence tests

- **Net change.** Friedman χ²(21) = 334.30, Bonferroni-adjusted p = 6.29e-58, Kendall’s W = 0.177. 87 of 90 families have at least one difference.
- **Absolute change.** Friedman χ²(21) = 137.18, Bonferroni-adjusted p = 9.25e-19, Kendall’s W = 0.073. 87 of 90 families have at least one difference.

The two one-sided tests (TOST) compare SuperBPE B Unicode + regional with released RAI BPE 96k. Equivalence at the 5% level requires the entire 90% interval to lie strictly inside the chosen margin. The margins are exploratory tolerances in tokens per prompt. They have no status as release requirements.

| Measure | Difference | 90% t interval | Margin | Larger one-sided p | Equivalent at this margin? |
|---|---:|---:|---:|---:|:---:|
| Net | +0.160 | [+0.054, +0.266] | ±0.05 | 0.9558 | Inconclusive |
| Net | +0.160 | [+0.054, +0.266] | ±0.10 | 0.8263 | Inconclusive |
| Net | +0.160 | [+0.054, +0.266] | ±0.25 | 0.08055 | Inconclusive |
| Absolute | -0.076 | [-0.193, +0.042] | ±0.05 | 0.6424 | Inconclusive |
| Absolute | -0.076 | [-0.193, +0.042] | ±0.10 | 0.3636 | Inconclusive |
| Absolute | -0.076 | [-0.193, +0.042] | ±0.25 | 0.008264 | Yes |

## Which configuration choices matter?

Each contrast subtracts the second condition from the first and averages over all matching settings in the 12 original SuperBPE configurations. Each cell gives tokens per prompt and a pointwise 95% family interval. The 65% and 70% recipes also change the non-Romanian data sources.

| First minus second | Net change | Absolute change |
|---|---:|---:|
| 65% Romanian minus 70% Romanian | -0.010 [-0.044, +0.023] | -0.023 [-0.049, +0.002] |
| digits + hyphens minus standard | -0.052 [-0.094, -0.008] | -0.063 [-0.110, -0.014] |
| SuperBPE A minus SuperBPE B | +0.051 [-0.007, +0.114] | +0.030 [-0.029, +0.088] |
| SuperBPE A minus SuperBPE C | +0.127 [+0.039, +0.221] | +0.036 [-0.055, +0.124] |
| SuperBPE B minus SuperBPE C | +0.076 [+0.022, +0.135] | +0.006 [-0.056, +0.067] |

The mixed model describes variation in **family averages** across the 12 configurations. Shares combine empirical variation in the fitted means with estimated variance components. Small differences between configurations can coexist with large differences between individual rewrites.

| Outcome | Topic | Tokenizer | Topic × tokenizer | Family within topic | Residual |
|---|---:|---:|---:|---:|---:|
| Net | 30.26% | 0.19% | 1.31% | 63.63% | 4.61% |
| Absolute | 43.48% | 0.11% | 1.65% | 47.32% | 7.44% |

## How much does the sample mix matter?

Leave one rewrite topic out at a time. Rank uses total tokens among the 24 tokenizers. Ties share the best rank. Savings and extra net change compare SuperBPE B Unicode + regional with RAI BPE 96k.

| Topic omitted | Default rank | Savings | Extra net tokens per pair | Fewest tokens |
|---|---:|---:|---:|---|
| Chat abbreviations | 4 | 12.01% | +0.119 | SuperBPE A · 70% Romanian · digits + hyphens |
| Legacy cedillas | 4 | 13.17% | +0.178 | SuperBPE A · 70% Romanian · digits + hyphens |
| Forum, chat and SMS | 4 | 11.86% | +0.186 | SuperBPE A · 70% Romanian · digits + hyphens |
| Contractions | 4 | 11.51% | +0.188 | SuperBPE A · 70% Romanian · digits + hyphens |
| Currency | 4 | 11.01% | +0.136 | SuperBPE A · 70% Romanian · digits + hyphens |
| Dates and times | 4 | 10.98% | +0.175 | SuperBPE A · 70% Romanian · digits + hyphens |
| Diacritics in context | 4 | 11.88% | +0.153 | SuperBPE A · 70% Romanian · digits + hyphens |
| Legal references | 4 | 11.52% | +0.121 | SuperBPE A · 70% Romanian · digits + hyphens |
| Romanian + English / code | 4 | 11.99% | +0.160 | SuperBPE A · 70% Romanian · digits + hyphens |
| Proper names | 4 | 11.79% | +0.144 | SuperBPE A · 70% Romanian · digits + hyphens |
| Numbers | 4 | 11.37% | +0.158 | SuperBPE A · 70% Romanian · digits + hyphens |
| Simulated OCR | 4 | 11.68% | +0.183 | SuperBPE A · 70% Romanian · digits + hyphens |
| Punctuation | 4 | 11.68% | +0.195 | SuperBPE A · 70% Romanian · digits + hyphens |
| Regional forms | 4 | 11.74% | +0.145 | SuperBPE A · 70% Romanian · digits + hyphens |

Change the source mix of the 3,126-document benchmark using the same 24 tokenizers. Equal source weights average tokens per character across the three sources before ranking. The other rows use pooled counts on the included documents. These ranks are specific to this roster.

| Document mixture | Default rank | Savings vs RAI BPE 96k | Fewest tokens |
|---|---:|---:|---|
| All documents | 2 | 15.68% | SuperBPE A · 65% Romanian · digits + hyphens |
| Equal character budgets | 2 | 15.38% | SuperBPE A · 65% Romanian · digits + hyphens |
| Without Wikipedia | 2 | 14.58% | SuperBPE A · 65% Romanian · digits + hyphens |
| Without books | 2 | 15.95% | SuperBPE A · 65% Romanian · digits + hyphens |
| Without legal text | 1 | 16.17% | SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens |

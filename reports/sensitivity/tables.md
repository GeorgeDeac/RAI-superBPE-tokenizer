# Compression and sensitivity to Romanian rewrites

[Overview and methods](README.md) · [All topic rows](summary.csv) · [All estimates and tests](statistics.json)

## Token counts and stability

Each row covers 450 synthetic pairs with the same intended answer. Total counts both sides once. Net is the mean of variant minus standard. Absolute is the mean magnitude of that change. P95 is the nearest-rank 95th percentile of the magnitude. All three are in tokens per pair. The three counts in the middle compare each variant with its own standard prompt.

![Compression and stability frontier for all 14 SuperBPE configurations](frontier.svg)

A tokenizer is on the frontier when no other tested tokenizer has both a lower or equal total and a lower or equal absolute change, with at least one strict improvement. The percentage is the share of 5,000 resamples in which the tokenizer qualifies among all 23. Ties stay together. This frequency describes stability under template resampling. Deployment traffic may have a different mix.

| Tokenizer | Total | Shorter | Same | Longer | Net | Absolute | P95 | Frontier | In draws |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 11,241 | 60 | 225 | 165 | +0.402 | 0.824 | 3 | Yes | 94.9% |
| SuperBPE A · 65% Romanian · digits + hyphens | 11,285 | 68 | 223 | 159 | +0.393 | 0.811 | 3 | Yes | 72.1% |
| SuperBPE B · 70% Romanian · digits + hyphens | 11,467 | 65 | 249 | 136 | +0.327 | 0.793 | 3 | Yes | 62.6% |
| SuperBPE B · 65% Romanian · digits + hyphens | 11,633 | 67 | 246 | 137 | +0.340 | 0.771 | 3 | Yes | 63.9% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 11,633 | 67 | 246 | 137 | +0.340 | 0.771 | 3 | Yes | 63.9% |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 11,633 | 67 | 246 | 137 | +0.340 | 0.771 | 3 | Yes | 63.9% |
| SuperBPE C · 65% Romanian · digits + hyphens | 11,666 | 78 | 248 | 124 | +0.227 | 0.773 | 3 | — | 43.8% |
| SuperBPE C · 70% Romanian · digits + hyphens | 11,670 | 76 | 238 | 136 | +0.284 | 0.800 | 3 | — | 10.8% |
| SuperBPE A · 70% Romanian · standard | 11,843 | 62 | 213 | 175 | +0.438 | 0.896 | 3 | — | 0.0% |
| SuperBPE A · 65% Romanian · standard | 11,897 | 68 | 218 | 164 | +0.424 | 0.864 | 3 | — | 0.0% |
| SuperBPE B · 70% Romanian · standard | 12,196 | 61 | 236 | 153 | +0.382 | 0.876 | 3 | — | 0.0% |
| SuperBPE B · 65% Romanian · standard | 12,238 | 62 | 236 | 152 | +0.404 | 0.836 | 3 | — | 0.7% |
| SuperBPE C · 65% Romanian · standard | 12,282 | 68 | 238 | 144 | +0.311 | 0.836 | 3 | — | 1.3% |
| SuperBPE C · 70% Romanian · standard | 12,293 | 66 | 238 | 146 | +0.327 | 0.842 | 3 | — | 0.1% |
| BPE 96k · 65% Romanian · digits + hyphens | 12,532 | 132 | 205 | 113 | +0.013 | 0.867 | 3 | — | 0.9% |
| Neurograf 80k · original | 12,901 | 90 | 189 | 171 | +1.011 | 1.700 | 8 | — | 0.0% |
| BPE 128k · 70% Romanian · standard | 12,922 | 92 | 254 | 104 | +0.080 | 0.778 | 3 | — | 33.9% |
| RAI BPE 96k (released) | 13,155 | 90 | 240 | 120 | +0.136 | 0.824 | 3 | — | 0.1% |
| RAI Lab 300M · released BPE 32,768 | 14,339 | 80 | 139 | 231 | +1.073 | 1.793 | 8 | — | 0.0% |
| RoGemma 2 9B · OpenLLM-Ro | 17,002 | 216 | 103 | 131 | -0.476 | 1.276 | 4 | — | 0.0% |
| EuroLLM 9B | 17,125 | 160 | 120 | 170 | -0.109 | 1.282 | 4 | — | 0.0% |
| Llama 3 8B | 19,379 | 268 | 107 | 75 | -1.002 | 1.469 | 3 | — | 0.0% |
| Qwen 3 8B | 19,949 | 254 | 112 | 84 | -0.896 | 1.420 | 3 | — | 0.0% |

### Does the frontier change with more tokenizers?

The [67-tokenizer comparison](../leaderboards/rewrites.md) uses the same 450 pairs. The same six SuperBPE configurations remain on the frontier. Three share one point. The open square marks Lab Unigram, which lost text on 60 variants and cannot qualify for the frontier.

![Compression and absolute change across all 67 tokenizers](../leaderboards/rewrites-frontier.svg)

## What changed relative to each tokenizer?

Each cell subtracts the named row from SuperBPE B Unicode. A negative net difference means a smaller increase or a larger decrease. A negative absolute difference means less movement in either direction. The intervals are paired, pointwise 95% bootstrap intervals. The signed-rank p-values use Holm correction over both metrics and all 20 distinct comparisons. The two other profiles identical to the default on these prompts share its test column and are omitted here.

| Reference | Net difference [95%] | Holm p | Absolute difference [95%] | Holm p |
|---|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | -0.062 [-0.133, +0.007] | 1 | -0.053 [-0.118, +0.009] | 1 |
| SuperBPE A · 65% Romanian · digits + hyphens | -0.053 [-0.122, +0.016] | 1 | -0.040 [-0.109, +0.027] | 1 |
| SuperBPE B · 70% Romanian · digits + hyphens | +0.013 [-0.042, +0.073] | 1 | -0.022 [-0.073, +0.031] | 1 |
| SuperBPE C · 65% Romanian · digits + hyphens | +0.113 [+0.042, +0.187] | 0.2142 | -0.002 [-0.080, +0.071] | 1 |
| SuperBPE C · 70% Romanian · digits + hyphens | +0.056 [-0.020, +0.133] | 1 | -0.029 [-0.102, +0.042] | 1 |
| SuperBPE A · 70% Romanian · standard | -0.098 [-0.180, -0.018] | 1 | -0.124 [-0.200, -0.051] | 0.276 |
| SuperBPE A · 65% Romanian · standard | -0.084 [-0.164, -0.009] | 1 | -0.093 [-0.173, -0.016] | 1 |
| SuperBPE B · 70% Romanian · standard | -0.042 [-0.116, +0.036] | 1 | -0.104 [-0.182, -0.029] | 0.547 |
| SuperBPE B · 65% Romanian · standard | -0.064 [-0.113, -0.011] | 1 | -0.064 [-0.124, -0.004] | 1 |
| SuperBPE C · 65% Romanian · standard | +0.029 [-0.053, +0.116] | 1 | -0.064 [-0.156, +0.027] | 1 |
| SuperBPE C · 70% Romanian · standard | +0.013 [-0.069, +0.100] | 1 | -0.071 [-0.160, +0.020] | 1 |
| BPE 96k · 65% Romanian · digits + hyphens | +0.327 [+0.227, +0.429] | 3.896e-05 | -0.096 [-0.213, +0.018] | 1 |
| Neurograf 80k · original | -0.671 [-0.900, -0.442] | 1 | -0.929 [-1.167, -0.700] | 0.422 |
| BPE 128k · 70% Romanian · standard | +0.260 [+0.142, +0.382] | 0.005245 | -0.007 [-0.127, +0.111] | 1 |
| RAI BPE 96k (released) | +0.204 [+0.098, +0.311] | 0.05868 | -0.053 [-0.169, +0.058] | 1 |
| RAI Lab 300M · released BPE 32,768 | -0.733 [-1.020, -0.444] | 1 | -1.022 [-1.309, -0.724] | 0.01559 |
| RoGemma 2 9B · OpenLLM-Ro | +0.816 [+0.611, +1.022] | 0.0001454 | -0.504 [-0.764, -0.269] | 0.006827 |
| EuroLLM 9B | +0.449 [+0.198, +0.702] | 0.2612 | -0.511 [-0.791, -0.247] | 0.01366 |
| Llama 3 8B | +1.342 [+1.098, +1.598] | 1.978e-08 | -0.698 [-1.016, -0.429] | 0.002153 |
| Qwen 3 8B | +1.236 [+0.998, +1.487] | 5.632e-08 | -0.649 [-0.962, -0.387] | 0.002164 |

## Global and equivalence tests

- **Net change.** Friedman χ²(20) = 326.96, Bonferroni-adjusted p = 4.87e-57, Kendall’s W = 0.182. 87 of 90 families have at least one difference.
- **Absolute change.** Friedman χ²(20) = 128.88, Bonferroni-adjusted p = 1.26e-17, Kendall’s W = 0.072. 87 of 90 families have at least one difference.

The two one-sided tests (TOST) compare SuperBPE B Unicode with released RAI BPE 96k. Equivalence at the 5% level requires the entire 90% interval to lie strictly inside the chosen margin. The margins are exploratory tolerances in tokens per prompt. They have no status as release requirements.

| Measure | Difference | 90% t interval | Margin | Larger one-sided p | Equivalent at this margin? |
|---|---:|---:|---:|---:|:---:|
| Net | +0.204 | [+0.105, +0.304] | ±0.05 | 0.9937 | Inconclusive |
| Net | +0.204 | [+0.105, +0.304] | ±0.10 | 0.9573 | Inconclusive |
| Net | +0.204 | [+0.105, +0.304] | ±0.25 | 0.2236 | Inconclusive |
| Absolute | -0.053 | [-0.164, +0.058] | ±0.05 | 0.5201 | Inconclusive |
| Absolute | -0.053 | [-0.164, +0.058] | ±0.10 | 0.2412 | Inconclusive |
| Absolute | -0.053 | [-0.164, +0.058] | ±0.25 | 0.002562 | Yes |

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

Leave one rewrite topic out at a time. Rank uses total tokens among the 23 measured configurations, with ties sharing the best rank. Savings and extra net change compare SuperBPE B Unicode with RAI BPE 96k.

| Topic omitted | Default rank | Savings | Extra net tokens per pair | Fewest tokens |
|---|---:|---:|---:|---|
| Chat abbreviations | 4 | 11.84% | +0.170 | SuperBPE A · 70% Romanian · digits + hyphens |
| Legacy cedillas | 4 | 13.00% | +0.227 | SuperBPE A · 70% Romanian · digits + hyphens |
| Forum, chat and SMS | 4 | 11.78% | +0.210 | SuperBPE A · 70% Romanian · digits + hyphens |
| Contractions | 4 | 11.34% | +0.237 | SuperBPE A · 70% Romanian · digits + hyphens |
| Currency | 4 | 10.85% | +0.183 | SuperBPE A · 70% Romanian · digits + hyphens |
| Dates and times | 4 | 10.82% | +0.221 | SuperBPE A · 70% Romanian · digits + hyphens |
| Diacritics in context | 4 | 11.71% | +0.202 | SuperBPE A · 70% Romanian · digits + hyphens |
| Legal references | 4 | 11.36% | +0.167 | SuperBPE A · 70% Romanian · digits + hyphens |
| Romanian + English / code | 4 | 11.82% | +0.207 | SuperBPE A · 70% Romanian · digits + hyphens |
| Proper names | 4 | 11.63% | +0.191 | SuperBPE A · 70% Romanian · digits + hyphens |
| Numbers | 4 | 11.21% | +0.205 | SuperBPE A · 70% Romanian · digits + hyphens |
| Simulated OCR | 4 | 11.52% | +0.231 | SuperBPE A · 70% Romanian · digits + hyphens |
| Punctuation | 4 | 11.60% | +0.219 | SuperBPE A · 70% Romanian · digits + hyphens |
| Regional forms | 4 | 11.58% | +0.193 | SuperBPE A · 70% Romanian · digits + hyphens |

Now change the source mix of the separate 3,126-document benchmark, using the same 23 tokenizers. Equal source weights average tokens per character across the three sources before ranking. The other rows use pooled counts on the included documents. These ranks are specific to this roster.

| Document mixture | Default rank | Savings vs RAI BPE 96k | Fewest tokens |
|---|---:|---:|---|
| All documents | 3 | 15.54% | SuperBPE A · 65% Romanian · digits + hyphens |
| Equal character budgets | 3 | 15.27% | SuperBPE A · 65% Romanian · digits + hyphens |
| Without Wikipedia | 3 | 14.55% | SuperBPE A · 65% Romanian · digits + hyphens |
| Without books | 2 | 15.80% | SuperBPE A · 65% Romanian · digits + hyphens |
| Without legal text | 4 | 15.99% | SuperBPE A · 70% Romanian · digits + hyphens |

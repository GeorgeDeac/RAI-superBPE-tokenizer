# How much do Romanian text edits cost across tokenizers?

**DeepSeek V4.1 Flash** had the smallest pooled increase (10.27%) and the smallest area under the degradation curve (14.39%). **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** used the fewest tokens across all edited inputs (1,388,724 versus 2,116,769 for DeepSeek V4.1 Flash). On clean text the two used 47,863 and 76,787, respectively. A larger clean denominator can make a given increase look smaller.

We ran all 29 tokenizers on the same 288 clean passages and 25 edited versions of each. The experiment measures token use and text reconstruction. The artificial doses do not estimate how often these edits occur or how well a language model understands them.

**† Reconstruction warning.** Salamandra 2B had 1,170 mismatches after Romanian normalization. Each mismatch was one dropped leading space, affecting 45 windows per condition. We include these counts. Across all 217,152 encodings we observed 0 unknown-token IDs.

![Positive token growth by edit family and total edited token counts](noise.svg)

![Net token change over five doses for all 29 tokenizers](noise-curves.svg)

The curves include both increases and decreases. The heatmap above keeps only increases when measuring degradation.

## Pooled net growth and actual cost

The clean column counts one pass over 288 windows. The edited column counts 7,200 windows, excluding clean. **Net growth** is `100 × (edited / (25 × clean) − 1)`. Each dose has equal weight. Added and saved count tokens separately on longer and shorter versions of each passage. Subtracting saved from added gives the net token difference. Cost rank uses edited tokens alone.

Brackets show paired 95% intervals. The last column subtracts the default (SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens) on each draw, in percentage points. All ranks use point estimates before display rounding, with equal estimates sharing a rank. Small rank gaps can reflect sampling noise.

Qwen 3 8B was only 0.01 [-0.07, 0.09] percentage points above DeepSeek V4.1 Flash in net growth. This descriptive interval includes zero. It holds the two observed leaders fixed after selection.

| Net rank | Tokenizer | Clean | Edited | Cost rank | Added | Saved | Net growth (%) | vs default (pp) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | DeepSeek V4.1 Flash | 76,787 | 2,116,769 | 25 | 209,893 | 12,799 | 10.27 [9.93, 10.61] | -5.79 [-6.47, -5.10] |
| 2 | Qwen 3 8B | 80,031 | 2,206,388 | 28 | 219,387 | 13,774 | 10.28 [9.92, 10.66] | -5.78 [-6.47, -5.10] |
| 3 | Llama 3 8B | 78,551 | 2,165,763 | 27 | 216,668 | 14,680 | 10.29 [9.94, 10.65] | -5.77 [-6.45, -5.09] |
| 4 | OpenAI o200k_base | 69,780 | 1,946,475 | 20 | 210,655 | 8,680 | 11.58 [11.16, 12.03] | -4.48 [-5.09, -3.89] |
| 5 | RoGemma 2 9B · OpenLLM-Ro | 69,715 | 1,945,921 | 19 | 208,664 | 5,618 | 11.65 [11.20, 12.11] | -4.41 [-5.00, -3.82] |
| 6 | Gemma 4 31B IT | 71,222 | 1,997,018 | 21 | 222,848 | 6,380 | 12.16 [11.67, 12.64] | -3.90 [-4.47, -3.35] |
| 7 | Mistral Nemo · Tekken | 72,313 | 2,072,523 | 24 | 270,471 | 5,773 | 14.64 [14.10, 15.21] | -1.42 [-1.92, -0.92] |
| 8 | SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 47,863 | 1,388,724 | 1 | 192,466 | 317 | 16.06 [15.14, 17.02] | 0.00 [0.00, 0.00] |
| 9 | Neurograf 80k · original | 70,732 | 2,060,700 | 23 | 292,565 | 165 | 16.54 [15.14, 18.11] | 0.48 [-0.34, 1.41] |
| 10 | EuroLLM 9B | 71,549 | 2,124,075 | 26 | 339,633 | 4,283 | 18.75 [18.00, 19.52] | 2.69 [2.30, 3.10] |
| 11 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | 47,930 | 1,426,312 | 2 | 228,389 | 327 | 19.03 [17.98, 20.14] | 2.97 [2.83, 3.13] |
| 12 | RAI BPE 96k (released) | 54,527 | 1,624,053 | 18 | 261,228 | 350 | 19.14 [18.21, 20.09] | 3.08 [2.86, 3.27] |
| 13 | BPE 128k · 70% Romanian · standard | 53,220 | 1,588,710 | 17 | 258,475 | 265 | 19.41 [18.48, 20.35] | 3.35 [3.12, 3.56] |
| 14 | BPE 96k · 65% Romanian · digits + hyphens | 52,642 | 1,576,892 | 16 | 261,168 | 326 | 19.82 [18.92, 20.78] | 3.76 [3.60, 3.91] |
| 15 | SuperBPE C · 65% Romanian · standard | 49,922 | 1,517,943 | 14 | 270,194 | 301 | 21.63 [20.42, 22.87] | 5.57 [5.24, 5.90] |
| 16 | RAI Lab 300M · released BPE 32,768 | 75,831 | 2,306,979 | 29 | 411,297 | 93 | 21.69 [19.97, 23.60] | 5.63 [4.61, 6.86] |
| 17 | SuperBPE C · 70% Romanian · standard | 49,862 | 1,518,157 | 15 | 271,942 | 335 | 21.79 [20.58, 23.04] | 5.73 [5.38, 6.08] |
| 18 | SuperBPE B · 65% Romanian · standard | 49,518 | 1,510,186 | 11 | 272,557 | 321 | 21.99 [20.73, 23.30] | 5.93 [5.57, 6.30] |
| 19 | SuperBPE A · 65% Romanian · standard | 49,567 | 1,512,511 | 13 | 273,690 | 354 | 22.06 [20.78, 23.42] | 6.00 [5.61, 6.42] |
| 20 | SuperBPE B · 70% Romanian · standard | 49,409 | 1,509,643 | 10 | 274,740 | 322 | 22.22 [20.96, 23.54] | 6.16 [5.77, 6.55] |
| 21 | SuperBPE A · 70% Romanian · standard | 49,421 | 1,511,071 | 12 | 275,876 | 330 | 22.30 [21.02, 23.68] | 6.24 [5.83, 6.67] |
| 22 | SuperBPE C · 65% Romanian · digits + hyphens | 48,356 | 1,478,939 | 8 | 270,344 | 305 | 22.34 [21.17, 23.59] | 6.28 [5.99, 6.58] |
| 23 | SuperBPE C · 70% Romanian · digits + hyphens | 48,289 | 1,479,737 | 9 | 272,841 | 329 | 22.57 [21.40, 23.84] | 6.52 [6.21, 6.83] |
| 24 | SuperBPE B · 65% Romanian · digits + hyphens | 48,001 | 1,472,491 | 4 | 272,793 | 327 | 22.71 [21.47, 24.00] | 6.65 [6.32, 6.99] |
| 24 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 48,001 | 1,472,491 | 4 | 272,793 | 327 | 22.71 [21.47, 24.00] | 6.65 [6.32, 6.99] |
| 26 | SuperBPE A · 65% Romanian · digits + hyphens | 48,130 | 1,476,757 | 7 | 273,853 | 346 | 22.73 [21.46, 24.07] | 6.67 [6.31, 7.06] |
| 27 | SuperBPE B · 70% Romanian · digits + hyphens | 47,929 | 1,472,456 | 3 | 274,568 | 337 | 22.89 [21.64, 24.20] | 6.83 [6.48, 7.20] |
| 28 | SuperBPE A · 70% Romanian · digits + hyphens | 47,970 | 1,474,733 | 6 | 275,819 | 336 | 22.97 [21.69, 24.32] | 6.91 [6.53, 7.32] |
| 29 | Salamandra 2B † | 63,928 | 2,012,071 | 22 | 417,282 | 3,411 | 25.90 [24.77, 27.09] | 9.84 [9.45, 10.26] |

## Degradation across the dose range

For each passage at each dose we compute `max(edited tokens − clean tokens, 0)`. We sum those increases over passages and divide by the tokenizer’s clean total, in percent. This keeps reductions on other passages from offsetting the increases. The reduction curve uses the reverse subtraction with the same zero floor.

**Degradation AUC** is the area under the increase curve. We start each family at zero change on clean text and join points at 5%, 10%, 25%, 50% and 100% of eligible sites by straight lines. Trapezoids span dose fractions from 0 to 1, so the area reads as an average percentage increase. The ranking averages the five family areas equally. The reduction AUC uses the same weights. Unlike the pooled net measure, the area gives wider dose gaps more weight.

The regional rules reduced the mean increase area by 3.91 [3.72, 4.11] percentage points relative to SuperBPE B Unicode. The largest difference was on emoji, where the increase area fell from 62.90% to 43.22%. For Latin Extended-A letters, the two areas were 39.29% and 39.35% respectively.

| AUC rank | Tokenizer | Increase AUC (%) | Reduction AUC (%) | Increase vs default (pp) |
|---:|---|---:|---:|---:|
| 1 | DeepSeek V4.1 Flash | 14.39 [13.95, 14.85] | 0.88 [0.84, 0.92] | -6.77 [-7.66, -5.88] |
| 2 | Qwen 3 8B | 14.43 [13.95, 14.93] | 0.90 [0.86, 0.95] | -6.73 [-7.59, -5.87] |
| 3 | Llama 3 8B | 14.53 [14.07, 15.01] | 0.98 [0.93, 1.03] | -6.64 [-7.52, -5.76] |
| 4 | RoGemma 2 9B · OpenLLM-Ro | 15.76 [15.17, 16.37] | 0.42 [0.39, 0.45] | -5.40 [-6.17, -4.65] |
| 5 | OpenAI o200k_base | 15.90 [15.34, 16.48] | 0.65 [0.62, 0.69] | -5.27 [-6.05, -4.50] |
| 6 | Gemma 4 31B IT | 16.48 [15.85, 17.12] | 0.47 [0.44, 0.50] | -4.68 [-5.42, -3.96] |
| 7 | Mistral Nemo · Tekken | 19.69 [18.97, 20.43] | 0.42 [0.38, 0.45] | -1.48 [-2.14, -0.83] |
| 8 | SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 21.16 [19.96, 22.42] | 0.03 [0.02, 0.04] | 0.00 [0.00, 0.00] |
| 9 | Neurograf 80k · original | 21.77 [19.92, 23.87] | 0.01 [0.01, 0.02] | 0.61 [-0.47, 1.84] |
| 10 | EuroLLM 9B | 24.99 [24.02, 26.01] | 0.31 [0.29, 0.33] | 3.82 [3.31, 4.34] |
| 11 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | 25.08 [23.67, 26.53] | 0.03 [0.02, 0.04] | 3.91 [3.72, 4.11] |
| 12 | RAI BPE 96k (released) | 25.22 [23.99, 26.48] | 0.03 [0.02, 0.04] | 4.05 [3.77, 4.31] |
| 13 | BPE 128k · 70% Romanian · standard | 25.56 [24.34, 26.82] | 0.02 [0.02, 0.03] | 4.40 [4.10, 4.67] |
| 14 | BPE 96k · 65% Romanian · digits + hyphens | 26.11 [24.91, 27.36] | 0.03 [0.02, 0.04] | 4.95 [4.73, 5.14] |
| 15 | SuperBPE C · 65% Romanian · standard | 28.48 [26.86, 30.12] | 0.03 [0.02, 0.04] | 7.32 [6.89, 7.75] |
| 16 | RAI Lab 300M · released BPE 32,768 | 28.56 [26.29, 31.11] | 0.00 [0.00, 0.01] | 7.40 [6.05, 9.03] |
| 17 | SuperBPE C · 70% Romanian · standard | 28.71 [27.10, 30.37] | 0.03 [0.02, 0.04] | 7.54 [7.08, 8.00] |
| 18 | SuperBPE B · 65% Romanian · standard | 28.97 [27.28, 30.70] | 0.03 [0.02, 0.04] | 7.81 [7.33, 8.30] |
| 19 | SuperBPE A · 65% Romanian · standard | 29.07 [27.38, 30.84] | 0.03 [0.02, 0.04] | 7.91 [7.38, 8.45] |
| 20 | SuperBPE B · 70% Romanian · standard | 29.27 [27.59, 31.02] | 0.03 [0.02, 0.04] | 8.11 [7.60, 8.63] |
| 21 | SuperBPE A · 70% Romanian · standard | 29.39 [27.69, 31.23] | 0.03 [0.02, 0.04] | 8.23 [7.67, 8.78] |
| 22 | SuperBPE C · 65% Romanian · digits + hyphens | 29.42 [27.84, 31.06] | 0.03 [0.02, 0.04] | 8.26 [7.87, 8.65] |
| 23 | SuperBPE C · 70% Romanian · digits + hyphens | 29.74 [28.15, 31.39] | 0.03 [0.02, 0.04] | 8.58 [8.17, 8.99] |
| 24 | SuperBPE B · 65% Romanian · digits + hyphens | 29.91 [28.26, 31.62] | 0.03 [0.02, 0.04] | 8.75 [8.31, 9.19] |
| 24 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 29.91 [28.26, 31.62] | 0.03 [0.02, 0.04] | 8.75 [8.31, 9.19] |
| 26 | SuperBPE A · 65% Romanian · digits + hyphens | 29.95 [28.28, 31.74] | 0.03 [0.02, 0.04] | 8.79 [8.30, 9.30] |
| 27 | SuperBPE B · 70% Romanian · digits + hyphens | 30.16 [28.50, 31.88] | 0.03 [0.02, 0.04] | 8.99 [8.53, 9.47] |
| 28 | SuperBPE A · 70% Romanian · digits + hyphens | 30.27 [28.60, 32.06] | 0.03 [0.02, 0.04] | 9.11 [8.60, 9.64] |
| 29 | Salamandra 2B † | 34.36 [32.87, 35.89] | 0.27 [0.24, 0.31] | 13.20 [12.70, 13.73] |

## Partial UTF-8 tokens

A partial token starts or ends inside a UTF-8 character. We count each occurrence and divide by all tokens at that dose. A split character can contribute several partial tokens. The denominator can grow even when the partial count stays fixed. Zero fallback alone says nothing about total cost.

At the same 2,425 positions, the default produced 26 partial tokens out of 51,722 for Latin Extended-A letters and 814 out of 52,070 for emoji. RoGemma 2 9B · OpenLLM-Ro recorded zero partial tokens across all 26 conditions. The table gives shares in percent. The chart includes all five doses.

![Partial UTF-8 token rates from clean through all Latin and emoji doses](noise-fallback.svg)

| Tokenizer | Clean (%) | Latin 10% | Latin 100% | Emoji 10% | Emoji 100% |
|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 0.746 | 5.309 | 32.094 | 6.587 | 39.808 |
| Qwen 3 8B | 0.012 | 4.928 | 33.525 | 6.044 | 39.843 |
| Llama 3 8B | 0.779 | 5.534 | 33.467 | 6.875 | 40.825 |
| RoGemma 2 9B · OpenLLM-Ro | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| OpenAI o200k_base | 0.123 | 3.905 | 24.808 | 6.236 | 39.214 |
| Gemma 4 31B IT | 0.230 | 0.486 | 1.842 | 0.354 | 1.081 |
| Mistral Nemo · Tekken | 0.586 | 5.198 | 31.315 | 9.640 | 50.388 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 0.046 | 0.050 | 0.066 | 1.563 | 9.419 |
| Neurograf 80k · original | 0.424 | 6.419 | 36.155 | 7.043 | 38.844 |
| EuroLLM 9B | 0.296 | 1.585 | 8.742 | 9.415 | 42.595 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 0.096 | 0.097 | 0.094 | 8.612 | 42.902 |
| RAI BPE 96k (released) | 0.389 | 7.883 | 41.080 | 8.023 | 41.915 |
| BPE 128k · 70% Romanian · standard | 0.365 | 7.920 | 40.956 | 7.761 | 40.463 |
| BPE 96k · 65% Romanian · digits + hyphens | 0.323 | 8.184 | 42.482 | 8.209 | 42.595 |
| SuperBPE C · 65% Romanian · standard | 0.341 | 8.509 | 42.200 | 8.535 | 42.343 |
| RAI Lab 300M · released BPE 32,768 | 0.360 | 5.688 | 33.650 | 11.267 | 47.758 |
| SuperBPE C · 70% Romanian · standard | 0.433 | 8.473 | 41.412 | 8.621 | 42.266 |
| SuperBPE B · 65% Romanian · standard | 0.368 | 8.585 | 42.258 | 8.730 | 42.914 |
| SuperBPE A · 65% Romanian · standard | 0.440 | 8.700 | 42.484 | 8.782 | 42.844 |
| SuperBPE B · 70% Romanian · standard | 0.453 | 8.549 | 41.458 | 8.815 | 42.777 |
| SuperBPE A · 70% Romanian · standard | 0.502 | 8.647 | 41.724 | 8.850 | 42.703 |
| SuperBPE C · 65% Romanian · digits + hyphens | 0.364 | 8.763 | 42.801 | 8.790 | 42.949 |
| SuperBPE C · 70% Romanian · digits + hyphens | 0.447 | 8.716 | 41.985 | 8.989 | 43.349 |
| SuperBPE B · 65% Romanian · digits + hyphens | 0.392 | 8.834 | 42.833 | 8.983 | 43.500 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 0.346 | 7.767 | 37.572 | 8.942 | 43.479 |
| SuperBPE A · 65% Romanian · digits + hyphens | 0.457 | 8.933 | 43.037 | 9.018 | 43.406 |
| SuperBPE B · 70% Romanian · digits + hyphens | 0.476 | 8.791 | 42.035 | 9.064 | 43.372 |
| SuperBPE A · 70% Romanian · digits + hyphens | 0.521 | 8.882 | 42.284 | 9.091 | 43.276 |
| Salamandra 2B † | 1.115 | 5.075 | 23.718 | 13.608 | 51.381 |

## Sampling and interpretation

We reuse the [original experiment](../sensitivity/noise.md), including one 768-character window from each of 96 eligible documents per source (Wikipedia, Wikisource books and Wikisource legal texts, seed 7241). Clean text uses NFC and Romanian normalization. Each family starts afresh and shuffles eligible positions once with seed 7242. Each dose takes the stated share of all sites rounded down and keeps earlier replacements.

- **Cedillas** replace 3,620 eligible ș and ț letters with legacy forms at full dose. RAI normalization reverses these substitutions.
- **Stripped** removes diacritics from up to 10,513 Romanian ă, â, î, ș and ț letters. Both spelling tests include uppercase letters.
- **Spaces** duplicates up to 24,254 single spaces after a non-whitespace character and before an ASCII letter. The measured cost includes the additional characters.
- **Latin** and **emoji** replace the ASCII letters at the same sites. We sample uniformly from U+0100–U+017F excluding Romanian diacritics and legacy forms, or U+1F600–U+1F64F, respectively.

We resampled 96 documents per source with replacement 2,000 times (seed 7243). Each draw keeps passages, versions and tokenizers paired. Ratios and areas use pooled counts on that draw. Intervals use the 2.5th and 97.5th percentiles and are pointwise, conditional on the fixed edits and trained tokenizers. They do not adjust for ranking multiple systems.

We encoded raw content without automatic wrappers. Of 19,908 literal decode mismatches, 18,738 disappear after the same NFC and Romanian normalization on both strings. Each observed non-UNK ID was decoded alone. A replacement character signals an incomplete UTF-8 sequence for these codecs. The inputs contain no literal U+FFFD. Unknown markers and full-sequence reconstruction failures are counted separately. A short sequence with lost content is unreliable.

## Reproduce on CPU

With the repository’s `[analysis]` dependencies, check the reports offline from [paired counts](noise-counts.json.gz). This compares condition hashes and ordered token and partial counts with the [sensitivity archive](../sensitivity/noise.json) for all 26 conditions. The [summary](noise.json) includes raw totals, decode checks, paired intervals and each dose’s change from clean. Cases follow the conditions array in order. Neither file includes passages.

```sh
python -m benchmarks.compare_noise --check
```

For a full [replay](../../benchmarks/compare_noise.py), use the `[parallel]` extra with tokenizers 0.23.3 and tiktoken 0.14.0. Keep [verified external files](../../src/rai_superbpe/external.json) in `external/<id>/tokenizer.json` and the [pinned references](../../data/parallel.json) `gemma4.json`, `deepseek.json` and `o200k.tiktoken` in `out/parallel-inputs`. Run from the repository root. This command uses local files only.

```sh
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.compare_noise \
  --external-dir external --inputs out/parallel-inputs --output out/leaderboards/noise
```

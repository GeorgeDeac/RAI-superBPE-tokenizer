# Romanian and English on the same content

[Project](../../README.md) · [Method and replay](../../docs/parallel.md) · [Offline calculator](index.html) · [Matched vocabulary](vocabulary.md) · [Estimates](summary.json)

How many input tokens do translations of the same sentence take? The paired tests encode each side separately, without a template or added control tokens. The table compares **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** (98,304 entries) with its single-stage parent, **BPE 96k · 65% Romanian · digits + hyphens** (96,000 entries). They share the same base mix and splitting rules. The default also uses 512 merges learned from a [separate Wikipedia sample](../../docs/training-data.md#regional-pair-training).

| Corpus | Pairs | RO tokens | EN tokens | RO vs EN | Saved vs parent · RO | Saved vs parent · EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLORES-200 | 2,009 | 47,965 | 45,994 | +4.29% | 18.73% [18.34, 19.12] | 14.94% [14.53, 15.34] |
| WMT16 news | 1,999 | 43,934 | 44,976 | -2.32% | 18.72% [18.26, 19.20] | 15.12% [14.43, 15.83] |

The **RO vs EN** column holds the tokenizer fixed. The **saved** columns hold the language fixed. Brackets give 95% percentile intervals over 10,000 paired resamples of articles. A small language gap can also come from expensive English. Check both lengths.

![Pooled character and word rates in Romanian and English on FLORES-200 and WMT16](../figures/translation-rates.svg)

[All 68 on FLORES-200](#flores-200-compression-and-fertility) · [All 68 on WMT16](#wmt16-news-compression-and-fertility)

<a id="how-the-coverage-variants-compare-with-b"></a>

## How the coverage variants compare with SuperBPE B

SuperBPE B Reuse rearranges pairs of partial UTF-8 tokens using existing IDs. SuperBPE B Unicode adds 512 IDs. SuperBPE B Unicode + regional extends the v1.3.0 vocabulary with 1,280 Unicode and 512 regional merges. The table gives the change in total token count from the 96k SuperBPE B fit on each side. Negative values mean fewer tokens. **Tie** means equal totals in that language. We omit the interval for a tie only when both bounds are zero.

| Configuration | FLORES RO | FLORES EN | WMT16 RO | WMT16 EN |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | Tie | Tie | Tie | Tie |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | -8 | -8 | Tie | Tie |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | -19 | -12 | -4 | -4 |

![Selected translations and the separate spacing control](../figures/parallel.svg)

## Reading the tables

ID counts are totals and means are tokens per sentence. The language gap is `100 × (RO tokens / EN tokens − 1)`. **Per char** compares tokens per Unicode character in the same way. **Changed** counts decoded strings differing from their input. **Failed** counts differences that remain after NFC and Romanian cedilla mapping on both sides. Treat any row with failures as a diagnostic. No sentences were dropped. Ties can reflect shared vocabularies.

Each **compression and fertility** table divides pooled Unicode characters by tokens (CR) and tokens by whitespace words (FR), separately per language. Translation changes both denominators. The [G2 spelling experiment](../efficiency/comparisons.md#spelling) instead keeps the words fixed.

![SuperBPE B Unicode + regional savings against named references on each corpus](../figures/paired-savings.svg)

**Fewer IDs** compares the token count for SuperBPE B Unicode + regional with each reference in that language, `100 × (1 − candidate / reference)`. **More text** is the corresponding increase in nominal capacity, `100 × (reference / candidate − 1)`. Negative numbers indicate a disadvantage for the default. These are ratios of pooled totals.

## FLORES-200

2,009 pairs from 562 articles. The Romanian side has 289,613 characters and the English side has 257,160 (+12.62% for Romanian). Ordered by Romanian count.

| Configuration | RO IDs | EN IDs | RO mean | EN mean | RO vs EN [95%] | Per char | Changed RO / EN | Failed RO / EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 47,055 | 47,620 | 23.42 | 23.70 | -1.19% [-1.78, -0.58] | -12.26% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 47,397 | 45,610 | 23.59 | 22.70 | +3.92% [3.28, 4.57] | -7.73% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 47,617 | 47,862 | 23.70 | 23.82 | -0.51% [-1.09, 0.09] | -11.66% | 1 / 1 | 0 / 0 |
| SuperBPE A · 70% Romanian · standard | 47,902 | 48,468 | 23.84 | 24.13 | -1.17% [-1.75, -0.57] | -12.24% | 1 / 1 | 0 / 0 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 47,965 | 45,994 | 23.88 | 22.89 | +4.29% [3.67, 4.93] | -7.40% | 1 / 1 | 0 / 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 47,976 | 45,998 | 23.88 | 22.90 | +4.30% [3.69, 4.94] | -7.39% | 1 / 1 | 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 47,984 | 46,006 | 23.88 | 22.90 | +4.30% [3.69, 4.94] | -7.39% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 47,984 | 46,006 | 23.88 | 22.90 | +4.30% [3.69, 4.94] | -7.39% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · standard | 48,233 | 46,454 | 24.01 | 23.12 | +3.83% [3.22, 4.46] | -7.81% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · standard | 48,510 | 48,710 | 24.15 | 24.25 | -0.41% [-0.98, 0.19] | -11.57% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 48,800 | 48,616 | 24.29 | 24.20 | +0.38% [-0.22, 0.99] | -10.87% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · standard | 48,854 | 46,866 | 24.32 | 23.33 | +4.24% [3.64, 4.87] | -7.44% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 49,094 | 46,877 | 24.44 | 23.33 | +4.73% [4.11, 5.37] | -7.01% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · standard | 49,719 | 49,434 | 24.75 | 24.61 | +0.58% [-0.01, 1.18] | -10.69% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · standard | 49,972 | 47,735 | 24.87 | 23.76 | +4.69% [4.09, 5.32] | -7.04% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 58,688 | 62,705 | 29.21 | 31.21 | -6.41% [-7.05, -5.75] | -16.89% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 58,903 | 54,920 | 29.32 | 27.34 | +7.25% [6.59, 7.94] | -4.77% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 59,016 | 54,073 | 29.38 | 26.92 | +9.14% [8.48, 9.84] | -3.09% | 1 / 1 | 0 / 0 |
| BPE 128k · 70% Romanian · standard | 59,037 | 54,586 | 29.39 | 27.17 | +8.15% [7.49, 8.83] | -3.97% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits | 59,176 | 62,612 | 29.46 | 31.17 | -5.49% [-6.14, -4.82] | -16.08% | 1 / 1 | 0 / 0 |
| Neurograf 80k · Romanian normalization | 59,282 | 67,937 | 29.51 | 33.82 | -12.74% [-13.37, -12.09] | -22.52% | 1 / 1 | 0 / 0 |
| Neurograf 80k · original | 59,284 | 67,941 | 29.51 | 33.82 | -12.74% [-13.37, -12.10] | -22.52% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits | 59,384 | 54,935 | 29.56 | 27.34 | +8.10% [7.41, 8.79] | -4.01% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 70% Romanian · standard | 59,428 | 55,952 | 29.58 | 27.85 | +6.21% [5.54, 6.91] | -5.69% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits | 59,508 | 54,096 | 29.62 | 26.93 | +10.00% [9.32, 10.71] | -2.32% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 59,521 | 63,486 | 29.63 | 31.60 | -6.25% [-6.89, -5.60] | -16.75% | 1 / 1 | 0 / 0 |
| BPE 128k · 47.5% Romanian · standard | 59,573 | 53,410 | 29.65 | 26.59 | +11.54% [10.85, 12.26] | -0.96% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · hyphens | 59,720 | 55,774 | 29.73 | 27.76 | +7.07% [6.42, 7.75] | -4.92% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · hyphens | 59,834 | 54,939 | 29.78 | 27.35 | +8.91% [8.26, 9.59] | -3.29% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 47.5% Romanian · standard | 59,996 | 53,828 | 29.86 | 26.79 | +11.46% [10.77, 12.17] | -1.03% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · standard | 60,027 | 63,439 | 29.88 | 31.58 | -5.38% [-6.03, -4.72] | -15.98% | 1 / 1 | 0 / 0 |
| BPE 96k (released) · 70% Romanian · standard | 60,224 | 55,784 | 29.98 | 27.77 | +7.96% [7.29, 8.64] | -4.14% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · standard | 60,341 | 54,950 | 30.04 | 27.35 | +9.81% [9.15, 10.50] | -2.49% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 70% Romanian · standard | 60,596 | 57,414 | 30.16 | 28.58 | +5.54% [4.88, 6.23] | -6.28% | 1 / 1 | 0 / 0 |
| BPE 96k · 47.5% Romanian · standard | 60,936 | 54,194 | 30.33 | 26.98 | +12.44% [11.75, 13.16] | -0.16% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 47.5% Romanian · standard | 61,286 | 54,679 | 30.51 | 27.22 | +12.08% [11.40, 12.80] | -0.48% | 1 / 1 | 0 / 0 |
| Lab BPE 64,512 · 5% stripped copies | 61,339 | 66,589 | 30.53 | 33.15 | -7.88% [-8.54, -7.22] | -18.21% | 0 / 0 | 0 / 0 |
| BPE 64k · 70% Romanian · standard | 62,384 | 58,079 | 31.05 | 28.91 | +7.41% [6.76, 8.08] | -4.62% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 70% Romanian · standard | 62,710 | 59,989 | 31.21 | 29.86 | +4.54% [3.90, 5.20] | -7.18% | 1 / 1 | 0 / 0 |
| BPE 64k · 47.5% Romanian · standard | 63,354 | 55,775 | 31.54 | 27.76 | +13.59% [12.92, 14.29] | +0.86% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 47.5% Romanian · standard | 63,684 | 56,258 | 31.70 | 28.00 | +13.20% [12.54, 13.89] | +0.52% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 65,620 | 76,429 | 32.66 | 38.04 | -14.14% [-14.75, -13.53] | -23.76% | 1 / 1 | 0 / 0 |
| Lab BPE 32,768 · full Wikipedia refit | 65,804 | 74,483 | 32.75 | 37.07 | -11.65% [-12.28, -11.02] | -21.55% | 0 / 0 | 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 65,804 | 74,483 | 32.75 | 37.07 | -11.65% [-12.28, -11.02] | -21.55% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · no augmentation | 65,849 | 74,620 | 32.78 | 37.14 | -11.75% [-12.37, -11.13] | -21.64% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · 5% stripped copies | 65,951 | 74,618 | 32.83 | 37.14 | -11.62% [-12.23, -10.99] | -21.52% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits | 66,033 | 76,335 | 32.87 | 38.00 | -13.50% [-14.11, -12.88] | -23.19% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 66,313 | 77,150 | 33.01 | 38.40 | -14.05% [-14.65, -13.44] | -23.68% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · standard | 66,722 | 77,139 | 33.21 | 38.40 | -13.50% [-14.11, -12.89] | -23.20% | 1 / 1 | 0 / 0 |
| Lab Unigram 32,768 · 5% stripped copies | 67,795 | 82,493 | 33.75 | 41.06 | -17.82% [-18.42, -17.21] | -27.03% | 1 / 1 | 1 / 1 |
| Salamandra 2B | 71,070 | 57,776 | 35.38 | 28.76 | +23.01% [22.21, 23.84] | +9.23% | 0 / 0 | 0 / 0 |
| Amazon Ergo | 79,568 | 53,122 | 39.61 | 26.44 | +49.78% [48.72, 50.93] | +33.00% | 0 / 0 | 0 / 0 |
| EuroLLM 9B | 80,759 | 56,342 | 40.20 | 28.04 | +43.34% [42.31, 44.41] | +27.28% | 0 / 0 | 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 81,973 | 52,856 | 40.80 | 26.31 | +55.09% [53.93, 56.30] | +37.71% | 0 / 0 | 0 / 0 |
| Gemma 3 4B | 83,210 | 52,995 | 41.42 | 26.38 | +57.01% [55.81, 58.27] | +39.42% | 0 / 0 | 0 / 0 |
| Gemma 4 31B IT | 83,210 | 52,995 | 41.42 | 26.38 | +57.01% [55.81, 58.27] | +39.42% | 0 / 0 | 0 / 0 |
| Qwen4 35B A3B · compat | 84,560 | 53,698 | 42.09 | 26.73 | +57.47% [56.29, 58.69] | +39.83% | 0 / 0 | 0 / 0 |
| OpenAI o200k_base | 85,347 | 52,409 | 42.48 | 26.09 | +62.85% [61.62, 64.15] | +44.60% | 0 / 0 | 0 / 0 |
| Mistral Nemo · Tekken | 87,094 | 54,305 | 43.35 | 27.03 | +60.38% [59.10, 61.70] | +42.41% | 0 / 0 | 0 / 0 |
| NemoChonk Nano 95B A7B Preview | 88,337 | 53,779 | 43.97 | 26.77 | +64.26% [62.99, 65.58] | +45.85% | 0 / 0 | 0 / 0 |
| Inkling 2 Mini | 88,410 | 57,119 | 44.01 | 28.43 | +54.78% [53.61, 55.99] | +37.44% | 0 / 0 | 0 / 0 |
| GLM 5.4 | 91,332 | 53,004 | 45.46 | 26.38 | +72.31% [70.98, 73.69] | +53.00% | 0 / 0 | 0 / 0 |
| DeepSeek V4.1 Flash | 98,001 | 52,736 | 48.78 | 26.25 | +85.83% [84.28, 87.46] | +65.01% | 0 / 0 | 0 / 0 |
| Llama 3 8B | 98,863 | 52,963 | 49.21 | 26.36 | +86.66% [85.09, 88.31] | +65.75% | 0 / 0 | 0 / 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 98,863 | 52,963 | 49.21 | 26.36 | +86.66% [85.09, 88.31] | +65.75% | 0 / 0 | 0 / 0 |
| Qwen 2.5 7B | 100,092 | 53,876 | 49.82 | 26.82 | +85.78% [84.15, 87.46] | +64.96% | 0 / 0 | 0 / 0 |
| Qwen 3 8B | 100,092 | 53,876 | 49.82 | 26.82 | +85.78% [84.15, 87.46] | +64.96% | 0 / 0 | 0 / 0 |
| Kimi K3.1 Pro | 100,354 | 52,921 | 49.95 | 26.34 | +89.63% [88.00, 91.32] | +68.38% | 0 / 0 | 0 / 0 |

### FLORES-200 compression and fertility

46,446 Romanian words and 42,855 English words.

| Configuration | RO chars/token ↑ | EN chars/token ↑ | RO tokens/word ↓ | EN tokens/word ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 6.155 | 5.400 | 1.013 | 1.111 |
| SuperBPE A · 65% Romanian · digits + hyphens | 6.110 | 5.638 | 1.020 | 1.064 |
| SuperBPE B · 70% Romanian · digits + hyphens | 6.082 | 5.373 | 1.025 | 1.117 |
| SuperBPE A · 70% Romanian · standard | 6.046 | 5.306 | 1.031 | 1.131 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 6.038 | 5.591 | 1.033 | 1.073 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 6.037 | 5.591 | 1.033 | 1.073 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 6.036 | 5.590 | 1.033 | 1.074 |
| SuperBPE B · 65% Romanian · digits + hyphens | 6.036 | 5.590 | 1.033 | 1.074 |
| SuperBPE A · 65% Romanian · standard | 6.004 | 5.536 | 1.038 | 1.084 |
| SuperBPE B · 70% Romanian · standard | 5.970 | 5.279 | 1.044 | 1.137 |
| SuperBPE C · 70% Romanian · digits + hyphens | 5.935 | 5.290 | 1.051 | 1.134 |
| SuperBPE B · 65% Romanian · standard | 5.928 | 5.487 | 1.052 | 1.094 |
| SuperBPE C · 65% Romanian · digits + hyphens | 5.899 | 5.486 | 1.057 | 1.094 |
| SuperBPE C · 70% Romanian · standard | 5.825 | 5.202 | 1.070 | 1.154 |
| SuperBPE C · 65% Romanian · standard | 5.796 | 5.387 | 1.076 | 1.114 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 4.935 | 4.101 | 1.264 | 1.463 |
| BPE 96k · 70% Romanian · digits + hyphens | 4.917 | 4.682 | 1.268 | 1.282 |
| BPE 96k · 65% Romanian · digits + hyphens | 4.907 | 4.756 | 1.271 | 1.262 |
| BPE 128k · 70% Romanian · standard | 4.906 | 4.711 | 1.271 | 1.274 |
| Pilot BPE 96k · Wikipedia · digits | 4.894 | 4.107 | 1.274 | 1.461 |
| Neurograf 80k · Romanian normalization | 4.885 | 3.785 | 1.276 | 1.585 |
| Neurograf 80k · original | 4.885 | 3.785 | 1.276 | 1.585 |
| BPE 96k · 70% Romanian · digits | 4.877 | 4.681 | 1.279 | 1.282 |
| Early BPE 128k · 70% Romanian · standard | 4.873 | 4.596 | 1.280 | 1.306 |
| BPE 96k · 65% Romanian · digits | 4.867 | 4.754 | 1.281 | 1.262 |
| Pilot BPE 96k · Wikipedia · hyphens | 4.866 | 4.051 | 1.282 | 1.481 |
| BPE 128k · 47.5% Romanian · standard | 4.861 | 4.815 | 1.283 | 1.246 |
| BPE 96k · 70% Romanian · hyphens | 4.850 | 4.611 | 1.286 | 1.301 |
| BPE 96k · 65% Romanian · hyphens | 4.840 | 4.681 | 1.288 | 1.282 |
| Early BPE 128k · 47.5% Romanian · standard | 4.827 | 4.777 | 1.292 | 1.256 |
| Pilot BPE 96k · Wikipedia · standard | 4.825 | 4.054 | 1.292 | 1.480 |
| BPE 96k (released) · 70% Romanian · standard | 4.809 | 4.610 | 1.297 | 1.302 |
| BPE 96k · 65% Romanian · standard | 4.800 | 4.680 | 1.299 | 1.282 |
| Early BPE 96k · 70% Romanian · standard | 4.779 | 4.479 | 1.305 | 1.340 |
| BPE 96k · 47.5% Romanian · standard | 4.753 | 4.745 | 1.312 | 1.265 |
| Early BPE 96k · 47.5% Romanian · standard | 4.726 | 4.703 | 1.320 | 1.276 |
| Lab BPE 64,512 · 5% stripped copies | 4.722 | 3.862 | 1.321 | 1.554 |
| BPE 64k · 70% Romanian · standard | 4.642 | 4.428 | 1.343 | 1.355 |
| Early BPE 64k · 70% Romanian · standard | 4.618 | 4.287 | 1.350 | 1.400 |
| BPE 64k · 47.5% Romanian · standard | 4.571 | 4.611 | 1.364 | 1.301 |
| Early BPE 64k · 47.5% Romanian · standard | 4.548 | 4.571 | 1.371 | 1.313 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 4.413 | 3.365 | 1.413 | 1.783 |
| Lab BPE 32,768 · full Wikipedia refit | 4.401 | 3.453 | 1.417 | 1.738 |
| RAI Lab 300M · released BPE 32,768 | 4.401 | 3.453 | 1.417 | 1.738 |
| Lab BPE 32,768 · no augmentation | 4.398 | 3.446 | 1.418 | 1.741 |
| Lab BPE 32,768 · 5% stripped copies | 4.391 | 3.446 | 1.420 | 1.741 |
| Pilot BPE 32k · Wikipedia · digits | 4.386 | 3.369 | 1.422 | 1.781 |
| Pilot BPE 32k · Wikipedia · hyphens | 4.367 | 3.333 | 1.428 | 1.800 |
| Pilot BPE 32k · Wikipedia · standard | 4.341 | 3.334 | 1.437 | 1.800 |
| Lab Unigram 32,768 · 5% stripped copies | 4.272 | 3.117 | 1.460 | 1.925 |
| Salamandra 2B | 4.075 | 4.451 | 1.530 | 1.348 |
| Amazon Ergo | 3.640 | 4.841 | 1.713 | 1.240 |
| EuroLLM 9B | 3.586 | 4.564 | 1.739 | 1.315 |
| RoGemma 2 9B · OpenLLM-Ro | 3.533 | 4.865 | 1.765 | 1.233 |
| Gemma 3 4B | 3.481 | 4.853 | 1.792 | 1.237 |
| Gemma 4 31B IT | 3.481 | 4.853 | 1.792 | 1.237 |
| Qwen4 35B A3B · compat | 3.425 | 4.789 | 1.821 | 1.253 |
| OpenAI o200k_base | 3.393 | 4.907 | 1.838 | 1.223 |
| Mistral Nemo · Tekken | 3.325 | 4.735 | 1.875 | 1.267 |
| NemoChonk Nano 95B A7B Preview | 3.279 | 4.782 | 1.902 | 1.255 |
| Inkling 2 Mini | 3.276 | 4.502 | 1.904 | 1.333 |
| GLM 5.4 | 3.171 | 4.852 | 1.966 | 1.237 |
| DeepSeek V4.1 Flash | 2.955 | 4.876 | 2.110 | 1.231 |
| Llama 3 8B | 2.929 | 4.855 | 2.129 | 1.236 |
| RoLlama 3.1 8B · OpenLLM-Ro | 2.929 | 4.855 | 2.129 | 1.236 |
| Qwen 2.5 7B | 2.893 | 4.773 | 2.155 | 1.257 |
| Qwen 3 8B | 2.893 | 4.773 | 2.155 | 1.257 |
| Kimi K3.1 Pro | 2.886 | 4.859 | 2.161 | 1.235 |

### SuperBPE B Unicode + regional savings on FLORES-200

| Reference | Fewer RO IDs | Fewer EN IDs | More RO text | More EN text |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | -1.93% [-2.19, -1.68] | 3.41% [3.17, 3.66] | -1.90% [-2.14, -1.65] | 3.54% [3.27, 3.80] |
| SuperBPE A · 65% Romanian · digits + hyphens | -1.20% [-1.42, -0.98] | -0.84% [-1.06, -0.63] | -1.18% [-1.40, -0.97] | -0.83% [-1.05, -0.62] |
| SuperBPE B · 70% Romanian · digits + hyphens | -0.73% [-0.88, -0.58] | 3.90% [3.70, 4.12] | -0.73% [-0.87, -0.58] | 4.06% [3.84, 4.29] |
| SuperBPE A · 70% Romanian · standard | -0.13% [-0.51, 0.25] | 5.10% [4.73, 5.48] | -0.13% [-0.51, 0.25] | 5.38% [4.97, 5.80] |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 0.023% [0.008, 0.040] | 0.009% [0.00, 0.020] | 0.023% [0.008, 0.040] | 0.009% [0.00, 0.020] |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 0.040% [0.019, 0.063] | 0.026% [0.009, 0.048] | 0.040% [0.019, 0.063] | 0.026% [0.009, 0.048] |
| SuperBPE B · 65% Romanian · digits + hyphens | 0.040% [0.019, 0.063] | 0.026% [0.009, 0.048] | 0.040% [0.019, 0.063] | 0.026% [0.009, 0.048] |
| SuperBPE A · 65% Romanian · standard | 0.56% [0.20, 0.92] | 0.99% [0.62, 1.36] | 0.56% [0.20, 0.93] | 1.00% [0.63, 1.38] |
| SuperBPE B · 70% Romanian · standard | 1.12% [0.82, 1.45] | 5.58% [5.25, 5.90] | 1.14% [0.82, 1.47] | 5.91% [5.54, 6.27] |
| SuperBPE C · 70% Romanian · digits + hyphens | 1.71% [1.50, 1.93] | 5.39% [5.17, 5.62] | 1.74% [1.52, 1.96] | 5.70% [5.46, 5.95] |
| SuperBPE B · 65% Romanian · standard | 1.82% [1.55, 2.10] | 1.86% [1.58, 2.15] | 1.85% [1.58, 2.15] | 1.90% [1.61, 2.20] |
| SuperBPE C · 65% Romanian · digits + hyphens | 2.30% [2.10, 2.50] | 1.88% [1.70, 2.07] | 2.35% [2.15, 2.56] | 1.92% [1.73, 2.12] |
| SuperBPE C · 70% Romanian · standard | 3.53% [3.21, 3.85] | 6.96% [6.64, 7.28] | 3.66% [3.31, 4.00] | 7.48% [7.12, 7.85] |
| SuperBPE C · 65% Romanian · standard | 4.02% [3.71, 4.32] | 3.65% [3.33, 3.96] | 4.18% [3.86, 4.51] | 3.79% [3.45, 4.13] |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 18.27% [17.73, 18.81] | 26.65% [26.10, 27.19] | 22.36% [21.55, 23.17] | 36.33% [35.31, 37.35] |
| BPE 96k · 70% Romanian · digits + hyphens | 18.57% [18.18, 18.97] | 16.25% [15.88, 16.62] | 22.80% [22.22, 23.41] | 19.41% [18.88, 19.94] |
| BPE 96k · 65% Romanian · digits + hyphens | 18.73% [18.34, 19.12] | 14.94% [14.53, 15.34] | 23.04% [22.46, 23.64] | 17.57% [17.00, 18.12] |
| BPE 128k · 70% Romanian · standard | 18.75% [18.29, 19.22] | 15.74% [15.30, 16.19] | 23.08% [22.39, 23.79] | 18.68% [18.06, 19.31] |
| Pilot BPE 96k · Wikipedia · digits | 18.95% [18.41, 19.48] | 26.54% [25.99, 27.08] | 23.37% [22.56, 24.19] | 36.13% [35.12, 37.14] |
| Neurograf 80k · Romanian normalization | 19.09% [18.67, 19.51] | 32.30% [31.89, 32.71] | 23.59% [22.96, 24.23] | 47.71% [46.81, 48.61] |
| Neurograf 80k · original | 19.09% [18.68, 19.51] | 32.30% [31.89, 32.72] | 23.60% [22.96, 24.24] | 47.72% [46.82, 48.62] |
| BPE 96k · 70% Romanian · digits | 19.23% [18.83, 19.63] | 16.28% [15.91, 16.65] | 23.81% [23.20, 24.43] | 19.44% [18.92, 19.97] |
| Early BPE 128k · 70% Romanian · standard | 19.29% [18.84, 19.74] | 17.80% [17.39, 18.20] | 23.90% [23.21, 24.59] | 21.65% [21.05, 22.24] |
| BPE 96k · 65% Romanian · digits | 19.40% [19.01, 19.79] | 14.98% [14.57, 15.38] | 24.07% [23.48, 24.68] | 17.62% [17.05, 18.18] |
| Pilot BPE 96k · Wikipedia · hyphens | 19.41% [18.87, 19.94] | 27.55% [27.04, 28.05] | 24.09% [23.26, 24.91] | 38.03% [37.06, 38.99] |
| BPE 128k · 47.5% Romanian · standard | 19.49% [19.04, 19.93] | 13.89% [13.38, 14.39] | 24.20% [23.52, 24.89] | 16.12% [15.44, 16.81] |
| BPE 96k · 70% Romanian · hyphens | 19.68% [19.26, 20.10] | 17.54% [17.15, 17.92] | 24.51% [23.85, 25.16] | 21.26% [20.70, 21.84] |
| BPE 96k · 65% Romanian · hyphens | 19.84% [19.42, 20.25] | 16.28% [15.86, 16.70] | 24.75% [24.10, 25.39] | 19.45% [18.86, 20.05] |
| Early BPE 128k · 47.5% Romanian · standard | 20.05% [19.62, 20.49] | 14.55% [14.08, 15.03] | 25.08% [24.41, 25.77] | 17.03% [16.38, 17.69] |
| Pilot BPE 96k · Wikipedia · standard | 20.09% [19.56, 20.62] | 27.50% [26.99, 28.00] | 25.15% [24.32, 25.98] | 37.93% [36.97, 38.89] |
| BPE 96k (released) · 70% Romanian · standard | 20.36% [19.94, 20.77] | 17.55% [17.16, 17.94] | 25.56% [24.90, 26.22] | 21.29% [20.72, 21.86] |
| BPE 96k · 65% Romanian · standard | 20.51% [20.10, 20.92] | 16.30% [15.88, 16.72] | 25.80% [25.15, 26.46] | 19.47% [18.88, 20.08] |
| Early BPE 96k · 70% Romanian · standard | 20.84% [20.43, 21.27] | 19.89% [19.50, 20.28] | 26.33% [25.67, 27.01] | 24.83% [24.22, 25.44] |
| BPE 96k · 47.5% Romanian · standard | 21.29% [20.88, 21.69] | 15.13% [14.68, 15.58] | 27.04% [26.39, 27.70] | 17.83% [17.20, 18.46] |
| Early BPE 96k · 47.5% Romanian · standard | 21.74% [21.35, 22.13] | 15.88% [15.45, 16.32] | 27.77% [27.14, 28.43] | 18.88% [18.28, 19.50] |
| Lab BPE 64,512 · 5% stripped copies | 21.80% [21.27, 22.35] | 30.93% [30.36, 31.49] | 27.88% [27.02, 28.78] | 44.78% [43.59, 45.97] |
| BPE 64k · 70% Romanian · standard | 23.11% [22.74, 23.48] | 20.81% [20.44, 21.17] | 30.06% [29.44, 30.69] | 26.28% [25.70, 26.85] |
| Early BPE 64k · 70% Romanian · standard | 23.51% [23.14, 23.89] | 23.33% [22.96, 23.70] | 30.74% [30.11, 31.39] | 30.43% [29.80, 31.07] |
| BPE 64k · 47.5% Romanian · standard | 24.29% [23.93, 24.65] | 17.54% [17.16, 17.92] | 32.08% [31.46, 32.72] | 21.27% [20.71, 21.83] |
| Early BPE 64k · 47.5% Romanian · standard | 24.68% [24.32, 25.04] | 18.24% [17.86, 18.62] | 32.77% [32.13, 33.40] | 22.32% [21.75, 22.88] |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 26.90% [26.44, 27.37] | 39.82% [39.32, 40.30] | 36.81% [35.95, 37.69] | 66.17% [64.81, 67.52] |
| Lab BPE 32,768 · full Wikipedia refit | 27.11% [26.61, 27.61] | 38.25% [37.72, 38.76] | 37.19% [36.26, 38.14] | 61.94% [60.58, 63.29] |
| RAI Lab 300M · released BPE 32,768 | 27.11% [26.61, 27.61] | 38.25% [37.72, 38.76] | 37.19% [36.26, 38.14] | 61.94% [60.58, 63.29] |
| Lab BPE 32,768 · no augmentation | 27.16% [26.66, 27.66] | 38.36% [37.83, 38.88] | 37.29% [36.35, 38.24] | 62.24% [60.86, 63.62] |
| Lab BPE 32,768 · 5% stripped copies | 27.27% [26.77, 27.77] | 38.36% [37.83, 38.88] | 37.50% [36.56, 38.45] | 62.23% [60.85, 63.62] |
| Pilot BPE 32k · Wikipedia · digits | 27.36% [26.91, 27.82] | 39.75% [39.25, 40.23] | 37.67% [36.81, 38.54] | 65.97% [64.61, 67.31] |
| Pilot BPE 32k · Wikipedia · hyphens | 27.67% [27.23, 28.10] | 40.38% [39.93, 40.83] | 38.25% [37.43, 39.09] | 67.74% [66.47, 69.02] |
| Pilot BPE 32k · Wikipedia · standard | 28.11% [27.69, 28.54] | 40.38% [39.92, 40.83] | 39.11% [38.29, 39.94] | 67.72% [66.44, 68.99] |
| Lab Unigram 32,768 · 5% stripped copies | 29.25% [28.68, 29.82] | 44.24% [43.69, 44.79] | 41.34% [40.21, 42.49] | 79.36% [77.58, 81.12] |
| Salamandra 2B | 32.51% [32.10, 32.92] | 20.39% [19.93, 20.85] | 48.17% [47.27, 49.07] | 25.62% [24.90, 26.35] |
| Amazon Ergo | 39.72% [39.29, 40.14] | 13.42% [12.85, 13.99] | 65.89% [64.71, 67.07] | 15.50% [14.75, 16.26] |
| EuroLLM 9B | 40.61% [40.17, 41.03] | 18.37% [17.92, 18.80] | 68.37% [67.14, 69.59] | 22.50% [21.84, 23.15] |
| RoGemma 2 9B · OpenLLM-Ro | 41.49% [41.03, 41.94] | 12.98% [12.40, 13.56] | 70.90% [69.57, 72.25] | 14.92% [14.16, 15.69] |
| Gemma 3 4B | 42.36% [41.90, 42.80] | 13.21% [12.62, 13.79] | 73.48% [72.13, 74.82] | 15.22% [14.45, 15.99] |
| Gemma 4 31B IT | 42.36% [41.90, 42.80] | 13.21% [12.62, 13.79] | 73.48% [72.13, 74.82] | 15.22% [14.45, 15.99] |
| Qwen4 35B A3B · compat | 43.28% [42.85, 43.69] | 14.35% [13.82, 14.87] | 76.30% [74.98, 77.60] | 16.75% [16.03, 17.47] |
| OpenAI o200k_base | 43.80% [43.33, 44.27] | 12.24% [11.71, 12.76] | 77.94% [76.45, 79.43] | 13.95% [13.27, 14.63] |
| Mistral Nemo · Tekken | 44.93% [44.48, 45.37] | 15.30% [14.81, 15.79] | 81.58% [80.10, 83.05] | 18.07% [17.38, 18.76] |
| NemoChonk Nano 95B A7B Preview | 45.70% [45.23, 46.17] | 14.48% [14.00, 14.95] | 84.17% [82.57, 85.79] | 16.93% [16.28, 17.57] |
| Inkling 2 Mini | 45.75% [45.31, 46.19] | 19.48% [19.07, 19.88] | 84.32% [82.84, 85.83] | 24.19% [23.56, 24.82] |
| GLM 5.4 | 47.48% [47.03, 47.93] | 13.23% [12.72, 13.73] | 90.41% [88.79, 92.06] | 15.24% [14.57, 15.92] |
| DeepSeek V4.1 Flash | 51.06% [50.58, 51.53] | 12.78% [12.29, 13.28] | 104.32% [102.33, 106.30] | 14.66% [14.01, 15.32] |
| Llama 3 8B | 51.48% [51.02, 51.95] | 13.16% [12.65, 13.66] | 106.11% [104.17, 108.10] | 15.15% [14.48, 15.82] |
| RoLlama 3.1 8B · OpenLLM-Ro | 51.48% [51.02, 51.95] | 13.16% [12.65, 13.66] | 106.11% [104.17, 108.10] | 15.15% [14.48, 15.82] |
| Qwen 2.5 7B | 52.08% [51.64, 52.51] | 14.63% [14.12, 15.14] | 108.68% [106.80, 110.57] | 17.14% [16.43, 17.85] |
| Qwen 3 8B | 52.08% [51.64, 52.51] | 14.63% [14.12, 15.14] | 108.68% [106.80, 110.57] | 17.14% [16.43, 17.85] |
| Kimi K3.1 Pro | 52.20% [51.74, 52.66] | 13.09% [12.60, 13.59] | 109.22% [107.20, 111.25] | 15.06% [14.41, 15.72] |

## WMT16 news

1,999 pairs from 93 articles. The Romanian side has 264,377 characters and the English side has 246,591 (+7.21% for Romanian). Ordered by Romanian count.

| Configuration | RO IDs | EN IDs | RO mean | EN mean | RO vs EN [95%] | Per char | Changed RO / EN | Failed RO / EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 43,124 | 46,317 | 21.57 | 23.17 | -6.89% [-7.96, -5.81] | -13.16% | 0 / 0 | 0 / 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 43,264 | 44,496 | 21.64 | 22.26 | -2.77% [-3.85, -1.67] | -9.31% | 0 / 0 | 0 / 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 43,731 | 46,712 | 21.88 | 23.37 | -6.38% [-7.42, -5.30] | -12.68% | 0 / 0 | 0 / 0 |
| SuperBPE A · 70% Romanian · standard | 43,919 | 47,125 | 21.97 | 23.57 | -6.80% [-7.87, -5.71] | -13.07% | 0 / 0 | 0 / 0 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 43,934 | 44,976 | 21.98 | 22.50 | -2.32% [-3.38, -1.21] | -8.89% | 0 / 0 | 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 43,938 | 44,980 | 21.98 | 22.50 | -2.32% [-3.39, -1.21] | -8.89% | 0 / 0 | 0 / 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 43,938 | 44,980 | 21.98 | 22.50 | -2.32% [-3.39, -1.21] | -8.89% | 0 / 0 | 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 43,938 | 44,980 | 21.98 | 22.50 | -2.32% [-3.39, -1.21] | -8.89% | 0 / 0 | 0 / 0 |
| SuperBPE A · 65% Romanian · standard | 44,078 | 45,273 | 22.05 | 22.65 | -2.64% [-3.73, -1.54] | -9.19% | 0 / 0 | 0 / 0 |
| SuperBPE B · 70% Romanian · standard | 44,602 | 47,515 | 22.31 | 23.77 | -6.13% [-7.16, -5.05] | -12.45% | 0 / 0 | 0 / 0 |
| SuperBPE B · 65% Romanian · standard | 44,748 | 45,765 | 22.39 | 22.89 | -2.22% [-3.25, -1.14] | -8.80% | 0 / 0 | 0 / 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 44,927 | 47,518 | 22.47 | 23.77 | -5.45% [-6.46, -4.38] | -11.81% | 0 / 0 | 0 / 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 45,136 | 45,892 | 22.58 | 22.96 | -1.65% [-2.66, -0.54] | -8.26% | 0 / 0 | 0 / 0 |
| SuperBPE C · 70% Romanian · standard | 45,789 | 48,302 | 22.91 | 24.16 | -5.20% [-6.19, -4.14] | -11.58% | 0 / 0 | 0 / 0 |
| SuperBPE C · 65% Romanian · standard | 45,979 | 46,708 | 23.00 | 23.37 | -1.56% [-2.55, -0.49] | -8.18% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 54,055 | 52,987 | 27.04 | 26.51 | +2.02% [0.71, 3.43] | -4.85% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 54,071 | 53,697 | 27.05 | 26.86 | +0.70% [-0.59, 2.08] | -6.08% | 0 / 0 | 0 / 0 |
| BPE 128k · 70% Romanian · standard | 54,490 | 53,465 | 27.26 | 26.75 | +1.92% [0.63, 3.30] | -4.94% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · digits | 54,587 | 53,006 | 27.31 | 26.52 | +2.98% [1.69, 4.39] | -3.95% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits | 54,603 | 53,713 | 27.32 | 26.87 | +1.66% [0.38, 3.03] | -5.18% | 0 / 0 | 0 / 0 |
| Neurograf 80k · Romanian normalization | 54,625 | 64,570 | 27.33 | 32.30 | -15.40% [-16.51, -14.28] | -21.09% | 0 / 0 | 0 / 0 |
| Neurograf 80k · original | 54,625 | 64,570 | 27.33 | 32.30 | -15.40% [-16.51, -14.28] | -21.09% | 0 / 0 | 0 / 0 |
| Early BPE 128k · 70% Romanian · standard | 54,762 | 54,650 | 27.39 | 27.34 | +0.20% [-1.09, 1.61] | -6.54% | 0 / 0 | 0 / 0 |
| BPE 128k · 47.5% Romanian · standard | 54,803 | 52,482 | 27.42 | 26.25 | +4.42% [3.05, 5.88] | -2.60% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · hyphens | 54,869 | 53,788 | 27.45 | 26.91 | +2.01% [0.72, 3.41] | -4.85% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · hyphens | 54,891 | 54,510 | 27.46 | 27.27 | +0.70% [-0.57, 2.07] | -6.08% | 0 / 0 | 0 / 0 |
| Early BPE 128k · 47.5% Romanian · standard | 55,225 | 52,811 | 27.63 | 26.42 | +4.57% [3.19, 6.06] | -2.46% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · standard | 55,401 | 53,815 | 27.71 | 26.92 | +2.95% [1.65, 4.35] | -3.98% | 0 / 0 | 0 / 0 |
| BPE 96k (released) · 70% Romanian · standard | 55,420 | 54,529 | 27.72 | 27.28 | +1.63% [0.38, 2.99] | -5.20% | 0 / 0 | 0 / 0 |
| Early BPE 96k · 70% Romanian · standard | 55,770 | 55,988 | 27.90 | 28.01 | -0.39% [-1.67, 0.97] | -7.09% | 0 / 0 | 0 / 0 |
| BPE 96k · 47.5% Romanian · standard | 55,987 | 53,304 | 28.01 | 26.67 | +5.03% [3.65, 6.51] | -2.03% | 0 / 0 | 0 / 0 |
| Early BPE 96k · 47.5% Romanian · standard | 56,292 | 53,534 | 28.16 | 26.78 | +5.15% [3.75, 6.67] | -1.92% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 56,352 | 60,260 | 28.19 | 30.15 | -6.49% [-7.70, -5.23] | -12.78% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits | 56,830 | 60,190 | 28.43 | 30.11 | -5.58% [-6.75, -4.35] | -11.93% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 57,148 | 61,000 | 28.59 | 30.52 | -6.31% [-7.52, -5.05] | -12.62% | 0 / 0 | 0 / 0 |
| BPE 64k · 70% Romanian · standard | 57,264 | 56,582 | 28.65 | 28.31 | +1.21% [-0.08, 2.56] | -5.60% | 0 / 0 | 0 / 0 |
| Early BPE 64k · 70% Romanian · standard | 57,620 | 58,347 | 28.82 | 29.19 | -1.25% [-2.56, 0.09] | -7.89% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · standard | 57,656 | 60,973 | 28.84 | 30.50 | -5.44% [-6.62, -4.20] | -11.80% | 0 / 0 | 0 / 0 |
| BPE 64k · 47.5% Romanian · standard | 57,970 | 54,683 | 29.00 | 27.36 | +6.01% [4.63, 7.50] | -1.12% | 0 / 0 | 0 / 0 |
| Lab BPE 64,512 · 5% stripped copies | 58,306 | 63,914 | 29.17 | 31.97 | -8.77% [-9.74, -7.71] | -14.91% | 0 / 0 | 0 / 0 |
| Early BPE 64k · 47.5% Romanian · standard | 58,391 | 55,123 | 29.21 | 27.58 | +5.93% [4.54, 7.40] | -1.20% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · full Wikipedia refit | 62,339 | 71,222 | 31.19 | 35.63 | -12.47% [-13.43, -11.45] | -18.36% | 0 / 0 | 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 62,339 | 71,222 | 31.19 | 35.63 | -12.47% [-13.43, -11.45] | -18.36% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · 5% stripped copies | 62,646 | 71,564 | 31.34 | 35.80 | -12.46% [-13.44, -11.40] | -18.35% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 62,818 | 73,307 | 31.42 | 36.67 | -14.31% [-15.47, -13.10] | -20.07% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · no augmentation | 63,009 | 71,614 | 31.52 | 35.82 | -12.02% [-13.04, -10.92] | -17.93% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits | 63,229 | 73,245 | 31.63 | 36.64 | -13.67% [-14.81, -12.47] | -19.48% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 63,517 | 74,013 | 31.77 | 37.03 | -14.18% [-15.36, -12.94] | -19.95% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · standard | 63,943 | 74,002 | 31.99 | 37.02 | -13.59% [-14.76, -12.37] | -19.41% | 0 / 0 | 0 / 0 |
| Lab Unigram 32,768 · 5% stripped copies | 64,263 | 79,305 | 32.15 | 39.67 | -18.97% [-19.94, -17.91] | -24.42% | 1 / 1 | 1 / 1 |
| Salamandra 2B | 65,040 | 56,385 | 32.54 | 28.21 | +15.35% [13.91, 16.94] | +7.59% | 0 / 0 | 0 / 0 |
| Amazon Ergo | 72,678 | 52,829 | 36.36 | 26.43 | +37.57% [35.25, 40.04] | +28.32% | 0 / 0 | 0 / 0 |
| EuroLLM 9B | 74,174 | 55,669 | 37.11 | 27.85 | +33.24% [31.13, 35.43] | +24.28% | 0 / 0 | 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 74,561 | 52,615 | 37.30 | 26.32 | +41.71% [38.96, 44.64] | +32.18% | 0 / 0 | 0 / 0 |
| Gemma 3 4B | 75,584 | 52,778 | 37.81 | 26.40 | +43.21% [40.46, 46.13] | +33.58% | 0 / 0 | 0 / 0 |
| Gemma 4 31B IT | 75,584 | 52,778 | 37.81 | 26.40 | +43.21% [40.46, 46.13] | +33.58% | 0 / 0 | 0 / 0 |
| Qwen4 35B A3B · compat | 76,274 | 52,883 | 38.16 | 26.45 | +44.23% [41.30, 47.29] | +34.53% | 0 / 0 | 0 / 0 |
| OpenAI o200k_base | 76,693 | 51,681 | 38.37 | 25.85 | +48.40% [44.86, 52.06] | +38.41% | 0 / 0 | 0 / 0 |
| Mistral Nemo · Tekken | 79,413 | 53,615 | 39.73 | 26.82 | +48.12% [45.24, 51.17] | +38.15% | 0 / 0 | 0 / 0 |
| NemoChonk Nano 95B A7B Preview | 79,959 | 53,106 | 40.00 | 26.57 | +50.56% [47.08, 54.12] | +40.44% | 0 / 0 | 0 / 0 |
| Inkling 2 Mini | 81,021 | 56,706 | 40.53 | 28.37 | +42.88% [40.15, 45.73] | +33.27% | 0 / 0 | 0 / 0 |
| GLM 5.4 | 82,671 | 52,263 | 41.36 | 26.14 | +58.18% [54.64, 61.87] | +47.54% | 0 / 0 | 0 / 0 |
| DeepSeek V4.1 Flash | 88,136 | 52,299 | 44.09 | 26.16 | +68.52% [64.16, 73.02] | +57.19% | 0 / 0 | 0 / 0 |
| Llama 3 8B | 88,663 | 52,267 | 44.35 | 26.15 | +69.63% [65.00, 74.35] | +58.22% | 0 / 0 | 0 / 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 88,663 | 52,267 | 44.35 | 26.15 | +69.63% [65.00, 74.35] | +58.22% | 0 / 0 | 0 / 0 |
| Qwen 2.5 7B | 89,816 | 53,121 | 44.93 | 26.57 | +69.08% [64.60, 73.63] | +57.70% | 0 / 0 | 0 / 0 |
| Qwen 3 8B | 89,816 | 53,121 | 44.93 | 26.57 | +69.08% [64.60, 73.63] | +57.70% | 0 / 0 | 0 / 0 |
| Kimi K3.1 Pro | 90,272 | 52,199 | 45.16 | 26.11 | +72.94% [68.29, 77.69] | +61.30% | 0 / 0 | 0 / 0 |

### WMT16 news compression and fertility

43,352 Romanian words and 42,055 English words.

| Configuration | RO chars/token ↑ | EN chars/token ↑ | RO tokens/word ↓ | EN tokens/word ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 6.131 | 5.324 | 0.995 | 1.101 |
| SuperBPE A · 65% Romanian · digits + hyphens | 6.111 | 5.542 | 0.998 | 1.058 |
| SuperBPE B · 70% Romanian · digits + hyphens | 6.046 | 5.279 | 1.009 | 1.111 |
| SuperBPE A · 70% Romanian · standard | 6.020 | 5.233 | 1.013 | 1.121 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 6.018 | 5.483 | 1.013 | 1.069 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 6.017 | 5.482 | 1.014 | 1.070 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 6.017 | 5.482 | 1.014 | 1.070 |
| SuperBPE B · 65% Romanian · digits + hyphens | 6.017 | 5.482 | 1.014 | 1.070 |
| SuperBPE A · 65% Romanian · standard | 5.998 | 5.447 | 1.017 | 1.077 |
| SuperBPE B · 70% Romanian · standard | 5.927 | 5.190 | 1.029 | 1.130 |
| SuperBPE B · 65% Romanian · standard | 5.908 | 5.388 | 1.032 | 1.088 |
| SuperBPE C · 70% Romanian · digits + hyphens | 5.885 | 5.189 | 1.036 | 1.130 |
| SuperBPE C · 65% Romanian · digits + hyphens | 5.857 | 5.373 | 1.041 | 1.091 |
| SuperBPE C · 70% Romanian · standard | 5.774 | 5.105 | 1.056 | 1.149 |
| SuperBPE C · 65% Romanian · standard | 5.750 | 5.279 | 1.061 | 1.111 |
| BPE 96k · 65% Romanian · digits + hyphens | 4.891 | 4.654 | 1.247 | 1.260 |
| BPE 96k · 70% Romanian · digits + hyphens | 4.889 | 4.592 | 1.247 | 1.277 |
| BPE 128k · 70% Romanian · standard | 4.852 | 4.612 | 1.257 | 1.271 |
| BPE 96k · 65% Romanian · digits | 4.843 | 4.652 | 1.259 | 1.260 |
| BPE 96k · 70% Romanian · digits | 4.842 | 4.591 | 1.260 | 1.277 |
| Neurograf 80k · Romanian normalization | 4.840 | 3.819 | 1.260 | 1.535 |
| Neurograf 80k · original | 4.840 | 3.819 | 1.260 | 1.535 |
| Early BPE 128k · 70% Romanian · standard | 4.828 | 4.512 | 1.263 | 1.299 |
| BPE 128k · 47.5% Romanian · standard | 4.824 | 4.699 | 1.264 | 1.248 |
| BPE 96k · 65% Romanian · hyphens | 4.818 | 4.584 | 1.266 | 1.279 |
| BPE 96k · 70% Romanian · hyphens | 4.816 | 4.524 | 1.266 | 1.296 |
| Early BPE 128k · 47.5% Romanian · standard | 4.787 | 4.669 | 1.274 | 1.256 |
| BPE 96k · 65% Romanian · standard | 4.772 | 4.582 | 1.278 | 1.280 |
| BPE 96k (released) · 70% Romanian · standard | 4.770 | 4.522 | 1.278 | 1.297 |
| Early BPE 96k · 70% Romanian · standard | 4.740 | 4.404 | 1.286 | 1.331 |
| BPE 96k · 47.5% Romanian · standard | 4.722 | 4.626 | 1.291 | 1.267 |
| Early BPE 96k · 47.5% Romanian · standard | 4.697 | 4.606 | 1.298 | 1.273 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 4.692 | 4.092 | 1.300 | 1.433 |
| Pilot BPE 96k · Wikipedia · digits | 4.652 | 4.097 | 1.311 | 1.431 |
| Pilot BPE 96k · Wikipedia · hyphens | 4.626 | 4.042 | 1.318 | 1.450 |
| BPE 64k · 70% Romanian · standard | 4.617 | 4.358 | 1.321 | 1.345 |
| Early BPE 64k · 70% Romanian · standard | 4.588 | 4.226 | 1.329 | 1.387 |
| Pilot BPE 96k · Wikipedia · standard | 4.585 | 4.044 | 1.330 | 1.450 |
| BPE 64k · 47.5% Romanian · standard | 4.561 | 4.509 | 1.337 | 1.300 |
| Lab BPE 64,512 · 5% stripped copies | 4.534 | 3.858 | 1.345 | 1.520 |
| Early BPE 64k · 47.5% Romanian · standard | 4.528 | 4.473 | 1.347 | 1.311 |
| Lab BPE 32,768 · full Wikipedia refit | 4.241 | 3.462 | 1.438 | 1.694 |
| RAI Lab 300M · released BPE 32,768 | 4.241 | 3.462 | 1.438 | 1.694 |
| Lab BPE 32,768 · 5% stripped copies | 4.220 | 3.446 | 1.445 | 1.702 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 4.209 | 3.364 | 1.449 | 1.743 |
| Lab BPE 32,768 · no augmentation | 4.196 | 3.443 | 1.453 | 1.703 |
| Pilot BPE 32k · Wikipedia · digits | 4.181 | 3.367 | 1.459 | 1.742 |
| Pilot BPE 32k · Wikipedia · hyphens | 4.162 | 3.332 | 1.465 | 1.760 |
| Pilot BPE 32k · Wikipedia · standard | 4.135 | 3.332 | 1.475 | 1.760 |
| Lab Unigram 32,768 · 5% stripped copies | 4.114 | 3.109 | 1.482 | 1.886 |
| Salamandra 2B | 4.065 | 4.373 | 1.500 | 1.341 |
| Amazon Ergo | 3.638 | 4.668 | 1.676 | 1.256 |
| EuroLLM 9B | 3.564 | 4.430 | 1.711 | 1.324 |
| RoGemma 2 9B · OpenLLM-Ro | 3.546 | 4.687 | 1.720 | 1.251 |
| Gemma 3 4B | 3.498 | 4.672 | 1.743 | 1.255 |
| Gemma 4 31B IT | 3.498 | 4.672 | 1.743 | 1.255 |
| Qwen4 35B A3B · compat | 3.466 | 4.663 | 1.759 | 1.257 |
| OpenAI o200k_base | 3.447 | 4.771 | 1.769 | 1.229 |
| Mistral Nemo · Tekken | 3.329 | 4.599 | 1.832 | 1.275 |
| NemoChonk Nano 95B A7B Preview | 3.306 | 4.643 | 1.844 | 1.263 |
| Inkling 2 Mini | 3.263 | 4.349 | 1.869 | 1.348 |
| GLM 5.4 | 3.198 | 4.718 | 1.907 | 1.243 |
| DeepSeek V4.1 Flash | 3.000 | 4.715 | 2.033 | 1.244 |
| Llama 3 8B | 2.982 | 4.718 | 2.045 | 1.243 |
| RoLlama 3.1 8B · OpenLLM-Ro | 2.982 | 4.718 | 2.045 | 1.243 |
| Qwen 2.5 7B | 2.944 | 4.642 | 2.072 | 1.263 |
| Qwen 3 8B | 2.944 | 4.642 | 2.072 | 1.263 |
| Kimi K3.1 Pro | 2.929 | 4.724 | 2.082 | 1.241 |

### SuperBPE B Unicode + regional savings on WMT16 news

| Reference | Fewer RO IDs | Fewer EN IDs | More RO text | More EN text |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | -1.88% [-2.25, -1.50] | 2.90% [2.59, 3.23] | -1.84% [-2.20, -1.48] | 2.98% [2.66, 3.33] |
| SuperBPE A · 65% Romanian · digits + hyphens | -1.55% [-1.83, -1.27] | -1.08% [-1.40, -0.75] | -1.53% [-1.80, -1.25] | -1.07% [-1.38, -0.74] |
| SuperBPE B · 70% Romanian · digits + hyphens | -0.46% [-0.65, -0.27] | 3.72% [3.45, 4.00] | -0.46% [-0.65, -0.27] | 3.86% [3.58, 4.17] |
| SuperBPE A · 70% Romanian · standard | -0.034% [-0.65, 0.69] | 4.56% [4.04, 5.19] | -0.034% [-0.64, 0.69] | 4.78% [4.21, 5.48] |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] |
| SuperBPE B · 65% Romanian · digits + hyphens | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] | 0.009% [0.00, 0.022] |
| SuperBPE A · 65% Romanian · standard | 0.33% [-0.26, 1.04] | 0.66% [0.050, 1.38] | 0.33% [-0.26, 1.05] | 0.66% [0.050, 1.40] |
| SuperBPE B · 70% Romanian · standard | 1.50% [0.98, 2.14] | 5.34% [4.86, 5.93] | 1.52% [0.99, 2.19] | 5.65% [5.11, 6.31] |
| SuperBPE B · 65% Romanian · standard | 1.82% [1.37, 2.37] | 1.72% [1.30, 2.24] | 1.85% [1.39, 2.43] | 1.75% [1.32, 2.29] |
| SuperBPE C · 70% Romanian · digits + hyphens | 2.21% [1.94, 2.48] | 5.35% [5.04, 5.66] | 2.26% [1.98, 2.54] | 5.65% [5.31, 6.00] |
| SuperBPE C · 65% Romanian · digits + hyphens | 2.66% [2.45, 2.89] | 2.00% [1.77, 2.22] | 2.74% [2.51, 2.98] | 2.04% [1.81, 2.27] |
| SuperBPE C · 70% Romanian · standard | 4.05% [3.56, 4.64] | 6.89% [6.50, 7.34] | 4.22% [3.70, 4.87] | 7.40% [6.95, 7.92] |
| SuperBPE C · 65% Romanian · standard | 4.45% [3.98, 5.02] | 3.71% [3.31, 4.19] | 4.65% [4.15, 5.29] | 3.85% [3.42, 4.38] |
| BPE 96k · 65% Romanian · digits + hyphens | 18.72% [18.26, 19.20] | 15.12% [14.43, 15.83] | 23.04% [22.34, 23.76] | 17.81% [16.86, 18.81] |
| BPE 96k · 70% Romanian · digits + hyphens | 18.75% [18.30, 19.21] | 16.24% [15.62, 16.88] | 23.07% [22.39, 23.78] | 19.39% [18.51, 20.31] |
| BPE 128k · 70% Romanian · standard | 19.37% [18.79, 19.98] | 15.88% [15.25, 16.52] | 24.03% [23.13, 24.96] | 18.87% [18.00, 19.79] |
| BPE 96k · 65% Romanian · digits | 19.52% [19.04, 20.01] | 15.15% [14.45, 15.87] | 24.25% [23.52, 25.01] | 17.85% [16.89, 18.86] |
| BPE 96k · 70% Romanian · digits | 19.54% [19.06, 20.03] | 16.27% [15.64, 16.92] | 24.28% [23.54, 25.05] | 19.43% [18.54, 20.36] |
| Neurograf 80k · Romanian normalization | 19.57% [19.07, 20.06] | 30.35% [29.64, 31.04] | 24.33% [23.57, 25.09] | 43.57% [42.13, 45.02] |
| Neurograf 80k · original | 19.57% [19.07, 20.06] | 30.35% [29.64, 31.04] | 24.33% [23.57, 25.09] | 43.57% [42.13, 45.02] |
| Early BPE 128k · 70% Romanian · standard | 19.77% [19.16, 20.40] | 17.70% [17.15, 18.27] | 24.65% [23.71, 25.64] | 21.51% [20.70, 22.35] |
| BPE 128k · 47.5% Romanian · standard | 19.83% [19.25, 20.43] | 14.30% [13.55, 15.06] | 24.74% [23.84, 25.67] | 16.69% [15.67, 17.74] |
| BPE 96k · 65% Romanian · hyphens | 19.93% [19.42, 20.48] | 16.38% [15.79, 16.99] | 24.89% [24.10, 25.75] | 19.59% [18.74, 20.47] |
| BPE 96k · 70% Romanian · hyphens | 19.96% [19.45, 20.51] | 17.49% [16.95, 18.04] | 24.94% [24.15, 25.81] | 21.20% [20.41, 22.01] |
| Early BPE 128k · 47.5% Romanian · standard | 20.45% [19.89, 21.02] | 14.84% [14.12, 15.56] | 25.70% [24.83, 26.62] | 17.42% [16.44, 18.43] |
| BPE 96k · 65% Romanian · standard | 20.70% [20.19, 21.24] | 16.42% [15.83, 17.04] | 26.10% [25.30, 26.96] | 19.65% [18.81, 20.54] |
| BPE 96k (released) · 70% Romanian · standard | 20.73% [20.20, 21.28] | 17.52% [16.98, 18.07] | 26.14% [25.31, 27.03] | 21.24% [20.46, 22.05] |
| Early BPE 96k · 70% Romanian · standard | 21.22% [20.68, 21.80] | 19.67% [19.13, 20.20] | 26.94% [26.08, 27.87] | 24.48% [23.66, 25.32] |
| BPE 96k · 47.5% Romanian · standard | 21.53% [21.01, 22.07] | 15.62% [14.97, 16.28] | 27.43% [26.60, 28.32] | 18.52% [17.60, 19.45] |
| Early BPE 96k · 47.5% Romanian · standard | 21.95% [21.42, 22.53] | 15.99% [15.30, 16.66] | 28.13% [27.26, 29.08] | 19.03% [18.07, 19.99] |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 22.04% [21.08, 23.07] | 25.36% [24.53, 26.16] | 28.27% [26.71, 29.98] | 33.98% [32.50, 35.43] |
| Pilot BPE 96k · Wikipedia · digits | 22.69% [21.77, 23.67] | 25.28% [24.44, 26.08] | 29.35% [27.84, 31.01] | 33.83% [32.35, 35.28] |
| Pilot BPE 96k · Wikipedia · hyphens | 23.12% [22.19, 24.12] | 26.27% [25.50, 27.02] | 30.08% [28.52, 31.79] | 35.63% [34.23, 37.02] |
| BPE 64k · 70% Romanian · standard | 23.28% [22.78, 23.81] | 20.51% [20.01, 21.03] | 30.34% [29.50, 31.25] | 25.80% [25.01, 26.63] |
| Early BPE 64k · 70% Romanian · standard | 23.75% [23.21, 24.33] | 22.92% [22.40, 23.44] | 31.15% [30.22, 32.15] | 29.73% [28.87, 30.62] |
| Pilot BPE 96k · Wikipedia · standard | 23.80% [22.90, 24.76] | 26.24% [25.47, 26.99] | 31.23% [29.69, 32.91] | 35.57% [34.17, 36.97] |
| BPE 64k · 47.5% Romanian · standard | 24.21% [23.70, 24.78] | 17.75% [17.20, 18.31] | 31.95% [31.06, 32.94] | 21.58% [20.77, 22.41] |
| Lab BPE 64,512 · 5% stripped copies | 24.65% [23.90, 25.45] | 29.63% [28.78, 30.46] | 32.71% [31.40, 34.13] | 42.11% [40.41, 43.81] |
| Early BPE 64k · 47.5% Romanian · standard | 24.76% [24.22, 25.33] | 18.41% [17.83, 18.98] | 32.91% [31.97, 33.92] | 22.56% [21.70, 23.42] |
| Lab BPE 32,768 · full Wikipedia refit | 29.52% [28.80, 30.31] | 36.85% [36.07, 37.62] | 41.89% [40.44, 43.49] | 58.36% [56.43, 60.30] |
| RAI Lab 300M · released BPE 32,768 | 29.52% [28.80, 30.31] | 36.85% [36.07, 37.62] | 41.89% [40.44, 43.49] | 58.36% [56.43, 60.30] |
| Lab BPE 32,768 · 5% stripped copies | 29.87% [29.15, 30.64] | 37.15% [36.36, 37.94] | 42.59% [41.14, 44.17] | 59.12% [57.13, 61.13] |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 30.06% [29.19, 30.98] | 38.65% [37.82, 39.45] | 42.98% [41.23, 44.88] | 62.99% [60.81, 65.15] |
| Lab BPE 32,768 · no augmentation | 30.27% [29.44, 31.15] | 37.20% [36.41, 37.98] | 43.42% [41.73, 45.24] | 59.23% [57.25, 61.23] |
| Pilot BPE 32k · Wikipedia · digits | 30.52% [29.69, 31.39] | 38.60% [37.75, 39.40] | 43.92% [42.23, 45.75] | 62.85% [60.65, 65.02] |
| Pilot BPE 32k · Wikipedia · hyphens | 30.83% [29.97, 31.73] | 39.23% [38.44, 39.99] | 44.57% [42.79, 46.48] | 64.56% [62.44, 66.64] |
| Pilot BPE 32k · Wikipedia · standard | 31.29% [30.46, 32.17] | 39.22% [38.43, 39.99] | 45.54% [43.80, 47.42] | 64.54% [62.41, 66.63] |
| Lab Unigram 32,768 · 5% stripped copies | 31.63% [30.73, 32.57] | 43.29% [42.46, 44.07] | 46.27% [44.37, 48.30] | 76.33% [73.79, 78.81] |
| Salamandra 2B | 32.45% [31.83, 33.12] | 20.23% [19.56, 20.89] | 48.04% [46.70, 49.53] | 25.37% [24.32, 26.40] |
| Amazon Ergo | 39.55% [38.80, 40.30] | 14.86% [13.92, 15.78] | 65.43% [63.40, 67.51] | 17.46% [16.18, 18.74] |
| EuroLLM 9B | 40.77% [39.98, 41.54] | 19.21% [18.58, 19.84] | 68.83% [66.60, 71.04] | 23.77% [22.82, 24.75] |
| RoGemma 2 9B · OpenLLM-Ro | 41.08% [40.17, 41.96] | 14.52% [13.54, 15.47] | 69.71% [67.13, 72.28] | 16.98% [15.66, 18.30] |
| Gemma 3 4B | 41.87% [41.00, 42.73] | 14.78% [13.83, 15.72] | 72.04% [69.49, 74.60] | 17.35% [16.04, 18.66] |
| Gemma 4 31B IT | 41.87% [41.00, 42.73] | 14.78% [13.83, 15.72] | 72.04% [69.49, 74.60] | 17.35% [16.04, 18.66] |
| Qwen4 35B A3B · compat | 42.40% [41.53, 43.24] | 14.95% [13.97, 15.91] | 73.61% [71.02, 76.18] | 17.58% [16.24, 18.92] |
| OpenAI o200k_base | 42.71% [41.77, 43.61] | 12.97% [11.79, 14.13] | 74.56% [71.74, 77.35] | 14.91% [13.36, 16.45] |
| Mistral Nemo · Tekken | 44.68% [43.79, 45.50] | 16.11% [15.25, 16.97] | 80.76% [77.92, 83.48] | 19.21% [18.00, 20.43] |
| NemoChonk Nano 95B A7B Preview | 45.05% [44.09, 45.95] | 15.31% [14.38, 16.25] | 82.00% [78.87, 85.02] | 18.08% [16.80, 19.40] |
| Inkling 2 Mini | 45.77% [45.02, 46.51] | 20.69% [19.92, 21.47] | 84.42% [81.89, 86.93] | 26.08% [24.88, 27.33] |
| GLM 5.4 | 46.86% [46.00, 47.70] | 13.94% [12.81, 15.06] | 88.17% [85.18, 91.19] | 16.20% [14.69, 17.73] |
| DeepSeek V4.1 Flash | 50.15% [49.19, 51.05] | 14.00% [12.91, 15.07] | 100.61% [96.81, 104.30] | 16.28% [14.83, 17.74] |
| Llama 3 8B | 50.45% [49.42, 51.42] | 13.95% [12.79, 15.09] | 101.81% [97.71, 105.83] | 16.21% [14.66, 17.77] |
| RoLlama 3.1 8B · OpenLLM-Ro | 50.45% [49.42, 51.42] | 13.95% [12.79, 15.09] | 101.81% [97.71, 105.83] | 16.21% [14.66, 17.77] |
| Qwen 2.5 7B | 51.08% [50.09, 52.02] | 15.33% [14.29, 16.36] | 104.43% [100.38, 108.42] | 18.11% [16.67, 19.56] |
| Qwen 3 8B | 51.08% [50.09, 52.02] | 15.33% [14.29, 16.36] | 104.43% [100.38, 108.42] | 18.11% [16.67, 19.56] |
| Kimi K3.1 Pro | 51.33% [50.38, 52.22] | 13.84% [12.68, 14.97] | 105.47% [101.52, 109.30] | 16.06% [14.53, 17.60] |

## Direction and whitespace controls

Each cell is a within-tokenizer gap. The FLORES splits use trimmed input. The WMT columns use the original article language recorded in the archive. WMT is counted once. The last column preserves FLORES edge whitespace on both sides. These slices are descriptive.

| Configuration | Dev · 997 | Devtest · 1,012 | RO source · 999 | EN source · 1,000 | FLORES untrimmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | -0.80% | -1.55% | -7.92% | -5.91% | -0.99% |
| SuperBPE A · 65% Romanian · digits + hyphens | +4.25% | +3.60% | -3.83% | -1.76% | +4.12% |
| SuperBPE B · 70% Romanian · digits + hyphens | -0.33% | -0.68% | -7.71% | -5.10% | -0.32% |
| SuperBPE A · 70% Romanian · standard | -0.81% | -1.51% | -7.91% | -5.75% | -0.98% |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | +4.32% | +4.26% | -3.63% | -1.05% | +4.48% |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | +4.32% | +4.28% | -3.64% | -1.04% | +4.50% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | +4.32% | +4.28% | -3.64% | -1.04% | +4.50% |
| SuperBPE B · 65% Romanian · digits + hyphens | +4.32% | +4.28% | -3.64% | -1.04% | +4.50% |
| SuperBPE A · 65% Romanian · standard | +4.17% | +3.51% | -3.76% | -1.58% | +4.03% |
| SuperBPE B · 70% Romanian · standard | -0.22% | -0.59% | -7.42% | -4.90% | -0.22% |
| SuperBPE C · 70% Romanian · digits + hyphens | +0.47% | +0.29% | -6.91% | -4.04% | +0.57% |
| SuperBPE B · 65% Romanian · standard | +4.29% | +4.19% | -3.49% | -1.00% | +4.44% |
| SuperBPE C · 65% Romanian · digits + hyphens | +4.89% | +4.58% | -3.09% | -0.25% | +4.92% |
| SuperBPE C · 70% Romanian · standard | +0.73% | +0.43% | -6.59% | -3.86% | +0.76% |
| SuperBPE C · 65% Romanian · standard | +4.83% | +4.55% | -2.97% | -0.20% | +4.88% |
| Pilot BPE 96k · Wikipedia · digits + hyphens | -5.88% | -6.91% | -6.83% | -6.14% | -6.26% |
| BPE 96k · 70% Romanian · digits + hyphens | +7.59% | +6.94% | -2.34% | +3.73% | +7.42% |
| BPE 96k · 65% Romanian · digits + hyphens | +9.37% | +8.93% | -1.15% | +5.19% | +9.31% |
| BPE 128k · 70% Romanian · standard | +8.39% | +7.93% | -1.28% | +5.10% | +8.32% |
| Pilot BPE 96k · Wikipedia · digits | -4.97% | -5.98% | -6.02% | -5.15% | -5.34% |
| Neurograf 80k · Romanian normalization | -12.25% | -13.21% | -17.83% | -13.00% | -12.61% |
| Neurograf 80k · original | -12.25% | -13.21% | -17.83% | -13.00% | -12.61% |
| BPE 96k · 70% Romanian · digits | +8.38% | +7.83% | -1.41% | +4.71% | +8.26% |
| Early BPE 128k · 70% Romanian · standard | +6.30% | +6.13% | -3.12% | +3.52% | +6.38% |
| BPE 96k · 65% Romanian · digits | +10.20% | +9.82% | -0.20% | +6.18% | +10.17% |
| Pilot BPE 96k · Wikipedia · hyphens | -5.68% | -6.78% | -6.73% | -5.90% | -6.10% |
| BPE 128k · 47.5% Romanian · standard | +11.67% | +11.41% | +1.10% | +7.75% | +11.71% |
| BPE 96k · 70% Romanian · hyphens | +7.40% | +6.77% | -2.33% | +3.70% | +7.24% |
| BPE 96k · 65% Romanian · hyphens | +9.14% | +8.69% | -1.14% | +5.15% | +9.08% |
| Early BPE 128k · 47.5% Romanian · standard | +11.58% | +11.35% | +1.12% | +8.04% | +11.63% |
| Pilot BPE 96k · Wikipedia · standard | -4.85% | -5.87% | -5.91% | -4.97% | -5.24% |
| BPE 96k (released) · 70% Romanian · standard | +8.23% | +7.70% | -1.39% | +4.63% | +8.12% |
| BPE 96k · 65% Romanian · standard | +10.00% | +9.63% | -0.22% | +6.10% | +9.98% |
| Early BPE 96k · 70% Romanian · standard | +5.59% | +5.50% | -3.64% | +2.84% | +5.70% |
| BPE 96k · 47.5% Romanian · standard | +12.53% | +12.35% | +1.74% | +8.33% | +12.61% |
| Early BPE 96k · 47.5% Romanian · standard | +12.24% | +11.94% | +1.75% | +8.56% | +12.25% |
| Lab BPE 64,512 · 5% stripped copies | -7.53% | -8.22% | -9.56% | -8.00% | -7.75% |
| BPE 64k · 70% Romanian · standard | +7.73% | +7.11% | -1.71% | +4.09% | +7.57% |
| Early BPE 64k · 70% Romanian · standard | +4.74% | +4.34% | -4.39% | +1.87% | +4.69% |
| BPE 64k · 47.5% Romanian · standard | +13.72% | +13.47% | +2.91% | +9.10% | +13.75% |
| Early BPE 64k · 47.5% Romanian · standard | +13.30% | +13.11% | +2.66% | +9.18% | +13.36% |
| Pilot BPE 32k · Wikipedia · digits + hyphens | -13.86% | -14.41% | -14.26% | -14.36% | -14.02% |
| Lab BPE 32,768 · full Wikipedia refit | -11.43% | -11.86% | -13.32% | -11.63% | -11.53% |
| RAI Lab 300M · released BPE 32,768 | -11.43% | -11.86% | -13.32% | -11.63% | -11.53% |
| Lab BPE 32,768 · no augmentation | -11.54% | -11.95% | -12.07% | -11.96% | -11.63% |
| Lab BPE 32,768 · 5% stripped copies | -11.34% | -11.88% | -13.28% | -11.65% | -11.49% |
| Pilot BPE 32k · Wikipedia · digits | -13.24% | -13.73% | -13.74% | -13.61% | -13.38% |
| Pilot BPE 32k · Wikipedia · hyphens | -13.76% | -14.32% | -14.15% | -14.21% | -13.93% |
| Pilot BPE 32k · Wikipedia · standard | -13.24% | -13.76% | -13.66% | -13.53% | -13.39% |
| Lab Unigram 32,768 · 5% stripped copies | -17.58% | -18.04% | -18.96% | -18.97% | -17.71% |
| Salamandra 2B | +23.08% | +22.94% | +12.81% | +17.89% | +23.17% |
| Amazon Ergo | +49.28% | +50.27% | +32.43% | +42.81% | +49.95% |
| EuroLLM 9B | +42.91% | +43.74% | +28.90% | +37.57% | +43.50% |
| RoGemma 2 9B · OpenLLM-Ro | +54.66% | +55.50% | +35.26% | +48.30% | +55.26% |
| Gemma 3 4B | +56.52% | +57.49% | +36.99% | +49.57% | +57.19% |
| Gemma 4 31B IT | +56.52% | +57.49% | +36.99% | +49.57% | +57.19% |
| Qwen4 35B A3B · compat | +57.34% | +57.60% | +37.17% | +51.50% | +57.64% |
| OpenAI o200k_base | +62.57% | +63.11% | +39.15% | +58.07% | +63.02% |
| Mistral Nemo · Tekken | +60.09% | +60.66% | +41.05% | +55.33% | +60.55% |
| NemoChonk Nano 95B A7B Preview | +64.15% | +64.37% | +41.62% | +59.76% | +64.42% |
| Inkling 2 Mini | +54.94% | +54.63% | +36.20% | +49.69% | +54.94% |
| GLM 5.4 | +72.11% | +72.50% | +49.11% | +67.63% | +72.48% |
| DeepSeek V4.1 Flash | +85.67% | +85.98% | +57.11% | +80.36% | +86.00% |
| Llama 3 8B | +86.55% | +86.77% | +57.66% | +82.12% | +86.83% |
| RoLlama 3.1 8B · OpenLLM-Ro | +86.55% | +86.77% | +57.66% | +82.12% | +86.83% |
| Qwen 2.5 7B | +85.63% | +85.93% | +57.44% | +81.14% | +85.95% |
| Qwen 3 8B | +85.63% | +85.93% | +57.44% | +81.14% | +85.95% |
| Kimi K3.1 Pro | +89.35% | +89.89% | +60.34% | +86.12% | +89.80% |

### FLORES with original edge whitespace

| Configuration | RO IDs | EN IDs | RO mean | EN mean | RO vs EN [95%] | Per char | Changed RO / EN | Failed RO / EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 47,147 | 47,620 | 23.47 | 23.70 | -0.99% [-1.59, -0.38] | -12.12% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 47,489 | 45,610 | 23.64 | 22.70 | +4.12% [3.49, 4.77] | -7.58% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 47,708 | 47,862 | 23.75 | 23.82 | -0.32% [-0.90, 0.28] | -11.52% | 1 / 1 | 0 / 0 |
| SuperBPE A · 70% Romanian · standard | 47,994 | 48,468 | 23.89 | 24.13 | -0.98% [-1.57, -0.38] | -12.10% | 1 / 1 | 0 / 0 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 48,056 | 45,994 | 23.92 | 22.89 | +4.48% [3.87, 5.13] | -7.25% | 1 / 1 | 0 / 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 48,067 | 45,998 | 23.93 | 22.90 | +4.50% [3.88, 5.14] | -7.24% | 1 / 1 | 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 48,075 | 46,006 | 23.93 | 22.90 | +4.50% [3.88, 5.14] | -7.24% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 48,075 | 46,006 | 23.93 | 22.90 | +4.50% [3.88, 5.14] | -7.24% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · standard | 48,325 | 46,454 | 24.05 | 23.12 | +4.03% [3.41, 4.66] | -7.66% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · standard | 48,601 | 48,710 | 24.19 | 24.25 | -0.22% [-0.79, 0.37] | -11.43% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 48,891 | 48,616 | 24.34 | 24.20 | +0.57% [-0.04, 1.17] | -10.73% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · standard | 48,945 | 46,866 | 24.36 | 23.33 | +4.44% [3.84, 5.07] | -7.30% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 49,185 | 46,877 | 24.48 | 23.33 | +4.92% [4.31, 5.57] | -6.86% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · standard | 49,810 | 49,434 | 24.79 | 24.61 | +0.76% [0.17, 1.36] | -10.56% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · standard | 50,063 | 47,735 | 24.92 | 23.76 | +4.88% [4.28, 5.51] | -6.91% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 58,778 | 62,705 | 29.26 | 31.21 | -6.26% [-6.91, -5.61] | -16.79% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 58,994 | 54,920 | 29.36 | 27.34 | +7.42% [6.75, 8.11] | -4.65% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 59,107 | 54,073 | 29.42 | 26.92 | +9.31% [8.65, 10.01] | -2.97% | 1 / 1 | 0 / 0 |
| BPE 128k · 70% Romanian · standard | 59,128 | 54,586 | 29.43 | 27.17 | +8.32% [7.66, 9.00] | -3.85% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits | 59,266 | 62,612 | 29.50 | 31.17 | -5.34% [-6.00, -4.68] | -15.98% | 1 / 1 | 0 / 0 |
| Neurograf 80k · Romanian normalization | 59,373 | 67,937 | 29.55 | 33.82 | -12.61% [-13.24, -11.96] | -22.42% | 1 / 1 | 0 / 0 |
| Neurograf 80k · original | 59,375 | 67,941 | 29.55 | 33.82 | -12.61% [-13.24, -11.96] | -22.43% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits | 59,475 | 54,935 | 29.60 | 27.34 | +8.26% [7.58, 8.96] | -3.90% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 70% Romanian · standard | 59,519 | 55,952 | 29.63 | 27.85 | +6.38% [5.70, 7.07] | -5.58% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits | 59,599 | 54,096 | 29.67 | 26.93 | +10.17% [9.49, 10.88] | -2.20% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 59,611 | 63,486 | 29.67 | 31.60 | -6.10% [-6.75, -5.45] | -16.65% | 1 / 1 | 0 / 0 |
| BPE 128k · 47.5% Romanian · standard | 59,664 | 53,410 | 29.70 | 26.59 | +11.71% [11.01, 12.43] | -0.84% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · hyphens | 59,811 | 55,774 | 29.77 | 27.76 | +7.24% [6.58, 7.91] | -4.81% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · hyphens | 59,925 | 54,939 | 29.83 | 27.35 | +9.08% [8.42, 9.76] | -3.18% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 47.5% Romanian · standard | 60,087 | 53,828 | 29.91 | 26.79 | +11.63% [10.93, 12.34] | -0.91% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · standard | 60,117 | 63,439 | 29.92 | 31.58 | -5.24% [-5.90, -4.58] | -15.88% | 1 / 1 | 0 / 0 |
| BPE 96k (released) · 70% Romanian · standard | 60,315 | 55,784 | 30.02 | 27.77 | +8.12% [7.45, 8.81] | -4.02% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · standard | 60,432 | 54,950 | 30.08 | 27.35 | +9.98% [9.31, 10.67] | -2.38% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 70% Romanian · standard | 60,687 | 57,414 | 30.21 | 28.58 | +5.70% [5.04, 6.39] | -6.17% | 1 / 1 | 0 / 0 |
| BPE 96k · 47.5% Romanian · standard | 61,027 | 54,194 | 30.38 | 26.98 | +12.61% [11.91, 13.33] | -0.04% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 47.5% Romanian · standard | 61,377 | 54,679 | 30.55 | 27.22 | +12.25% [11.56, 12.97] | -0.36% | 1 / 1 | 0 / 0 |
| Lab BPE 64,512 · 5% stripped copies | 61,429 | 66,589 | 30.58 | 33.15 | -7.75% [-8.41, -7.09] | -18.11% | 0 / 0 | 0 / 0 |
| BPE 64k · 70% Romanian · standard | 62,476 | 58,079 | 31.10 | 28.91 | +7.57% [6.92, 8.24] | -4.51% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 70% Romanian · standard | 62,801 | 59,989 | 31.26 | 29.86 | +4.69% [4.04, 5.35] | -7.07% | 1 / 1 | 0 / 0 |
| BPE 64k · 47.5% Romanian · standard | 63,444 | 55,775 | 31.58 | 27.76 | +13.75% [13.08, 14.46] | +0.97% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 47.5% Romanian · standard | 63,774 | 56,258 | 31.74 | 28.00 | +13.36% [12.70, 14.05] | +0.62% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 65,710 | 76,429 | 32.71 | 38.04 | -14.02% [-14.63, -13.41] | -23.68% | 1 / 1 | 0 / 0 |
| Lab BPE 32,768 · full Wikipedia refit | 65,894 | 74,483 | 32.80 | 37.07 | -11.53% [-12.16, -10.90] | -21.47% | 0 / 0 | 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 65,894 | 74,483 | 32.80 | 37.07 | -11.53% [-12.16, -10.90] | -21.47% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · no augmentation | 65,939 | 74,620 | 32.82 | 37.14 | -11.63% [-12.25, -11.01] | -21.56% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · 5% stripped copies | 66,041 | 74,618 | 32.87 | 37.14 | -11.49% [-12.11, -10.87] | -21.44% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits | 66,123 | 76,335 | 32.91 | 38.00 | -13.38% [-13.99, -12.76] | -23.11% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 66,403 | 77,150 | 33.05 | 38.40 | -13.93% [-14.53, -13.32] | -23.60% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · standard | 66,812 | 77,139 | 33.26 | 38.40 | -13.39% [-13.99, -12.77] | -23.12% | 1 / 1 | 0 / 0 |
| Lab Unigram 32,768 · 5% stripped copies | 67,886 | 82,493 | 33.79 | 41.06 | -17.71% [-18.31, -17.10] | -26.95% | 4 / 1 | 4 / 1 |
| Salamandra 2B | 71,161 | 57,776 | 35.42 | 28.76 | +23.17% [22.37, 24.00] | +9.33% | 3 / 0 | 3 / 0 |
| Amazon Ergo | 79,658 | 53,122 | 39.65 | 26.44 | +49.95% [48.89, 51.09] | +33.11% | 0 / 0 | 0 / 0 |
| EuroLLM 9B | 80,853 | 56,342 | 40.25 | 28.04 | +43.50% [42.47, 44.58] | +27.38% | 0 / 0 | 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 82,064 | 52,856 | 40.85 | 26.31 | +55.26% [54.10, 56.47] | +37.82% | 0 / 0 | 0 / 0 |
| Gemma 3 4B | 83,301 | 52,995 | 41.46 | 26.38 | +57.19% [55.99, 58.44] | +39.53% | 0 / 0 | 0 / 0 |
| Gemma 4 31B IT | 83,301 | 52,995 | 41.46 | 26.38 | +57.19% [55.99, 58.44] | +39.53% | 0 / 0 | 0 / 0 |
| Qwen4 35B A3B · compat | 84,650 | 53,698 | 42.14 | 26.73 | +57.64% [56.46, 58.85] | +39.93% | 0 / 0 | 0 / 0 |
| OpenAI o200k_base | 85,438 | 52,409 | 42.53 | 26.09 | +63.02% [61.79, 64.33] | +44.71% | 0 / 0 | 0 / 0 |
| Mistral Nemo · Tekken | 87,184 | 54,305 | 43.40 | 27.03 | +60.55% [59.27, 61.88] | +42.51% | 0 / 0 | 0 / 0 |
| NemoChonk Nano 95B A7B Preview | 88,426 | 53,779 | 44.01 | 26.77 | +64.42% [63.16, 65.74] | +45.95% | 0 / 0 | 0 / 0 |
| Inkling 2 Mini | 88,501 | 57,119 | 44.05 | 28.43 | +54.94% [53.76, 56.15] | +37.53% | 0 / 0 | 0 / 0 |
| GLM 5.4 | 91,422 | 53,004 | 45.51 | 26.38 | +72.48% [71.15, 73.86] | +53.10% | 0 / 0 | 0 / 0 |
| DeepSeek V4.1 Flash | 98,091 | 52,736 | 48.83 | 26.25 | +86.00% [84.46, 87.62] | +65.11% | 0 / 0 | 0 / 0 |
| Llama 3 8B | 98,953 | 52,963 | 49.25 | 26.36 | +86.83% [85.25, 88.48] | +65.84% | 0 / 0 | 0 / 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 98,953 | 52,963 | 49.25 | 26.36 | +86.83% [85.25, 88.48] | +65.84% | 0 / 0 | 0 / 0 |
| Qwen 2.5 7B | 100,182 | 53,876 | 49.87 | 26.82 | +85.95% [84.31, 87.63] | +65.06% | 0 / 0 | 0 / 0 |
| Qwen 3 8B | 100,182 | 53,876 | 49.87 | 26.82 | +85.95% [84.31, 87.63] | +65.06% | 0 / 0 | 0 / 0 |
| Kimi K3.1 Pro | 100,445 | 52,921 | 50.00 | 26.34 | +89.80% [88.18, 91.49] | +68.48% | 0 / 0 | 0 / 0 |

### Untrimmed compression and fertility

| Configuration | RO chars/token ↑ | EN chars/token ↑ | RO tokens/word ↓ | EN tokens/word ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 6.145 | 5.400 | 1.015 | 1.111 |
| SuperBPE A · 65% Romanian · digits + hyphens | 6.101 | 5.638 | 1.022 | 1.064 |
| SuperBPE B · 70% Romanian · digits + hyphens | 6.073 | 5.373 | 1.027 | 1.117 |
| SuperBPE A · 70% Romanian · standard | 6.036 | 5.306 | 1.033 | 1.131 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 6.029 | 5.591 | 1.035 | 1.073 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 6.027 | 5.591 | 1.035 | 1.073 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 6.026 | 5.590 | 1.035 | 1.074 |
| SuperBPE B · 65% Romanian · digits + hyphens | 6.026 | 5.590 | 1.035 | 1.074 |
| SuperBPE A · 65% Romanian · standard | 5.995 | 5.536 | 1.040 | 1.084 |
| SuperBPE B · 70% Romanian · standard | 5.961 | 5.279 | 1.046 | 1.137 |
| SuperBPE C · 70% Romanian · digits + hyphens | 5.926 | 5.290 | 1.053 | 1.134 |
| SuperBPE B · 65% Romanian · standard | 5.919 | 5.487 | 1.054 | 1.094 |
| SuperBPE C · 65% Romanian · digits + hyphens | 5.890 | 5.486 | 1.059 | 1.094 |
| SuperBPE C · 70% Romanian · standard | 5.816 | 5.202 | 1.072 | 1.154 |
| SuperBPE C · 65% Romanian · standard | 5.787 | 5.387 | 1.078 | 1.114 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 4.929 | 4.101 | 1.266 | 1.463 |
| BPE 96k · 70% Romanian · digits + hyphens | 4.911 | 4.682 | 1.270 | 1.282 |
| BPE 96k · 65% Romanian · digits + hyphens | 4.901 | 4.756 | 1.273 | 1.262 |
| BPE 128k · 70% Romanian · standard | 4.900 | 4.711 | 1.273 | 1.274 |
| Pilot BPE 96k · Wikipedia · digits | 4.888 | 4.107 | 1.276 | 1.461 |
| Neurograf 80k · Romanian normalization | 4.879 | 3.785 | 1.278 | 1.585 |
| Neurograf 80k · original | 4.879 | 3.785 | 1.278 | 1.585 |
| BPE 96k · 70% Romanian · digits | 4.871 | 4.681 | 1.281 | 1.282 |
| Early BPE 128k · 70% Romanian · standard | 4.867 | 4.596 | 1.281 | 1.306 |
| BPE 96k · 65% Romanian · digits | 4.861 | 4.754 | 1.283 | 1.262 |
| Pilot BPE 96k · Wikipedia · hyphens | 4.860 | 4.051 | 1.283 | 1.481 |
| BPE 128k · 47.5% Romanian · standard | 4.856 | 4.815 | 1.285 | 1.246 |
| BPE 96k · 70% Romanian · hyphens | 4.844 | 4.611 | 1.288 | 1.301 |
| BPE 96k · 65% Romanian · hyphens | 4.834 | 4.681 | 1.290 | 1.282 |
| Early BPE 128k · 47.5% Romanian · standard | 4.821 | 4.777 | 1.294 | 1.256 |
| Pilot BPE 96k · Wikipedia · standard | 4.819 | 4.054 | 1.294 | 1.480 |
| BPE 96k (released) · 70% Romanian · standard | 4.803 | 4.610 | 1.299 | 1.302 |
| BPE 96k · 65% Romanian · standard | 4.794 | 4.680 | 1.301 | 1.282 |
| Early BPE 96k · 70% Romanian · standard | 4.774 | 4.479 | 1.307 | 1.340 |
| BPE 96k · 47.5% Romanian · standard | 4.747 | 4.745 | 1.314 | 1.265 |
| Early BPE 96k · 47.5% Romanian · standard | 4.720 | 4.703 | 1.321 | 1.276 |
| Lab BPE 64,512 · 5% stripped copies | 4.716 | 3.862 | 1.323 | 1.554 |
| BPE 64k · 70% Romanian · standard | 4.637 | 4.428 | 1.345 | 1.355 |
| Early BPE 64k · 70% Romanian · standard | 4.613 | 4.287 | 1.352 | 1.400 |
| BPE 64k · 47.5% Romanian · standard | 4.566 | 4.611 | 1.366 | 1.301 |
| Early BPE 64k · 47.5% Romanian · standard | 4.543 | 4.571 | 1.373 | 1.313 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 4.409 | 3.365 | 1.415 | 1.783 |
| Lab BPE 32,768 · full Wikipedia refit | 4.397 | 3.453 | 1.419 | 1.738 |
| RAI Lab 300M · released BPE 32,768 | 4.397 | 3.453 | 1.419 | 1.738 |
| Lab BPE 32,768 · no augmentation | 4.394 | 3.446 | 1.420 | 1.741 |
| Lab BPE 32,768 · 5% stripped copies | 4.387 | 3.446 | 1.422 | 1.741 |
| Pilot BPE 32k · Wikipedia · digits | 4.381 | 3.369 | 1.424 | 1.781 |
| Pilot BPE 32k · Wikipedia · hyphens | 4.363 | 3.333 | 1.430 | 1.800 |
| Pilot BPE 32k · Wikipedia · standard | 4.336 | 3.334 | 1.438 | 1.800 |
| Lab Unigram 32,768 · 5% stripped copies | 4.268 | 3.117 | 1.462 | 1.925 |
| Salamandra 2B | 4.071 | 4.451 | 1.532 | 1.348 |
| Amazon Ergo | 3.637 | 4.841 | 1.715 | 1.240 |
| EuroLLM 9B | 3.583 | 4.564 | 1.741 | 1.315 |
| RoGemma 2 9B · OpenLLM-Ro | 3.530 | 4.865 | 1.767 | 1.233 |
| Gemma 3 4B | 3.478 | 4.853 | 1.794 | 1.237 |
| Gemma 4 31B IT | 3.478 | 4.853 | 1.794 | 1.237 |
| Qwen4 35B A3B · compat | 3.422 | 4.789 | 1.823 | 1.253 |
| OpenAI o200k_base | 3.391 | 4.907 | 1.840 | 1.223 |
| Mistral Nemo · Tekken | 3.323 | 4.735 | 1.877 | 1.267 |
| NemoChonk Nano 95B A7B Preview | 3.276 | 4.782 | 1.904 | 1.255 |
| Inkling 2 Mini | 3.273 | 4.502 | 1.905 | 1.333 |
| GLM 5.4 | 3.169 | 4.852 | 1.968 | 1.237 |
| DeepSeek V4.1 Flash | 2.953 | 4.876 | 2.112 | 1.231 |
| Llama 3 8B | 2.928 | 4.855 | 2.130 | 1.236 |
| RoLlama 3.1 8B · OpenLLM-Ro | 2.928 | 4.855 | 2.130 | 1.236 |
| Qwen 2.5 7B | 2.892 | 4.773 | 2.157 | 1.257 |
| Qwen 3 8B | 2.892 | 4.773 | 2.157 | 1.257 |
| Kimi K3.1 Pro | 2.884 | 4.859 | 2.163 | 1.235 |

### Repeated spaces in Romanian documents

These are 3,126 separate Romanian documents from the [public comparison](../comparison.md). Collapsing repeated spaces, tabs and nonbreaking spaces removed 576,881 characters. Legal documents contributed 570,416 of them (98.88%). Intervals resample documents.

| Configuration | Original IDs | Collapsed IDs | Saved [95%] |
| --- | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 2,195,082 | 1.80% [1.25, 2.39] |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 2,236,619 | 2,196,903 | 1.78% [1.23, 2.37] |
| SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 2,190,249 | 2.19% [1.25, 3.44] |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 2,240,189 | 2,200,474 | 1.77% [1.22, 2.36] |
| SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 2,202,194 | 1.77% [1.22, 2.36] |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 2,202,194 | 1.77% [1.22, 2.36] |
| SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 2,195,476 | 2.09% [1.24, 3.18] |
| SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 2,229,449 | 1.75% [1.21, 2.34] |
| SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 2,224,487 | 2.06% [1.22, 3.14] |
| SuperBPE A · 65% Romanian · standard | 2,332,905 | 2,292,730 | 1.72% [1.20, 2.28] |
| SuperBPE A · 70% Romanian · standard | 2,336,254 | 2,287,170 | 2.10% [1.20, 3.28] |
| SuperBPE B · 70% Romanian · standard | 2,341,885 | 2,294,948 | 2.00% [1.19, 3.04] |
| SuperBPE B · 65% Romanian · standard | 2,342,521 | 2,302,806 | 1.70% [1.17, 2.25] |
| SuperBPE C · 65% Romanian · standard | 2,371,093 | 2,331,305 | 1.68% [1.16, 2.23] |
| SuperBPE C · 70% Romanian · standard | 2,373,149 | 2,326,325 | 1.97% [1.17, 3.00] |
| BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 2,491,196 | 1.59% [1.10, 2.10] |
| BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 2,491,283 | 1.87% [1.13, 2.82] |
| BPE 96k · 65% Romanian · digits | 2,547,233 | 2,507,091 | 1.58% [1.10, 2.09] |
| BPE 96k · 70% Romanian · digits | 2,554,769 | 2,507,247 | 1.86% [1.12, 2.81] |
| BPE 128k · 70% Romanian · standard | 2,595,127 | 2,547,643 | 1.83% [1.10, 2.75] |
| BPE 128k · 47.5% Romanian · standard | 2,608,362 | 2,568,646 | 1.52% [1.07, 2.01] |
| Early BPE 128k · 70% Romanian · standard | 2,620,677 | 2,563,305 | 2.19% [1.11, 3.76] |
| BPE 96k · 65% Romanian · hyphens | 2,629,904 | 2,589,762 | 1.53% [1.06, 2.02] |
| BPE 96k · 70% Romanian · hyphens | 2,636,909 | 2,589,387 | 1.80% [1.09, 2.70] |
| Early BPE 128k · 47.5% Romanian · standard | 2,644,439 | 2,587,083 | 2.17% [1.10, 3.73] |
| BPE 96k · 65% Romanian · standard | 2,645,566 | 2,605,443 | 1.52% [1.06, 2.01] |
| BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 2,604,996 | 1.79% [1.08, 2.69] |
| BPE 96k · 47.5% Romanian · standard | 2,670,829 | 2,630,923 | 1.49% [1.04, 1.98] |
| Early BPE 96k · 70% Romanian · standard | 2,675,336 | 2,617,753 | 2.15% [1.09, 3.70] |
| Early BPE 96k · 47.5% Romanian · standard | 2,705,268 | 2,647,745 | 2.13% [1.08, 3.65] |
| BPE 64k · 70% Romanian · standard | 2,751,987 | 2,701,874 | 1.82% [1.06, 2.81] |
| Early BPE 64k · 70% Romanian · standard | 2,770,865 | 2,712,741 | 2.10% [1.07, 3.59] |
| BPE 64k · 47.5% Romanian · standard | 2,777,941 | 2,736,561 | 1.49% [1.02, 2.00] |
| Early BPE 64k · 47.5% Romanian · standard | 2,808,976 | 2,750,836 | 2.07% [1.05, 3.54] |
| Salamandra 2B | 3,032,028 | 2,990,577 | 1.37% [0.92, 1.86] |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 3,080,807 | 2,484,420 | 19.36% [14.16, 24.57] |
| Pilot BPE 96k · Wikipedia · digits | 3,096,415 | 2,500,029 | 19.26% [14.07, 24.45] |
| Lab BPE 64,512 · 5% stripped copies | 3,173,031 | 2,576,633 | 18.80% [13.67, 23.98] |
| Pilot BPE 96k · Wikipedia · hyphens | 3,179,953 | 2,583,566 | 18.75% [13.73, 23.84] |
| Neurograf 80k · original | 3,189,656 | 2,593,291 | 18.70% [13.67, 23.77] |
| Neurograf 80k · Romanian normalization | 3,189,656 | 2,593,291 | 18.70% [13.67, 23.77] |
| Pilot BPE 96k · Wikipedia · standard | 3,195,479 | 2,599,093 | 18.66% [13.65, 23.74] |
| Amazon Ergo | 3,304,528 | 3,273,364 | 0.94% [0.52, 1.41] |
| Lab Unigram 32,768 · 5% stripped copies | 3,358,385 | 2,797,756 | 16.69% [11.85, 21.82] |
| Lab BPE 32,768 · full Wikipedia refit | 3,359,883 | 2,763,452 | 17.75% [12.87, 22.73] |
| RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2,763,452 | 17.75% [12.87, 22.73] |
| Lab BPE 32,768 · no augmentation | 3,360,855 | 2,764,423 | 17.75% [12.87, 22.72] |
| Lab BPE 32,768 · 5% stripped copies | 3,363,326 | 2,766,894 | 17.73% [12.85, 22.71] |
| OpenAI o200k_base | 3,371,211 | 3,330,613 | 1.20% [0.81, 1.64] |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 3,378,168 | 2,781,780 | 17.65% [12.83, 22.56] |
| RoGemma 2 9B · OpenLLM-Ro | 3,378,865 | 3,344,512 | 1.02% [0.49, 1.68] |
| Pilot BPE 32k · Wikipedia · digits | 3,390,441 | 2,794,053 | 17.59% [12.77, 22.48] |
| NemoChonk Nano 95B A7B Preview | 3,432,677 | 3,390,253 | 1.24% [0.81, 1.72] |
| Qwen4 35B A3B · compat | 3,468,842 | 3,428,262 | 1.17% [0.79, 1.59] |
| Gemma 3 4B | 3,469,751 | 3,401,515 | 1.97% [0.55, 4.25] |
| Gemma 4 31B IT | 3,469,812 | 3,401,574 | 1.97% [0.55, 4.25] |
| EuroLLM 9B | 3,469,953 | 3,383,814 | 2.48% [1.00, 4.75] |
| Pilot BPE 32k · Wikipedia · hyphens | 3,470,240 | 2,873,851 | 17.19% [12.51, 21.96] |
| Pilot BPE 32k · Wikipedia · standard | 3,482,555 | 2,886,166 | 17.13% [12.46, 21.89] |
| Mistral Nemo · Tekken | 3,516,480 | 3,467,538 | 1.39% [0.80, 2.17] |
| Inkling 2 Mini | 3,572,631 | 3,469,813 | 2.88% [1.79, 4.13] |
| GLM 5.4 | 3,587,403 | 3,546,846 | 1.13% [0.76, 1.54] |
| DeepSeek V4.1 Flash | 3,747,499 | 3,722,006 | 0.68% [0.37, 1.04] |
| Llama 3 8B | 3,817,562 | 3,778,570 | 1.02% [0.70, 1.37] |
| RoLlama 3.1 8B · OpenLLM-Ro | 3,817,562 | 3,778,570 | 1.02% [0.70, 1.37] |
| Kimi K3.1 Pro | 3,856,817 | 3,801,695 | 1.43% [0.73, 2.43] |
| Qwen 2.5 7B | 3,931,456 | 3,890,897 | 1.03% [0.69, 1.40] |
| Qwen 3 8B | 3,931,456 | 3,890,897 | 1.03% [0.69, 1.40] |

## What the token counts buy

![Illustrative input cost and capacity](../figures/capacity.svg)

At a common price of USD 1 per million input tokens the mean count equals the cost in USD per million sentences. Divide the available window by the mean count for nominal sentences per window. The [calculator](index.html) accepts other budgets and prices. It excludes output cost, cache discounts and per-request fees. Answer accuracy and recall require model evaluations.

## Measurement files

[Aligned sentence lengths](counts.json.gz) · [Document lengths](spacing.json.gz) · [Vocabulary sweep](sweep.json.gz) · [Statistics](summary.json) · [Source lock](../../data/parallel.json)

# Romanian and English on the same content

[Project](../../README.md) · [Method and replay](../../docs/parallel.md) · [Offline calculator](index.html) · [Matched vocabulary](vocabulary.md) · [Estimates](summary.json)

How many input positions do translations of the same sentence take? The paired tests encode each side separately, without a template or added control tokens. The default **SuperBPE B Unicode · 65% Romanian · digits + hyphens** has 96,512 entries. Its single-stage parent **BPE 96k · 65% Romanian · digits + hyphens** has 96,000.

A flat token occupies one position. [SuperBPE+ X](../../docs/x-training.md) packs a B Unicode ID and three modifiers into one structured position. X uses fixed endings, X learned uses learned endings and X adaptive adds a fallback policy. X parallel changes the prediction head and shares X adaptive’s encoding. We compare 67 flat tokenizers and 4 X configurations. X has no assumed token price.

| Corpus | Configuration | RO | EN | RO vs EN | Saved vs parent · RO | Saved vs parent · EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLORES-200 | SuperBPE B Unicode | 47,976 | 45,998 | +4.30% | 18.71% [18.32, 19.10] | 14.93% [14.52, 15.33] |
| FLORES-200 | SuperBPE+ X | 43,580 | 42,552 | +2.42% | 26.16% [25.79, 26.52] | 21.31% [20.90, 21.70] |
| FLORES-200 | SuperBPE+ X learned | 43,205 | 42,006 | +2.85% | 26.79% [26.42, 27.15] | 22.32% [21.91, 22.71] |
| FLORES-200 | SuperBPE+ X adaptive | 43,300 | 42,106 | +2.84% | 26.63% [26.26, 26.99] | 22.13% [21.73, 22.52] |
| FLORES-200 | SuperBPE+ X parallel | 43,300 | 42,106 | +2.84% | 26.63% [26.26, 26.99] | 22.13% [21.73, 22.52] |
| WMT16 news | SuperBPE B Unicode | 43,938 | 44,980 | -2.32% | 18.72% [18.25, 19.19] | 15.11% [14.42, 15.82] |
| WMT16 news | SuperBPE+ X | 40,468 | 41,830 | -3.26% | 25.14% [24.64, 25.62] | 21.06% [20.34, 21.78] |
| WMT16 news | SuperBPE+ X learned | 40,132 | 41,354 | -2.95% | 25.76% [25.28, 26.23] | 21.95% [21.28, 22.63] |
| WMT16 news | SuperBPE+ X adaptive | 40,225 | 41,450 | -2.96% | 25.59% [25.11, 26.06] | 21.77% [21.09, 22.47] |
| WMT16 news | SuperBPE+ X parallel | 40,225 | 41,450 | -2.96% | 25.59% [25.11, 26.06] | 21.77% [21.09, 22.47] |

The **RO vs EN** column holds the tokenizer fixed. The **saved** columns hold the language fixed. Brackets give 95% percentile intervals over 10,000 paired resamples of articles. A small language gap can also come from expensive English. Check both lengths.

![Pooled character and word rates in Romanian and English on FLORES-200 and WMT16](../figures/translation-rates.svg)

[All 71 on FLORES-200](#flores-200-compression-and-fertility) · [All 71 on WMT16](#wmt16-news-compression-and-fertility)

## How the coverage variants compare with B

Reuse rearranges pairs of partial UTF-8 tokens using existing IDs. Unicode adds 512 IDs. The table gives the change in total token count from the 96k B fit on each side. Negative values mean fewer tokens. **Tie** means equal totals in that language. We omit the interval for a tie only when both bounds are zero.

| Configuration | FLORES RO | FLORES EN | WMT16 RO | WMT16 EN |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | Tie | Tie | Tie | Tie |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | -8 | -8 | Tie | Tie |

![Selected translations and the separate spacing control](../figures/parallel.svg)

## Reading the tables

Counts are total positions and means are positions per sentence. The language gap is `100 × (RO positions / EN positions − 1)`. **Per char** compares positions per Unicode character in the same way. **Changed** counts decoded strings differing from their input. **Failed** counts differences that remain after NFC and Romanian cedilla mapping on both sides. Treat any row with failures as a diagnostic. No sentences were dropped. Ties can reflect shared vocabularies.

Each **compression and fertility** table divides pooled Unicode characters by positions (CR) and positions by whitespace words (FR), separately per language. Translation changes both denominators. The [G2 spelling experiment](../efficiency/comparisons.md#spelling) instead keeps the words fixed.

![X savings against B Unicode and B Unicode savings against other references](../figures/paired-savings.svg)

**Fewer positions** measures `100 × (1 − candidate / reference)`. **More text** is the corresponding nominal capacity gain, `100 × (reference / candidate − 1)`. Negative values favor the reference. Both use pooled totals. Each X savings table uses B Unicode as the reference. Each B Unicode savings table uses it as the candidate. B Unicode and X normalize one sentence per side on FLORES and none on WMT16. The [X audit](../structured/coverage.json) also measures both tokenizers in literal mode.

## FLORES-200

2,009 pairs from 562 articles. The Romanian side has 289,613 characters and the English side has 257,160 (+12.62% for Romanian). Ordered by Romanian count.

| Configuration | RO positions | EN positions | RO mean | EN mean | RO vs EN [95%] | Per char | Changed RO / EN | Failed RO / EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 43,205 | 42,006 | 21.506 | 20.909 | +2.85% [2.20, 3.53] | -8.67% | 1 / 1 | 0 / 0 |
| SuperBPE+ X adaptive | 43,300 | 42,106 | 21.553 | 20.959 | +2.84% [2.18, 3.52] | -8.69% | 1 / 1 | 0 / 0 |
| SuperBPE+ X parallel | 43,300 | 42,106 | 21.553 | 20.959 | +2.84% [2.18, 3.52] | -8.69% | 1 / 1 | 0 / 0 |
| SuperBPE+ X | 43,580 | 42,552 | 21.692 | 21.181 | +2.42% [1.77, 3.08] | -9.06% | 1 / 1 | 0 / 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 47,055 | 47,620 | 23.422 | 23.703 | -1.19% [-1.78, -0.58] | -12.26% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 47,397 | 45,610 | 23.592 | 22.703 | +3.92% [3.28, 4.57] | -7.73% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 47,617 | 47,862 | 23.702 | 23.824 | -0.51% [-1.09, 0.09] | -11.66% | 1 / 1 | 0 / 0 |
| SuperBPE A · 70% Romanian · standard | 47,902 | 48,468 | 23.844 | 24.125 | -1.17% [-1.75, -0.57] | -12.24% | 1 / 1 | 0 / 0 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 47,976 | 45,998 | 23.881 | 22.896 | +4.30% [3.69, 4.94] | -7.39% | 1 / 1 | 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 47,984 | 46,006 | 23.885 | 22.900 | +4.30% [3.69, 4.94] | -7.39% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 47,984 | 46,006 | 23.885 | 22.900 | +4.30% [3.69, 4.94] | -7.39% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · standard | 48,233 | 46,454 | 24.008 | 23.123 | +3.83% [3.22, 4.46] | -7.81% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · standard | 48,510 | 48,710 | 24.146 | 24.246 | -0.41% [-0.98, 0.19] | -11.57% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 48,800 | 48,616 | 24.291 | 24.199 | +0.38% [-0.22, 0.99] | -10.87% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · standard | 48,854 | 46,866 | 24.318 | 23.328 | +4.24% [3.64, 4.87] | -7.44% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 49,094 | 46,877 | 24.437 | 23.333 | +4.73% [4.11, 5.37] | -7.01% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · standard | 49,719 | 49,434 | 24.748 | 24.606 | +0.58% [-0.01, 1.18] | -10.69% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · standard | 49,972 | 47,735 | 24.874 | 23.761 | +4.69% [4.09, 5.32] | -7.04% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 58,688 | 62,705 | 29.213 | 31.212 | -6.41% [-7.05, -5.75] | -16.89% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 58,903 | 54,920 | 29.320 | 27.337 | +7.25% [6.59, 7.94] | -4.77% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 59,016 | 54,073 | 29.376 | 26.915 | +9.14% [8.48, 9.84] | -3.09% | 1 / 1 | 0 / 0 |
| BPE 128k · 70% Romanian · standard | 59,037 | 54,586 | 29.386 | 27.171 | +8.15% [7.49, 8.83] | -3.97% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits | 59,176 | 62,612 | 29.455 | 31.166 | -5.49% [-6.14, -4.82] | -16.08% | 1 / 1 | 0 / 0 |
| Neurograf 80k · Romanian normalization | 59,282 | 67,937 | 29.508 | 33.816 | -12.74% [-13.37, -12.09] | -22.52% | 1 / 1 | 0 / 0 |
| Neurograf 80k · original | 59,284 | 67,941 | 29.509 | 33.818 | -12.74% [-13.37, -12.10] | -22.52% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits | 59,384 | 54,935 | 29.559 | 27.344 | +8.10% [7.41, 8.79] | -4.01% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 70% Romanian · standard | 59,428 | 55,952 | 29.581 | 27.851 | +6.21% [5.54, 6.91] | -5.69% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits | 59,508 | 54,096 | 29.621 | 26.927 | +10.00% [9.32, 10.71] | -2.32% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 59,521 | 63,486 | 29.627 | 31.601 | -6.25% [-6.89, -5.60] | -16.75% | 1 / 1 | 0 / 0 |
| BPE 128k · 47.5% Romanian · standard | 59,573 | 53,410 | 29.653 | 26.585 | +11.54% [10.85, 12.26] | -0.96% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · hyphens | 59,720 | 55,774 | 29.726 | 27.762 | +7.07% [6.42, 7.75] | -4.92% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · hyphens | 59,834 | 54,939 | 29.783 | 27.346 | +8.91% [8.26, 9.59] | -3.29% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 47.5% Romanian · standard | 59,996 | 53,828 | 29.864 | 26.793 | +11.46% [10.77, 12.17] | -1.03% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · standard | 60,027 | 63,439 | 29.879 | 31.577 | -5.38% [-6.03, -4.72] | -15.98% | 1 / 1 | 0 / 0 |
| BPE 96k (released) · 70% Romanian · standard | 60,224 | 55,784 | 29.977 | 27.767 | +7.96% [7.29, 8.64] | -4.14% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · standard | 60,341 | 54,950 | 30.035 | 27.352 | +9.81% [9.15, 10.50] | -2.49% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 70% Romanian · standard | 60,596 | 57,414 | 30.162 | 28.578 | +5.54% [4.88, 6.23] | -6.28% | 1 / 1 | 0 / 0 |
| BPE 96k · 47.5% Romanian · standard | 60,936 | 54,194 | 30.332 | 26.976 | +12.44% [11.75, 13.16] | -0.16% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 47.5% Romanian · standard | 61,286 | 54,679 | 30.506 | 27.217 | +12.08% [11.40, 12.80] | -0.48% | 1 / 1 | 0 / 0 |
| Lab BPE 64,512 · 5% stripped copies | 61,339 | 66,589 | 30.532 | 33.145 | -7.88% [-8.54, -7.22] | -18.21% | 0 / 0 | 0 / 0 |
| BPE 64k · 70% Romanian · standard | 62,384 | 58,079 | 31.052 | 28.909 | +7.41% [6.76, 8.08] | -4.62% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 70% Romanian · standard | 62,710 | 59,989 | 31.215 | 29.860 | +4.54% [3.90, 5.20] | -7.18% | 1 / 1 | 0 / 0 |
| BPE 64k · 47.5% Romanian · standard | 63,354 | 55,775 | 31.535 | 27.763 | +13.59% [12.92, 14.29] | +0.86% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 47.5% Romanian · standard | 63,684 | 56,258 | 31.699 | 28.003 | +13.20% [12.54, 13.89] | +0.52% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 65,620 | 76,429 | 32.663 | 38.043 | -14.14% [-14.75, -13.53] | -23.76% | 1 / 1 | 0 / 0 |
| Lab BPE 32,768 · full Wikipedia refit | 65,804 | 74,483 | 32.755 | 37.075 | -11.65% [-12.28, -11.02] | -21.55% | 0 / 0 | 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 65,804 | 74,483 | 32.755 | 37.075 | -11.65% [-12.28, -11.02] | -21.55% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · no augmentation | 65,849 | 74,620 | 32.777 | 37.143 | -11.75% [-12.37, -11.13] | -21.64% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · 5% stripped copies | 65,951 | 74,618 | 32.828 | 37.142 | -11.62% [-12.23, -10.99] | -21.52% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits | 66,033 | 76,335 | 32.869 | 37.997 | -13.50% [-14.11, -12.88] | -23.19% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 66,313 | 77,150 | 33.008 | 38.402 | -14.05% [-14.65, -13.44] | -23.68% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · standard | 66,722 | 77,139 | 33.212 | 38.397 | -13.50% [-14.11, -12.89] | -23.20% | 1 / 1 | 0 / 0 |
| Lab Unigram 32,768 · 5% stripped copies | 67,795 | 82,493 | 33.746 | 41.062 | -17.82% [-18.42, -17.21] | -27.03% | 1 / 1 | 1 / 1 |
| Salamandra 2B | 71,070 | 57,776 | 35.376 | 28.759 | +23.01% [22.21, 23.84] | +9.23% | 0 / 0 | 0 / 0 |
| Amazon Ergo | 79,568 | 53,122 | 39.606 | 26.442 | +49.78% [48.72, 50.93] | +33.00% | 0 / 0 | 0 / 0 |
| EuroLLM 9B | 80,759 | 56,342 | 40.199 | 28.045 | +43.34% [42.31, 44.41] | +27.28% | 0 / 0 | 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 81,973 | 52,856 | 40.803 | 26.310 | +55.09% [53.93, 56.30] | +37.71% | 0 / 0 | 0 / 0 |
| Gemma 3 4B | 83,210 | 52,995 | 41.419 | 26.379 | +57.01% [55.81, 58.27] | +39.42% | 0 / 0 | 0 / 0 |
| Gemma 4 31B IT | 83,210 | 52,995 | 41.419 | 26.379 | +57.01% [55.81, 58.27] | +39.42% | 0 / 0 | 0 / 0 |
| Qwen4 35B A3B · compat | 84,560 | 53,698 | 42.091 | 26.729 | +57.47% [56.29, 58.69] | +39.83% | 0 / 0 | 0 / 0 |
| OpenAI o200k_base | 85,347 | 52,409 | 42.482 | 26.087 | +62.85% [61.62, 64.15] | +44.60% | 0 / 0 | 0 / 0 |
| Mistral Nemo · Tekken | 87,094 | 54,305 | 43.352 | 27.031 | +60.38% [59.10, 61.70] | +42.41% | 0 / 0 | 0 / 0 |
| NemoChonk Nano 95B A7B Preview | 88,337 | 53,779 | 43.971 | 26.769 | +64.26% [62.99, 65.58] | +45.85% | 0 / 0 | 0 / 0 |
| Inkling 2 Mini | 88,410 | 57,119 | 44.007 | 28.432 | +54.78% [53.61, 55.99] | +37.44% | 0 / 0 | 0 / 0 |
| GLM 5.4 | 91,332 | 53,004 | 45.461 | 26.383 | +72.31% [70.98, 73.69] | +53.00% | 0 / 0 | 0 / 0 |
| DeepSeek V4.1 Flash | 98,001 | 52,736 | 48.781 | 26.250 | +85.83% [84.28, 87.46] | +65.01% | 0 / 0 | 0 / 0 |
| Llama 3 8B | 98,863 | 52,963 | 49.210 | 26.363 | +86.66% [85.09, 88.31] | +65.75% | 0 / 0 | 0 / 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 98,863 | 52,963 | 49.210 | 26.363 | +86.66% [85.09, 88.31] | +65.75% | 0 / 0 | 0 / 0 |
| Qwen 2.5 7B | 100,092 | 53,876 | 49.822 | 26.817 | +85.78% [84.15, 87.46] | +64.96% | 0 / 0 | 0 / 0 |
| Qwen 3 8B | 100,092 | 53,876 | 49.822 | 26.817 | +85.78% [84.15, 87.46] | +64.96% | 0 / 0 | 0 / 0 |
| Kimi K3.1 Pro | 100,354 | 52,921 | 49.952 | 26.342 | +89.63% [88.00, 91.32] | +68.38% | 0 / 0 | 0 / 0 |

### FLORES-200 compression and fertility

46,446 Romanian words and 42,855 English words.

| Configuration | RO chars/position ↑ | EN chars/position ↑ | RO positions/word ↓ | EN positions/word ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 6.703 | 6.122 | 0.930 | 0.980 |
| SuperBPE+ X adaptive | 6.689 | 6.107 | 0.932 | 0.983 |
| SuperBPE+ X parallel | 6.689 | 6.107 | 0.932 | 0.983 |
| SuperBPE+ X | 6.646 | 6.043 | 0.938 | 0.993 |
| SuperBPE A · 70% Romanian · digits + hyphens | 6.155 | 5.400 | 1.013 | 1.111 |
| SuperBPE A · 65% Romanian · digits + hyphens | 6.110 | 5.638 | 1.020 | 1.064 |
| SuperBPE B · 70% Romanian · digits + hyphens | 6.082 | 5.373 | 1.025 | 1.117 |
| SuperBPE A · 70% Romanian · standard | 6.046 | 5.306 | 1.031 | 1.131 |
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

### X savings against SuperBPE B Unicode on FLORES-200

| Candidate | Fewer RO positions | Fewer EN positions | More RO text | More EN text |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X | 9.16% [8.92, 9.41] | 7.49% [7.28, 7.70] | 10.09% [9.79, 10.38] | 8.10% [7.85, 8.35] |
| SuperBPE+ X learned | 9.94% [9.68, 10.21] | 8.68% [8.44, 8.92] | 11.04% [10.71, 11.37] | 9.50% [9.21, 9.80] |
| SuperBPE+ X adaptive | 9.75% [9.48, 10.01] | 8.46% [8.23, 8.70] | 10.80% [10.47, 11.12] | 9.24% [8.96, 9.53] |
| SuperBPE+ X parallel | 9.75% [9.48, 10.01] | 8.46% [8.23, 8.70] | 10.80% [10.47, 11.12] | 9.24% [8.96, 9.53] |

### SuperBPE B Unicode savings on FLORES-200

| Reference | Fewer RO positions | Fewer EN positions | More RO text | More EN text |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | -11.04% [-11.37, -10.71] | -9.50% [-9.80, -9.21] | -9.94% [-10.21, -9.68] | -8.68% [-8.92, -8.44] |
| SuperBPE+ X adaptive | -10.80% [-11.12, -10.47] | -9.24% [-9.53, -8.96] | -9.75% [-10.01, -9.48] | -8.46% [-8.70, -8.23] |
| SuperBPE+ X parallel | -10.80% [-11.12, -10.47] | -9.24% [-9.53, -8.96] | -9.75% [-10.01, -9.48] | -8.46% [-8.70, -8.23] |
| SuperBPE+ X | -10.09% [-10.38, -9.79] | -8.10% [-8.35, -7.85] | -9.16% [-9.41, -8.92] | -7.49% [-7.70, -7.28] |
| SuperBPE A · 70% Romanian · digits + hyphens | -1.96% [-2.21, -1.70] | 3.41% [3.16, 3.65] | -1.92% [-2.16, -1.68] | 3.53% [3.26, 3.79] |
| SuperBPE A · 65% Romanian · digits + hyphens | -1.22% [-1.44, -1.00] | -0.85% [-1.07, -0.64] | -1.21% [-1.42, -0.99] | -0.84% [-1.05, -0.63] |
| SuperBPE B · 70% Romanian · digits + hyphens | -0.75% [-0.90, -0.61] | 3.89% [3.69, 4.11] | -0.75% [-0.89, -0.60] | 4.05% [3.83, 4.29] |
| SuperBPE A · 70% Romanian · standard | -0.15% [-0.53, 0.22] | 5.10% [4.73, 5.47] | -0.15% [-0.53, 0.22] | 5.37% [4.96, 5.79] |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 0.017% [0.002, 0.035] | 0.017% [0.002, 0.037] | 0.017% [0.002, 0.035] | 0.017% [0.002, 0.037] |
| SuperBPE B · 65% Romanian · digits + hyphens | 0.017% [0.002, 0.035] | 0.017% [0.002, 0.037] | 0.017% [0.002, 0.035] | 0.017% [0.002, 0.037] |
| SuperBPE A · 65% Romanian · standard | 0.53% [0.18, 0.89] | 0.98% [0.61, 1.35] | 0.54% [0.18, 0.90] | 0.99% [0.62, 1.37] |
| SuperBPE B · 70% Romanian · standard | 1.10% [0.79, 1.42] | 5.57% [5.25, 5.89] | 1.11% [0.80, 1.44] | 5.90% [5.54, 6.26] |
| SuperBPE C · 70% Romanian · digits + hyphens | 1.69% [1.47, 1.91] | 5.39% [5.17, 5.61] | 1.72% [1.50, 1.94] | 5.69% [5.45, 5.94] |
| SuperBPE B · 65% Romanian · standard | 1.80% [1.53, 2.08] | 1.85% [1.57, 2.14] | 1.83% [1.56, 2.12] | 1.89% [1.60, 2.19] |
| SuperBPE C · 65% Romanian · digits + hyphens | 2.28% [2.08, 2.48] | 1.88% [1.69, 2.06] | 2.33% [2.13, 2.54] | 1.91% [1.72, 2.11] |
| SuperBPE C · 70% Romanian · standard | 3.51% [3.19, 3.82] | 6.95% [6.64, 7.27] | 3.63% [3.29, 3.97] | 7.47% [7.11, 7.84] |
| SuperBPE C · 65% Romanian · standard | 3.99% [3.69, 4.30] | 3.64% [3.33, 3.95] | 4.16% [3.83, 4.49] | 3.78% [3.44, 4.12] |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 18.25% [17.71, 18.79] | 26.64% [26.09, 27.19] | 22.33% [21.51, 23.14] | 36.32% [35.30, 37.34] |
| BPE 96k · 70% Romanian · digits + hyphens | 18.55% [18.16, 18.95] | 16.25% [15.87, 16.62] | 22.78% [22.19, 23.38] | 19.40% [18.87, 19.93] |
| BPE 96k · 65% Romanian · digits + hyphens | 18.71% [18.32, 19.10] | 14.93% [14.52, 15.33] | 23.01% [22.43, 23.61] | 17.56% [16.99, 18.11] |
| BPE 128k · 70% Romanian · standard | 18.74% [18.28, 19.20] | 15.73% [15.29, 16.18] | 23.06% [22.36, 23.76] | 18.67% [18.05, 19.30] |
| Pilot BPE 96k · Wikipedia · digits | 18.93% [18.38, 19.46] | 26.53% [25.98, 27.07] | 23.35% [22.53, 24.16] | 36.12% [35.10, 37.13] |
| Neurograf 80k · Romanian normalization | 19.07% [18.66, 19.49] | 32.29% [31.88, 32.71] | 23.57% [22.93, 24.21] | 47.70% [46.80, 48.60] |
| Neurograf 80k · original | 19.07% [18.66, 19.49] | 32.30% [31.88, 32.71] | 23.57% [22.94, 24.21] | 47.70% [46.81, 48.61] |
| BPE 96k · 70% Romanian · digits | 19.21% [18.82, 19.61] | 16.27% [15.90, 16.64] | 23.78% [23.18, 24.40] | 19.43% [18.91, 19.96] |
| Early BPE 128k · 70% Romanian · standard | 19.27% [18.82, 19.72] | 17.79% [17.38, 18.19] | 23.87% [23.18, 24.56] | 21.64% [21.04, 22.23] |
| BPE 96k · 65% Romanian · digits | 19.38% [19.00, 19.77] | 14.97% [14.56, 15.37] | 24.04% [23.45, 24.65] | 17.61% [17.04, 18.17] |
| Pilot BPE 96k · Wikipedia · hyphens | 19.40% [18.85, 19.93] | 27.55% [27.03, 28.05] | 24.06% [23.23, 24.89] | 38.02% [37.05, 38.98] |
| BPE 128k · 47.5% Romanian · standard | 19.47% [19.02, 19.91] | 13.88% [13.37, 14.38] | 24.17% [23.49, 24.86] | 16.11% [15.43, 16.80] |
| BPE 96k · 70% Romanian · hyphens | 19.67% [19.24, 20.08] | 17.53% [17.14, 17.92] | 24.48% [23.83, 25.13] | 21.25% [20.68, 21.83] |
| BPE 96k · 65% Romanian · hyphens | 19.82% [19.40, 20.23] | 16.27% [15.86, 16.69] | 24.72% [24.07, 25.36] | 19.44% [18.85, 20.04] |
| Early BPE 128k · 47.5% Romanian · standard | 20.03% [19.60, 20.47] | 14.55% [14.07, 15.02] | 25.05% [24.38, 25.74] | 17.02% [16.37, 17.68] |
| Pilot BPE 96k · Wikipedia · standard | 20.08% [19.54, 20.60] | 27.49% [26.98, 28.00] | 25.12% [24.29, 25.95] | 37.92% [36.95, 38.88] |
| BPE 96k (released) · 70% Romanian · standard | 20.34% [19.92, 20.75] | 17.54% [17.16, 17.93] | 25.53% [24.87, 26.19] | 21.27% [20.71, 21.85] |
| BPE 96k · 65% Romanian · standard | 20.49% [20.08, 20.91] | 16.29% [15.87, 16.71] | 25.77% [25.12, 26.43] | 19.46% [18.87, 20.07] |
| Early BPE 96k · 70% Romanian · standard | 20.83% [20.41, 21.25] | 19.88% [19.49, 20.27] | 26.30% [25.65, 26.98] | 24.82% [24.21, 25.43] |
| BPE 96k · 47.5% Romanian · standard | 21.27% [20.87, 21.68] | 15.12% [14.67, 15.57] | 27.01% [26.37, 27.68] | 17.82% [17.19, 18.45] |
| Early BPE 96k · 47.5% Romanian · standard | 21.72% [21.33, 22.12] | 15.88% [15.45, 16.31] | 27.74% [27.11, 28.40] | 18.87% [18.27, 19.48] |
| Lab BPE 64,512 · 5% stripped copies | 21.79% [21.26, 22.33] | 30.92% [30.35, 31.49] | 27.85% [26.99, 28.75] | 44.76% [43.58, 45.96] |
| BPE 64k · 70% Romanian · standard | 23.10% [22.73, 23.47] | 20.80% [20.44, 21.16] | 30.03% [29.41, 30.66] | 26.26% [25.69, 26.84] |
| Early BPE 64k · 70% Romanian · standard | 23.50% [23.13, 23.87] | 23.32% [22.95, 23.70] | 30.71% [30.09, 31.36] | 30.42% [29.79, 31.05] |
| BPE 64k · 47.5% Romanian · standard | 24.27% [23.91, 24.63] | 17.53% [17.15, 17.91] | 32.05% [31.43, 32.69] | 21.26% [20.70, 21.82] |
| Early BPE 64k · 47.5% Romanian · standard | 24.67% [24.30, 25.02] | 18.24% [17.86, 18.61] | 32.74% [32.10, 33.37] | 22.31% [21.74, 22.87] |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 26.89% [26.42, 27.36] | 39.82% [39.32, 40.30] | 36.78% [35.92, 37.66] | 66.16% [64.79, 67.50] |
| Lab BPE 32,768 · full Wikipedia refit | 27.09% [26.59, 27.59] | 38.24% [37.72, 38.75] | 37.16% [36.23, 38.11] | 61.93% [60.56, 63.28] |
| RAI Lab 300M · released BPE 32,768 | 27.09% [26.59, 27.59] | 38.24% [37.72, 38.75] | 37.16% [36.23, 38.11] | 61.93% [60.56, 63.28] |
| Lab BPE 32,768 · no augmentation | 27.14% [26.64, 27.64] | 38.36% [37.83, 38.88] | 37.25% [36.32, 38.21] | 62.22% [60.85, 63.60] |
| Lab BPE 32,768 · 5% stripped copies | 27.26% [26.76, 27.76] | 38.36% [37.83, 38.88] | 37.47% [36.53, 38.42] | 62.22% [60.84, 63.60] |
| Pilot BPE 32k · Wikipedia · digits | 27.35% [26.89, 27.81] | 39.74% [39.24, 40.22] | 37.64% [36.78, 38.52] | 65.95% [64.59, 67.29] |
| Pilot BPE 32k · Wikipedia · hyphens | 27.65% [27.22, 28.09] | 40.38% [39.92, 40.83] | 38.22% [37.39, 39.06] | 67.72% [66.45, 69.00] |
| Pilot BPE 32k · Wikipedia · standard | 28.10% [27.67, 28.53] | 40.37% [39.91, 40.82] | 39.07% [38.26, 39.91] | 67.70% [66.43, 68.98] |
| Lab Unigram 32,768 · 5% stripped copies | 29.23% [28.66, 29.80] | 44.24% [43.68, 44.78] | 41.31% [40.17, 42.45] | 79.34% [77.56, 81.11] |
| Salamandra 2B | 32.49% [32.08, 32.90] | 20.39% [19.93, 20.84] | 48.14% [47.24, 49.04] | 25.61% [24.88, 26.33] |
| Amazon Ergo | 39.70% [39.27, 40.13] | 13.41% [12.84, 13.98] | 65.85% [64.67, 67.04] | 15.49% [14.74, 16.25] |
| EuroLLM 9B | 40.59% [40.16, 41.02] | 18.36% [17.92, 18.79] | 68.33% [67.10, 69.56] | 22.49% [21.83, 23.14] |
| RoGemma 2 9B · OpenLLM-Ro | 41.47% [41.01, 41.93] | 12.97% [12.39, 13.55] | 70.86% [69.52, 72.21] | 14.91% [14.15, 15.68] |
| Gemma 3 4B | 42.34% [41.89, 42.79] | 13.20% [12.61, 13.78] | 73.44% [72.09, 74.79] | 15.21% [14.43, 15.98] |
| Gemma 4 31B IT | 42.34% [41.89, 42.79] | 13.20% [12.61, 13.78] | 73.44% [72.09, 74.79] | 15.21% [14.43, 15.98] |
| Qwen4 35B A3B · compat | 43.26% [42.84, 43.68] | 14.34% [13.81, 14.87] | 76.25% [74.93, 77.57] | 16.74% [16.02, 17.46] |
| OpenAI o200k_base | 43.79% [43.31, 44.25] | 12.23% [11.71, 12.75] | 77.90% [76.41, 79.39] | 13.94% [13.26, 14.62] |
| Mistral Nemo · Tekken | 44.91% [44.46, 45.36] | 15.30% [14.80, 15.79] | 81.54% [80.06, 83.01] | 18.06% [17.37, 18.75] |
| NemoChonk Nano 95B A7B Preview | 45.69% [45.22, 46.16] | 14.47% [14.00, 14.94] | 84.13% [82.53, 85.75] | 16.92% [16.27, 17.57] |
| Inkling 2 Mini | 45.73% [45.30, 46.17] | 19.47% [19.06, 19.88] | 84.28% [82.80, 85.78] | 24.18% [23.55, 24.81] |
| GLM 5.4 | 47.47% [47.02, 47.92] | 13.22% [12.71, 13.72] | 90.37% [88.75, 92.02] | 15.23% [14.56, 15.91] |
| DeepSeek V4.1 Flash | 51.05% [50.57, 51.52] | 12.78% [12.28, 13.28] | 104.27% [102.29, 106.26] | 14.65% [14.00, 15.31] |
| Llama 3 8B | 51.47% [51.01, 51.93] | 13.15% [12.64, 13.65] | 106.07% [104.12, 108.04] | 15.14% [14.47, 15.81] |
| RoLlama 3.1 8B · OpenLLM-Ro | 51.47% [51.01, 51.93] | 13.15% [12.64, 13.65] | 106.07% [104.12, 108.04] | 15.14% [14.47, 15.81] |
| Qwen 2.5 7B | 52.07% [51.63, 52.50] | 14.62% [14.11, 15.14] | 108.63% [106.75, 110.52] | 17.13% [16.43, 17.83] |
| Qwen 3 8B | 52.07% [51.63, 52.50] | 14.62% [14.11, 15.14] | 108.63% [106.75, 110.52] | 17.13% [16.43, 17.83] |
| Kimi K3.1 Pro | 52.19% [51.72, 52.65] | 13.08% [12.59, 13.58] | 109.18% [107.14, 111.21] | 15.05% [14.40, 15.72] |

## WMT16 news

1,999 pairs from 93 articles. The Romanian side has 264,377 characters and the English side has 246,591 (+7.21% for Romanian). Ordered by Romanian count.

| Configuration | RO positions | EN positions | RO mean | EN mean | RO vs EN [95%] | Per char | Changed RO / EN | Failed RO / EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 40,132 | 41,354 | 20.076 | 20.687 | -2.95% [-3.97, -1.89] | -9.48% | 0 / 0 | 0 / 0 |
| SuperBPE+ X adaptive | 40,225 | 41,450 | 20.123 | 20.735 | -2.96% [-3.96, -1.88] | -9.48% | 0 / 0 | 0 / 0 |
| SuperBPE+ X parallel | 40,225 | 41,450 | 20.123 | 20.735 | -2.96% [-3.96, -1.88] | -9.48% | 0 / 0 | 0 / 0 |
| SuperBPE+ X | 40,468 | 41,830 | 20.244 | 20.925 | -3.26% [-4.31, -2.15] | -9.76% | 0 / 0 | 0 / 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 43,124 | 46,317 | 21.573 | 23.170 | -6.89% [-7.96, -5.81] | -13.16% | 0 / 0 | 0 / 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 43,264 | 44,496 | 21.643 | 22.259 | -2.77% [-3.85, -1.67] | -9.31% | 0 / 0 | 0 / 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 43,731 | 46,712 | 21.876 | 23.368 | -6.38% [-7.42, -5.30] | -12.68% | 0 / 0 | 0 / 0 |
| SuperBPE A · 70% Romanian · standard | 43,919 | 47,125 | 21.970 | 23.574 | -6.80% [-7.87, -5.71] | -13.07% | 0 / 0 | 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 43,938 | 44,980 | 21.980 | 22.501 | -2.32% [-3.39, -1.21] | -8.89% | 0 / 0 | 0 / 0 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 43,938 | 44,980 | 21.980 | 22.501 | -2.32% [-3.39, -1.21] | -8.89% | 0 / 0 | 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 43,938 | 44,980 | 21.980 | 22.501 | -2.32% [-3.39, -1.21] | -8.89% | 0 / 0 | 0 / 0 |
| SuperBPE A · 65% Romanian · standard | 44,078 | 45,273 | 22.050 | 22.648 | -2.64% [-3.73, -1.54] | -9.19% | 0 / 0 | 0 / 0 |
| SuperBPE B · 70% Romanian · standard | 44,602 | 47,515 | 22.312 | 23.769 | -6.13% [-7.16, -5.05] | -12.45% | 0 / 0 | 0 / 0 |
| SuperBPE B · 65% Romanian · standard | 44,748 | 45,765 | 22.385 | 22.894 | -2.22% [-3.25, -1.14] | -8.80% | 0 / 0 | 0 / 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 44,927 | 47,518 | 22.475 | 23.771 | -5.45% [-6.46, -4.38] | -11.81% | 0 / 0 | 0 / 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 45,136 | 45,892 | 22.579 | 22.957 | -1.65% [-2.66, -0.54] | -8.26% | 0 / 0 | 0 / 0 |
| SuperBPE C · 70% Romanian · standard | 45,789 | 48,302 | 22.906 | 24.163 | -5.20% [-6.19, -4.14] | -11.58% | 0 / 0 | 0 / 0 |
| SuperBPE C · 65% Romanian · standard | 45,979 | 46,708 | 23.001 | 23.366 | -1.56% [-2.55, -0.49] | -8.18% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 54,055 | 52,987 | 27.041 | 26.507 | +2.02% [0.71, 3.43] | -4.85% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 54,071 | 53,697 | 27.049 | 26.862 | +0.70% [-0.59, 2.08] | -6.08% | 0 / 0 | 0 / 0 |
| BPE 128k · 70% Romanian · standard | 54,490 | 53,465 | 27.259 | 26.746 | +1.92% [0.63, 3.30] | -4.94% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · digits | 54,587 | 53,006 | 27.307 | 26.516 | +2.98% [1.69, 4.39] | -3.95% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits | 54,603 | 53,713 | 27.315 | 26.870 | +1.66% [0.38, 3.03] | -5.18% | 0 / 0 | 0 / 0 |
| Neurograf 80k · Romanian normalization | 54,625 | 64,570 | 27.326 | 32.301 | -15.40% [-16.51, -14.28] | -21.09% | 0 / 0 | 0 / 0 |
| Neurograf 80k · original | 54,625 | 64,570 | 27.326 | 32.301 | -15.40% [-16.51, -14.28] | -21.09% | 0 / 0 | 0 / 0 |
| Early BPE 128k · 70% Romanian · standard | 54,762 | 54,650 | 27.395 | 27.339 | +0.20% [-1.09, 1.61] | -6.54% | 0 / 0 | 0 / 0 |
| BPE 128k · 47.5% Romanian · standard | 54,803 | 52,482 | 27.415 | 26.254 | +4.42% [3.05, 5.88] | -2.60% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · hyphens | 54,869 | 53,788 | 27.448 | 26.907 | +2.01% [0.72, 3.41] | -4.85% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · hyphens | 54,891 | 54,510 | 27.459 | 27.269 | +0.70% [-0.57, 2.07] | -6.08% | 0 / 0 | 0 / 0 |
| Early BPE 128k · 47.5% Romanian · standard | 55,225 | 52,811 | 27.626 | 26.419 | +4.57% [3.19, 6.06] | -2.46% | 0 / 0 | 0 / 0 |
| BPE 96k · 65% Romanian · standard | 55,401 | 53,815 | 27.714 | 26.921 | +2.95% [1.65, 4.35] | -3.98% | 0 / 0 | 0 / 0 |
| BPE 96k (released) · 70% Romanian · standard | 55,420 | 54,529 | 27.724 | 27.278 | +1.63% [0.38, 2.99] | -5.20% | 0 / 0 | 0 / 0 |
| Early BPE 96k · 70% Romanian · standard | 55,770 | 55,988 | 27.899 | 28.008 | -0.39% [-1.67, 0.97] | -7.09% | 0 / 0 | 0 / 0 |
| BPE 96k · 47.5% Romanian · standard | 55,987 | 53,304 | 28.008 | 26.665 | +5.03% [3.65, 6.51] | -2.03% | 0 / 0 | 0 / 0 |
| Early BPE 96k · 47.5% Romanian · standard | 56,292 | 53,534 | 28.160 | 26.780 | +5.15% [3.75, 6.67] | -1.92% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 56,352 | 60,260 | 28.190 | 30.145 | -6.49% [-7.70, -5.23] | -12.78% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits | 56,830 | 60,190 | 28.429 | 30.110 | -5.58% [-6.75, -4.35] | -11.93% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 57,148 | 61,000 | 28.588 | 30.515 | -6.31% [-7.52, -5.05] | -12.62% | 0 / 0 | 0 / 0 |
| BPE 64k · 70% Romanian · standard | 57,264 | 56,582 | 28.646 | 28.305 | +1.21% [-0.08, 2.56] | -5.60% | 0 / 0 | 0 / 0 |
| Early BPE 64k · 70% Romanian · standard | 57,620 | 58,347 | 28.824 | 29.188 | -1.25% [-2.56, 0.09] | -7.89% | 0 / 0 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · standard | 57,656 | 60,973 | 28.842 | 30.502 | -5.44% [-6.62, -4.20] | -11.80% | 0 / 0 | 0 / 0 |
| BPE 64k · 47.5% Romanian · standard | 57,970 | 54,683 | 29.000 | 27.355 | +6.01% [4.63, 7.50] | -1.12% | 0 / 0 | 0 / 0 |
| Lab BPE 64,512 · 5% stripped copies | 58,306 | 63,914 | 29.168 | 31.973 | -8.77% [-9.74, -7.71] | -14.91% | 0 / 0 | 0 / 0 |
| Early BPE 64k · 47.5% Romanian · standard | 58,391 | 55,123 | 29.210 | 27.575 | +5.93% [4.54, 7.40] | -1.20% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · full Wikipedia refit | 62,339 | 71,222 | 31.185 | 35.629 | -12.47% [-13.43, -11.45] | -18.36% | 0 / 0 | 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 62,339 | 71,222 | 31.185 | 35.629 | -12.47% [-13.43, -11.45] | -18.36% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · 5% stripped copies | 62,646 | 71,564 | 31.339 | 35.800 | -12.46% [-13.44, -11.40] | -18.35% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 62,818 | 73,307 | 31.425 | 36.672 | -14.31% [-15.47, -13.10] | -20.07% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · no augmentation | 63,009 | 71,614 | 31.520 | 35.825 | -12.02% [-13.04, -10.92] | -17.93% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits | 63,229 | 73,245 | 31.630 | 36.641 | -13.67% [-14.81, -12.47] | -19.48% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 63,517 | 74,013 | 31.774 | 37.025 | -14.18% [-15.36, -12.94] | -19.95% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · standard | 63,943 | 74,002 | 31.987 | 37.020 | -13.59% [-14.76, -12.37] | -19.41% | 0 / 0 | 0 / 0 |
| Lab Unigram 32,768 · 5% stripped copies | 64,263 | 79,305 | 32.148 | 39.672 | -18.97% [-19.94, -17.91] | -24.42% | 1 / 1 | 1 / 1 |
| Salamandra 2B | 65,040 | 56,385 | 32.536 | 28.207 | +15.35% [13.91, 16.94] | +7.59% | 0 / 0 | 0 / 0 |
| Amazon Ergo | 72,678 | 52,829 | 36.357 | 26.428 | +37.57% [35.25, 40.04] | +28.32% | 0 / 0 | 0 / 0 |
| EuroLLM 9B | 74,174 | 55,669 | 37.106 | 27.848 | +33.24% [31.13, 35.43] | +24.28% | 0 / 0 | 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 74,561 | 52,615 | 37.299 | 26.321 | +41.71% [38.96, 44.64] | +32.18% | 0 / 0 | 0 / 0 |
| Gemma 3 4B | 75,584 | 52,778 | 37.811 | 26.402 | +43.21% [40.46, 46.13] | +33.58% | 0 / 0 | 0 / 0 |
| Gemma 4 31B IT | 75,584 | 52,778 | 37.811 | 26.402 | +43.21% [40.46, 46.13] | +33.58% | 0 / 0 | 0 / 0 |
| Qwen4 35B A3B · compat | 76,274 | 52,883 | 38.156 | 26.455 | +44.23% [41.30, 47.29] | +34.53% | 0 / 0 | 0 / 0 |
| OpenAI o200k_base | 76,693 | 51,681 | 38.366 | 25.853 | +48.40% [44.86, 52.06] | +38.41% | 0 / 0 | 0 / 0 |
| Mistral Nemo · Tekken | 79,413 | 53,615 | 39.726 | 26.821 | +48.12% [45.24, 51.17] | +38.15% | 0 / 0 | 0 / 0 |
| NemoChonk Nano 95B A7B Preview | 79,959 | 53,106 | 39.999 | 26.566 | +50.56% [47.08, 54.12] | +40.44% | 0 / 0 | 0 / 0 |
| Inkling 2 Mini | 81,021 | 56,706 | 40.531 | 28.367 | +42.88% [40.15, 45.73] | +33.27% | 0 / 0 | 0 / 0 |
| GLM 5.4 | 82,671 | 52,263 | 41.356 | 26.145 | +58.18% [54.64, 61.87] | +47.54% | 0 / 0 | 0 / 0 |
| DeepSeek V4.1 Flash | 88,136 | 52,299 | 44.090 | 26.163 | +68.52% [64.16, 73.02] | +57.19% | 0 / 0 | 0 / 0 |
| Llama 3 8B | 88,663 | 52,267 | 44.354 | 26.147 | +69.63% [65.00, 74.35] | +58.22% | 0 / 0 | 0 / 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 88,663 | 52,267 | 44.354 | 26.147 | +69.63% [65.00, 74.35] | +58.22% | 0 / 0 | 0 / 0 |
| Qwen 2.5 7B | 89,816 | 53,121 | 44.930 | 26.574 | +69.08% [64.60, 73.63] | +57.70% | 0 / 0 | 0 / 0 |
| Qwen 3 8B | 89,816 | 53,121 | 44.930 | 26.574 | +69.08% [64.60, 73.63] | +57.70% | 0 / 0 | 0 / 0 |
| Kimi K3.1 Pro | 90,272 | 52,199 | 45.159 | 26.113 | +72.94% [68.29, 77.69] | +61.30% | 0 / 0 | 0 / 0 |

### WMT16 news compression and fertility

43,352 Romanian words and 42,055 English words.

| Configuration | RO chars/position ↑ | EN chars/position ↑ | RO positions/word ↓ | EN positions/word ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 6.588 | 5.963 | 0.926 | 0.983 |
| SuperBPE+ X adaptive | 6.572 | 5.949 | 0.928 | 0.986 |
| SuperBPE+ X parallel | 6.572 | 5.949 | 0.928 | 0.986 |
| SuperBPE+ X | 6.533 | 5.895 | 0.933 | 0.995 |
| SuperBPE A · 70% Romanian · digits + hyphens | 6.131 | 5.324 | 0.995 | 1.101 |
| SuperBPE A · 65% Romanian · digits + hyphens | 6.111 | 5.542 | 0.998 | 1.058 |
| SuperBPE B · 70% Romanian · digits + hyphens | 6.046 | 5.279 | 1.009 | 1.111 |
| SuperBPE A · 70% Romanian · standard | 6.020 | 5.233 | 1.013 | 1.121 |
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

### X savings against SuperBPE B Unicode on WMT16 news

| Candidate | Fewer RO positions | Fewer EN positions | More RO text | More EN text |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X | 7.90% [7.57, 8.24] | 7.00% [6.66, 7.36] | 8.57% [8.19, 8.97] | 7.53% [7.14, 7.94] |
| SuperBPE+ X learned | 8.66% [8.32, 9.01] | 8.06% [7.72, 8.42] | 9.48% [9.07, 9.90] | 8.77% [8.36, 9.19] |
| SuperBPE+ X adaptive | 8.45% [8.11, 8.79] | 7.85% [7.51, 8.20] | 9.23% [8.83, 9.64] | 8.52% [8.11, 8.94] |
| SuperBPE+ X parallel | 8.45% [8.11, 8.79] | 7.85% [7.51, 8.20] | 9.23% [8.83, 9.64] | 8.52% [8.11, 8.94] |

### SuperBPE B Unicode savings on WMT16 news

| Reference | Fewer RO positions | Fewer EN positions | More RO text | More EN text |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | -9.48% [-9.90, -9.07] | -8.77% [-9.19, -8.36] | -8.66% [-9.01, -8.32] | -8.06% [-8.42, -7.72] |
| SuperBPE+ X adaptive | -9.23% [-9.64, -8.83] | -8.52% [-8.94, -8.11] | -8.45% [-8.79, -8.11] | -7.85% [-8.20, -7.51] |
| SuperBPE+ X parallel | -9.23% [-9.64, -8.83] | -8.52% [-8.94, -8.11] | -8.45% [-8.79, -8.11] | -7.85% [-8.20, -7.51] |
| SuperBPE+ X | -8.57% [-8.97, -8.19] | -7.53% [-7.94, -7.14] | -7.90% [-8.24, -7.57] | -7.00% [-7.36, -6.66] |
| SuperBPE A · 70% Romanian · digits + hyphens | -1.89% [-2.26, -1.51] | 2.89% [2.58, 3.22] | -1.85% [-2.21, -1.49] | 2.97% [2.64, 3.33] |
| SuperBPE A · 65% Romanian · digits + hyphens | -1.56% [-1.84, -1.28] | -1.09% [-1.41, -0.75] | -1.53% [-1.81, -1.26] | -1.08% [-1.39, -0.75] |
| SuperBPE B · 70% Romanian · digits + hyphens | -0.47% [-0.66, -0.28] | 3.71% [3.44, 4.00] | -0.47% [-0.65, -0.28] | 3.85% [3.56, 4.16] |
| SuperBPE A · 70% Romanian · standard | -0.043% [-0.65, 0.68] | 4.55% [4.03, 5.18] | -0.043% [-0.65, 0.68] | 4.77% [4.20, 5.47] |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | Tie | Tie | Tie | Tie |
| SuperBPE B · 65% Romanian · digits + hyphens | Tie | Tie | Tie | Tie |
| SuperBPE A · 65% Romanian · standard | 0.32% [-0.28, 1.04] | 0.65% [0.040, 1.37] | 0.32% [-0.27, 1.05] | 0.65% [0.040, 1.39] |
| SuperBPE B · 70% Romanian · standard | 1.49% [0.97, 2.13] | 5.34% [4.85, 5.92] | 1.51% [0.98, 2.18] | 5.64% [5.09, 6.30] |
| SuperBPE B · 65% Romanian · standard | 1.81% [1.36, 2.36] | 1.72% [1.29, 2.23] | 1.84% [1.38, 2.42] | 1.75% [1.31, 2.28] |
| SuperBPE C · 70% Romanian · digits + hyphens | 2.20% [1.93, 2.47] | 5.34% [5.04, 5.65] | 2.25% [1.97, 2.53] | 5.64% [5.30, 5.99] |
| SuperBPE C · 65% Romanian · digits + hyphens | 2.65% [2.44, 2.89] | 1.99% [1.77, 2.21] | 2.73% [2.50, 2.97] | 2.03% [1.80, 2.26] |
| SuperBPE C · 70% Romanian · standard | 4.04% [3.56, 4.63] | 6.88% [6.49, 7.33] | 4.21% [3.69, 4.86] | 7.39% [6.94, 7.91] |
| SuperBPE C · 65% Romanian · standard | 4.44% [3.97, 5.02] | 3.70% [3.30, 4.18] | 4.65% [4.14, 5.28] | 3.84% [3.41, 4.37] |
| BPE 96k · 65% Romanian · digits + hyphens | 18.72% [18.25, 19.19] | 15.11% [14.42, 15.82] | 23.03% [22.33, 23.75] | 17.80% [16.85, 18.80] |
| BPE 96k · 70% Romanian · digits + hyphens | 18.74% [18.29, 19.21] | 16.23% [15.62, 16.87] | 23.06% [22.38, 23.77] | 19.38% [18.51, 20.30] |
| BPE 128k · 70% Romanian · standard | 19.37% [18.78, 19.97] | 15.87% [15.25, 16.51] | 24.02% [23.12, 24.95] | 18.86% [17.99, 19.78] |
| BPE 96k · 65% Romanian · digits | 19.51% [19.03, 20.00] | 15.14% [14.44, 15.86] | 24.24% [23.51, 25.00] | 17.84% [16.88, 18.85] |
| BPE 96k · 70% Romanian · digits | 19.53% [19.05, 20.03] | 16.26% [15.63, 16.91] | 24.27% [23.53, 25.04] | 19.42% [18.53, 20.35] |
| Neurograf 80k · Romanian normalization | 19.56% [19.07, 20.05] | 30.34% [29.63, 31.04] | 24.32% [23.56, 25.08] | 43.55% [42.11, 45.01] |
| Neurograf 80k · original | 19.56% [19.07, 20.05] | 30.34% [29.63, 31.04] | 24.32% [23.56, 25.08] | 43.55% [42.11, 45.01] |
| Early BPE 128k · 70% Romanian · standard | 19.77% [19.16, 20.40] | 17.69% [17.14, 18.26] | 24.63% [23.69, 25.63] | 21.50% [20.69, 22.34] |
| BPE 128k · 47.5% Romanian · standard | 19.83% [19.25, 20.42] | 14.29% [13.54, 15.06] | 24.73% [23.83, 25.67] | 16.68% [15.66, 17.72] |
| BPE 96k · 65% Romanian · hyphens | 19.92% [19.41, 20.47] | 16.38% [15.78, 16.99] | 24.88% [24.09, 25.74] | 19.58% [18.74, 20.46] |
| BPE 96k · 70% Romanian · hyphens | 19.95% [19.44, 20.51] | 17.48% [16.95, 18.03] | 24.93% [24.13, 25.80] | 21.19% [20.40, 22.00] |
| Early BPE 128k · 47.5% Romanian · standard | 20.44% [19.88, 21.02] | 14.83% [14.11, 15.55] | 25.69% [24.82, 26.61] | 17.41% [16.43, 18.42] |
| BPE 96k · 65% Romanian · standard | 20.69% [20.18, 21.23] | 16.42% [15.82, 17.03] | 26.09% [25.28, 26.96] | 19.64% [18.80, 20.52] |
| BPE 96k (released) · 70% Romanian · standard | 20.72% [20.19, 21.28] | 17.51% [16.98, 18.06] | 26.13% [25.30, 27.03] | 21.23% [20.45, 22.04] |
| Early BPE 96k · 70% Romanian · standard | 21.22% [20.68, 21.79] | 19.66% [19.12, 20.20] | 26.93% [26.06, 27.86] | 24.47% [23.64, 25.31] |
| BPE 96k · 47.5% Romanian · standard | 21.52% [21.00, 22.06] | 15.62% [14.96, 16.28] | 27.42% [26.58, 28.30] | 18.51% [17.59, 19.44] |
| Early BPE 96k · 47.5% Romanian · standard | 21.95% [21.41, 22.53] | 15.98% [15.30, 16.65] | 28.12% [27.24, 29.08] | 19.02% [18.06, 19.98] |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 22.03% [21.07, 23.06] | 25.36% [24.52, 26.16] | 28.25% [26.70, 29.97] | 33.97% [32.49, 35.42] |
| Pilot BPE 96k · Wikipedia · digits | 22.69% [21.76, 23.67] | 25.27% [24.43, 26.07] | 29.34% [27.82, 31.00] | 33.82% [32.33, 35.27] |
| Pilot BPE 96k · Wikipedia · hyphens | 23.12% [22.18, 24.12] | 26.26% [25.49, 27.01] | 30.07% [28.50, 31.78] | 35.62% [34.22, 37.01] |
| BPE 64k · 70% Romanian · standard | 23.27% [22.77, 23.80] | 20.50% [20.00, 21.02] | 30.33% [29.49, 31.24] | 25.79% [25.00, 26.62] |
| Early BPE 64k · 70% Romanian · standard | 23.75% [23.20, 24.32] | 22.91% [22.40, 23.44] | 31.14% [30.21, 32.14] | 29.72% [28.87, 30.61] |
| Pilot BPE 96k · Wikipedia · standard | 23.79% [22.89, 24.75] | 26.23% [25.46, 26.99] | 31.22% [29.68, 32.90] | 35.56% [34.16, 36.96] |
| BPE 64k · 47.5% Romanian · standard | 24.21% [23.69, 24.77] | 17.74% [17.19, 18.30] | 31.94% [31.05, 32.93] | 21.57% [20.76, 22.39] |
| Lab BPE 64,512 · 5% stripped copies | 24.64% [23.88, 25.44] | 29.62% [28.77, 30.46] | 32.70% [31.38, 34.13] | 42.09% [40.39, 43.80] |
| Early BPE 64k · 47.5% Romanian · standard | 24.75% [24.21, 25.33] | 18.40% [17.82, 18.97] | 32.89% [31.95, 33.92] | 22.55% [21.69, 23.41] |
| Lab BPE 32,768 · full Wikipedia refit | 29.52% [28.79, 30.30] | 36.85% [36.07, 37.62] | 41.88% [40.42, 43.48] | 58.34% [56.41, 60.30] |
| RAI Lab 300M · released BPE 32,768 | 29.52% [28.79, 30.30] | 36.85% [36.07, 37.62] | 41.88% [40.42, 43.48] | 58.34% [56.41, 60.30] |
| Lab BPE 32,768 · 5% stripped copies | 29.86% [29.14, 30.64] | 37.15% [36.35, 37.94] | 42.58% [41.12, 44.17] | 59.10% [57.12, 61.13] |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 30.06% [29.19, 30.97] | 38.64% [37.81, 39.45] | 42.97% [41.22, 44.87] | 62.98% [60.79, 65.14] |
| Lab BPE 32,768 · no augmentation | 30.27% [29.44, 31.14] | 37.19% [36.40, 37.97] | 43.40% [41.71, 45.23] | 59.21% [57.23, 61.22] |
| Pilot BPE 32k · Wikipedia · digits | 30.51% [29.68, 31.39] | 38.59% [37.74, 39.40] | 43.91% [42.21, 45.74] | 62.84% [60.63, 65.02] |
| Pilot BPE 32k · Wikipedia · hyphens | 30.82% [29.96, 31.73] | 39.23% [38.43, 39.99] | 44.56% [42.78, 46.47] | 64.55% [62.42, 66.63] |
| Pilot BPE 32k · Wikipedia · standard | 31.29% [30.45, 32.16] | 39.22% [38.42, 39.98] | 45.53% [43.79, 47.41] | 64.52% [62.39, 66.62] |
| Lab Unigram 32,768 · 5% stripped copies | 31.63% [30.73, 32.57] | 43.28% [42.45, 44.07] | 46.26% [44.35, 48.29] | 76.31% [73.77, 78.80] |
| Salamandra 2B | 32.44% [31.82, 33.12] | 20.23% [19.56, 20.88] | 48.03% [46.67, 49.52] | 25.36% [24.31, 26.40] |
| Amazon Ergo | 39.54% [38.79, 40.30] | 14.86% [13.92, 15.78] | 65.41% [63.38, 67.50] | 17.45% [16.17, 18.74] |
| EuroLLM 9B | 40.76% [39.97, 41.53] | 19.20% [18.57, 19.83] | 68.82% [66.58, 71.04] | 23.76% [22.80, 24.74] |
| RoGemma 2 9B · OpenLLM-Ro | 41.07% [40.16, 41.95] | 14.51% [13.54, 15.47] | 69.70% [67.11, 72.27] | 16.97% [15.66, 18.30] |
| Gemma 3 4B | 41.87% [40.99, 42.72] | 14.78% [13.82, 15.72] | 72.02% [69.46, 74.59] | 17.34% [16.03, 18.65] |
| Gemma 4 31B IT | 41.87% [40.99, 42.72] | 14.78% [13.82, 15.72] | 72.02% [69.46, 74.59] | 17.34% [16.03, 18.65] |
| Qwen4 35B A3B · compat | 42.39% [41.52, 43.24] | 14.94% [13.96, 15.91] | 73.59% [70.99, 76.17] | 17.57% [16.23, 18.91] |
| OpenAI o200k_base | 42.71% [41.76, 43.61] | 12.97% [11.78, 14.12] | 74.55% [71.72, 77.34] | 14.90% [13.36, 16.44] |
| Mistral Nemo · Tekken | 44.67% [43.78, 45.50] | 16.11% [15.24, 16.96] | 80.74% [77.89, 83.47] | 19.20% [17.98, 20.42] |
| NemoChonk Nano 95B A7B Preview | 45.05% [44.09, 45.95] | 15.30% [14.37, 16.24] | 81.98% [78.84, 85.00] | 18.07% [16.79, 19.39] |
| Inkling 2 Mini | 45.77% [45.01, 46.50] | 20.68% [19.91, 21.46] | 84.40% [81.86, 86.93] | 26.07% [24.86, 27.33] |
| GLM 5.4 | 46.85% [45.99, 47.69] | 13.94% [12.80, 15.05] | 88.15% [85.15, 91.19] | 16.19% [14.68, 17.72] |
| DeepSeek V4.1 Flash | 50.15% [49.18, 51.05] | 13.99% [12.90, 15.06] | 100.59% [96.78, 104.29] | 16.27% [14.82, 17.73] |
| Llama 3 8B | 50.44% [49.41, 51.41] | 13.94% [12.78, 15.08] | 101.79% [97.67, 105.82] | 16.20% [14.65, 17.76] |
| RoLlama 3.1 8B · OpenLLM-Ro | 50.44% [49.41, 51.41] | 13.94% [12.78, 15.08] | 101.79% [97.67, 105.82] | 16.20% [14.65, 17.76] |
| Qwen 2.5 7B | 51.08% [50.09, 52.02] | 15.33% [14.28, 16.35] | 104.42% [100.35, 108.40] | 18.10% [16.66, 19.55] |
| Qwen 3 8B | 51.08% [50.09, 52.02] | 15.33% [14.28, 16.35] | 104.42% [100.35, 108.40] | 18.10% [16.66, 19.55] |
| Kimi K3.1 Pro | 51.33% [50.37, 52.22] | 13.83% [12.67, 14.96] | 105.45% [101.49, 109.29] | 16.05% [14.51, 17.59] |

## Direction and whitespace controls

Each cell is a within-tokenizer gap. The FLORES splits use trimmed input. The WMT columns use the original article language recorded in the archive. WMT is counted once. The last column preserves FLORES edge whitespace on both sides. These slices are descriptive.

| Configuration | Dev · 997 | Devtest · 1,012 | RO source · 999 | EN source · 1,000 | FLORES untrimmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | +2.85% | +2.86% | -4.21% | -1.75% | +3.07% |
| SuperBPE+ X adaptive | +2.84% | +2.83% | -4.20% | -1.76% | +3.05% |
| SuperBPE+ X parallel | +2.84% | +2.83% | -4.20% | -1.76% | +3.05% |
| SuperBPE+ X | +2.39% | +2.44% | -4.28% | -2.27% | +2.63% |
| SuperBPE A · 70% Romanian · digits + hyphens | -0.80% | -1.55% | -7.92% | -5.91% | -0.99% |
| SuperBPE A · 65% Romanian · digits + hyphens | +4.25% | +3.60% | -3.83% | -1.76% | +4.12% |
| SuperBPE B · 70% Romanian · digits + hyphens | -0.33% | -0.68% | -7.71% | -5.10% | -0.32% |
| SuperBPE A · 70% Romanian · standard | -0.81% | -1.51% | -7.91% | -5.75% | -0.98% |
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

| Configuration | RO positions | EN positions | RO mean | EN mean | RO vs EN [95%] | Per char | Changed RO / EN | Failed RO / EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 43,296 | 42,006 | 21.551 | 20.909 | +3.07% [2.41, 3.75] | -8.51% | 1 / 1 | 0 / 0 |
| SuperBPE+ X adaptive | 43,391 | 42,106 | 21.598 | 20.959 | +3.05% [2.40, 3.73] | -8.53% | 1 / 1 | 0 / 0 |
| SuperBPE+ X parallel | 43,391 | 42,106 | 21.598 | 20.959 | +3.05% [2.40, 3.73] | -8.53% | 1 / 1 | 0 / 0 |
| SuperBPE+ X | 43,671 | 42,552 | 21.738 | 21.181 | +2.63% [1.99, 3.30] | -8.90% | 1 / 1 | 0 / 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 47,147 | 47,620 | 23.468 | 23.703 | -0.99% [-1.59, -0.38] | -12.12% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 47,489 | 45,610 | 23.638 | 22.703 | +4.12% [3.49, 4.77] | -7.58% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 47,708 | 47,862 | 23.747 | 23.824 | -0.32% [-0.90, 0.28] | -11.52% | 1 / 1 | 0 / 0 |
| SuperBPE A · 70% Romanian · standard | 47,994 | 48,468 | 23.889 | 24.125 | -0.98% [-1.57, -0.38] | -12.10% | 1 / 1 | 0 / 0 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 48,067 | 45,998 | 23.926 | 22.896 | +4.50% [3.88, 5.14] | -7.24% | 1 / 1 | 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 48,075 | 46,006 | 23.930 | 22.900 | +4.50% [3.88, 5.14] | -7.24% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 48,075 | 46,006 | 23.930 | 22.900 | +4.50% [3.88, 5.14] | -7.24% | 1 / 1 | 0 / 0 |
| SuperBPE A · 65% Romanian · standard | 48,325 | 46,454 | 24.054 | 23.123 | +4.03% [3.41, 4.66] | -7.66% | 1 / 1 | 0 / 0 |
| SuperBPE B · 70% Romanian · standard | 48,601 | 48,710 | 24.192 | 24.246 | -0.22% [-0.79, 0.37] | -11.43% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 48,891 | 48,616 | 24.336 | 24.199 | +0.57% [-0.04, 1.17] | -10.73% | 1 / 1 | 0 / 0 |
| SuperBPE B · 65% Romanian · standard | 48,945 | 46,866 | 24.363 | 23.328 | +4.44% [3.84, 5.07] | -7.30% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 49,185 | 46,877 | 24.482 | 23.333 | +4.92% [4.31, 5.57] | -6.86% | 1 / 1 | 0 / 0 |
| SuperBPE C · 70% Romanian · standard | 49,810 | 49,434 | 24.793 | 24.606 | +0.76% [0.17, 1.36] | -10.56% | 1 / 1 | 0 / 0 |
| SuperBPE C · 65% Romanian · standard | 50,063 | 47,735 | 24.919 | 23.761 | +4.88% [4.28, 5.51] | -6.91% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 58,778 | 62,705 | 29.257 | 31.212 | -6.26% [-6.91, -5.61] | -16.79% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 58,994 | 54,920 | 29.365 | 27.337 | +7.42% [6.75, 8.11] | -4.65% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 59,107 | 54,073 | 29.421 | 26.915 | +9.31% [8.65, 10.01] | -2.97% | 1 / 1 | 0 / 0 |
| BPE 128k · 70% Romanian · standard | 59,128 | 54,586 | 29.432 | 27.171 | +8.32% [7.66, 9.00] | -3.85% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · digits | 59,266 | 62,612 | 29.500 | 31.166 | -5.34% [-6.00, -4.68] | -15.98% | 1 / 1 | 0 / 0 |
| Neurograf 80k · Romanian normalization | 59,373 | 67,937 | 29.554 | 33.816 | -12.61% [-13.24, -11.96] | -22.42% | 1 / 1 | 0 / 0 |
| Neurograf 80k · original | 59,375 | 67,941 | 29.555 | 33.818 | -12.61% [-13.24, -11.96] | -22.43% | 0 / 0 | 0 / 0 |
| BPE 96k · 70% Romanian · digits | 59,475 | 54,935 | 29.604 | 27.344 | +8.26% [7.58, 8.96] | -3.90% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 70% Romanian · standard | 59,519 | 55,952 | 29.626 | 27.851 | +6.38% [5.70, 7.07] | -5.58% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · digits | 59,599 | 54,096 | 29.666 | 26.927 | +10.17% [9.49, 10.88] | -2.20% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 59,611 | 63,486 | 29.672 | 31.601 | -6.10% [-6.75, -5.45] | -16.65% | 1 / 1 | 0 / 0 |
| BPE 128k · 47.5% Romanian · standard | 59,664 | 53,410 | 29.698 | 26.585 | +11.71% [11.01, 12.43] | -0.84% | 1 / 1 | 0 / 0 |
| BPE 96k · 70% Romanian · hyphens | 59,811 | 55,774 | 29.772 | 27.762 | +7.24% [6.58, 7.91] | -4.81% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · hyphens | 59,925 | 54,939 | 29.828 | 27.346 | +9.08% [8.42, 9.76] | -3.18% | 1 / 1 | 0 / 0 |
| Early BPE 128k · 47.5% Romanian · standard | 60,087 | 53,828 | 29.909 | 26.793 | +11.63% [10.93, 12.34] | -0.91% | 1 / 1 | 0 / 0 |
| Pilot BPE 96k · Wikipedia · standard | 60,117 | 63,439 | 29.924 | 31.577 | -5.24% [-5.90, -4.58] | -15.88% | 1 / 1 | 0 / 0 |
| BPE 96k (released) · 70% Romanian · standard | 60,315 | 55,784 | 30.022 | 27.767 | +8.12% [7.45, 8.81] | -4.02% | 1 / 1 | 0 / 0 |
| BPE 96k · 65% Romanian · standard | 60,432 | 54,950 | 30.081 | 27.352 | +9.98% [9.31, 10.67] | -2.38% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 70% Romanian · standard | 60,687 | 57,414 | 30.208 | 28.578 | +5.70% [5.04, 6.39] | -6.17% | 1 / 1 | 0 / 0 |
| BPE 96k · 47.5% Romanian · standard | 61,027 | 54,194 | 30.377 | 26.976 | +12.61% [11.91, 13.33] | -0.04% | 1 / 1 | 0 / 0 |
| Early BPE 96k · 47.5% Romanian · standard | 61,377 | 54,679 | 30.551 | 27.217 | +12.25% [11.56, 12.97] | -0.36% | 1 / 1 | 0 / 0 |
| Lab BPE 64,512 · 5% stripped copies | 61,429 | 66,589 | 30.577 | 33.145 | -7.75% [-8.41, -7.09] | -18.11% | 0 / 0 | 0 / 0 |
| BPE 64k · 70% Romanian · standard | 62,476 | 58,079 | 31.098 | 28.909 | +7.57% [6.92, 8.24] | -4.51% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 70% Romanian · standard | 62,801 | 59,989 | 31.260 | 29.860 | +4.69% [4.04, 5.35] | -7.07% | 1 / 1 | 0 / 0 |
| BPE 64k · 47.5% Romanian · standard | 63,444 | 55,775 | 31.580 | 27.763 | +13.75% [13.08, 14.46] | +0.97% | 1 / 1 | 0 / 0 |
| Early BPE 64k · 47.5% Romanian · standard | 63,774 | 56,258 | 31.744 | 28.003 | +13.36% [12.70, 14.05] | +0.62% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 65,710 | 76,429 | 32.708 | 38.043 | -14.02% [-14.63, -13.41] | -23.68% | 1 / 1 | 0 / 0 |
| Lab BPE 32,768 · full Wikipedia refit | 65,894 | 74,483 | 32.799 | 37.075 | -11.53% [-12.16, -10.90] | -21.47% | 0 / 0 | 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 65,894 | 74,483 | 32.799 | 37.075 | -11.53% [-12.16, -10.90] | -21.47% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · no augmentation | 65,939 | 74,620 | 32.822 | 37.143 | -11.63% [-12.25, -11.01] | -21.56% | 0 / 0 | 0 / 0 |
| Lab BPE 32,768 · 5% stripped copies | 66,041 | 74,618 | 32.873 | 37.142 | -11.49% [-12.11, -10.87] | -21.44% | 0 / 0 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · digits | 66,123 | 76,335 | 32.913 | 37.997 | -13.38% [-13.99, -12.76] | -23.11% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 66,403 | 77,150 | 33.053 | 38.402 | -13.93% [-14.53, -13.32] | -23.60% | 1 / 1 | 0 / 0 |
| Pilot BPE 32k · Wikipedia · standard | 66,812 | 77,139 | 33.256 | 38.397 | -13.39% [-13.99, -12.77] | -23.12% | 1 / 1 | 0 / 0 |
| Lab Unigram 32,768 · 5% stripped copies | 67,886 | 82,493 | 33.791 | 41.062 | -17.71% [-18.31, -17.10] | -26.95% | 4 / 1 | 4 / 1 |
| Salamandra 2B | 71,161 | 57,776 | 35.421 | 28.759 | +23.17% [22.37, 24.00] | +9.33% | 3 / 0 | 3 / 0 |
| Amazon Ergo | 79,658 | 53,122 | 39.651 | 26.442 | +49.95% [48.89, 51.09] | +33.11% | 0 / 0 | 0 / 0 |
| EuroLLM 9B | 80,853 | 56,342 | 40.245 | 28.045 | +43.50% [42.47, 44.58] | +27.38% | 0 / 0 | 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 82,064 | 52,856 | 40.848 | 26.310 | +55.26% [54.10, 56.47] | +37.82% | 0 / 0 | 0 / 0 |
| Gemma 3 4B | 83,301 | 52,995 | 41.464 | 26.379 | +57.19% [55.99, 58.44] | +39.53% | 0 / 0 | 0 / 0 |
| Gemma 4 31B IT | 83,301 | 52,995 | 41.464 | 26.379 | +57.19% [55.99, 58.44] | +39.53% | 0 / 0 | 0 / 0 |
| Qwen4 35B A3B · compat | 84,650 | 53,698 | 42.135 | 26.729 | +57.64% [56.46, 58.85] | +39.93% | 0 / 0 | 0 / 0 |
| OpenAI o200k_base | 85,438 | 52,409 | 42.528 | 26.087 | +63.02% [61.79, 64.33] | +44.71% | 0 / 0 | 0 / 0 |
| Mistral Nemo · Tekken | 87,184 | 54,305 | 43.397 | 27.031 | +60.55% [59.27, 61.88] | +42.51% | 0 / 0 | 0 / 0 |
| NemoChonk Nano 95B A7B Preview | 88,426 | 53,779 | 44.015 | 26.769 | +64.42% [63.16, 65.74] | +45.95% | 0 / 0 | 0 / 0 |
| Inkling 2 Mini | 88,501 | 57,119 | 44.052 | 28.432 | +54.94% [53.76, 56.15] | +37.53% | 0 / 0 | 0 / 0 |
| GLM 5.4 | 91,422 | 53,004 | 45.506 | 26.383 | +72.48% [71.15, 73.86] | +53.10% | 0 / 0 | 0 / 0 |
| DeepSeek V4.1 Flash | 98,091 | 52,736 | 48.826 | 26.250 | +86.00% [84.46, 87.62] | +65.11% | 0 / 0 | 0 / 0 |
| Llama 3 8B | 98,953 | 52,963 | 49.255 | 26.363 | +86.83% [85.25, 88.48] | +65.84% | 0 / 0 | 0 / 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 98,953 | 52,963 | 49.255 | 26.363 | +86.83% [85.25, 88.48] | +65.84% | 0 / 0 | 0 / 0 |
| Qwen 2.5 7B | 100,182 | 53,876 | 49.867 | 26.817 | +85.95% [84.31, 87.63] | +65.06% | 0 / 0 | 0 / 0 |
| Qwen 3 8B | 100,182 | 53,876 | 49.867 | 26.817 | +85.95% [84.31, 87.63] | +65.06% | 0 / 0 | 0 / 0 |
| Kimi K3.1 Pro | 100,445 | 52,921 | 49.998 | 26.342 | +89.80% [88.18, 91.49] | +68.48% | 0 / 0 | 0 / 0 |

### Untrimmed compression and fertility

| Configuration | RO chars/position ↑ | EN chars/position ↑ | RO positions/word ↓ | EN positions/word ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 6.691 | 6.122 | 0.932 | 0.980 |
| SuperBPE+ X adaptive | 6.677 | 6.107 | 0.934 | 0.983 |
| SuperBPE+ X parallel | 6.677 | 6.107 | 0.934 | 0.983 |
| SuperBPE+ X | 6.634 | 6.043 | 0.940 | 0.993 |
| SuperBPE A · 70% Romanian · digits + hyphens | 6.145 | 5.400 | 1.015 | 1.111 |
| SuperBPE A · 65% Romanian · digits + hyphens | 6.101 | 5.638 | 1.022 | 1.064 |
| SuperBPE B · 70% Romanian · digits + hyphens | 6.073 | 5.373 | 1.027 | 1.117 |
| SuperBPE A · 70% Romanian · standard | 6.036 | 5.306 | 1.033 | 1.131 |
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

| Configuration | Original positions | Collapsed positions | Saved [95%] |
| --- | ---: | ---: | ---: |
| SuperBPE+ X learned | 2,037,968 | 1,998,435 | 1.94% [1.35, 2.58] |
| SuperBPE+ X adaptive | 2,046,606 | 2,007,069 | 1.93% [1.34, 2.57] |
| SuperBPE+ X parallel | 2,046,606 | 2,007,069 | 1.93% [1.34, 2.57] |
| SuperBPE+ X | 2,056,297 | 2,016,750 | 1.92% [1.33, 2.55] |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 2,195,082 | 1.80% [1.25, 2.39] |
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

## Nominal capacity and illustrative flat-token cost

![Illustrative input cost and capacity](../figures/capacity.svg)

At USD 1 per million flat input tokens the mean count equals the cost in USD per million sentences. Structured positions require a compatible model and have no price here. Divide the available positions by the mean count for nominal sentences per window. The [calculator](index.html) accepts other budgets and prices. It excludes output cost, cache discounts and per-request fees. Answer accuracy and recall require model evaluations.

## Measurement files

[Aligned sentence lengths](counts.json.gz) · [Document lengths](spacing.json.gz) · [Vocabulary sweep](sweep.json.gz) · [X sentences](x-counts.json.gz) · [X documents](x-spacing.json.gz) · [X sweep](x-sweep.json.gz) · [Statistics](summary.json) · [Source lock](../../data/parallel.json)

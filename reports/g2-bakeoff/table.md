# G2 Romanian tokenizer comparison

[Findings and methods](README.md) · [Fallback](#byte-fallback) · [Fertility](#fertility-and-spelling) · [CSV with 95% intervals](summary.csv) · [Domain counts](domains.csv)

[All 57 on one chart](leaderboard.svg) · [Spelling overhead](spelling.svg) · [Spacing experiment](fallback.svg)

**Rank** compares all 57 candidates. **Registry rank** compares only the 54 ready entries in the pinned registry. **Local** marks the three profiles measured alongside that registry. [PR #6](README.md#registered-replay) includes all three. The archived replay covers SuperBPE B Reuse and SuperBPE B Unicode, before the addition of SuperBPE B Unicode + regional. All candidates use the same test documents. Lower values rank first, with ties sharing a rank. Rates give each of the five domains equal weight. Counts pool all 3,806 documents.

## Byte fallback

A partial token decodes to text containing U+FFFD in isolation. Fallback divides partial tokens by all tokens on normalised text. Raw repeats this measure on the original sources. UNK counts unknown IDs, which are excluded from the partial count. Lossy docs counts original documents that still differ after normalising both sides of the round trip. Check these columns before interpreting a low rate.

| Rank | Registry rank | Tokenizer ID | Fallback % | Raw % | Partial / total | UNK | Lossy docs | FR rank |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | `ro-bert` | 0.00000 | 0.00000 | 0 / 2,811,499 | 8,602 | 3,804 | 20 |
| 1 | 1 | `xlm-r` | 0.00000 | 0.00000 | 0 / 3,302,442 | 12 | 3,779 | 38 |
| 3 | 3 | `gemma-2` | 0.00083 | 0.00083 | 65 / 3,914,112 | 0 | 0 | 49 |
| 4 | 4 | `umt5` | 0.00098 | 0.00098 | 71 / 3,570,482 | 0 | 0 | 43 |
| 5 | 5 | `qwen3` | 0.01722 | 0.03428 | 1,315 / 4,548,178 | 0 | 0 | 55 |
| 6 | 6 | `llmic` | 0.01818 | 0.01818 | 685 / 2,762,950 | 0 | 3,806 | 19 |
| 7 | local | **`local-rai-superbpe-ro65-dh-b-unicode-regional`** | 0.02198 | 0.02198 | 779 / 2,565,402 | 0 | 0 | 4 |
| 8 | 7 | `roen-spm-64k` | 0.02367 | 0.02367 | 1,136 / 3,376,562 | 0 | 0 | 36 |
| 9 | 8 | `roen-spm-96k` | 0.02445 | 0.02445 | 1,136 / 3,278,919 | 0 | 0 | 35 |
| 10 | 9 | `roen-spm-128k` | 0.02499 | 0.02499 | 1,136 / 3,203,362 | 0 | 0 | 34 |
| 11 | local | **`local-rai-superbpe-ro65-dh-b-unicode`** | 0.04108 | 0.04108 | 1,464 / 2,568,982 | 0 | 0 | 5 |
| 12 | 10 | `roen-uni-128k` | 0.07307 | 0.07307 | 4,123 / 3,523,370 | 0 | 0 | 40 |
| 13 | 11 | `roen-code-math-128k` | 0.07384 | 0.07384 | 3,484 / 2,989,291 | 0 | 0 | 21 |
| 14 | 12 | `roen-hybrid-96k` | 0.08328 | 0.08328 | 4,522 / 3,375,135 | 0 | 0 | 37 |
| 15 | 13 | `roen-uni-96k` | 0.08465 | 0.08465 | 4,757 / 3,567,333 | 0 | 0 | 41 |
| 16 | 14 | `roen-code-math-96k` | 0.09496 | 0.09496 | 4,595 / 3,054,344 | 0 | 0 | 26 |
| 17 | 15 | `roen-uni-64k` | 0.10079 | 0.10079 | 5,925 / 3,664,359 | 0 | 0 | 44 |
| 18 | 16 | `rai-superbpe-ro65-std-c` | 0.10174 | 0.10174 | 4,505 / 2,716,944 | 0 | 0 | 18 |
| 19 | local | **`local-rai-superbpe-ro65-dh-b-reuse`** | 0.10412 | 0.10412 | 4,522 / 2,570,711 | 0 | 0 | 6 |
| 20 | 17 | `rai-superbpe-ro65-dh-c` | 0.10929 | 0.10929 | 4,638 / 2,605,503 | 0 | 0 | 9 |
| 21 | 18 | `rai-superbpe-ro65-std-b` | 0.10956 | 0.10956 | 4,806 / 2,680,564 | 0 | 0 | 16 |
| 22 | 19 | **`rai-superbpe-ro65-dh-b`** | 0.11679 | 0.11679 | 4,922 / 2,570,711 | 0 | 0 | 6 |
| 23 | 20 | `roen-128k` | 0.16162 | 0.16162 | 7,245 / 2,995,187 | 0 | 0 | 22 |
| 24 | 21 | `rai-superbpe-ro65-std-a` | 0.16359 | 0.16359 | 7,117 / 2,666,696 | 0 | 0 | 14 |
| 25 | 22 | `roen-en-sb-200k` | 0.16588 | 0.17701 | 8,047 / 4,372,681 | 0 | 0 | 53 |
| 26 | 23 | `roen-bpe80m-128k` | 0.17326 | 0.17326 | 7,652 / 3,017,976 | 0 | 0 | 24 |
| 27 | 24 | `rai-superbpe-ro65-dh-a` | 0.17427 | 0.17427 | 7,297 / 2,560,300 | 0 | 0 | 2 |
| 28 | 25 | `rai-bpe-128k` | 0.17780 | 0.17780 | 7,901 / 2,995,124 | 0 | 0 | 23 |
| 29 | 26 | `roen-96k` | 0.18931 | 0.18931 | 8,647 / 3,059,417 | 0 | 0 | 25 |
| 30 | 27 | `roen-sb-128k` | 0.19543 | 0.19543 | 7,894 / 2,638,123 | 0 | 0 | 12 |
| 31 | 28 | `roen-bpe80m-96k` | 0.19650 | 0.19650 | 9,132 / 3,092,676 | 0 | 0 | 28 |
| 32 | 29 | `mistral-nemo` | 0.19977 | 0.65535 | 9,401 / 4,081,540 | 0 | 0 | 51 |
| 33 | 30 | **`rai-bpe-96k`** | 0.20520 | 0.20520 | 9,417 / 3,059,690 | 0 | 0 | 27 |
| 34 | 31 | `roen-64k` | 0.21644 | 0.21644 | 10,668 / 3,174,685 | 0 | 0 | 30 |
| 35 | 32 | `roen-sb80m-128k` | 0.23318 | 0.23318 | 9,368 / 2,639,568 | 0 | 0 | 11 |
| 36 | 33 | `roen-ent-sb-128k` | 0.23320 | 0.23320 | 9,368 / 2,639,427 | 0 | 0 | 10 |
| 37 | 34 | `rollama-3.1` | 0.23816 | 0.23589 | 11,096 / 4,423,235 | 0 | 0 | 54 |
| 38 | 35 | `rai-superbpe-ro70-std-c` | 0.24103 | 0.24103 | 10,057 / 2,717,138 | 0 | 0 | 17 |
| 39 | 36 | `roen-bpe80m-64k` | 0.24747 | 0.24747 | 12,135 / 3,201,592 | 0 | 0 | 32 |
| 40 | 37 | `roen-ent-64k` | 0.24822 | 0.24822 | 12,135 / 3,189,381 | 0 | 0 | 31 |
| 41 | 38 | `rai-superbpe-ro70-dh-c` | 0.25164 | 0.25164 | 10,074 / 2,605,642 | 0 | 0 | 8 |
| 42 | 39 | `rai-superbpe-ro70-std-b` | 0.25493 | 0.25493 | 10,551 / 2,677,950 | 0 | 0 | 15 |
| 43 | 40 | `rost-tok-bilingual` | 0.25968 | 1.34541 | 15,968 / 3,916,069 | 0 | 0 | 46 |
| 44 | 41 | `superbpe-olmo2` | 0.26371 | 0.26615 | 12,069 / 4,333,054 | 0 | 0 | 52 |
| 45 | 42 | `rai-bpe-64k` | 0.26594 | 0.26594 | 12,983 / 3,171,525 | 0 | 0 | 29 |
| 46 | 43 | `rai-superbpe-ro70-dh-b` | 0.26800 | 0.26800 | 10,652 / 2,569,289 | 0 | 0 | 3 |
| 47 | 44 | `rai-superbpe-ro70-std-a` | 0.31368 | 0.31368 | 12,983 / 2,668,053 | 0 | 0 | 13 |
| 48 | 45 | `rai-superbpe-ro70-dh-a` | 0.32999 | 0.32999 | 13,140 / 2,562,271 | 0 | 0 | 1 |
| 49 | 46 | `openeurollm-128k-v2` | 0.39592 | 0.87546 | 16,835 / 3,944,232 | 0 | 0 | 50 |
| 50 | 47 | `openeurollm-256k-v2` | 0.42575 | 0.93991 | 16,835 / 3,666,974 | 0 | 0 | 45 |
| 51 | 48 | `salamandra` | 0.44303 | 0.41961 | 16,807 / 3,518,999 | 0 | 0 | 42 |
| 52 | 49 | `neurograf-80k` | 0.78485 | 2.00080 | 51,747 / 3,594,263 | 0 | 0 | 39 |
| 53 | 50 | `rogpt2` | 1.19162 | 1.19164 | 53,820 / 3,161,398 | 0 | 0 | 33 |
| 54 | 51 | `rost-tok-ro-raw` | 1.36856 | 1.36774 | 75,640 / 3,973,990 | 0 | 0 | 48 |
| 55 | 52 | `rost-tok-ro-normalized` | 1.37380 | 2.45855 | 75,640 / 3,958,394 | 0 | 0 | 47 |
| 56 | 53 | `utf8-bytes` | 8.22012 | 8.22012 | 1,211,177 / 13,502,066 | 0 | 0 | 57 |
| 57 | 54 | `rost-tok-ro-stripped` | 20.85208 | 20.85208 | 1,155,228 / 5,251,993 | 0 | 0 | 56 |

## Fertility and spelling

Compression rate (CR) counts Unicode characters per token. Higher is better. Fertility (FR) counts tokens per word and determines rank here. Token overhead (TO) measures the percentage change in FR after removing Romanian diacritics or substituting legacy cedillas. Positive values mean more tokens. Ranks use the stored rates before display rounding.

| Rank | Registry rank | Tokenizer ID | CR ↑ | FR ↓ | TO% stripped | TO% cedilla | Fallback rank |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | `rai-superbpe-ro70-dh-a` | 5.1892 | 1.25862 | +1.1131 | +0.0000 | 48 |
| 2 | 2 | `rai-superbpe-ro65-dh-a` | 5.1819 | 1.25971 | +1.0888 | +0.0000 | 27 |
| 3 | 3 | `rai-superbpe-ro70-dh-b` | 5.1574 | 1.26521 | +1.0133 | +0.0000 | 46 |
| 4 | local | **`local-rai-superbpe-ro65-dh-b-unicode-regional`** | 5.1516 | 1.26588 | +1.0063 | +0.0000 | 7 |
| 5 | local | **`local-rai-superbpe-ro65-dh-b-unicode`** | 5.1480 | 1.26694 | +0.9860 | +0.0000 | 11 |
| 6 | 4 | **`rai-superbpe-ro65-dh-b`** | 5.1462 | 1.26748 | +0.9856 | +0.0000 | 22 |
| 6 | local | **`local-rai-superbpe-ro65-dh-b-reuse`** | 5.1462 | 1.26748 | +0.9856 | +0.0000 | 19 |
| 8 | 5 | `rai-superbpe-ro70-dh-c` | 5.0694 | 1.28602 | +0.8465 | +0.0000 | 41 |
| 9 | 6 | `rai-superbpe-ro65-dh-c` | 5.0609 | 1.28773 | +0.9049 | +0.0000 | 20 |
| 10 | 7 | `roen-ent-sb-128k` | 5.0712 | 1.28826 | -1.6634 | +0.0000 | 36 |
| 11 | 8 | `roen-sb80m-128k` | 5.0705 | 1.28842 | -1.6691 | +0.0000 | 35 |
| 12 | 9 | `roen-sb-128k` | 5.0660 | 1.28942 | -0.1891 | +0.0000 | 30 |
| 13 | 10 | `rai-superbpe-ro70-std-a` | 5.0312 | 1.30024 | +1.0760 | +0.0000 | 47 |
| 14 | 11 | `rai-superbpe-ro65-std-a` | 5.0245 | 1.30135 | +1.0310 | +0.0000 | 24 |
| 15 | 12 | `rai-superbpe-ro70-std-b` | 4.9958 | 1.30825 | +0.9881 | +0.0000 | 42 |
| 16 | 13 | `rai-superbpe-ro65-std-b` | 4.9837 | 1.31095 | +0.9662 | +0.0000 | 21 |
| 17 | 14 | `rai-superbpe-ro70-std-c` | 4.9074 | 1.33055 | +0.8250 | +0.0000 | 38 |
| 18 | 15 | `rai-superbpe-ro65-std-c` | 4.8993 | 1.33224 | +0.8773 | +0.0000 | 18 |
| 19 | 16 | `llmic` | 4.6277 | 1.40278 | +0.0000 | +0.0000 | 6 |
| 20 | 17 | `ro-bert` | 4.5085 | 1.44412 | +3.0901 | -1.5277 | 1 |
| 21 | 18 | `roen-code-math-128k` | 4.3660 | 1.48867 | -0.0089 | +0.0000 | 13 |
| 22 | 19 | `roen-128k` | 4.3644 | 1.48948 | +0.0574 | +0.0000 | 23 |
| 23 | 20 | `rai-bpe-128k` | 4.3641 | 1.48972 | +0.2359 | +0.0000 | 28 |
| 24 | 21 | `roen-bpe80m-128k` | 4.3278 | 1.50168 | -0.8581 | +0.0000 | 26 |
| 25 | 22 | `roen-96k` | 4.2804 | 1.51915 | +0.1081 | +0.0000 | 29 |
| 26 | 23 | `roen-code-math-96k` | 4.2797 | 1.51917 | -0.0296 | +0.0000 | 16 |
| 27 | 24 | **`rai-bpe-96k`** | 4.2787 | 1.51995 | +0.2984 | +0.0000 | 33 |
| 28 | 25 | `roen-bpe80m-96k` | 4.2331 | 1.53580 | -1.0010 | +0.0000 | 31 |
| 29 | 26 | `rai-bpe-64k` | 4.1373 | 1.57256 | +0.3772 | +0.0000 | 45 |
| 30 | 27 | `roen-64k` | 4.1365 | 1.57267 | +0.0367 | +0.0000 | 34 |
| 31 | 28 | `roen-ent-64k` | 4.1181 | 1.57947 | -1.0025 | +0.0000 | 40 |
| 32 | 29 | `roen-bpe80m-64k` | 4.0975 | 1.58723 | -1.1740 | +0.0000 | 39 |
| 33 | 30 | `rogpt2` | 4.0853 | 1.58927 | +3.2725 | -0.2795 | 53 |
| 34 | 31 | `roen-spm-128k` | 4.0877 | 1.59142 | -0.9318 | +0.0000 | 10 |
| 35 | 32 | `roen-spm-96k` | 4.0022 | 1.62594 | -1.1149 | +0.0000 | 9 |
| 36 | 33 | `roen-spm-64k` | 3.8915 | 1.67278 | -1.3279 | +0.0000 | 8 |
| 37 | 34 | `roen-hybrid-96k` | 3.8805 | 1.67650 | -0.7148 | +0.0000 | 14 |
| 38 | 35 | `xlm-r` | 3.8557 | 1.68793 | -3.0701 | -0.2366 | 1 |
| 39 | 36 | `neurograf-80k` | 3.9053 | 1.73387 | +0.7301 | +13.6114 | 52 |
| 40 | 37 | `roen-uni-128k` | 3.7203 | 1.74776 | -1.2570 | +0.0000 | 12 |
| 41 | 38 | `roen-uni-96k` | 3.6784 | 1.76817 | -1.3225 | +0.0000 | 15 |
| 42 | 39 | `salamandra` | 3.6566 | 1.77434 | +0.3505 | -0.6096 | 51 |
| 43 | 40 | `umt5` | 3.6431 | 1.78379 | -1.2960 | +0.4296 | 4 |
| 44 | 41 | `roen-uni-64k` | 3.5892 | 1.81298 | -1.3774 | +0.0000 | 17 |
| 45 | 42 | `openeurollm-256k-v2` | 3.5096 | 1.84772 | +0.1185 | +7.5025 | 50 |
| 46 | 43 | `rost-tok-bilingual` | 3.5313 | 1.90011 | +0.5818 | +11.4606 | 43 |
| 47 | 44 | `rost-tok-ro-normalized` | 3.5243 | 1.90991 | +0.5085 | +11.5507 | 55 |
| 48 | 45 | `rost-tok-ro-raw` | 3.5111 | 1.91700 | +0.1886 | +0.5418 | 54 |
| 49 | 46 | `gemma-2` | 3.2869 | 1.97319 | -3.0531 | +0.4848 | 3 |
| 50 | 47 | `openeurollm-128k-v2` | 3.2671 | 1.98504 | -1.3597 | +6.2742 | 49 |
| 51 | 48 | `mistral-nemo` | 3.1362 | 2.06670 | -2.7265 | +5.3732 | 32 |
| 52 | 49 | `superbpe-olmo2` | 2.9561 | 2.19797 | -8.8967 | +1.2194 | 44 |
| 53 | 50 | `roen-en-sb-200k` | 2.9156 | 2.22629 | -8.3463 | +1.0013 | 25 |
| 54 | 51 | `rollama-3.1` | 2.8991 | 2.23899 | -7.2735 | -0.4358 | 37 |
| 55 | 52 | `qwen3` | 2.8359 | 2.28889 | -6.9984 | -0.3256 | 5 |
| 56 | 53 | `rost-tok-ro-stripped` | 2.6941 | 2.52121 | -25.2796 | +0.0000 | 57 |
| 57 | 54 | `utf8-bytes` | 0.9583 | 6.78526 | -3.7401 | +0.0000 | 56 |

## Additional local JSON controls

These [separately sourced files](../../src/rai_superbpe/external.json) use the same harness. They are excluded from both rankings. The gated revisions remain unmeasured. [Control CSV](local.csv)

| Tokenizer ID | Fallback % | Raw % | Partial / total | UNK | Lossy docs | CR ↑ | FR ↓ | TO% stripped | TO% cedilla |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local-llama-3-8b` | 0.23816 | 0.23589 | 11,096 / 4,423,235 | 0 | 0 | 2.8991 | 2.23899 | -7.2735 | -0.4358 |
| `local-gemma-3-4b-pt` | 0.78815 | 0.78815 | 46,536 / 4,013,752 | 0 | 0 | 3.2130 | 2.01917 | -3.2932 | +0.6156 |
| `local-eurollm-9b` | 0.84709 | 0.84703 | 48,768 / 4,011,870 | 0 | 0 | 3.2161 | 2.01757 | -1.9517 | +1.2325 |

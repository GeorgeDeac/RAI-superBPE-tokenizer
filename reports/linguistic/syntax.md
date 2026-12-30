# Dependency distances

[Overview](README.md) · [Romanian G2](g2.md) · [Merges and robustness](diagnostics.md) · [Curated gate](gate.md) · [Methods](../../docs/linguistic.md) · [JSON](syntax.json)

Romanian-RRT contains **9,524 sentences**, 218,464 syntactic words and 208,940 non-root arcs in the pinned splits. Distance runs from the first token of the earlier word to the last token of the later word. Both endpoints can share a single token, giving distance zero.

[Window misses](#window-misses) · [Relations](#relations) · [Hyphens](#hyphens)

| Model | Tokens | Mean/sent. | Mean dist. | P95 | P99 | P99.9 | Max | Dist. 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ro70-both-A` | 209,878 | 22.04 | 3.20 | 12 | 23 | 42 | 130 | 20,818 |
| `quota-both-A` | 211,468 | 22.20 | 3.23 | 12 | 24 | 42 | 133 | 20,314 |
| `ro70-both-B` | 211,537 | 22.21 | 3.21 | 12 | 24 | 43 | 132 | 17,792 |
| **`quota-both-B`** | 212,926 | 22.36 | 3.23 | 12 | 24 | 43 | 137 | 17,357 |
| `ro70-baseline-A` | 213,858 | 22.45 | 3.28 | 12 | 24 | 44 | 128 | 20,829 |
| `quota-baseline-A` | 215,435 | 22.62 | 3.31 | 12 | 24 | 44 | 133 | 20,339 |
| `ro70-both-C` | 215,661 | 22.64 | 3.27 | 12 | 24 | 43 | 134 | 14,273 |
| `ro70-baseline-B` | 215,735 | 22.65 | 3.29 | 12 | 24 | 44 | 132 | 17,667 |
| `quota-both-C` | 216,972 | 22.78 | 3.29 | 12 | 24 | 44 | 137 | 13,919 |
| `quota-baseline-B` | 216,973 | 22.78 | 3.31 | 12 | 24 | 45 | 135 | 17,254 |
| `ro70-baseline-C` | 220,013 | 23.10 | 3.35 | 12 | 25 | 45 | 134 | 14,125 |
| `quota-baseline-C` | 221,179 | 23.22 | 3.38 | 12 | 25 | 46 | 138 | 13,759 |
| `neurograf-80k-mapped` | 249,880 | 26.24 | 3.85 | 14 | 28 | 52 | 180 | 115 |
| `neurograf-80k` | 249,882 | 26.24 | 3.85 | 14 | 28 | 52 | 180 | 115 |
| `ro70-both` | 249,911 | 26.24 | 3.86 | 14 | 28 | 52 | 176 | 275 |
| `quota-both` | 250,429 | 26.29 | 3.87 | 14 | 28 | 52 | 177 | 277 |
| `bpe-128k-ro70` | 250,869 | 26.34 | 3.87 | 14 | 28 | 53 | 177 | 127 |
| `early-bpe-128k-ro70` | 252,139 | 26.47 | 3.90 | 14 | 28 | 53 | 174 | 125 |
| `ro70-digits` | 252,474 | 26.51 | 3.90 | 14 | 28 | 52 | 178 | 125 |
| `pilot-96k-both` | 252,724 | 26.54 | 3.90 | 14 | 28 | 52 | 185 | 247 |
| `quota-digits` | 252,927 | 26.56 | 3.91 | 14 | 28 | 52 | 179 | 127 |
| `bpe-128k-ro48` | 253,798 | 26.65 | 3.93 | 14 | 29 | 53 | 178 | 127 |
| `ro70-hyphen` | 253,960 | 26.67 | 3.94 | 14 | 29 | 53 | 176 | 276 |
| `quota-hyphen` | 254,418 | 26.71 | 3.95 | 14 | 29 | 54 | 177 | 279 |
| `pilot-96k-digits` | 255,041 | 26.78 | 3.94 | 14 | 29 | 52 | 187 | 95 |
| `early-bpe-128k-ro48` | 255,635 | 26.84 | 3.97 | 15 | 29 | 54 | 176 | 125 |
| `ro70-baseline` | 256,491 | 26.93 | 3.99 | 15 | 29 | 54 | 178 | 125 |
| `pilot-96k-hyphen` | 256,740 | 26.96 | 3.98 | 15 | 29 | 53 | 184 | 251 |
| `quota-baseline` | 256,905 | 26.97 | 3.99 | 15 | 29 | 54 | 179 | 127 |
| `early-bpe-96k-ro70` | 257,510 | 27.04 | 4.01 | 15 | 29 | 54 | 178 | 121 |
| `pilot-96k-baseline` | 259,066 | 27.20 | 4.02 | 15 | 29 | 54 | 186 | 95 |
| `bpe-96k-ro48` | 260,343 | 27.34 | 4.07 | 15 | 29 | 54 | 179 | 126 |
| `early-bpe-96k-ro48` | 261,712 | 27.48 | 4.10 | 15 | 30 | 55 | 178 | 124 |
| `lab-bpe-64k-aug5` | 265,385 | 27.86 | 4.15 | 15 | 30 | 54 | 198 | 2 |
| `bpe-64k-ro70` | 266,183 | 27.95 | 4.19 | 15 | 30 | 55 | 186 | 119 |
| `early-bpe-64k-ro70` | 266,995 | 28.03 | 4.20 | 15 | 30 | 55 | 186 | 118 |
| `bpe-64k-ro48` | 271,527 | 28.51 | 4.30 | 16 | 31 | 57 | 187 | 122 |
| `early-bpe-64k-ro48` | 272,776 | 28.64 | 4.32 | 16 | 31 | 57 | 185 | 118 |
| `pilot-32k-both` | 286,695 | 30.10 | 4.59 | 16 | 32 | 58 | 214 | 101 |
| `lab-rowiki-bpe32k` | 287,195 | 30.15 | 4.60 | 16 | 32 | 58 | 213 | 1 |
| `rai-300m-bpe-32k` | 287,195 | 30.15 | 4.60 | 16 | 32 | 58 | 213 | 1 |
| `lab-bpe-32k-noaug` | 287,411 | 30.18 | 4.60 | 16 | 32 | 58 | 215 | 1 |
| `lab-bpe-32k-aug5` | 287,899 | 30.23 | 4.61 | 16 | 32 | 58 | 214 | 1 |
| `pilot-32k-digits` | 288,789 | 30.32 | 4.63 | 16 | 32 | 58 | 216 | 10 |
| `pilot-32k-hyphen` | 290,076 | 30.46 | 4.66 | 17 | 33 | 60 | 213 | 101 |
| `pilot-32k-baseline` | 292,184 | 30.68 | 4.70 | 17 | 33 | 60 | 215 | 10 |
| `lab-unigram-32k-aug5` | 296,826 | 31.17 | 4.83 | 17 | 34 | 61 | 224 | 1,328 |
| `salamandra-2b-256k` | 306,141 | 32.14 | 5.04 | 18 | 35 | 64 | 218 | 2 |
| `eurollm-9b` | 350,021 | 36.75 | 5.98 | 20 | 40 | 73 | 252 | 2 |
| `gemma-2-256k` | 353,740 | 37.14 | 6.06 | 21 | 40 | 74 | 254 | 3 |
| `gemma-3-4b-pt` | 359,501 | 37.75 | 6.18 | 21 | 41 | 75 | 255 | 3 |
| `mistral-tekken-131k` | 373,629 | 39.23 | 6.48 | 22 | 43 | 78 | 272 | 121 |
| `llama-3-8b` | 422,682 | 44.38 | 7.50 | 25 | 49 | 89 | 309 | 121 |
| `llama-3.1-128k` | 422,682 | 44.38 | 7.50 | 25 | 49 | 89 | 309 | 121 |
| `qwen2.5-7b` | 428,115 | 44.95 | 7.62 | 25 | 49 | 90 | 312 | 120 |
| `qwen3-152k` | 428,115 | 44.95 | 7.62 | 25 | 49 | 90 | 312 | 120 |

## Window misses

A causal sliding window of W tokens includes the current token. The table counts arcs with distance ≥ W. Exact counts show rare misses even when percentage coverage rounds to 100%. These are single-layer distances within sentences.

| Model | W = 16 | W = 32 | W = 64 | W = 128 | W = 256 | W = 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ro70-both-A` | 6,326 | 655 | 42 | 1 | 0 | 0 |
| `quota-both-A` | 6,403 | 684 | 40 | 1 | 0 | 0 |
| `ro70-both-B` | 6,436 | 686 | 42 | 1 | 0 | 0 |
| **`quota-both-B`** | 6,514 | 703 | 40 | 1 | 0 | 0 |
| `ro70-baseline-A` | 6,628 | 750 | 49 | 1 | 0 | 0 |
| `quota-baseline-A` | 6,734 | 770 | 47 | 1 | 0 | 0 |
| `ro70-both-C` | 6,674 | 736 | 45 | 1 | 0 | 0 |
| `ro70-baseline-B` | 6,762 | 781 | 50 | 1 | 0 | 0 |
| `quota-both-C` | 6,748 | 750 | 49 | 1 | 0 | 0 |
| `quota-baseline-B` | 6,847 | 797 | 48 | 1 | 0 | 0 |
| `ro70-baseline-C` | 7,016 | 836 | 53 | 1 | 0 | 0 |
| `quota-baseline-C` | 7,113 | 850 | 57 | 1 | 0 | 0 |
| `neurograf-80k-mapped` | 8,979 | 1,365 | 88 | 3 | 0 | 0 |
| `neurograf-80k` | 8,979 | 1,365 | 88 | 3 | 0 | 0 |
| `ro70-both` | 9,012 | 1,390 | 93 | 3 | 0 | 0 |
| `quota-both` | 9,045 | 1,399 | 93 | 3 | 0 | 0 |
| `bpe-128k-ro70` | 9,108 | 1,439 | 106 | 6 | 0 | 0 |
| `early-bpe-128k-ro70` | 9,174 | 1,457 | 105 | 5 | 0 | 0 |
| `ro70-digits` | 9,152 | 1,425 | 95 | 3 | 0 | 0 |
| `pilot-96k-both` | 9,137 | 1,381 | 93 | 4 | 0 | 0 |
| `quota-digits` | 9,185 | 1,427 | 94 | 3 | 0 | 0 |
| `bpe-128k-ro48` | 9,309 | 1,471 | 109 | 6 | 0 | 0 |
| `ro70-hyphen` | 9,332 | 1,517 | 112 | 6 | 0 | 0 |
| `quota-hyphen` | 9,366 | 1,524 | 113 | 6 | 0 | 0 |
| `pilot-96k-digits` | 9,259 | 1,419 | 94 | 4 | 0 | 0 |
| `early-bpe-128k-ro48` | 9,387 | 1,515 | 112 | 5 | 0 | 0 |
| `ro70-baseline` | 9,463 | 1,553 | 115 | 6 | 0 | 0 |
| `pilot-96k-hyphen` | 9,455 | 1,517 | 111 | 6 | 0 | 0 |
| `quota-baseline` | 9,495 | 1,551 | 115 | 6 | 0 | 0 |
| `early-bpe-96k-ro70` | 9,523 | 1,579 | 115 | 6 | 0 | 0 |
| `pilot-96k-baseline` | 9,576 | 1,557 | 112 | 6 | 0 | 0 |
| `bpe-96k-ro48` | 9,717 | 1,627 | 122 | 6 | 0 | 0 |
| `early-bpe-96k-ro48` | 9,802 | 1,661 | 125 | 6 | 0 | 0 |
| `lab-bpe-64k-aug5` | 9,896 | 1,646 | 103 | 5 | 0 | 0 |
| `bpe-64k-ro70` | 10,133 | 1,766 | 133 | 7 | 0 | 0 |
| `early-bpe-64k-ro70` | 10,157 | 1,792 | 130 | 6 | 0 | 0 |
| `bpe-64k-ro48` | 10,466 | 1,914 | 138 | 7 | 0 | 0 |
| `early-bpe-64k-ro48` | 10,563 | 1,958 | 143 | 8 | 0 | 0 |
| `pilot-32k-both` | 11,362 | 2,253 | 157 | 11 | 0 | 0 |
| `lab-rowiki-bpe32k` | 11,371 | 2,223 | 144 | 8 | 0 | 0 |
| `rai-300m-bpe-32k` | 11,371 | 2,223 | 144 | 8 | 0 | 0 |
| `lab-bpe-32k-noaug` | 11,390 | 2,235 | 144 | 8 | 0 | 0 |
| `lab-bpe-32k-aug5` | 11,418 | 2,251 | 148 | 8 | 0 | 0 |
| `pilot-32k-digits` | 11,479 | 2,303 | 156 | 11 | 0 | 0 |
| `pilot-32k-hyphen` | 11,610 | 2,363 | 175 | 12 | 0 | 0 |
| `pilot-32k-baseline` | 11,723 | 2,410 | 178 | 13 | 0 | 0 |
| `lab-unigram-32k-aug5` | 12,168 | 2,598 | 184 | 11 | 0 | 0 |
| `salamandra-2b-256k` | 12,779 | 2,883 | 217 | 15 | 0 | 0 |
| `eurollm-9b` | 15,721 | 4,306 | 338 | 23 | 0 | 0 |
| `gemma-2-256k` | 15,941 | 4,391 | 346 | 24 | 0 | 0 |
| `gemma-3-4b-pt` | 16,296 | 4,590 | 369 | 24 | 0 | 0 |
| `mistral-tekken-131k` | 17,263 | 5,056 | 432 | 28 | 1 | 0 |
| `llama-3-8b` | 20,691 | 6,735 | 734 | 50 | 1 | 0 |
| `llama-3.1-128k` | 20,691 | 6,735 | 734 | 50 | 1 | 0 |
| `qwen2.5-7b` | 21,099 | 6,937 | 788 | 51 | 1 | 0 |
| `qwen3-152k` | 21,099 | 6,937 | 788 | 51 | 1 | 0 |

## Relations

99th-percentile token distance by dependency family. Subtypes inherit the main relation.

| Model | Clitics / aux. | Nominal | Verbal args. | Clauses | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ro70-both-A` | 4 | 8 | 19 | 27 | 31 |
| `quota-both-A` | 4 | 8 | 19 | 26 | 31 |
| `ro70-both-B` | 4 | 8 | 19 | 26 | 31 |
| **`quota-both-B`** | 4 | 8 | 19 | 27 | 32 |
| `ro70-baseline-A` | 4 | 9 | 19 | 27 | 32 |
| `quota-baseline-A` | 5 | 9 | 19 | 27 | 32 |
| `ro70-both-C` | 4 | 8 | 19 | 27 | 32 |
| `ro70-baseline-B` | 4 | 9 | 19 | 28 | 32 |
| `quota-both-C` | 4 | 8 | 19 | 27 | 32 |
| `quota-baseline-B` | 4 | 9 | 19 | 28 | 32 |
| `ro70-baseline-C` | 4 | 9 | 20 | 28 | 33 |
| `quota-baseline-C` | 4 | 9 | 20 | 28 | 33 |
| `neurograf-80k-mapped` | 5 | 9 | 22 | 32 | 38 |
| `neurograf-80k` | 5 | 9 | 22 | 32 | 38 |
| `ro70-both` | 5 | 9 | 22 | 32 | 37 |
| `quota-both` | 5 | 9 | 22 | 32 | 37 |
| `bpe-128k-ro70` | 5 | 10 | 22 | 32 | 38 |
| `early-bpe-128k-ro70` | 5 | 10 | 23 | 32 | 38 |
| `ro70-digits` | 5 | 9 | 22 | 32 | 38 |
| `pilot-96k-both` | 5 | 9 | 22 | 32 | 37 |
| `quota-digits` | 5 | 9 | 22 | 32 | 38 |
| `bpe-128k-ro48` | 5 | 10 | 23 | 33 | 38 |
| `ro70-hyphen` | 5 | 10 | 23 | 33 | 38 |
| `quota-hyphen` | 5 | 10 | 23 | 33 | 39 |
| `pilot-96k-digits` | 5 | 9 | 23 | 32 | 38 |
| `early-bpe-128k-ro48` | 5 | 10 | 23 | 33 | 39 |
| `ro70-baseline` | 5 | 10 | 23 | 33 | 39 |
| `pilot-96k-hyphen` | 5 | 10 | 23 | 33 | 38 |
| `quota-baseline` | 5 | 10 | 23 | 33 | 39 |
| `early-bpe-96k-ro70` | 5 | 10 | 23 | 33 | 39 |
| `pilot-96k-baseline` | 5 | 10 | 23 | 33 | 39 |
| `bpe-96k-ro48` | 5 | 10 | 24 | 34 | 39 |
| `early-bpe-96k-ro48` | 5 | 10 | 24 | 34 | 39 |
| `lab-bpe-64k-aug5` | 6 | 9 | 23 | 33 | 39 |
| `bpe-64k-ro70` | 6 | 11 | 24 | 34 | 40 |
| `early-bpe-64k-ro70` | 5 | 11 | 24 | 35 | 40 |
| `bpe-64k-ro48` | 6 | 11 | 25 | 35 | 41 |
| `early-bpe-64k-ro48` | 6 | 11 | 25 | 35 | 41 |
| `pilot-32k-both` | 6 | 10 | 26 | 36 | 43 |
| `lab-rowiki-bpe32k` | 6 | 10 | 25 | 36 | 42 |
| `rai-300m-bpe-32k` | 6 | 10 | 25 | 36 | 42 |
| `lab-bpe-32k-noaug` | 6 | 10 | 25 | 36 | 42 |
| `lab-bpe-32k-aug5` | 6 | 10 | 25 | 36 | 42 |
| `pilot-32k-digits` | 6 | 10 | 26 | 36 | 43 |
| `pilot-32k-hyphen` | 6 | 11 | 26 | 37 | 43 |
| `pilot-32k-baseline` | 6 | 11 | 26 | 37 | 44 |
| `lab-unigram-32k-aug5` | 6 | 11 | 26 | 37 | 45 |
| `salamandra-2b-256k` | 6 | 12 | 28 | 39 | 46 |
| `eurollm-9b` | 7 | 13 | 32 | 45 | 53 |
| `gemma-2-256k` | 7 | 13 | 32 | 45 | 53 |
| `gemma-3-4b-pt` | 7 | 13 | 33 | 46 | 54 |
| `mistral-tekken-131k` | 8 | 14 | 34 | 48 | 57 |
| `llama-3-8b` | 9 | 16 | 39 | 54 | 65 |
| `llama-3.1-128k` | 9 | 16 | 39 | 54 | 65 |
| `qwen2.5-7b` | 9 | 16 | 39 | 55 | 66 |
| `qwen3-152k` | 9 | 16 | 39 | 55 | 66 |

## Hyphens

A token crosses a hyphen when it covers both surrounding letters. Among letter-flanked hyphens, 3,140 fall at syntactic word boundaries and 469 inside a word. Crossing can reduce fragmentation while combining distinct syntactic words.

| Model | Between words | Share | Within a word | Share |
| --- | ---: | ---: | ---: | ---: |
| `ro70-both-A` | 2,647 | 84.30% | 92 | 19.62% |
| `quota-both-A` | 2,642 | 84.14% | 84 | 17.91% |
| `ro70-both-B` | 2,692 | 85.73% | 98 | 20.90% |
| **`quota-both-B`** | 2,695 | 85.83% | 96 | 20.47% |
| `ro70-baseline-A` | 2,367 | 75.38% | 70 | 14.93% |
| `quota-baseline-A` | 2,370 | 75.48% | 71 | 15.14% |
| `ro70-both-C` | 2,703 | 86.08% | 106 | 22.60% |
| `ro70-baseline-B` | 2,242 | 71.40% | 51 | 10.87% |
| `quota-both-C` | 2,701 | 86.02% | 102 | 21.75% |
| `quota-baseline-B` | 2,254 | 71.78% | 52 | 11.09% |
| `ro70-baseline-C` | 2,115 | 67.36% | 39 | 8.32% |
| `quota-baseline-C` | 2,121 | 67.55% | 38 | 8.10% |
| `neurograf-80k-mapped` | 0 | 0.00% | 0 | 0.00% |
| `neurograf-80k` | 0 | 0.00% | 0 | 0.00% |
| `ro70-both` | 2,716 | 86.50% | 107 | 22.81% |
| `quota-both` | 2,711 | 86.34% | 106 | 22.60% |
| `bpe-128k-ro70` | 0 | 0.00% | 0 | 0.00% |
| `early-bpe-128k-ro70` | 0 | 0.00% | 0 | 0.00% |
| `ro70-digits` | 0 | 0.00% | 0 | 0.00% |
| `pilot-96k-both` | 2,525 | 80.41% | 133 | 28.36% |
| `quota-digits` | 0 | 0.00% | 0 | 0.00% |
| `bpe-128k-ro48` | 0 | 0.00% | 0 | 0.00% |
| `ro70-hyphen` | 2,716 | 86.50% | 108 | 23.03% |
| `quota-hyphen` | 2,715 | 86.46% | 107 | 22.81% |
| `pilot-96k-digits` | 0 | 0.00% | 0 | 0.00% |
| `early-bpe-128k-ro48` | 0 | 0.00% | 0 | 0.00% |
| `ro70-baseline` | 0 | 0.00% | 0 | 0.00% |
| `pilot-96k-hyphen` | 2,527 | 80.48% | 134 | 28.57% |
| `quota-baseline` | 0 | 0.00% | 0 | 0.00% |
| `early-bpe-96k-ro70` | 0 | 0.00% | 0 | 0.00% |
| `pilot-96k-baseline` | 0 | 0.00% | 0 | 0.00% |
| `bpe-96k-ro48` | 0 | 0.00% | 0 | 0.00% |
| `early-bpe-96k-ro48` | 0 | 0.00% | 0 | 0.00% |
| `lab-bpe-64k-aug5` | 0 | 0.00% | 0 | 0.00% |
| `bpe-64k-ro70` | 0 | 0.00% | 0 | 0.00% |
| `early-bpe-64k-ro70` | 0 | 0.00% | 0 | 0.00% |
| `bpe-64k-ro48` | 0 | 0.00% | 0 | 0.00% |
| `early-bpe-64k-ro48` | 0 | 0.00% | 0 | 0.00% |
| `pilot-32k-both` | 2,223 | 70.80% | 88 | 18.76% |
| `lab-rowiki-bpe32k` | 0 | 0.00% | 0 | 0.00% |
| `rai-300m-bpe-32k` | 0 | 0.00% | 0 | 0.00% |
| `lab-bpe-32k-noaug` | 0 | 0.00% | 0 | 0.00% |
| `lab-bpe-32k-aug5` | 0 | 0.00% | 0 | 0.00% |
| `pilot-32k-digits` | 0 | 0.00% | 0 | 0.00% |
| `pilot-32k-hyphen` | 2,223 | 70.80% | 88 | 18.76% |
| `pilot-32k-baseline` | 0 | 0.00% | 0 | 0.00% |
| `lab-unigram-32k-aug5` | 2,022 | 64.39% | 96 | 20.47% |
| `salamandra-2b-256k` | 0 | 0.00% | 0 | 0.00% |
| `eurollm-9b` | 0 | 0.00% | 0 | 0.00% |
| `gemma-2-256k` | 0 | 0.00% | 0 | 0.00% |
| `gemma-3-4b-pt` | 0 | 0.00% | 0 | 0.00% |
| `mistral-tekken-131k` | 0 | 0.00% | 0 | 0.00% |
| `llama-3-8b` | 0 | 0.00% | 0 | 0.00% |
| `llama-3.1-128k` | 0 | 0.00% | 0 | 0.00% |
| `qwen2.5-7b` | 0 | 0.00% | 0 | 0.00% |
| `qwen3-152k` | 0 | 0.00% | 0 | 0.00% |

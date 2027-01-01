# Dependency distances

[Overview](README.md) · [Romanian G2](g2.md) · [Merges and robustness](diagnostics.md) · [Curated gate](gate.md) · [Methods](../../docs/linguistic.md) · [Stable IDs](../../docs/model-index.md) · [Flat JSON](syntax.json) · [X coverage](../structured/coverage.json) · [X packing and gate](x.json)

Romanian shares refer to the tokenizer training mix by character count. SuperBPE A, B and C reserve 32k, 16k and 8k of their 96k entries for second-stage merges. B Reuse changes boundaries using existing IDs. B Unicode adds 512 IDs to B’s vocabulary. In the tables, bold marks the package default, **SuperBPE B Unicode · 65% Romanian · digits + hyphens**, when present.

One position holds one flat ID or a structured X tuple (base, ending, shape, mark). The four X rows follow the flat rows and use SuperBPE B Unicode as their base. X parallel and X adaptive use the same encoding and tie on all input measurements. Position counts measure sequence length only.

Romanian-RRT contains **9,524 sentences**, 218,464 syntactic words and 208,940 non-root arcs in the pinned splits. Distance runs from the first position of the earlier word to the last position of the later word. Both endpoints can share a position, giving distance zero.

[Window misses](#window-misses) · [Relations](#relations) · [Hyphens](#hyphens)

| Tokenizer | Positions | Mean/sent. | Mean dist. | P95 | P99 | P99.9 | Max | Dist. 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 209,878 | 22.04 | 3.20 | 12 | 23 | 42 | 130 | 20,818 |
| SuperBPE A · 65% Romanian · digits + hyphens | 211,468 | 22.20 | 3.23 | 12 | 24 | 42 | 133 | 20,314 |
| SuperBPE B · 70% Romanian · digits + hyphens | 211,537 | 22.21 | 3.21 | 12 | 24 | 43 | 132 | 17,792 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 212,913 | 22.36 | 3.23 | 12 | 24 | 43 | 137 | 17,357 |
| SuperBPE B · 65% Romanian · digits + hyphens | 212,926 | 22.36 | 3.23 | 12 | 24 | 43 | 137 | 17,357 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 212,926 | 22.36 | 3.23 | 12 | 24 | 43 | 137 | 17,357 |
| SuperBPE A · 70% Romanian · standard | 213,858 | 22.45 | 3.28 | 12 | 24 | 44 | 128 | 20,829 |
| SuperBPE A · 65% Romanian · standard | 215,435 | 22.62 | 3.31 | 12 | 24 | 44 | 133 | 20,339 |
| SuperBPE C · 70% Romanian · digits + hyphens | 215,661 | 22.64 | 3.27 | 12 | 24 | 43 | 134 | 14,273 |
| SuperBPE B · 70% Romanian · standard | 215,735 | 22.65 | 3.29 | 12 | 24 | 44 | 132 | 17,667 |
| SuperBPE C · 65% Romanian · digits + hyphens | 216,972 | 22.78 | 3.29 | 12 | 24 | 44 | 137 | 13,919 |
| SuperBPE B · 65% Romanian · standard | 216,973 | 22.78 | 3.31 | 12 | 24 | 45 | 135 | 17,254 |
| SuperBPE C · 70% Romanian · standard | 220,013 | 23.10 | 3.35 | 12 | 25 | 45 | 134 | 14,125 |
| SuperBPE C · 65% Romanian · standard | 221,179 | 23.22 | 3.38 | 12 | 25 | 46 | 138 | 13,759 |
| Neurograf 80k · Romanian normalization | 249,880 | 26.24 | 3.85 | 14 | 28 | 52 | 180 | 115 |
| Neurograf 80k · original | 249,882 | 26.24 | 3.85 | 14 | 28 | 52 | 180 | 115 |
| BPE 96k · 70% Romanian · digits + hyphens | 249,911 | 26.24 | 3.86 | 14 | 28 | 52 | 176 | 275 |
| BPE 96k · 65% Romanian · digits + hyphens | 250,429 | 26.29 | 3.87 | 14 | 28 | 52 | 177 | 277 |
| BPE 128k · 70% Romanian · standard | 250,869 | 26.34 | 3.87 | 14 | 28 | 53 | 177 | 127 |
| Early BPE 128k · 70% Romanian · standard | 252,139 | 26.47 | 3.90 | 14 | 28 | 53 | 174 | 125 |
| BPE 96k · 70% Romanian · digits | 252,474 | 26.51 | 3.90 | 14 | 28 | 52 | 178 | 125 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 252,724 | 26.54 | 3.90 | 14 | 28 | 52 | 185 | 247 |
| BPE 96k · 65% Romanian · digits | 252,927 | 26.56 | 3.91 | 14 | 28 | 52 | 179 | 127 |
| BPE 128k · 47.5% Romanian · standard | 253,798 | 26.65 | 3.93 | 14 | 29 | 53 | 178 | 127 |
| BPE 96k · 70% Romanian · hyphens | 253,960 | 26.67 | 3.94 | 14 | 29 | 53 | 176 | 276 |
| BPE 96k · 65% Romanian · hyphens | 254,418 | 26.71 | 3.95 | 14 | 29 | 54 | 177 | 279 |
| Pilot BPE 96k · Wikipedia · digits | 255,041 | 26.78 | 3.94 | 14 | 29 | 52 | 187 | 95 |
| Early BPE 128k · 47.5% Romanian · standard | 255,635 | 26.84 | 3.97 | 15 | 29 | 54 | 176 | 125 |
| BPE 96k (released) · 70% Romanian · standard | 256,491 | 26.93 | 3.99 | 15 | 29 | 54 | 178 | 125 |
| Pilot BPE 96k · Wikipedia · hyphens | 256,740 | 26.96 | 3.98 | 15 | 29 | 53 | 184 | 251 |
| BPE 96k · 65% Romanian · standard | 256,905 | 26.97 | 3.99 | 15 | 29 | 54 | 179 | 127 |
| Early BPE 96k · 70% Romanian · standard | 257,510 | 27.04 | 4.01 | 15 | 29 | 54 | 178 | 121 |
| Pilot BPE 96k · Wikipedia · standard | 259,066 | 27.20 | 4.02 | 15 | 29 | 54 | 186 | 95 |
| BPE 96k · 47.5% Romanian · standard | 260,343 | 27.34 | 4.07 | 15 | 29 | 54 | 179 | 126 |
| Early BPE 96k · 47.5% Romanian · standard | 261,712 | 27.48 | 4.10 | 15 | 30 | 55 | 178 | 124 |
| Lab BPE 64,512 · 5% stripped copies | 265,385 | 27.86 | 4.15 | 15 | 30 | 54 | 198 | 2 |
| BPE 64k · 70% Romanian · standard | 266,183 | 27.95 | 4.19 | 15 | 30 | 55 | 186 | 119 |
| Early BPE 64k · 70% Romanian · standard | 266,995 | 28.03 | 4.20 | 15 | 30 | 55 | 186 | 118 |
| BPE 64k · 47.5% Romanian · standard | 271,527 | 28.51 | 4.30 | 16 | 31 | 57 | 187 | 122 |
| Early BPE 64k · 47.5% Romanian · standard | 272,776 | 28.64 | 4.32 | 16 | 31 | 57 | 185 | 118 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 286,695 | 30.10 | 4.59 | 16 | 32 | 58 | 214 | 101 |
| Lab BPE 32,768 · full Wikipedia refit | 287,195 | 30.15 | 4.60 | 16 | 32 | 58 | 213 | 1 |
| RAI Lab 300M · released BPE 32,768 | 287,195 | 30.15 | 4.60 | 16 | 32 | 58 | 213 | 1 |
| Lab BPE 32,768 · no augmentation | 287,411 | 30.18 | 4.60 | 16 | 32 | 58 | 215 | 1 |
| Lab BPE 32,768 · 5% stripped copies | 287,899 | 30.23 | 4.61 | 16 | 32 | 58 | 214 | 1 |
| Pilot BPE 32k · Wikipedia · digits | 288,789 | 30.32 | 4.63 | 16 | 32 | 58 | 216 | 10 |
| Pilot BPE 32k · Wikipedia · hyphens | 290,076 | 30.46 | 4.66 | 17 | 33 | 60 | 213 | 101 |
| Pilot BPE 32k · Wikipedia · standard | 292,184 | 30.68 | 4.70 | 17 | 33 | 60 | 215 | 10 |
| Lab Unigram 32,768 · 5% stripped copies | 296,826 | 31.17 | 4.83 | 17 | 34 | 61 | 224 | 1,328 |
| Salamandra 2B | 306,141 | 32.14 | 5.04 | 18 | 35 | 64 | 218 | 2 |
| EuroLLM 9B | 350,021 | 36.75 | 5.98 | 20 | 40 | 73 | 252 | 2 |
| RoGemma 2 9B · OpenLLM-Ro | 353,740 | 37.14 | 6.06 | 21 | 40 | 74 | 254 | 3 |
| Gemma 3 4B | 359,501 | 37.75 | 6.18 | 21 | 41 | 75 | 255 | 3 |
| Mistral Nemo · Tekken | 373,629 | 39.23 | 6.48 | 22 | 43 | 78 | 272 | 121 |
| Llama 3 8B | 422,682 | 44.38 | 7.50 | 25 | 49 | 89 | 309 | 121 |
| RoLlama 3.1 8B · OpenLLM-Ro | 422,682 | 44.38 | 7.50 | 25 | 49 | 89 | 309 | 121 |
| Qwen 2.5 7B | 428,115 | 44.95 | 7.62 | 25 | 49 | 90 | 312 | 120 |
| Qwen 3 8B | 428,115 | 44.95 | 7.62 | 25 | 49 | 90 | 312 | 120 |
| SuperBPE+ X | 193,292 | 20.30 | 3.01 | 11 | 22 | 40 | 128 | 17,970 |
| SuperBPE+ X learned | 191,062 | 20.06 | 2.96 | 11 | 22 | 40 | 126 | 17,988 |
| SuperBPE+ X adaptive | 191,556 | 20.11 | 2.97 | 11 | 22 | 40 | 126 | 17,988 |
| SuperBPE+ X parallel | 191,556 | 20.11 | 2.97 | 11 | 22 | 40 | 126 | 17,988 |

## Window misses

A causal sliding window of W positions includes the current position. The table counts arcs with distance ≥ W. Exact counts show rare misses even when percentage coverage rounds to 100%. These are single-layer distances within sentences.

| Tokenizer | W = 16 | W = 32 | W = 64 | W = 128 | W = 256 | W = 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 6,326 | 655 | 42 | 1 | 0 | 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 6,403 | 684 | 40 | 1 | 0 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 6,436 | 686 | 42 | 1 | 0 | 0 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 6,510 | 703 | 40 | 1 | 0 | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 6,514 | 703 | 40 | 1 | 0 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 6,514 | 703 | 40 | 1 | 0 | 0 |
| SuperBPE A · 70% Romanian · standard | 6,628 | 750 | 49 | 1 | 0 | 0 |
| SuperBPE A · 65% Romanian · standard | 6,734 | 770 | 47 | 1 | 0 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 6,674 | 736 | 45 | 1 | 0 | 0 |
| SuperBPE B · 70% Romanian · standard | 6,762 | 781 | 50 | 1 | 0 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 6,748 | 750 | 49 | 1 | 0 | 0 |
| SuperBPE B · 65% Romanian · standard | 6,847 | 797 | 48 | 1 | 0 | 0 |
| SuperBPE C · 70% Romanian · standard | 7,016 | 836 | 53 | 1 | 0 | 0 |
| SuperBPE C · 65% Romanian · standard | 7,113 | 850 | 57 | 1 | 0 | 0 |
| Neurograf 80k · Romanian normalization | 8,979 | 1,365 | 88 | 3 | 0 | 0 |
| Neurograf 80k · original | 8,979 | 1,365 | 88 | 3 | 0 | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 9,012 | 1,390 | 93 | 3 | 0 | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 9,045 | 1,399 | 93 | 3 | 0 | 0 |
| BPE 128k · 70% Romanian · standard | 9,108 | 1,439 | 106 | 6 | 0 | 0 |
| Early BPE 128k · 70% Romanian · standard | 9,174 | 1,457 | 105 | 5 | 0 | 0 |
| BPE 96k · 70% Romanian · digits | 9,152 | 1,425 | 95 | 3 | 0 | 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 9,137 | 1,381 | 93 | 4 | 0 | 0 |
| BPE 96k · 65% Romanian · digits | 9,185 | 1,427 | 94 | 3 | 0 | 0 |
| BPE 128k · 47.5% Romanian · standard | 9,309 | 1,471 | 109 | 6 | 0 | 0 |
| BPE 96k · 70% Romanian · hyphens | 9,332 | 1,517 | 112 | 6 | 0 | 0 |
| BPE 96k · 65% Romanian · hyphens | 9,366 | 1,524 | 113 | 6 | 0 | 0 |
| Pilot BPE 96k · Wikipedia · digits | 9,259 | 1,419 | 94 | 4 | 0 | 0 |
| Early BPE 128k · 47.5% Romanian · standard | 9,387 | 1,515 | 112 | 5 | 0 | 0 |
| BPE 96k (released) · 70% Romanian · standard | 9,463 | 1,553 | 115 | 6 | 0 | 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 9,455 | 1,517 | 111 | 6 | 0 | 0 |
| BPE 96k · 65% Romanian · standard | 9,495 | 1,551 | 115 | 6 | 0 | 0 |
| Early BPE 96k · 70% Romanian · standard | 9,523 | 1,579 | 115 | 6 | 0 | 0 |
| Pilot BPE 96k · Wikipedia · standard | 9,576 | 1,557 | 112 | 6 | 0 | 0 |
| BPE 96k · 47.5% Romanian · standard | 9,717 | 1,627 | 122 | 6 | 0 | 0 |
| Early BPE 96k · 47.5% Romanian · standard | 9,802 | 1,661 | 125 | 6 | 0 | 0 |
| Lab BPE 64,512 · 5% stripped copies | 9,896 | 1,646 | 103 | 5 | 0 | 0 |
| BPE 64k · 70% Romanian · standard | 10,133 | 1,766 | 133 | 7 | 0 | 0 |
| Early BPE 64k · 70% Romanian · standard | 10,157 | 1,792 | 130 | 6 | 0 | 0 |
| BPE 64k · 47.5% Romanian · standard | 10,466 | 1,914 | 138 | 7 | 0 | 0 |
| Early BPE 64k · 47.5% Romanian · standard | 10,563 | 1,958 | 143 | 8 | 0 | 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 11,362 | 2,253 | 157 | 11 | 0 | 0 |
| Lab BPE 32,768 · full Wikipedia refit | 11,371 | 2,223 | 144 | 8 | 0 | 0 |
| RAI Lab 300M · released BPE 32,768 | 11,371 | 2,223 | 144 | 8 | 0 | 0 |
| Lab BPE 32,768 · no augmentation | 11,390 | 2,235 | 144 | 8 | 0 | 0 |
| Lab BPE 32,768 · 5% stripped copies | 11,418 | 2,251 | 148 | 8 | 0 | 0 |
| Pilot BPE 32k · Wikipedia · digits | 11,479 | 2,303 | 156 | 11 | 0 | 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 11,610 | 2,363 | 175 | 12 | 0 | 0 |
| Pilot BPE 32k · Wikipedia · standard | 11,723 | 2,410 | 178 | 13 | 0 | 0 |
| Lab Unigram 32,768 · 5% stripped copies | 12,168 | 2,598 | 184 | 11 | 0 | 0 |
| Salamandra 2B | 12,779 | 2,883 | 217 | 15 | 0 | 0 |
| EuroLLM 9B | 15,721 | 4,306 | 338 | 23 | 0 | 0 |
| RoGemma 2 9B · OpenLLM-Ro | 15,941 | 4,391 | 346 | 24 | 0 | 0 |
| Gemma 3 4B | 16,296 | 4,590 | 369 | 24 | 0 | 0 |
| Mistral Nemo · Tekken | 17,263 | 5,056 | 432 | 28 | 1 | 0 |
| Llama 3 8B | 20,691 | 6,735 | 734 | 50 | 1 | 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 20,691 | 6,735 | 734 | 50 | 1 | 0 |
| Qwen 2.5 7B | 21,099 | 6,937 | 788 | 51 | 1 | 0 |
| Qwen 3 8B | 21,099 | 6,937 | 788 | 51 | 1 | 0 |
| SuperBPE+ X | 5,446 | 515 | 31 | 1 | 0 | 0 |
| SuperBPE+ X learned | 5,301 | 495 | 28 | 0 | 0 | 0 |
| SuperBPE+ X adaptive | 5,336 | 498 | 28 | 0 | 0 | 0 |
| SuperBPE+ X parallel | 5,336 | 498 | 28 | 0 | 0 | 0 |

## Relations

99th-percentile distance in positions by dependency family. Subtypes inherit the main relation.

| Tokenizer | Clitics / aux. | Nominal | Verbal args. | Clauses | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 4 | 8 | 19 | 27 | 31 |
| SuperBPE A · 65% Romanian · digits + hyphens | 4 | 8 | 19 | 26 | 31 |
| SuperBPE B · 70% Romanian · digits + hyphens | 4 | 8 | 19 | 26 | 31 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 4 | 8 | 19 | 27 | 32 |
| SuperBPE B · 65% Romanian · digits + hyphens | 4 | 8 | 19 | 27 | 32 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 4 | 8 | 19 | 27 | 32 |
| SuperBPE A · 70% Romanian · standard | 4 | 9 | 19 | 27 | 32 |
| SuperBPE A · 65% Romanian · standard | 5 | 9 | 19 | 27 | 32 |
| SuperBPE C · 70% Romanian · digits + hyphens | 4 | 8 | 19 | 27 | 32 |
| SuperBPE B · 70% Romanian · standard | 4 | 9 | 19 | 28 | 32 |
| SuperBPE C · 65% Romanian · digits + hyphens | 4 | 8 | 19 | 27 | 32 |
| SuperBPE B · 65% Romanian · standard | 4 | 9 | 19 | 28 | 32 |
| SuperBPE C · 70% Romanian · standard | 4 | 9 | 20 | 28 | 33 |
| SuperBPE C · 65% Romanian · standard | 4 | 9 | 20 | 28 | 33 |
| Neurograf 80k · Romanian normalization | 5 | 9 | 22 | 32 | 38 |
| Neurograf 80k · original | 5 | 9 | 22 | 32 | 38 |
| BPE 96k · 70% Romanian · digits + hyphens | 5 | 9 | 22 | 32 | 37 |
| BPE 96k · 65% Romanian · digits + hyphens | 5 | 9 | 22 | 32 | 37 |
| BPE 128k · 70% Romanian · standard | 5 | 10 | 22 | 32 | 38 |
| Early BPE 128k · 70% Romanian · standard | 5 | 10 | 23 | 32 | 38 |
| BPE 96k · 70% Romanian · digits | 5 | 9 | 22 | 32 | 38 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 5 | 9 | 22 | 32 | 37 |
| BPE 96k · 65% Romanian · digits | 5 | 9 | 22 | 32 | 38 |
| BPE 128k · 47.5% Romanian · standard | 5 | 10 | 23 | 33 | 38 |
| BPE 96k · 70% Romanian · hyphens | 5 | 10 | 23 | 33 | 38 |
| BPE 96k · 65% Romanian · hyphens | 5 | 10 | 23 | 33 | 39 |
| Pilot BPE 96k · Wikipedia · digits | 5 | 9 | 23 | 32 | 38 |
| Early BPE 128k · 47.5% Romanian · standard | 5 | 10 | 23 | 33 | 39 |
| BPE 96k (released) · 70% Romanian · standard | 5 | 10 | 23 | 33 | 39 |
| Pilot BPE 96k · Wikipedia · hyphens | 5 | 10 | 23 | 33 | 38 |
| BPE 96k · 65% Romanian · standard | 5 | 10 | 23 | 33 | 39 |
| Early BPE 96k · 70% Romanian · standard | 5 | 10 | 23 | 33 | 39 |
| Pilot BPE 96k · Wikipedia · standard | 5 | 10 | 23 | 33 | 39 |
| BPE 96k · 47.5% Romanian · standard | 5 | 10 | 24 | 34 | 39 |
| Early BPE 96k · 47.5% Romanian · standard | 5 | 10 | 24 | 34 | 39 |
| Lab BPE 64,512 · 5% stripped copies | 6 | 9 | 23 | 33 | 39 |
| BPE 64k · 70% Romanian · standard | 6 | 11 | 24 | 34 | 40 |
| Early BPE 64k · 70% Romanian · standard | 5 | 11 | 24 | 35 | 40 |
| BPE 64k · 47.5% Romanian · standard | 6 | 11 | 25 | 35 | 41 |
| Early BPE 64k · 47.5% Romanian · standard | 6 | 11 | 25 | 35 | 41 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 6 | 10 | 26 | 36 | 43 |
| Lab BPE 32,768 · full Wikipedia refit | 6 | 10 | 25 | 36 | 42 |
| RAI Lab 300M · released BPE 32,768 | 6 | 10 | 25 | 36 | 42 |
| Lab BPE 32,768 · no augmentation | 6 | 10 | 25 | 36 | 42 |
| Lab BPE 32,768 · 5% stripped copies | 6 | 10 | 25 | 36 | 42 |
| Pilot BPE 32k · Wikipedia · digits | 6 | 10 | 26 | 36 | 43 |
| Pilot BPE 32k · Wikipedia · hyphens | 6 | 11 | 26 | 37 | 43 |
| Pilot BPE 32k · Wikipedia · standard | 6 | 11 | 26 | 37 | 44 |
| Lab Unigram 32,768 · 5% stripped copies | 6 | 11 | 26 | 37 | 45 |
| Salamandra 2B | 6 | 12 | 28 | 39 | 46 |
| EuroLLM 9B | 7 | 13 | 32 | 45 | 53 |
| RoGemma 2 9B · OpenLLM-Ro | 7 | 13 | 32 | 45 | 53 |
| Gemma 3 4B | 7 | 13 | 33 | 46 | 54 |
| Mistral Nemo · Tekken | 8 | 14 | 34 | 48 | 57 |
| Llama 3 8B | 9 | 16 | 39 | 54 | 65 |
| RoLlama 3.1 8B · OpenLLM-Ro | 9 | 16 | 39 | 54 | 65 |
| Qwen 2.5 7B | 9 | 16 | 39 | 55 | 66 |
| Qwen 3 8B | 9 | 16 | 39 | 55 | 66 |
| SuperBPE+ X | 4 | 8 | 18 | 25 | 29 |
| SuperBPE+ X learned | 4 | 7 | 17 | 25 | 29 |
| SuperBPE+ X adaptive | 4 | 7 | 17 | 25 | 29 |
| SuperBPE+ X parallel | 4 | 7 | 17 | 25 | 29 |

## Hyphens

A position crosses a hyphen when it covers both surrounding letters. Among letter-flanked hyphens, 3,140 fall at syntactic word boundaries and 469 inside a word. Crossing can reduce fragmentation while combining distinct syntactic words.

| Tokenizer | Between words | Share | Within a word | Share |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 2,647 | 84.30% | 92 | 19.62% |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,642 | 84.14% | 84 | 17.91% |
| SuperBPE B · 70% Romanian · digits + hyphens | 2,692 | 85.73% | 98 | 20.90% |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,695 | 85.83% | 96 | 20.47% |
| SuperBPE B · 65% Romanian · digits + hyphens | 2,695 | 85.83% | 96 | 20.47% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,695 | 85.83% | 96 | 20.47% |
| SuperBPE A · 70% Romanian · standard | 2,367 | 75.38% | 70 | 14.93% |
| SuperBPE A · 65% Romanian · standard | 2,370 | 75.48% | 71 | 15.14% |
| SuperBPE C · 70% Romanian · digits + hyphens | 2,703 | 86.08% | 106 | 22.60% |
| SuperBPE B · 70% Romanian · standard | 2,242 | 71.40% | 51 | 10.87% |
| SuperBPE C · 65% Romanian · digits + hyphens | 2,701 | 86.02% | 102 | 21.75% |
| SuperBPE B · 65% Romanian · standard | 2,254 | 71.78% | 52 | 11.09% |
| SuperBPE C · 70% Romanian · standard | 2,115 | 67.36% | 39 | 8.32% |
| SuperBPE C · 65% Romanian · standard | 2,121 | 67.55% | 38 | 8.10% |
| Neurograf 80k · Romanian normalization | 0 | 0.00% | 0 | 0.00% |
| Neurograf 80k · original | 0 | 0.00% | 0 | 0.00% |
| BPE 96k · 70% Romanian · digits + hyphens | 2,716 | 86.50% | 107 | 22.81% |
| BPE 96k · 65% Romanian · digits + hyphens | 2,711 | 86.34% | 106 | 22.60% |
| BPE 128k · 70% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Early BPE 128k · 70% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| BPE 96k · 70% Romanian · digits | 0 | 0.00% | 0 | 0.00% |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 2,525 | 80.41% | 133 | 28.36% |
| BPE 96k · 65% Romanian · digits | 0 | 0.00% | 0 | 0.00% |
| BPE 128k · 47.5% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| BPE 96k · 70% Romanian · hyphens | 2,716 | 86.50% | 108 | 23.03% |
| BPE 96k · 65% Romanian · hyphens | 2,715 | 86.46% | 107 | 22.81% |
| Pilot BPE 96k · Wikipedia · digits | 0 | 0.00% | 0 | 0.00% |
| Early BPE 128k · 47.5% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| BPE 96k (released) · 70% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Pilot BPE 96k · Wikipedia · hyphens | 2,527 | 80.48% | 134 | 28.57% |
| BPE 96k · 65% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Early BPE 96k · 70% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Pilot BPE 96k · Wikipedia · standard | 0 | 0.00% | 0 | 0.00% |
| BPE 96k · 47.5% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Early BPE 96k · 47.5% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Lab BPE 64,512 · 5% stripped copies | 0 | 0.00% | 0 | 0.00% |
| BPE 64k · 70% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Early BPE 64k · 70% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| BPE 64k · 47.5% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Early BPE 64k · 47.5% Romanian · standard | 0 | 0.00% | 0 | 0.00% |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 2,223 | 70.80% | 88 | 18.76% |
| Lab BPE 32,768 · full Wikipedia refit | 0 | 0.00% | 0 | 0.00% |
| RAI Lab 300M · released BPE 32,768 | 0 | 0.00% | 0 | 0.00% |
| Lab BPE 32,768 · no augmentation | 0 | 0.00% | 0 | 0.00% |
| Lab BPE 32,768 · 5% stripped copies | 0 | 0.00% | 0 | 0.00% |
| Pilot BPE 32k · Wikipedia · digits | 0 | 0.00% | 0 | 0.00% |
| Pilot BPE 32k · Wikipedia · hyphens | 2,223 | 70.80% | 88 | 18.76% |
| Pilot BPE 32k · Wikipedia · standard | 0 | 0.00% | 0 | 0.00% |
| Lab Unigram 32,768 · 5% stripped copies | 2,022 | 64.39% | 96 | 20.47% |
| Salamandra 2B | 0 | 0.00% | 0 | 0.00% |
| EuroLLM 9B | 0 | 0.00% | 0 | 0.00% |
| RoGemma 2 9B · OpenLLM-Ro | 0 | 0.00% | 0 | 0.00% |
| Gemma 3 4B | 0 | 0.00% | 0 | 0.00% |
| Mistral Nemo · Tekken | 0 | 0.00% | 0 | 0.00% |
| Llama 3 8B | 0 | 0.00% | 0 | 0.00% |
| RoLlama 3.1 8B · OpenLLM-Ro | 0 | 0.00% | 0 | 0.00% |
| Qwen 2.5 7B | 0 | 0.00% | 0 | 0.00% |
| Qwen 3 8B | 0 | 0.00% | 0 | 0.00% |
| SuperBPE+ X | 2,695 | 85.83% | 96 | 20.47% |
| SuperBPE+ X learned | 2,695 | 85.83% | 96 | 20.47% |
| SuperBPE+ X adaptive | 2,695 | 85.83% | 96 | 20.47% |
| SuperBPE+ X parallel | 2,695 | 85.83% | 96 | 20.47% |

# Matched Romanian evaluation

The package loads **SuperBPE B Unicode · 65% Romanian · digits + hyphens** by default. The released RAI reference is **BPE 96k (released) · 70% Romanian · standard**. [Architecture](../README.md#how-superbpe-works) · [Tokenizer files](../docs/model-index.md)

Every row uses the same original document boundaries, raw whitespace and RAI normalization. W256 is the number of whitespace words implied by the pooled fertility at 256 IDs. P99 measures dependency distance in tokens on Romanian RRT. G2 is tokens per word on 704 words. The saved column compares token counts with the released BPE reference above. A lossy document failed exact decoding against its normalized input.

Characters, words and UTF-8 bytes use pooled totals. [Paired tests for the full 67](efficiency/comparisons.md#romanian-documents) · [Separate 3,806-document G2 bake-off](g2-bakeoff/README.md)

| Tokenizer | Vocab | Public IDs ↓ | IDs/word ↓ | Chars/ID ↑ | Bytes/ID ↑ | W256 ↑ | G2 ↓ | P99 ↓ | Saved | Lossy docs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE A · 65% Romanian · digits + hyphens** | 96,000 | 2,235,267 | 1.396 | 4.969 | 5.22 | 183.4 | 1.107 | 24 | +15.73% | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 96,000 | 2,239,366 | 1.399 | 4.960 | 5.21 | 183.0 | 1.102 | 23 | +15.58% | 0 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 96,512 | 2,240,189 | 1.399 | 4.958 | 5.21 | 183.0 | 1.121 | 24 | +15.54% | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 96,000 | 2,241,911 | 1.400 | 4.954 | 5.21 | 182.8 | 1.121 | 24 | +15.48% | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 96,000 | 2,241,911 | 1.400 | 4.954 | 5.21 | 182.8 | 1.121 | 24 | +15.48% | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 96,000 | 2,242,420 | 1.401 | 4.953 | 5.20 | 182.8 | 1.112 | 24 | +15.46% | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 96,000 | 2,269,227 | 1.417 | 4.895 | 5.14 | 180.6 | 1.128 | 24 | +14.45% | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 96,000 | 2,271,295 | 1.419 | 4.890 | 5.14 | 180.5 | 1.118 | 24 | +14.37% | 0 |
| SuperBPE A · 65% Romanian · standard | 96,000 | 2,332,905 | 1.457 | 4.761 | 5.00 | 175.7 | 1.125 | 24 | +12.05% | 0 |
| SuperBPE A · 70% Romanian · standard | 96,000 | 2,336,254 | 1.459 | 4.754 | 5.00 | 175.4 | 1.121 | 24 | +11.92% | 0 |
| SuperBPE B · 70% Romanian · standard | 96,000 | 2,341,885 | 1.463 | 4.743 | 4.98 | 175.0 | 1.133 | 24 | +11.71% | 0 |
| SuperBPE B · 65% Romanian · standard | 96,000 | 2,342,521 | 1.463 | 4.742 | 4.98 | 175.0 | 1.136 | 24 | +11.69% | 0 |
| SuperBPE C · 65% Romanian · standard | 96,000 | 2,371,093 | 1.481 | 4.684 | 4.92 | 172.9 | 1.142 | 25 | +10.61% | 0 |
| SuperBPE C · 70% Romanian · standard | 96,000 | 2,373,149 | 1.482 | 4.680 | 4.92 | 172.7 | 1.136 | 25 | +10.53% | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 96,000 | 2,531,339 | 1.581 | 4.388 | 4.61 | 161.9 | 1.263 | 28 | +4.57% | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 96,000 | 2,538,805 | 1.586 | 4.375 | 4.60 | 161.5 | 1.254 | 28 | +4.29% | 0 |
| BPE 96k · 65% Romanian · digits | 96,000 | 2,547,233 | 1.591 | 4.360 | 4.58 | 160.9 | 1.268 | 28 | +3.97% | 0 |
| BPE 96k · 70% Romanian · digits | 96,000 | 2,554,769 | 1.596 | 4.348 | 4.57 | 160.4 | 1.261 | 28 | +3.69% | 0 |
| BPE 128k · 70% Romanian · standard | 128,000 | 2,595,127 | 1.621 | 4.280 | 4.50 | 157.9 | 1.253 | 28 | +2.16% | 0 |
| BPE 128k · 47.5% Romanian · standard | 128,000 | 2,608,362 | 1.629 | 4.258 | 4.47 | 157.1 | 1.274 | 29 | +1.66% | 0 |
| Early BPE 128k · 70% Romanian · standard | 128,000 | 2,620,677 | 1.637 | 4.238 | 4.45 | 156.4 | 1.257 | 28 | +1.20% | 0 |
| BPE 96k · 65% Romanian · hyphens | 96,000 | 2,629,904 | 1.643 | 4.223 | 4.44 | 155.9 | 1.277 | 29 | +0.85% | 0 |
| BPE 96k · 70% Romanian · hyphens | 96,000 | 2,636,909 | 1.647 | 4.212 | 4.43 | 155.4 | 1.271 | 29 | +0.59% | 0 |
| Early BPE 128k · 47.5% Romanian · standard | 128,000 | 2,644,439 | 1.652 | 4.200 | 4.41 | 155.0 | 1.278 | 29 | +0.30% | 0 |
| BPE 96k · 65% Romanian · standard | 96,000 | 2,645,566 | 1.652 | 4.198 | 4.41 | 154.9 | 1.283 | 29 | +0.26% | 0 |
| BPE 96k (released) · 70% Romanian · standard | 96,000 | 2,652,516 | 1.657 | 4.187 | 4.40 | 154.5 | 1.278 | 29 | +0.00% | 0 |
| BPE 96k · 47.5% Romanian · standard | 96,000 | 2,670,829 | 1.668 | 4.159 | 4.37 | 153.5 | 1.308 | 29 | -0.69% | 0 |
| Early BPE 96k · 70% Romanian · standard | 96,000 | 2,675,336 | 1.671 | 4.152 | 4.36 | 153.2 | 1.290 | 29 | -0.86% | 0 |
| Early BPE 96k · 47.5% Romanian · standard | 96,000 | 2,705,268 | 1.690 | 4.106 | 4.31 | 151.5 | 1.312 | 30 | -1.99% | 0 |
| BPE 64k · 70% Romanian · standard | 64,000 | 2,751,987 | 1.719 | 4.036 | 4.24 | 148.9 | 1.335 | 30 | -3.75% | 0 |
| Early BPE 64k · 70% Romanian · standard | 64,000 | 2,770,865 | 1.731 | 4.009 | 4.21 | 147.9 | 1.338 | 30 | -4.46% | 0 |
| BPE 64k · 47.5% Romanian · standard | 64,000 | 2,777,941 | 1.735 | 3.998 | 4.20 | 147.6 | 1.362 | 31 | -4.73% | 0 |
| Early BPE 64k · 47.5% Romanian · standard | 64,000 | 2,808,976 | 1.754 | 3.954 | 4.15 | 145.9 | 1.372 | 31 | -5.90% | 0 |
| Salamandra 2B | 256,000 | 3,032,028 | 1.894 | 3.663 | 3.85 | 135.2 | 1.607 | 35 | -14.31% | 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 96,000 | 3,080,807 | 1.924 | 3.605 | 3.79 | 133.0 | 1.342 | 28 | -16.15% | 0 |
| Pilot BPE 96k · Wikipedia · digits | 96,000 | 3,096,415 | 1.934 | 3.587 | 3.77 | 132.4 | 1.347 | 29 | -16.74% | 0 |
| Lab BPE 64,512 · 5% stripped copies | 64,512 | 3,173,031 | 1.982 | 3.500 | 3.68 | 129.2 | 1.411 | 30 | -19.62% | 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 96,000 | 3,179,953 | 1.986 | 3.493 | 3.67 | 128.9 | 1.357 | 29 | -19.88% | 0 |
| Neurograf 80k · original | 80,192 | 3,189,656 | 1.992 | 3.482 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| Neurograf 80k · Romanian normalization | 80,192 | 3,189,656 | 1.992 | 3.482 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| Pilot BPE 96k · Wikipedia · standard | 96,000 | 3,195,479 | 1.996 | 3.476 | 3.65 | 128.3 | 1.359 | 29 | -20.47% | 0 |
| Lab Unigram 32,768 · 5% stripped copies | 32,768 | 3,358,385 | 2.097 | 3.307 | 3.48 | 122.1 | 1.621 | 34 | -26.61% | 332 |
| Lab BPE 32,768 · full Wikipedia refit | 32,768 | 3,359,883 | 2.098 | 3.306 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| RAI Lab 300M · released BPE 32,768 | 32,768 | 3,359,883 | 2.098 | 3.306 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| Lab BPE 32,768 · no augmentation | 32,768 | 3,360,855 | 2.099 | 3.305 | 3.47 | 122.0 | 1.544 | 32 | -26.70% | 0 |
| Lab BPE 32,768 · 5% stripped copies | 32,768 | 3,363,326 | 2.101 | 3.302 | 3.47 | 121.9 | 1.546 | 32 | -26.80% | 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 32,000 | 3,378,168 | 2.110 | 3.288 | 3.45 | 121.3 | 1.544 | 32 | -27.36% | 0 |
| RoGemma 2 9B · OpenLLM-Ro | 256,000 | 3,378,865 | 2.110 | 3.287 | 3.45 | 121.3 | 1.834 | 40 | -27.38% | 0 |
| Pilot BPE 32k · Wikipedia · digits | 32,000 | 3,390,441 | 2.118 | 3.276 | 3.44 | 120.9 | 1.546 | 32 | -27.82% | 0 |
| Gemma 3 4B | 262,145 | 3,469,751 | 2.167 | 3.201 | 3.36 | 118.1 | 1.864 | 41 | -30.81% | 0 |
| EuroLLM 9B | 128,000 | 3,469,953 | 2.167 | 3.201 | 3.36 | 118.1 | 1.822 | 40 | -30.82% | 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 32,000 | 3,470,240 | 2.167 | 3.201 | 3.36 | 118.1 | 1.555 | 33 | -30.83% | 0 |
| Pilot BPE 32k · Wikipedia · standard | 32,000 | 3,482,555 | 2.175 | 3.189 | 3.35 | 117.7 | 1.558 | 33 | -31.29% | 0 |
| Mistral Nemo · Tekken | 131,072 | 3,516,480 | 2.196 | 3.159 | 3.32 | 116.6 | 1.930 | 43 | -32.57% | 0 |
| Llama 3 8B | 128,256 | 3,817,562 | 2.384 | 2.909 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 128,256 | 3,817,562 | 2.384 | 2.909 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| Qwen 2.5 7B | 151,665 | 3,931,456 | 2.455 | 2.825 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |
| Qwen 3 8B | 151,669 | 3,931,456 | 2.455 | 2.825 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |

## Coverage variants of SuperBPE B

SuperBPE B Reuse replaces selected pairs of partial UTF-8 tokens with two complete tokens from the existing vocabulary. SuperBPE B Unicode adds 512 IDs for complete UTF-8 sequences. The table compares both with the 96k SuperBPE B tokenizer. Negative values mean fewer tokens. The last two columns count documents whose original text took fewer or more tokens than SuperBPE B.

| Tokenizer | Vocab | Wiki | Books | Legal | Total | Collapsed | Shorter | Longer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 96,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 96,512 | -1,335 | -96 | -291 | -1,722 | -1,720 | 199 | 0 |

SuperBPE B Reuse matched SuperBPE B’s token count on every document. Their [ordered ID digests](public.json) differ in all three domains. Equal lengths do not imply identical token sequences.

## Layout sensitivity and coverage

Collapsed replaces every run of at least two spaces, tabs or nonbreaking spaces by one ASCII space. Active counts distinct IDs on the original documents. Triples counts standalone ASCII strings `000`–`999` encoded as one ID.

| Tokenizer | Wiki | Books | Legal | Collapsed | Active | Triples | UD tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 1,089,042 | 425,473 | 720,752 | 2,195,082 | 61,930 | 798 | 211,468 |
| SuperBPE A · 70% Romanian · digits + hyphens | 1,088,001 | 425,473 | 725,892 | 2,190,249 | 62,779 | 515 | 209,878 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 1,088,770 | 426,878 | 724,541 | 2,200,474 | 62,159 | 1,000 | 212,913 |
| SuperBPE B · 65% Romanian · digits + hyphens | 1,090,105 | 426,974 | 724,832 | 2,202,194 | 62,000 | 1,000 | 212,926 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 1,090,105 | 426,974 | 724,832 | 2,202,194 | 62,002 | 1,000 | 212,926 |
| SuperBPE B · 70% Romanian · digits + hyphens | 1,088,001 | 426,005 | 728,414 | 2,195,476 | 62,634 | 824 | 211,537 |
| SuperBPE C · 65% Romanian · digits + hyphens | 1,101,840 | 432,426 | 734,961 | 2,229,449 | 61,146 | 1,000 | 216,972 |
| SuperBPE C · 70% Romanian · digits + hyphens | 1,100,086 | 431,462 | 739,747 | 2,224,487 | 61,618 | 950 | 215,661 |
| SuperBPE A · 65% Romanian · standard | 1,156,418 | 426,432 | 750,055 | 2,292,730 | 61,485 | 0 | 215,435 |
| SuperBPE A · 70% Romanian · standard | 1,154,869 | 426,632 | 754,753 | 2,287,170 | 62,430 | 0 | 213,858 |
| SuperBPE B · 70% Romanian · standard | 1,156,130 | 427,915 | 757,840 | 2,294,948 | 62,106 | 0 | 215,735 |
| SuperBPE B · 65% Romanian · standard | 1,159,024 | 428,976 | 754,521 | 2,302,806 | 61,406 | 0 | 216,973 |
| SuperBPE C · 65% Romanian · standard | 1,171,195 | 435,244 | 764,654 | 2,331,305 | 60,535 | 0 | 221,179 |
| SuperBPE C · 70% Romanian · standard | 1,169,808 | 434,206 | 769,135 | 2,326,325 | 60,940 | 0 | 220,013 |
| BPE 96k · 65% Romanian · digits + hyphens | 1,229,133 | 489,951 | 812,255 | 2,491,196 | 59,318 | 1,000 | 250,429 |
| BPE 96k · 70% Romanian · digits + hyphens | 1,230,502 | 489,894 | 818,409 | 2,491,283 | 59,535 | 997 | 249,911 |
| BPE 96k · 65% Romanian · digits | 1,235,795 | 498,375 | 813,063 | 2,507,091 | 59,221 | 1,000 | 252,927 |
| BPE 96k · 70% Romanian · digits | 1,237,019 | 498,167 | 819,583 | 2,507,247 | 59,375 | 999 | 252,474 |
| BPE 128k · 70% Romanian · standard | 1,273,021 | 487,890 | 834,216 | 2,547,643 | 70,454 | 0 | 250,869 |
| BPE 128k · 47.5% Romanian · standard | 1,280,039 | 494,889 | 833,434 | 2,568,646 | 66,008 | 0 | 253,798 |
| Early BPE 128k · 70% Romanian · standard | 1,283,651 | 490,913 | 846,113 | 2,563,305 | 68,084 | 0 | 252,139 |
| BPE 96k · 65% Romanian · hyphens | 1,297,380 | 490,916 | 841,608 | 2,589,762 | 58,699 | 0 | 254,418 |
| BPE 96k · 70% Romanian · hyphens | 1,298,782 | 490,823 | 847,304 | 2,589,387 | 58,900 | 0 | 253,960 |
| Early BPE 128k · 47.5% Romanian · standard | 1,289,550 | 498,972 | 855,917 | 2,587,083 | 63,329 | 0 | 255,635 |
| BPE 96k · 65% Romanian · standard | 1,303,974 | 499,299 | 842,293 | 2,605,443 | 58,581 | 0 | 256,905 |
| BPE 96k (released) · 70% Romanian · standard | 1,305,092 | 499,049 | 848,375 | 2,604,996 | 58,743 | 0 | 256,491 |
| BPE 96k · 47.5% Romanian · standard | 1,313,333 | 506,231 | 851,265 | 2,630,923 | 54,689 | 0 | 260,343 |
| Early BPE 96k · 70% Romanian · standard | 1,314,394 | 500,992 | 859,950 | 2,617,753 | 57,033 | 0 | 257,510 |
| Early BPE 96k · 47.5% Romanian · standard | 1,322,815 | 510,620 | 871,833 | 2,647,745 | 52,654 | 0 | 261,712 |
| BPE 64k · 70% Romanian · standard | 1,357,290 | 517,757 | 876,940 | 2,701,874 | 43,916 | 0 | 266,183 |
| Early BPE 64k · 70% Romanian · standard | 1,367,068 | 520,207 | 883,590 | 2,712,741 | 43,074 | 0 | 266,995 |
| BPE 64k · 47.5% Romanian · standard | 1,369,555 | 526,015 | 882,371 | 2,736,561 | 40,540 | 0 | 271,527 |
| Early BPE 64k · 47.5% Romanian · standard | 1,377,292 | 530,918 | 900,766 | 2,750,836 | 39,326 | 0 | 272,776 |
| Salamandra 2B | 1,460,314 | 598,332 | 973,382 | 2,990,577 | 46,842 | 0 | 306,141 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 1,190,956 | 506,176 | 1,383,675 | 2,484,420 | 69,914 | 1,000 | 252,724 |
| Pilot BPE 96k · Wikipedia · digits | 1,198,792 | 512,765 | 1,384,858 | 2,500,029 | 69,898 | 1,000 | 255,041 |
| Lab BPE 64,512 · 5% stripped copies | 1,220,579 | 554,263 | 1,398,189 | 2,576,633 | 54,391 | 790 | 265,385 |
| Pilot BPE 96k · Wikipedia · hyphens | 1,259,638 | 507,050 | 1,413,265 | 2,583,566 | 69,364 | 0 | 256,740 |
| Neurograf 80k · original | 1,288,564 | 511,962 | 1,389,130 | 2,593,291 | 59,913 | 0 | 249,882 |
| Neurograf 80k · Romanian normalization | 1,288,564 | 511,962 | 1,389,130 | 2,593,291 | 59,913 | 0 | 249,880 |
| Pilot BPE 96k · Wikipedia · standard | 1,267,451 | 513,735 | 1,414,293 | 2,599,093 | 69,310 | 0 | 259,066 |
| Lab Unigram 32,768 · 5% stripped copies | 1,302,666 | 621,251 | 1,434,468 | 2,797,756 | 25,782 | 33 | 296,826 |
| Lab BPE 32,768 · full Wikipedia refit | 1,310,074 | 591,926 | 1,457,883 | 2,763,452 | 30,640 | 328 | 287,195 |
| RAI Lab 300M · released BPE 32,768 | 1,310,074 | 591,926 | 1,457,883 | 2,763,452 | 30,640 | 328 | 287,195 |
| Lab BPE 32,768 · no augmentation | 1,310,167 | 592,228 | 1,458,460 | 2,764,423 | 30,514 | 336 | 287,411 |
| Lab BPE 32,768 · 5% stripped copies | 1,310,953 | 592,922 | 1,459,451 | 2,766,894 | 30,485 | 342 | 287,899 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 1,336,816 | 565,044 | 1,476,308 | 2,781,780 | 29,346 | 544 | 286,695 |
| RoGemma 2 9B · OpenLLM-Ro | 1,585,770 | 670,314 | 1,122,781 | 3,344,512 | 48,847 | 0 | 353,740 |
| Pilot BPE 32k · Wikipedia · digits | 1,343,589 | 570,045 | 1,476,807 | 2,794,053 | 29,361 | 557 | 288,789 |
| Gemma 3 4B | 1,618,866 | 683,678 | 1,167,207 | 3,401,515 | 43,516 | 0 | 359,501 |
| EuroLLM 9B | 1,609,532 | 680,117 | 1,180,304 | 3,383,814 | 33,925 | 0 | 350,021 |
| Pilot BPE 32k · Wikipedia · hyphens | 1,401,889 | 565,551 | 1,502,800 | 2,873,851 | 29,246 | 0 | 290,076 |
| Pilot BPE 32k · Wikipedia · standard | 1,408,570 | 570,499 | 1,503,486 | 2,886,166 | 29,248 | 0 | 292,184 |
| Mistral Nemo · Tekken | 1,635,328 | 698,639 | 1,182,513 | 3,467,538 | 34,182 | 0 | 373,629 |
| Llama 3 8B | 1,758,452 | 784,347 | 1,274,763 | 3,778,570 | 31,131 | 1,000 | 422,682 |
| RoLlama 3.1 8B · OpenLLM-Ro | 1,758,452 | 784,347 | 1,274,763 | 3,778,570 | 31,131 | 1,000 | 422,682 |
| Qwen 2.5 7B | 1,837,471 | 786,762 | 1,307,223 | 3,890,897 | 29,122 | 0 | 428,115 |
| Qwen 3 8B | 1,837,471 | 786,762 | 1,307,223 | 3,890,897 | 29,122 | 0 | 428,115 |

### Which tokenizers keep three digits together?

The [67-tokenizer ranking](leaderboards/numbers.md) extends the Triples column above. Fifteen tokenizers kept every number in one token. All 67 decoded all 1,000 strings exactly.

![Single-token triples and total IDs for isolated three-digit strings](leaderboards/numbers.svg)

## RAI108 and Romanian spelling

The first two columns compare 108 passage and question pairs before and after removing diacritics. G2 stripped shows the percent change on a different 24-paragraph sample. Cedilla gives exact ID agreement for the G2 legacy spellings. [RAI108 counts](rai108.json) · [G2 details](linguistic/g2.md#spelling)

| Tokenizer | RAI108 | Stripped | G2 stripped | Cedilla | Clitics | Inflections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 3298 | 3374 | +2.44% | 100.0% | 1.60 | 1.40 |
| SuperBPE A · 70% Romanian · digits + hyphens | 3280 | 3334 | +2.19% | 100.0% | 1.57 | 1.38 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 3340 | 3398 | +1.52% | 100.0% | 1.50 | 1.35 |
| SuperBPE B · 65% Romanian · digits + hyphens | 3340 | 3398 | +1.52% | 100.0% | 1.50 | 1.35 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 3340 | 3398 | +1.52% | 100.0% | 1.50 | 1.35 |
| SuperBPE B · 70% Romanian · digits + hyphens | 3318 | 3354 | +1.53% | 100.0% | 1.53 | 1.35 |
| SuperBPE C · 65% Romanian · digits + hyphens | 3407 | 3436 | +1.13% | 100.0% | 1.47 | 1.33 |
| SuperBPE C · 70% Romanian · digits + hyphens | 3387 | 3414 | +1.52% | 100.0% | 1.47 | 1.31 |
| SuperBPE A · 65% Romanian · standard | 3553 | 3631 | +2.27% | 100.0% | 1.67 | 1.40 |
| SuperBPE A · 70% Romanian · standard | 3534 | 3588 | +2.15% | 100.0% | 1.67 | 1.38 |
| SuperBPE B · 70% Romanian · standard | 3580 | 3620 | +1.38% | 100.0% | 1.73 | 1.33 |
| SuperBPE B · 65% Romanian · standard | 3595 | 3648 | +1.38% | 100.0% | 1.73 | 1.35 |
| SuperBPE C · 65% Romanian · standard | 3677 | 3704 | +1.24% | 100.0% | 1.73 | 1.33 |
| SuperBPE C · 70% Romanian · standard | 3647 | 3675 | +1.50% | 100.0% | 1.73 | 1.31 |
| BPE 96k · 65% Romanian · digits + hyphens | 3871 | 3893 | +0.45% | 100.0% | 1.43 | 1.31 |
| BPE 96k · 70% Romanian · digits + hyphens | 3865 | 3882 | +0.79% | 100.0% | 1.43 | 1.31 |
| BPE 96k · 65% Romanian · digits | 3875 | 3901 | +0.56% | 100.0% | 2.20 | 1.31 |
| BPE 96k · 70% Romanian · digits | 3874 | 3891 | +0.90% | 100.0% | 2.20 | 1.31 |
| BPE 128k · 70% Romanian · standard | 4047 | 4067 | +1.02% | 100.0% | 2.17 | 1.29 |
| BPE 128k · 47.5% Romanian · standard | 4097 | 4120 | +1.00% | 100.0% | 2.20 | 1.29 |
| Early BPE 128k · 70% Romanian · standard | 4068 | 4078 | +0.34% | 100.0% | 2.20 | 1.25 |
| BPE 96k · 65% Romanian · hyphens | 4124 | 4150 | +0.56% | 100.0% | 1.43 | 1.31 |
| BPE 96k · 70% Romanian · hyphens | 4121 | 4139 | +0.78% | 100.0% | 1.43 | 1.31 |
| Early BPE 128k · 47.5% Romanian · standard | 4126 | 4146 | +0.22% | 100.0% | 2.23 | 1.29 |
| BPE 96k · 65% Romanian · standard | 4126 | 4155 | +0.66% | 100.0% | 2.20 | 1.31 |
| BPE 96k (released) · 70% Romanian · standard | 4127 | 4146 | +0.89% | 100.0% | 2.20 | 1.31 |
| BPE 96k · 47.5% Romanian · standard | 4198 | 4210 | +0.43% | 100.0% | 2.23 | 1.35 |
| Early BPE 96k · 70% Romanian · standard | 4141 | 4161 | +0.22% | 100.0% | 2.23 | 1.29 |
| Early BPE 96k · 47.5% Romanian · standard | 4217 | 4226 | +0.43% | 100.0% | 2.33 | 1.33 |
| BPE 64k · 70% Romanian · standard | 4258 | 4281 | +0.74% | 100.0% | 2.27 | 1.40 |
| Early BPE 64k · 70% Romanian · standard | 4288 | 4296 | +0.74% | 100.0% | 2.30 | 1.38 |
| BPE 64k · 47.5% Romanian · standard | 4369 | 4355 | +1.67% | 100.0% | 2.30 | 1.52 |
| Early BPE 64k · 47.5% Romanian · standard | 4404 | 4366 | +1.45% | 100.0% | 2.37 | 1.56 |
| Salamandra 2B | 5039 | 5039 | +3.01% | 0.0% | 3.47 | 1.83 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 4109 | 4448 | +13.23% | 100.0% | 1.73 | 1.29 |
| Pilot BPE 96k · Wikipedia · digits | 4112 | 4450 | +13.08% | 100.0% | 2.23 | 1.29 |
| Lab BPE 64,512 · 5% stripped copies | 4046 | 4298 | +8.36% | 0.0% | 3.37 | 1.33 |
| Pilot BPE 96k · Wikipedia · hyphens | 4365 | 4705 | +13.09% | 100.0% | 1.73 | 1.29 |
| Neurograf 80k · original | 3971 | 4008 | +1.09% | 0.0% | 2.20 | 1.23 |
| Neurograf 80k · Romanian normalization | 3971 | 4008 | +1.09% | 100.0% | 2.20 | 1.23 |
| Pilot BPE 96k · Wikipedia · standard | 4369 | 4707 | +13.17% | 100.0% | 2.23 | 1.29 |
| Lab Unigram 32,768 · 5% stripped copies | 4595 | 4834 | +9.90% | 0.0% | 2.57 | 1.71 |
| Lab BPE 32,768 · full Wikipedia refit | 4405 | 4641 | +7.64% | 0.0% | 3.37 | 1.60 |
| RAI Lab 300M · released BPE 32,768 | 4405 | 4641 | +7.64% | 0.0% | 3.37 | 1.60 |
| Lab BPE 32,768 · no augmentation | 4396 | 4744 | +10.86% | 0.0% | 3.37 | 1.62 |
| Lab BPE 32,768 · 5% stripped copies | 4407 | 4644 | +7.81% | 0.0% | 3.37 | 1.62 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 4602 | 4968 | +10.49% | 100.0% | 2.00 | 1.52 |
| RoGemma 2 9B · OpenLLM-Ro | 5654 | 5369 | -3.10% | 0.0% | 3.77 | 2.71 |
| Pilot BPE 32k · Wikipedia · digits | 4604 | 4966 | +9.93% | 100.0% | 2.47 | 1.52 |
| Gemma 3 4B | 5718 | 5433 | -3.28% | 0.0% | 3.80 | 2.81 |
| EuroLLM 9B | 5661 | 5471 | -0.94% | 0.0% | 3.77 | 2.65 |
| Pilot BPE 32k · Wikipedia · hyphens | 4848 | 5215 | +10.41% | 100.0% | 2.00 | 1.52 |
| Pilot BPE 32k · Wikipedia · standard | 4848 | 5212 | +10.03% | 100.0% | 2.47 | 1.52 |
| Mistral Nemo · Tekken | 5821 | 5570 | -2.72% | 0.0% | 3.10 | 2.83 |
| Llama 3 8B | 6147 | 5579 | -11.36% | 0.0% | 3.53 | 3.85 |
| RoLlama 3.1 8B · OpenLLM-Ro | 6147 | 5579 | -11.36% | 0.0% | 3.53 | 3.85 |
| Qwen 2.5 7B | 6437 | 5870 | -11.06% | 0.0% | 3.53 | 3.85 |
| Qwen 3 8B | 6437 | 5870 | -11.06% | 0.0% | 3.53 | 3.85 |

### Which tokenizers change least when diacritics disappear?

The [67-tokenizer RAI108 ranking](leaderboards/rai108.md) orders rows by stripped length. The last column counts both increases and decreases, so changes on different prompts cannot cancel. It covers the 108 questions and passages only.

![Original and stripped lengths with mean absolute change per prompt](leaderboards/rai108.svg)

## Paired savings for the default SuperBPE B Unicode

The candidate is **SuperBPE B Unicode · 65% Romanian · digits + hyphens**. Savings equal `100 × (1 − candidate tokens / reference tokens)`. Positive values mean the default used fewer tokens. Intervals resample 3,126 paired documents with replacement 1,000 times using NumPy seed 42. Each row partitions the documents by the default tokenizer’s length relative to that tokenizer. These intervals describe document variation only.

| Reference tokenizer | Saved | 95% interval | Shorter | Tie | Longer |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | -0.22% | -0.43% to +0.00% | 1188 | 536 | 1402 |
| SuperBPE A · 70% Romanian · digits + hyphens | -0.04% | -0.63% to +0.71% | 1116 | 398 | 1612 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | +0.00% | +0.00% to +0.00% | 0 | 3126 | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | +0.08% | +0.04% to +0.14% | 199 | 2927 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | +0.08% | +0.04% to +0.14% | 199 | 2927 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | +0.10% | -0.27% to +0.68% | 879 | 610 | 1637 |
| SuperBPE C · 65% Romanian · digits + hyphens | +1.28% | +1.08% to +1.49% | 1965 | 576 | 585 |
| SuperBPE C · 70% Romanian · digits + hyphens | +1.37% | +0.93% to +1.96% | 1705 | 572 | 849 |
| SuperBPE A · 65% Romanian · standard | +3.97% | +3.37% to +4.65% | 2441 | 308 | 377 |
| SuperBPE A · 70% Romanian · standard | +4.11% | +3.15% to +5.31% | 2364 | 270 | 492 |
| SuperBPE B · 70% Romanian · standard | +4.34% | +3.54% to +5.36% | 2373 | 344 | 409 |
| SuperBPE B · 65% Romanian · standard | +4.37% | +3.84% to +4.97% | 2526 | 496 | 104 |
| SuperBPE C · 65% Romanian · standard | +5.52% | +5.02% to +6.02% | 2704 | 276 | 146 |
| SuperBPE C · 70% Romanian · standard | +5.60% | +4.81% to +6.61% | 2685 | 222 | 219 |
| BPE 96k · 65% Romanian · digits + hyphens | +11.50% | +10.61% to +12.39% | 2982 | 52 | 92 |
| BPE 96k · 70% Romanian · digits + hyphens | +11.76% | +10.66% to +12.80% | 2970 | 53 | 103 |
| BPE 96k · 65% Romanian · digits | +12.05% | +11.14% to +12.95% | 2991 | 45 | 90 |
| BPE 96k · 70% Romanian · digits | +12.31% | +11.21% to +13.31% | 2980 | 50 | 96 |
| BPE 128k · 70% Romanian · standard | +13.68% | +12.50% to +14.84% | 2897 | 73 | 156 |
| BPE 128k · 47.5% Romanian · standard | +14.12% | +13.13% to +14.97% | 2918 | 65 | 143 |
| Early BPE 128k · 70% Romanian · standard | +14.52% | +13.07% to +16.17% | 2922 | 65 | 139 |
| BPE 96k · 65% Romanian · hyphens | +14.82% | +13.86% to +15.68% | 3067 | 31 | 28 |
| BPE 96k · 70% Romanian · hyphens | +15.04% | +13.94% to +16.19% | 3040 | 46 | 40 |
| Early BPE 128k · 47.5% Romanian · standard | +15.29% | +13.80% to +16.98% | 2962 | 52 | 112 |
| BPE 96k · 65% Romanian · standard | +15.32% | +14.39% to +16.14% | 3066 | 31 | 29 |
| BPE 96k (released) · 70% Romanian · standard | +15.54% | +14.47% to +16.62% | 3049 | 37 | 40 |
| BPE 96k · 47.5% Romanian · standard | +16.12% | +15.19% to +16.93% | 3049 | 45 | 32 |
| Early BPE 96k · 70% Romanian · standard | +16.27% | +14.96% to +17.77% | 3057 | 32 | 37 |
| Early BPE 96k · 47.5% Romanian · standard | +17.19% | +15.85% to +18.73% | 3068 | 25 | 33 |
| BPE 64k · 70% Romanian · standard | +18.60% | +17.57% to +19.67% | 3120 | 6 | 0 |
| Early BPE 64k · 70% Romanian · standard | +19.15% | +18.00% to +20.47% | 3116 | 7 | 3 |
| BPE 64k · 47.5% Romanian · standard | +19.36% | +18.49% to +20.11% | 3123 | 2 | 1 |
| Early BPE 64k · 47.5% Romanian · standard | +20.25% | +19.03% to +21.67% | 3121 | 2 | 3 |
| Salamandra 2B | +26.12% | +24.90% to +27.09% | 3028 | 22 | 76 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | +27.29% | +23.56% to +31.23% | 2436 | 120 | 570 |
| Pilot BPE 96k · Wikipedia · digits | +27.65% | +23.99% to +31.56% | 2467 | 118 | 541 |
| Lab BPE 64,512 · 5% stripped copies | +29.40% | +26.07% to +32.87% | 2550 | 74 | 502 |
| Pilot BPE 96k · Wikipedia · hyphens | +29.55% | +26.18% to +33.44% | 2710 | 71 | 345 |
| Neurograf 80k · original | +29.77% | +26.44% to +33.51% | 3097 | 10 | 19 |
| Neurograf 80k · Romanian normalization | +29.77% | +26.44% to +33.51% | 3097 | 10 | 19 |
| Pilot BPE 96k · Wikipedia · standard | +29.90% | +26.58% to +33.70% | 2719 | 70 | 337 |
| Lab Unigram 32,768 · 5% stripped copies | +33.30% | +30.45% to +36.34% | 2543 | 54 | 529 |
| Lab BPE 32,768 · full Wikipedia refit | +33.33% | +30.38% to +36.39% | 2902 | 50 | 174 |
| RAI Lab 300M · released BPE 32,768 | +33.33% | +30.38% to +36.39% | 2902 | 50 | 174 |
| Lab BPE 32,768 · no augmentation | +33.34% | +30.42% to +36.42% | 2900 | 45 | 181 |
| Lab BPE 32,768 · 5% stripped copies | +33.39% | +30.47% to +36.44% | 2903 | 44 | 179 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | +33.69% | +30.68% to +36.95% | 3064 | 20 | 42 |
| RoGemma 2 9B · OpenLLM-Ro | +33.70% | +31.67% to +35.48% | 3011 | 11 | 104 |
| Pilot BPE 32k · Wikipedia · digits | +33.93% | +30.96% to +37.14% | 3066 | 20 | 40 |
| Gemma 3 4B | +35.44% | +32.99% to +37.70% | 3031 | 6 | 89 |
| EuroLLM 9B | +35.44% | +33.14% to +37.55% | 3077 | 5 | 44 |
| Pilot BPE 32k · Wikipedia · hyphens | +35.45% | +32.61% to +38.63% | 3079 | 12 | 35 |
| Pilot BPE 32k · Wikipedia · standard | +35.67% | +32.86% to +38.82% | 3079 | 13 | 34 |
| Mistral Nemo · Tekken | +36.29% | +34.26% to +38.06% | 3066 | 8 | 52 |
| Llama 3 8B | +41.32% | +39.26% to +43.18% | 3100 | 5 | 21 |
| RoLlama 3.1 8B · OpenLLM-Ro | +41.32% | +39.26% to +43.18% | 3100 | 5 | 21 |
| Qwen 2.5 7B | +43.02% | +41.09% to +44.73% | 3109 | 4 | 13 |
| Qwen 3 8B | +43.02% | +41.09% to +44.73% | 3109 | 4 | 13 |

## CPU throughput

Decimal MB/s of original UTF-8 input. The mixed batch contains 90 documents (309,695 bytes). Each configuration used a fresh tokenizer, a warm-up and 5 repetitions in each direction with 6 Rayon workers. Timing excludes loading and includes materializing all outputs. Serialization, model inference and concurrency are outside this comparison. Rows with round-trip failures may spend less time decoding. See [measurements](throughput.json) and [protocol](../docs/evaluation.md).

| Tokenizer | Backend | Encode MB/s ↑ | Decode MB/s ↑ | Lossy sample docs |
| --- | ---: | ---: | ---: | ---: |
| Salamandra 2B | tokenizers | 11.47 | 5.68 | 0 |
| RoGemma 2 9B · OpenLLM-Ro | tokenizers | 9.75 | 5.26 | 0 |
| Gemma 3 4B | tokenizers | 9.37 | 5.37 | 0 |
| EuroLLM 9B | tokenizers | 8.68 | 5.22 | 0 |
| Neurograf 80k · original | tokenizers | 7.43 | 14.59 | 0 |
| Lab BPE 32,768 · full Wikipedia refit | tokenizers | 7.32 | 14.66 | 0 |
| Mistral Nemo · Tekken | tokenizers | 7.11 | 15.33 | 0 |
| Lab Unigram 32,768 · 5% stripped copies | tokenizers | 6.87 | 15.58 | 9 |
| Lab BPE 32,768 · 5% stripped copies | tokenizers | 6.76 | 15.20 | 0 |
| Lab BPE 32,768 · no augmentation | tokenizers | 6.70 | 13.49 | 0 |
| Lab BPE 64,512 · 5% stripped copies | tokenizers | 6.63 | 15.02 | 0 |
| Neurograf 80k · Romanian normalization | tokenizers | 6.54 | 14.04 | 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | tokenizers | 6.48 | 14.61 | 0 |
| Qwen 2.5 7B | tokenizers | 6.48 | 14.40 | 0 |
| RAI Lab 300M · released BPE 32,768 | tokenizers | 6.34 | 14.33 | 0 |
| Qwen 3 8B | tokenizers | 6.24 | 13.91 | 0 |
| BPE 96k · 70% Romanian · hyphens | tokenizers | 6.18 | 17.47 | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | tokenizers | 6.16 | 16.92 | 0 |
| BPE 96k (released) · 70% Romanian · standard | tokenizers | 6.11 | 16.85 | 0 |
| Llama 3 8B | tokenizers | 6.10 | 13.88 | 0 |
| BPE 96k · 65% Romanian · digits | tokenizers | 5.98 | 17.32 | 0 |
| Pilot BPE 96k · Wikipedia · standard | tokenizers | 5.98 | 14.49 | 0 |
| Pilot BPE 96k · Wikipedia · digits | tokenizers | 5.67 | 14.64 | 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | tokenizers | 5.67 | 14.84 | 0 |
| BPE 96k · 65% Romanian · standard | tokenizers | 5.65 | 18.07 | 0 |
| Early BPE 64k · 70% Romanian · standard | tokenizers | 5.61 | 15.68 | 0 |
| BPE 64k · 47.5% Romanian · standard | tokenizers | 5.60 | 16.64 | 0 |
| Early BPE 64k · 47.5% Romanian · standard | tokenizers | 5.59 | 16.70 | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | tokenizers | 5.59 | 17.67 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | cython | 5.58 | 37.86 | 0 |
| BPE 128k · 70% Romanian · standard | tokenizers | 5.58 | 17.26 | 0 |
| BPE 128k · 47.5% Romanian · standard | tokenizers | 5.57 | 16.60 | 0 |
| BPE 96k · 70% Romanian · digits | tokenizers | 5.56 | 17.17 | 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | tokenizers | 5.53 | 13.65 | 0 |
| Early BPE 128k · 47.5% Romanian · standard | tokenizers | 5.52 | 16.01 | 0 |
| BPE 96k · 65% Romanian · hyphens | tokenizers | 5.46 | 16.10 | 0 |
| Early BPE 96k · 70% Romanian · standard | tokenizers | 5.42 | 17.05 | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | cython | 5.40 | 34.91 | 0 |
| BPE 96k · 47.5% Romanian · standard | tokenizers | 5.40 | 17.01 | 0 |
| Pilot BPE 32k · Wikipedia · hyphens | tokenizers | 5.39 | 14.09 | 0 |
| SuperBPE C · 65% Romanian · standard | cython | 5.36 | 40.96 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | cython | 5.35 | 41.18 | 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | cython | 5.33 | 38.32 | 0 |
| Early BPE 96k · 47.5% Romanian · standard | tokenizers | 5.24 | 17.34 | 0 |
| Early BPE 128k · 70% Romanian · standard | tokenizers | 5.18 | 15.96 | 0 |
| Pilot BPE 32k · Wikipedia · digits | tokenizers | 5.17 | 13.85 | 0 |
| BPE 64k · 70% Romanian · standard | tokenizers | 5.17 | 16.67 | 0 |
| Pilot BPE 32k · Wikipedia · standard | tokenizers | 5.13 | 13.55 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | cython | 5.09 | 37.52 | 0 |
| SuperBPE C · 70% Romanian · standard | cython | 5.01 | 38.23 | 0 |
| Pilot BPE 96k · Wikipedia · hyphens | tokenizers | 4.98 | 14.67 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | cython | 4.93 | 39.17 | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | cython | 4.87 | 35.89 | 0 |
| SuperBPE B · 70% Romanian · standard | cython | 4.85 | 38.78 | 0 |
| SuperBPE A · 70% Romanian · standard | cython | 4.77 | 35.20 | 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | cython | 4.73 | 38.32 | 0 |
| SuperBPE B · 65% Romanian · standard | cython | 4.71 | 35.89 | 0 |
| SuperBPE A · 65% Romanian · standard | cython | 4.64 | 38.19 | 0 |

The chart shows selected rows from the same run in encoding order. See [both speed rankings](leaderboards/throughput.md) for all 58 tokenizers.

![Batch encoding and per-document decoding on 90 Romanian documents](leaderboards/throughput.svg)

[G2 and UD breakdown](linguistic/README.md) · [Raw public evidence](public.json) · [All joined metrics](metrics.json)

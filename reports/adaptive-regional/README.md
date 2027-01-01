# Adaptive regional allocation for SuperBPE B Unicode + regional

**The unweighted pool saved 3.53% and the rewarded pool saved 3.47%** against v1.4.0 on the five regional FLORES-200 translations pooled by token count. The rewarded pool used 814 extra tokens on the four Romanian document sets. These results measure compression on a single training sample.

[Methods and replay](../../docs/adaptive-regional.md) · [Per-dataset counts](counts.csv) · [Fitted rules](fit.json) · [Summary](summary.json)

## Five regional translations

All fits start with the same 97,792 IDs. The five refits and the released SuperBPE B Unicode + regional v1.4.0 each have 98,304 IDs. Positive percentages mean fewer tokens. Devtest is also included in the pooled totals.

| Regional allocation | Tokens | Devtest | vs 97,792 | vs v1.4.0 [95%] | vs equal [95%] |
|---|---:|---:|---:|---:|---:|
| Before allocation | 756,513 | 387,820 | +0.00% | -16.73% [-16.87, -16.59] | -17.28% [-17.42, -17.14] |
| v1.4.0 | 648,095 | 332,309 | +14.33% | +0.00% [+0.00, +0.00] | -0.48% [-0.51, -0.44] |
| Equal rotation | 645,025 | 330,827 | +14.74% | +0.47% [+0.44, +0.51] | +0.00% [+0.00, +0.00] |
| Fragmentation | 630,822 | 323,606 | +16.61% | +2.67% [+2.61, +2.72] | +2.20% [+2.15, +2.26] |
| Expected savings | 631,359 | 323,820 | +16.54% | +2.58% [+2.53, +2.63] | +2.12% [+2.07, +2.17] |
| Minimum + pool | 625,197 | 320,480 | +17.36% | +3.53% [+3.45, +3.62] | +3.07% [+3.00, +3.15] |
| Minimum + reward | 625,584 | 320,715 | +17.31% | +3.47% [+3.39, +3.55] | +3.01% [+2.94, +3.09] |

The comparison that isolates the cross-language reward gives **-0.06% [-0.10, -0.02]** against the unweighted pool. Intervals use 10,000 paired article resamples of the five aligned translations. They describe evaluation sampling uncertainty for these fixed tokenizers.

![Pooled savings and differences by language](savings.svg)

| FLORES-200 | Before allocation | v1.4.0 | Equal rotation | Fragmentation | Expected savings | Minimum + pool | Minimum + reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Romanian | 47,978 | 47,967 | 47,967 | 47,975 | 47,977 | 47,973 | 47,973 |
| English | 46,002 | 45,998 | 45,998 | 46,000 | 46,000 | 46,000 | 46,000 |
| German | 107,026 | 99,721 | 99,765 | 101,476 | 101,201 | 101,228 | 101,507 |
| Hungarian | 129,151 | 115,157 | 115,360 | 115,947 | 114,866 | 115,817 | 117,114 |
| Ukrainian | 180,688 | 149,467 | 149,860 | 144,096 | 144,658 | 141,462 | 142,308 |
| Bulgarian | 169,791 | 141,459 | 142,782 | 136,855 | 137,977 | 135,773 | 135,254 |
| Serbian Cyrillic | 169,857 | 142,291 | 137,258 | 132,448 | 132,657 | 130,917 | 129,401 |
| All 204 subsets | 42,534,277 | 42,169,009 | 42,175,815 | 42,130,294 | 42,127,774 | 42,120,947 | 42,111,605 |

## Romanian and other held-out documents

The Romanian total includes Wikipedia, books, legal and web documents. Each count uses exact input bytes with literal normalization and no inserted controls.

| Held-out domain | Before allocation | v1.4.0 | Equal rotation | Fragmentation | Expected savings | Minimum + pool | Minimum + reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | 1,088,563 | 1,085,688 | 1,085,799 | 1,086,550 | 1,086,882 | 1,086,283 | 1,086,319 |
| Books | 426,772 | 426,662 | 426,662 | 426,700 | 426,703 | 426,684 | 426,688 |
| Legal | 724,510 | 724,269 | 724,410 | 724,424 | 724,417 | 724,417 | 724,420 |
| Web | 878,836 | 878,542 | 878,551 | 878,571 | 878,577 | 878,539 | 878,548 |
| English | 183,339 | 183,306 | 183,307 | 183,306 | 183,307 | 183,303 | 183,304 |
| Code | 266,064 | 266,019 | 266,019 | 266,031 | 266,024 | 266,033 | 266,027 |
| Mathematics | 243,840 | 243,826 | 243,826 | 243,827 | 243,827 | 243,827 | 243,828 |
| Romanian pooled | 3,118,681 | 3,115,161 | 3,115,422 | 3,116,245 | 3,116,579 | 3,115,923 | 3,115,975 |

Every arm reconstructed the text and token bytes on all 415,212 inputs. No extension lengthened an input relative to its 97,792-ID source. The [counts](counts.csv) also record which comparisons had longer inputs against v1.4.0 and how many incomplete UTF-8 tokens remained.

## How the training sample shaped the vocabulary

| Language | Articles | Source tokens | Letters | Splits per 1,000 | Pilot savings |
|---|---:|---:|---:|---:|---:|
| Romanian | 72 | 103,686 | 372,449 | 56.25 | 1,040 |
| German | 41 | 174,967 | 398,759 | 229.24 | 10,790 |
| Hungarian | 65 | 210,907 | 365,587 | 365.87 | 18,572 |
| Ukrainian | 53 | 190,632 | 218,212 | 617.96 | 25,344 |
| Bulgarian | 48 | 185,223 | 203,023 | 567.09 | 21,595 |
| Serbian | 46 | 186,650 | 218,105 | 576.94 | 25,345 |

The pilot applies 85 supported pairs independently in each language. The two pool fits reserve 48 nominations per language, leaving 224 for marginal savings. The reward gives extra weight to savings outside the largest beneficiary.

![Regional nominations and multilingual use in training](allocation.svg)

| Allocation | Romanian | German | Hungarian | Ukrainian | Bulgarian | Serbian | Active | Shared | Tokens saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal rotation | 86 | 86 | 85 | 85 | 85 | 85 | 502 | 250 | 123,947 |
| Fragmentation | 12 | 49 | 78 | 131 | 120 | 122 | 509 | 313 | 135,714 |
| Expected savings | 5 | 54 | 93 | 126 | 108 | 126 | 510 | 309 | 135,777 |
| Minimum + pool | 48 | 51 | 73 | 115 | 114 | 111 | 503 | 324 | 148,563 |
| Minimum + reward | 48 | 49 | 59 | 111 | 117 | 128 | 503 | 347 | 147,469 |

The six language columns count nominations. Active rules fired in training. Shared rules fired in two or more languages. The [ordered observations](observations.json.gz) store per-input lengths for the common source and sparse savings for all extensions.

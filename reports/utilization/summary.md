# How much of the vocabulary gets used?

[Method and replay](../../docs/utilization.md) · [All panels](metrics.csv) · [Components](components.csv) · [Matched prefixes](marginal.csv) · [Sources](sources.json)

**SuperBPE B Unicode + regional** used 62,586 distinct content IDs on 3,126 Romanian documents, 3,843 more than RAI BPE 96k, while emitting 15.68% fewer tokens. Its most frequent 1% of content IDs accounted for 48.16% of tokens, compared with 63.41% for RAI BPE 96k. The training replay below measures how often the decoder looked up each row.

![Public vocabulary coverage, effective size and Rényi efficiency](utilization.svg)

## Romanian Wikipedia, books and legal text

All rows encode the same 11,670,415 UTF-8 bytes. Content IDs exclude declared controls. Unused and rare counts apply only to this sample. Rare means one through nine occurrences. The top 1% column gives the share of emitted tokens held by the most frequent 1% of content IDs.

| Tokenizer | Tokens | Content IDs | Used | Unused | Rare | Top 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 2,236,619 | 98,176 | 63.75% | 35,590 | 35,084 | 48.16% |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 2,240,189 | 96,384 | 64.49% | 34,225 | 34,669 | 48.00% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 95,872 | 64.67% | 33,870 | 34,520 | 47.92% |
| SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 95,872 | 64.67% | 33,872 | 34,514 | 47.91% |
| BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 95,872 | 61.87% | 36,554 | 36,202 | 59.77% |
| RAI BPE 96k (released) | 2,652,516 | 95,872 | 61.27% | 37,129 | 36,213 | 63.41% |
| Neurograf 80k · original | 3,189,656 | 80,174 | 74.73% | 20,261 | 37,470 | 67.82% |
| RAI Lab 300M · released BPE 32,768 | 3,359,883 | 32,767 | 93.51% | 2,127 | 10,158 | 59.44% |
| Salamandra 2B | 3,032,028 | 255,896 | 18.31% | 209,054 | 30,202 | 78.89% |
| EuroLLM 9B | 3,469,953 | 127,997 | 26.50% | 94,072 | 21,214 | 77.94% |
| Amazon Ergo | 3,304,528 | 262,039 | 17.04% | 217,387 | 31,327 | 85.01% |
| Gemma 4 31B IT | 3,469,812 | 262,120 | 16.60% | 218,611 | 30,739 | 87.09% |
| OpenAI o200k_base | 3,371,211 | 199,998 | 19.96% | 160,079 | 26,930 | 83.04% |

### Entropy and imbalance

Effective sizes are the numbers of equally likely IDs with the same entropy. Rényi order 2.5 gives more weight to frequent IDs. Both efficiency columns divide that entropy by a log vocabulary size. Observed uses the IDs seen here. Capacity uses all content IDs. Gini includes unused IDs, with zero for a uniform distribution. Different vocabulary sizes and source mixtures limit comparisons.

| Tokenizer | Seen | Effective · Shannon | Effective · Rényi | Observed | Capacity | Gini |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 62,586 | 6,754.8 | 219.3 | 0.4881 | 0.4690 | 0.8767 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 62,159 | 6,734.4 | 219.9 | 0.4886 | 0.4699 | 0.8752 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 62,002 | 6,731.1 | 219.9 | 0.4887 | 0.4702 | 0.8747 |
| SuperBPE B · 65% Romanian · digits + hyphens | 62,000 | 6,735.0 | 220.1 | 0.4888 | 0.4703 | 0.8747 |
| BPE 96k · 65% Romanian · digits + hyphens | 59,318 | 2,977.5 | 105.9 | 0.4242 | 0.4064 | 0.9124 |
| RAI BPE 96k (released) | 58,743 | 2,339.3 | 105.9 | 0.4246 | 0.4065 | 0.9202 |
| Neurograf 80k · original | 59,913 | 839.5 | 14.2 | 0.2411 | 0.2349 | 0.9194 |
| RAI Lab 300M · released BPE 32,768 | 30,640 | 895.5 | 18.2 | 0.2807 | 0.2788 | 0.8709 |
| Salamandra 2B | 46,842 | 1,734.8 | 113.4 | 0.4399 | 0.3799 | 0.9825 |
| EuroLLM 9B | 33,925 | 1,229.8 | 102.2 | 0.4435 | 0.3934 | 0.9797 |
| Amazon Ergo | 44,652 | 1,428.9 | 124.4 | 0.4505 | 0.3866 | 0.9877 |
| Gemma 4 31B IT | 43,509 | 1,301.3 | 128.8 | 0.4549 | 0.3894 | 0.9890 |
| OpenAI o200k_base | 39,919 | 1,556.0 | 139.4 | 0.4660 | 0.4045 | 0.9853 |

## Decoder training exposure

These counts replay one pass over the 4,096 FineWeb-2 training windows used in the [decoder experiments](../../docs/training-data.md#what-trained-the-small-language-models). Each content token is a target. Every window omits its last target from input lookups. The final two columns measure the share of targets in a **separate** 256-window clean evaluation whose IDs had zero or fewer than ten training lookups, respectively. The second share includes zero.

| Tokenizer | Targets | Lookups | IDs seen as inputs | 1–9 | ≥100 | Eval · zero | Eval · <10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode + regional | 269,095 | 264,999 | 48,644 | 44,494 | 163 | 10.90% | 44.61% |
| SuperBPE B Unicode | 269,142 | 265,046 | 48,623 | 44,471 | 163 | 10.85% | 44.58% |
| SuperBPE B Reuse | 269,180 | 265,084 | 48,616 | 44,464 | 163 | 10.82% | 44.63% |
| SuperBPE B | 269,180 | 265,084 | 48,617 | 44,465 | 163 | 10.82% | 44.64% |
| BPE 96k (matched) | 322,196 | 318,100 | 42,063 | 38,311 | 254 | 10.42% | 35.21% |
| RAI BPE 96k | 329,772 | 325,676 | 41,850 | 38,258 | 262 | 10.05% | 33.51% |

![Training input exposure by tokenizer and component](exposure.svg)

The two BPE 96k controls use the 65% matched recipe and the released 70% recipe respectively. The earlier SuperBPE profiles use the 65% recipe with digits and hyphens. The [scratch experiment](../../docs/scratch.md) trained only a subset of these tokenizers. Tied output weights can receive gradients even for rows with zero input lookups. These counts cannot establish why early loss differs.

### SuperBPE B Unicode + regional by component

The first stage excludes 128 controls. **Targets** count final emitted IDs, so a first-stage ID consumed by a later merge contributes no direct exposure. The last two columns count distinct IDs observed on each evaluation pool. The regional pool combines five FLORES translations.

| Component | Content IDs | Training targets | Target IDs | Input IDs | Public IDs | Regional IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First stage | 79,872 | 219,676 | 39,283 | 39,075 | 52,163 | 7,384 |
| Learned pairs | 16,000 | 49,336 | 9,527 | 9,506 | 9,803 | 433 |
| Unicode coverage | 512 | 38 | 26 | 26 | 169 | 70 |
| Extra Unicode | 1,280 | 15 | 13 | 13 | 99 | 45 |
| Regional pairs | 512 | 30 | 25 | 24 | 352 | 427 |

## Where do extra entries help?

Each step adds the next ranked pairs from SuperBPE B Unicode + regional. The table gives **tokens saved per 1,000 added entries** on the same records at each step. The chart divides by the preceding token total as well. A normalized rate for a 512-entry step describes that step alone. The three pools have different sizes.

| Total vocabulary | Added | Romanian public | Four held-out domains | Five regional languages |
| --- | ---: | ---: | ---: | ---: |
| 80,000 → 84,000 | 4,000 | 60,698.8 | 50,928.8 | 1,219.0 |
| 84,000 → 88,000 | 4,000 | 10,354.2 | 9,914.2 | 163.5 |
| 88,000 → 92,000 | 4,000 | 7,046.8 | 6,210.8 | 155.2 |
| 92,000 → 96,000 | 4,000 | 5,212.0 | 4,606.5 | 63.0 |
| 96,000 → 96,512 | 512 | 3,363.3 | 1,267.6 | 32,683.6 |
| 96,512 → 97,792 | 1,280 | 268.8 | 1,228.9 | 10,850.0 |
| 97,792 → 98,304 | 512 | 6,300.8 | 753.9 | 211,753.9 |

![Token savings per 1,000 extra entries on matched prefixes](marginal.svg)

## Usage by domain and language

SuperBPE B Unicode + regional on each source separately. The last two columns give distinct IDs used from the extra 1,280 Unicode rows and the final 512 regional rows. The held-out pool covers Romanian web, English, code and mathematics. The regional pool covers German, Hungarian, Ukrainian, Bulgarian and Serbian Cyrillic. Each FLORES subset uses the same 2,009 sentence positions. Vocabulary coverage depends on sample size.

| Documents | Rows | Bytes | Tokens | Seen | Rare | Capacity | Extra Unicode | Regional |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | 2,759 | 5,254,853 | 1,085,688 | 55,455 | 39,017 | 0.4987 | 78 | 342 |
| Books | 235 | 2,163,009 | 426,662 | 30,552 | 23,397 | 0.5042 | 28 | 50 |
| Legal | 132 | 4,252,553 | 724,269 | 27,642 | 19,066 | 0.3994 | 9 | 53 |
| Web | 1,526 | 5,226,924 | 878,542 | 65,133 | 48,121 | 0.4987 | 23 | 171 |
| English | 230 | 1,006,754 | 183,306 | 23,181 | 19,525 | 0.4747 | 16 | 27 |
| Code | 299 | 1,007,518 | 266,019 | 20,373 | 16,278 | 0.4789 | 79 | 22 |
| Mathematics | 195 | 1,042,734 | 243,816 | 17,870 | 13,978 | 0.4570 | 78 | 6 |

| FLORES-200 | Rows | Bytes | Tokens | Seen | Rare | Capacity | Extra Unicode | Regional |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Romanian | 2,009 | 305,821 | 47,965 | 16,296 | 15,742 | 0.4413 | 0 | 8 |
| English | 2,009 | 257,386 | 45,994 | 12,177 | 11,468 | 0.4334 | 0 | 3 |
| German | 2,009 | 305,294 | 99,721 | 6,010 | 4,698 | 0.4682 | 2 | 97 |
| Hungarian | 2,009 | 297,550 | 115,157 | 4,754 | 3,636 | 0.4492 | 0 | 101 |
| Ukrainian | 2,009 | 481,364 | 149,467 | 834 | 393 | 0.4188 | 19 | 232 |
| Bulgarian | 2,009 | 487,874 | 141,459 | 994 | 594 | 0.4138 | 8 | 203 |
| Serbian Cyrillic | 2,009 | 464,427 | 142,291 | 855 | 467 | 0.3800 | 25 | 176 |
| Standard Arabic | 2,009 | 411,839 | 193,029 | 513 | 379 | 0.2834 | 51 | 0 |
| Hindi | 2,009 | 659,326 | 291,262 | 496 | 356 | 0.2599 | 36 | 0 |
| Simplified Chinese | 2,009 | 238,057 | 145,655 | 1,543 | 1,224 | 0.3979 | 130 | 1 |

### Validation and scope

External training rows in the CSV simulate the same inputs. Their original model training histories are unknown. Any panel with failed round trips or unknown tokens is diagnostic only. No record was dropped. Training lookups inherit the full training sequence checks.

| Tokenizer | Panel | Records | Round-trip failures | Unknown tokens |
| --- | ---: | ---: | ---: | ---: |
| Salamandra 2B | code | 299 | 1 | 0 |
| Salamandra 2B | clean | 256 | 57 | 0 |
| Salamandra 2B | train | 4,096 | 632 | 0 |

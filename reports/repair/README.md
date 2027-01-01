# UTF-8 boundary repair on the v1.4 tokenizer

On normalised G2 text the optional pass removed **13.35%** of partial tokens. It removed **2.65%** across all 204 FLORES-200 subsets. Every input kept the same length in tokens and reconstructed the same normalized bytes.

![Reductions in partial tokens on G2, heldout text, FLORES-200 and artificial emoji](repair.svg)

| Evaluation | Inputs | Tokens in either mode | Default partial | Repaired partial | Split characters before → after | Inputs changed |
|---|---:|---:|---:|---:|---:|---:|
| G2 normalised | 3,806 | 2,565,402 | 779 | 675 | 344 → 292 | 29 |
| Heldout documents | 2,250 | 1,571,683 | 2,753 | 2,647 | 1,247 → 1,194 | 5 |
| FLORES-200 | 409,836 | 42,164,138 | 20,224,778 | 19,689,728 | 7,927,678 → 7,660,153 | 64,805 |
| Emoji at 100% of sites | 288 | 88,649 | 8,350 | 8,328 | 4,175 → 4,164 | 5 |

Both runs use SuperBPE B Unicode + regional with 98,304 IDs. The second run applies 550 optional pair rewrites after the final merge. A partial token fails strict UTF-8 decoding by itself. A split character can span multiple partial tokens. A genuine U+FFFD counts as complete. Each applied rule removes one split and two partial tokens.

## Romanian G2

| Evaluation | Inputs | Tokens in either mode | Default partial | Repaired partial | Split characters before → after | Inputs changed |
|---|---:|---:|---:|---:|---:|---:|
| normalised | 3,806 | 2,565,402 | 779 | 675 | 344 → 292 | 29 |
| original | 3,806 | 2,565,402 | 779 | 675 | 344 → 292 | 29 |
| cedilla | 3,806 | 2,565,402 | 779 | 675 | 344 → 292 | 29 |
| stripped | 3,806 | 2,594,382 | 779 | 675 | 344 → 292 | 29 |

The four views use the same documents. This local replay reports pooled counts. It does not update the G2 registry. The original and cedilla views still use the tokenizer’s Romanian normalizer.

## Heldout documents

| Evaluation | Inputs | Tokens in either mode | Default partial | Repaired partial | Split characters before → after | Inputs changed |
|---|---:|---:|---:|---:|---:|---:|
| web | 1,526 | 878,542 | 68 | 64 | 29 → 27 | 2 |
| en | 230 | 183,306 | 327 | 325 | 126 → 125 | 1 |
| code | 299 | 266,019 | 1,381 | 1,283 | 638 → 589 | 1 |
| maths | 195 | 243,816 | 977 | 975 | 454 → 453 | 1 |

## FLORES-200

Repair reduced partial tokens in **79 of 204** language and script subsets. The rest were unchanged. Each subset contains 997 dev and 1,012 devtest sentences. The pooled rate gives more weight to longer token sequences. The table shows Romanian, English and the other five regional training languages.

| Evaluation | Inputs | Tokens in either mode | Default partial | Repaired partial | Split characters before → after | Inputs changed |
|---|---:|---:|---:|---:|---:|---:|
| ron_Latn | 2,009 | 47,965 | 0 | 0 | 0 → 0 | 0 |
| eng_Latn | 2,009 | 45,994 | 2 | 0 | 1 → 0 | 1 |
| deu_Latn | 2,009 | 99,721 | 4 | 2 | 2 → 1 | 1 |
| hun_Latn | 2,009 | 115,157 | 2 | 0 | 1 → 0 | 1 |
| ukr_Cyrl | 2,009 | 149,467 | 20 | 6 | 10 → 3 | 5 |
| bul_Cyrl | 2,009 | 141,459 | 2 | 2 | 1 → 1 | 0 |
| srp_Cyrl | 2,009 | 142,291 | 10 | 0 | 5 → 0 | 4 |

## Artificial emoji substitutions

| Evaluation | Inputs | Tokens in either mode | Default partial | Repaired partial | Split characters before → after | Inputs changed |
|---|---:|---:|---:|---:|---:|---:|
| clean | 288 | 47,863 | 22 | 0 | 11 → 0 | 5 |
| emoji-5 | 288 | 49,920 | 404 | 382 | 202 → 191 | 5 |
| emoji-10 | 288 | 52,070 | 814 | 792 | 407 → 396 | 5 |
| emoji-25 | 288 | 58,435 | 2,060 | 2,038 | 1,030 → 1,019 | 5 |
| emoji-50 | 288 | 68,801 | 4,086 | 4,064 | 2,043 → 2,032 | 5 |
| emoji-100 | 288 | 88,649 | 8,350 | 8,328 | 4,175 → 4,164 | 5 |

Each dose replaces that percentage of eligible ASCII letters after a space in the same 288 Romanian passages. Repair removed 22 partial tokens from the clean passages and from every edited version. **Emoji substitutions added just as many partial tokens in both modes.** These nested stress tests do not estimate how people use emoji.

## Additional probes

| Evaluation | Inputs | Tokens in either mode | Default partial | Repaired partial | Split characters before → after | Inputs changed |
|---|---:|---:|---:|---:|---:|---:|
| numbers | 1,000 | 11,496 | 0 | 0 | 0 → 0 | 0 |
| literal | 128 | 859 | 0 | 0 | 0 → 0 | 0 |
| stress | 8,000 | 77,757 | 7,892 | 7,418 | 3,346 → 3,109 | 211 |
| unicode | 72 | 739 | 243 | 237 | 90 → 87 | 3 |
| emoji | 48 | 399 | 147 | 147 | 48 → 48 | 0 |

The [complete counts](counts.csv) include all 204 subsets and per-panel digests of ordered token and partial-token counts. [Summary and input hashes](summary.json) record the locked inputs, rule digest and pooled counts. See [the implementation and replay instructions](../../docs/repair.md) for offsets, timing and compatibility limits. This experiment measures segmentation only. It gives no evidence about language-model quality.

# How Romanian edits change learned merges and cache reuse

[Aggregate counts and intervals](merges.json) · [Figure](merges.svg) · [Dataset and review status](../../data/romanian_pairs/README.md)

Across 15 configurations, **68.8–73.7%** of learned merges in the standard prompts survive at the corresponding location in the variant. Restrict the denominator to unchanged spans and survival rises to **96.4–97.7%**. Most losses therefore come from rewriting the characters inside a merge. Some unchanged words still pick up different tokens.

![Learned merge survival and changes on intact words](merges.svg)

## What changed for SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens?

- **406 of 590** learned rule applications survive (68.8%, 95% interval 62.8–74.4%). Of 184 losses, 169 intersect edits and 15 are wholly on unchanged text. The variant gains 48 applications, 41 across edits and 7 on unchanged text. Among visible tokens spanning multiple words, 245 of 358 survive.
- **Learned merges save 590 IDs on the standard prompts and 454 on the variants.** First-stage totals rise from 6,330 to 6,347 (+17). The variants lose 136 net savings from learned merges but save 20 IDs through added Unicode rules. The final gap is +133 (5,740 → 5,873). The paired change in learned savings per pair is -0.302 (95% interval -0.391 to -0.218). Learned savings fall on 141 pairs, rise on 10 and stay level on 299. Equal savings can hide replacement merges.
- **86 of 3,740 intact words** change tokenization in 74 pairs, up from 20 words at the first stage. The difference in percentage points is +1.76 (95% interval +0.95 to +2.65). The 95th percentile of the distance reached into unchanged text rises from 4 to 7 characters. Both maxima are 11.
- **4,211 old IDs lose cache reuse** across the 450 pairs. Of these, 748 overlap edits, 98 change on unchanged spans and 3,365 still match locally but follow a broken prefix. The minimum token edit distance totals 1,071. Shorter final sequences reduce evictions by 460 IDs, a change per pair of -1.02 (95% interval -1.20 to -0.85). They roll back more bytes of common text (620 versus 560).
- **Append-only replay** removes 467 prefix IDs across 900 branches versus 437 at stage one. The change per branch is +0.033 (95% interval +0.011 to +0.067). This experiment starts from the shared text alone. It answers a different question from replacing a completed prompt.

## Which occurrences survive?

Each cell gives survivors / standard occurrences. **Rules** include nested binary merges. **Final** counts only visible learned tokens. **Multiword** further requires overlap with at least two word spans on both sides for survival. Some learned tokens join punctuation or spaces to a single word. **Context** restricts rules to uninterrupted equal spans. The two loss columns partition all lost rules.

| Tokenizer | Rules | Final | Multiword | Context | Lost at edits | Lost in context |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 631 / 859 | 580 / 793 | 450 / 592 | 631 / 651 | 208 | 20 |
| SuperBPE B · 70% Romanian · digits + hyphens | 476 / 663 | 435 / 622 | 315 / 432 | 476 / 491 | 172 | 15 |
| SuperBPE C · 70% Romanian · digits + hyphens | 374 / 520 | 334 / 480 | 219 / 310 | 374 / 384 | 136 | 10 |
| SuperBPE A · 70% Romanian · standard | 636 / 869 | 580 / 798 | 450 / 597 | 636 / 656 | 213 | 20 |
| SuperBPE B · 70% Romanian · standard | 421 / 600 | 375 / 554 | 255 / 364 | 421 / 431 | 169 | 10 |
| SuperBPE C · 70% Romanian · standard | 379 / 515 | 339 / 475 | 219 / 300 | 379 / 389 | 126 | 10 |
| SuperBPE A · 65% Romanian · digits + hyphens | 617 / 840 | 566 / 774 | 441 / 582 | 617 / 637 | 203 | 20 |
| SuperBPE B · 65% Romanian · digits + hyphens | 406 / 590 | 365 / 549 | 245 / 358 | 406 / 421 | 169 | 15 |
| SuperBPE C · 65% Romanian · digits + hyphens | 374 / 510 | 334 / 470 | 219 / 300 | 374 / 384 | 126 | 10 |
| SuperBPE A · 65% Romanian · standard | 621 / 844 | 565 / 773 | 440 / 581 | 621 / 641 | 203 | 20 |
| SuperBPE B · 65% Romanian · standard | 411 / 595 | 370 / 554 | 245 / 358 | 411 / 426 | 169 | 15 |
| SuperBPE C · 65% Romanian · standard | 379 / 514 | 339 / 474 | 219 / 299 | 379 / 389 | 125 | 10 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 406 / 590 | 365 / 549 | 245 / 358 | 406 / 421 | 169 | 15 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 406 / 590 | 365 / 549 | 245 / 358 | 406 / 421 | 169 | 15 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 406 / 590 | 365 / 549 | 245 / 358 | 406 / 421 | 169 | 15 |

## What does the second stage save?

Counts run from standard to variant. Each configuration uses its own first-stage tokenizer. The last column gives the paired mean change in learned savings per pair and its 95% interval. The added rules for SuperBPE B Unicode + regional saved one ID on each of ten chat variants and two on each of five punctuation variants. All 20 savings came from emoji. No regional pair or boundary repair fired on these inputs.

| Tokenizer | First-stage IDs | Final IDs | Learned IDs saved | Additional IDs saved | Learned savings change per pair |
|---|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 6,389 → 6,413 | 5,530 → 5,711 | 859 → 702 | 0 → 0 | -0.349 [-0.460, -0.247] |
| SuperBPE B · 70% Romanian · digits + hyphens | 6,323 → 6,325 | 5,660 → 5,807 | 663 → 518 | 0 → 0 | -0.322 [-0.411, -0.231] |
| SuperBPE C · 70% Romanian · digits + hyphens | 6,291 → 6,298 | 5,771 → 5,899 | 520 → 399 | 0 → 0 | -0.269 [-0.353, -0.189] |
| SuperBPE A · 70% Romanian · standard | 6,692 → 6,753 | 5,823 → 6,020 | 869 → 733 | 0 → 0 | -0.302 [-0.413, -0.193] |
| SuperBPE B · 70% Romanian · standard | 6,612 → 6,663 | 6,012 → 6,184 | 600 → 479 | 0 → 0 | -0.269 [-0.358, -0.180] |
| SuperBPE C · 70% Romanian · standard | 6,588 → 6,640 | 6,073 → 6,220 | 515 → 420 | 0 → 0 | -0.211 [-0.289, -0.133] |
| SuperBPE A · 65% Romanian · digits + hyphens | 6,394 → 6,421 | 5,554 → 5,731 | 840 → 690 | 0 → 0 | -0.333 [-0.436, -0.236] |
| SuperBPE B · 65% Romanian · digits + hyphens | 6,330 → 6,347 | 5,740 → 5,893 | 590 → 454 | 0 → 0 | -0.302 [-0.391, -0.218] |
| SuperBPE C · 65% Romanian · digits + hyphens | 6,292 → 6,293 | 5,782 → 5,884 | 510 → 409 | 0 → 0 | -0.224 [-0.307, -0.142] |
| SuperBPE A · 65% Romanian · standard | 6,697 → 6,764 | 5,853 → 6,044 | 844 → 720 | 0 → 0 | -0.276 [-0.382, -0.171] |
| SuperBPE B · 65% Romanian · standard | 6,623 → 6,685 | 6,028 → 6,210 | 595 → 475 | 0 → 0 | -0.267 [-0.356, -0.178] |
| SuperBPE C · 65% Romanian · standard | 6,585 → 6,636 | 6,071 → 6,211 | 514 → 425 | 0 → 0 | -0.198 [-0.278, -0.120] |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 6,330 → 6,347 | 5,740 → 5,893 | 590 → 454 | 0 → 0 | -0.302 [-0.391, -0.218] |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 6,330 → 6,347 | 5,740 → 5,893 | 590 → 454 | 0 → 0 | -0.302 [-0.391, -0.218] |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 6,330 → 6,347 | 5,740 → 5,873 | 590 → 454 | 0 → 20 | -0.302 [-0.391, -0.218] |

## How far does an edit travel?

Every cell compares **first stage → final output**. Words are intact words with changed tokens. Reach is the 95th percentile in characters. The remaining columns total token operations, shared prefix IDs, invalidated old IDs, lost common-prefix bytes and IDs removed during append replay.

| Tokenizer | Words | Reach | Min edits | Prefix | Invalidated | Bytes lost | Append removals |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 20 → 111 | 4 → 8 | 1,127 → 1,123 | 1,687 → 1,470 | 4,702 → 4,060 | 533 → 645 | 417 → 458 |
| SuperBPE B · 70% Romanian · digits + hyphens | 20 → 89 | 4 → 7 | 1,114 → 1,091 | 1,649 → 1,504 | 4,674 → 4,156 | 556 → 626 | 434 → 469 |
| SuperBPE C · 70% Romanian · digits + hyphens | 20 → 66 | 4 → 6 | 1,105 → 1,076 | 1,637 → 1,512 | 4,654 → 4,259 | 560 → 620 | 435 → 465 |
| SuperBPE A · 70% Romanian · standard | 20 → 116 | 4 → 8 | 1,107 → 1,122 | 1,793 → 1,561 | 4,899 → 4,262 | 469 → 621 | 372 → 438 |
| SuperBPE B · 70% Romanian · standard | 20 → 86 | 4 → 8 | 1,089 → 1,097 | 1,749 → 1,604 | 4,863 → 4,408 | 472 → 582 | 379 → 424 |
| SuperBPE C · 70% Romanian · standard | 20 → 66 | 4 → 6 | 1,075 → 1,075 | 1,743 → 1,603 | 4,845 → 4,470 | 476 → 586 | 380 → 420 |
| SuperBPE A · 65% Romanian · digits + hyphens | 20 → 116 | 4 → 8 | 1,121 → 1,124 | 1,691 → 1,488 | 4,703 → 4,066 | 537 → 640 | 420 → 456 |
| SuperBPE B · 65% Romanian · digits + hyphens | 20 → 86 | 4 → 7 | 1,113 → 1,086 | 1,659 → 1,529 | 4,671 → 4,211 | 560 → 620 | 437 → 467 |
| SuperBPE C · 65% Romanian · digits + hyphens | 20 → 66 | 4 → 6 | 1,099 → 1,070 | 1,636 → 1,511 | 4,656 → 4,271 | 560 → 620 | 435 → 465 |
| SuperBPE A · 65% Romanian · standard | 20 → 116 | 4 → 8 | 1,101 → 1,118 | 1,797 → 1,579 | 4,900 → 4,274 | 473 → 616 | 375 → 436 |
| SuperBPE B · 65% Romanian · standard | 20 → 91 | 4 → 8 | 1,083 → 1,090 | 1,760 → 1,615 | 4,863 → 4,413 | 476 → 586 | 382 → 427 |
| SuperBPE C · 65% Romanian · standard | 20 → 70 | 4 → 6 | 1,074 → 1,073 | 1,737 → 1,597 | 4,848 → 4,474 | 476 → 586 | 380 → 420 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 20 → 86 | 4 → 7 | 1,113 → 1,086 | 1,659 → 1,529 | 4,671 → 4,211 | 560 → 620 | 437 → 467 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 20 → 86 | 4 → 7 | 1,113 → 1,086 | 1,659 → 1,529 | 4,671 → 4,211 | 560 → 620 | 437 → 467 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 20 → 86 | 4 → 7 | 1,113 → 1,071 | 1,659 → 1,529 | 4,671 → 4,211 | 560 → 620 | 437 → 467 |

### How much of a prompt can other tokenizers reuse?

The [29-tokenizer comparison](../leaderboards/context.md#replacing-completed-prompts) uses final IDs so it also covers tokenizers without a second merge stage. The right side shows the same 450 rewrites. The left side shows a separate set of 2,500 appends. Prefill counts the new IDs a model would process after reusing the matching prefix.

![Earlier IDs replaced after appends and intact words affected by rewrites](../leaderboards/context-cache.svg)

## Where do savings change for SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens?

The 45 legacy cedilla pairs become identical under Romanian normalization. Excluding them gives 68.5% rule survival over 405 changed pairs. Topic totals are descriptive. A small number of repeated templates can dominate a row.

| Intervention | Pairs | Rules, standard → variant | Survived | Lost in context | Affected words, first → final |
|---|---:|---:|---:|---:|---:|
| Chat abbreviations | 55 | 73 → 48 | 48 | 0 | 0 → 0 |
| Legacy cedillas | 45 | 5 → 5 | 5 | 0 | 0 → 0 |
| Forum, chat and SMS | 35 | 39 → 24 | 14 | 5 | 10 → 20 |
| Contractions | 40 | 73 → 43 | 43 | 0 | 0 → 5 |
| Currency | 30 | 60 → 55 | 50 | 0 | 0 → 5 |
| Dates and times | 15 | 40 → 30 | 30 | 0 | 0 → 0 |
| Diacritics in context | 45 | 74 → 69 | 64 | 5 | 0 → 5 |
| Legal references | 20 | 30 → 10 | 5 | 0 | 0 → 5 |
| Romanian + English / code | 30 | 20 → 25 | 10 | 5 | 0 → 15 |
| Proper names | 20 | 26 → 17 | 17 | 0 | 0 → 4 |
| Numbers | 25 | 40 → 30 | 30 | 0 | 0 → 0 |
| Simulated OCR | 30 | 40 → 40 | 40 | 0 | 0 → 0 |
| Punctuation | 25 | 26 → 26 | 25 | 0 | 10 → 11 |
| Regional forms | 35 | 44 → 32 | 25 | 0 | 0 → 16 |

## Measurement and limits

1. Select the 450 synthetic pairs labeled equivalent. Labels await independent review. Apply Romanian normalization and encode as ordinary text with the verified portable bundles. Align code points by minimum unit-cost Levenshtein distance, breaking ties from the left in match, substitution, deletion, insertion order. Repeated characters can admit other valid alignments. Project exact runs to UTF-8 byte positions, including partial characters. A span touching replaced or deleted text or crossing an insertion is edited. Mapping in reverse classifies gains.
2. Walk each final ID's binary tree, including nested rules absorbed by later merges. For the regional bundle, split the original fit from the appended rules at the manifest’s `unicode_upgrade.zero_counts_from_id` (96,000). Count only fitted applications in survival rates. A survivor needs the same ID at the exact projected byte span in the same pair. A repeated ID elsewhere gets no credit. Verify expansion to stage one and reconcile every length reduction with fitted and appended merges. Boundary repairs preserve length. All counts refer to individual occurrences.
3. Use the paired dataset's shared word expression, including hyphenated words and decimal numbers. Require a whole equal word with matching boundaries on both sides. A word changes if any overlapping old token fails the exact span and ID test, including tokens extending outside that word. Reach is the farthest unchanged character covered by a changed old token, measured to the nearest edit within its equal run, adjacent = 1. Use zero if none. Percentiles use the higher observed value.
4. Compare complete sequences by minimum unit-cost ID edits. For a full causal KV cache retain only the longest identical ID prefix. Invalidated = old length minus retained IDs. Prefill = new length minus retained IDs. Bytes lost = common UTF-8 prefix length minus bytes carried by retained IDs. Separately stream the longest common normalized character prefix and append each side's remaining text once, including empty suffixes. Check both the stream output and cache update against offline encoding. Compare with re-encoding the same prefixes at stage one.
5. Draw 5,000 paired bootstrap replicates of 90 whole template families with replacement within each of 14 phenomena, seed 20270101. Keep both sides, stages and configurations together. Recompute pooled ratios or means on each draw. Intervals use the 2.5th and 97.5th percentiles. They describe template variation under this fixed mixture. Related families may still be dependent. No simultaneous ranking, traffic estimate, model quality, latency or measured cache memory is implied.

## Reproduce offline

Run from the repository root with the benchmark dependencies and `PYTHONPATH=src`. The first command rewrites the three artifacts. The second recomputes them and checks exact bytes without writing.

```sh
python -m benchmarks.sensitivity_merges
python -m benchmarks.sensitivity_merges --check
python -m pytest -q tests/test_sensitivity_merges.py
```

The JSON stores additive totals, including sums of per-pair reach, and the same counts per phenomenon. Tails give per-pair percentiles and maxima. Interval arrays contain the estimate, lower and upper limits. No prompt text or token sequences are exported.

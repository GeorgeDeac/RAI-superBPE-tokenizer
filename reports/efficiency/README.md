# Compression, spelling and language-model performance

[Paired comparisons](comparisons.md) · [G2 bake-off](../g2-bakeoff/README.md) · [Model loss](#compression-and-model-loss) · [Rai-150M](#rai-150m-at-four-prompt-lengths) · [Reproduction](../../docs/evaluation.md#paired-efficiency-and-continuation-tests)

How many tokens does the same text need? How well does a model predict the next passage? These experiments measure the two questions separately.

## Matched documents

On the public Romanian set, SuperBPE B Unicode + regional shortened **807 of 3,126 documents** compared with SuperBPE B Unicode (v1.3.0). The other 2,319 documents kept the same length.

In the shared G2 bake-off, SuperBPE B Unicode + regional used fewer tokens than the released RAI BPE 96k on **3,736 of 3,806 documents**. Removing diacritics increased its length on 2,219 documents and reduced it on 676. Its mean domain overhead was **+1.01%**. Legacy cedillas had zero cost because the tokenizer maps them to comma-below forms before encoding.

![Shorter, tied and longer sequences in the G2 bake-off](../figures/g2-paired.svg)

**Compression rate (CR)** divides Unicode characters by tokens. **Fertility (FR)** divides tokens by words. **Token overhead (TO)** is `100 × (FR_variant / FR_normalized − 1)`. The [public leaderboard](../../README.md#romanian-leaderboard) pools 3,126 documents and counts whitespace words. G2 uses its shared word rule, including hyphenated forms and formatted numbers, and averages five domain rates equally. The datasets overlap. Neither totals nor rankings should be pooled across them.

The table below uses G2 domain means and 95% intervals from 1,000 paired document resamples within domains. The G2 run scored existing tokenizer files. Its results informed the coverage changes, so it measures progress on a known issue. [Training mix and documents](../../docs/training-data.md)

![G2 compression and fertility with 95% intervals](../figures/g2-rates.svg)

| G2 candidate | CR ↑ [95%] | FR ↓ [95%] | TO stripped [95%] | TO cedillas [95%] |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% · digits + hyphens | 5.1819 [5.0388, 5.3053] | 1.2597 [1.2239, 1.3187] | 1.0888% [0.8633, 1.2888] | 0.0000% [0.0000, 0.0000] |
| SuperBPE B · 96k | 5.1462 [5.0095, 5.2630] | 1.2675 [1.2328, 1.3249] | 0.9856% [0.8014, 1.1410] | 0.0000% [0.0000, 0.0000] |
| SuperBPE B Reuse | 5.1462 [5.0095, 5.2630] | 1.2675 [1.2328, 1.3249] | 0.9856% [0.8014, 1.1410] | 0.0000% [0.0000, 0.0000] |
| SuperBPE B Unicode | 5.1480 [5.0115, 5.2643] | 1.2669 [1.2322, 1.3242] | 0.9860% [0.8018, 1.1415] | 0.0000% [0.0000, 0.0000] |
| SuperBPE B Unicode + regional | 5.1516 [5.0153, 5.2678] | 1.2659 [1.2311, 1.3230] | 1.0063% [0.8253, 1.1608] | 0.0000% [0.0000, 0.0000] |
| SuperBPE C · 65% · digits + hyphens | 5.0609 [4.9342, 5.1677] | 1.2877 [1.2540, 1.3436] | 0.9049% [0.7441, 1.0268] | 0.0000% [0.0000, 0.0000] |
| RAI BPE 96k | 4.2787 [4.1800, 4.3677] | 1.5199 [1.4867, 1.5709] | 0.2984% [0.1933, 0.3724] | 0.0000% [0.0000, 0.0000] |
| Neurograf 80k | 3.9053 [3.7652, 4.0378] | 1.7339 [1.6211, 1.9378] | 0.7301% [0.6179, 0.8201] | 13.6114% [12.7312, 14.4765] |
| Qwen 3 | 2.8359 [2.7958, 2.8819] | 2.2889 [2.2639, 2.3294] | -6.9984% [-7.3020, -6.6979] | -0.3256% [-0.3686, -0.2927] |

### Paired tests

| Study | Documents | Conditions | Friedman χ² | df | Kendall W | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Romanian documents | 3,126 | 68 | 161,710.89 | 67 | 0.772 | ≤ 10⁻³⁰⁰ |
| G2 normalized | 3,806 | 57 | 180,451.64 | 56 | 0.847 | ≤ 10⁻³⁰⁰ |
| G2 spellings · SuperBPE B Unicode + regional | 3,806 | 3 | 1,644.80 | 2 | 0.216 | ≤ 10⁻³⁰⁰ |

Friedman tests compare all conditions on each document, using average ranks for ties. Kendall W measures agreement in those rankings. CR reverses the FR ranks because a document’s characters and words are fixed. Both metrics give the same omnibus result. The spelling test compares three versions within each tokenizer. We adjust over both metrics per corpus and over all 114 spelling tests separately.

For each pair we compute **two-sided Wilcoxon signed-rank tests** on document-level rate differences. We round to 12 decimals, drop zeros and average tied absolute ranks. Up to 50 nonzero differences we enumerate the conditional sign distribution by dynamic programming. Larger samples use the tie-adjusted normal approximation without continuity correction. All ties get p = 1 and no effect estimate. Rank-biserial r is the positive minus negative rank sum divided by their sum.

Bonferroni correction includes both metrics and every pair in each family. There are 4,556 public, 3,192 G2 and 342 spelling comparisons. The spelling family includes all three contrasts for every tokenizer. Tests give each document one vote, regardless of length or domain. They assess rank differences under the paired assumptions, including independent documents and symmetry for signed ranks. Related documents or duplicate sources can make uncertainty look too small.

On G2, SuperBPE B Unicode + regional shortened 815 documents relative to SuperBPE B Unicode. Its FR effect is -1 among changed documents (adjusted p = 1.58e-131). On 2,991 documents the lengths tied. The median change was zero and pooled tokens fell **0.1394%**. Mean byte fallback fell **46.50%** relative to SuperBPE B Unicode.

[See all candidates and both spelling changes](comparisons.md) · [Translation CR and FR](../parallel/README.md#flores-200-compression-and-fertility)

## Compression and model loss

The [small decoder experiment](../experiments.md#language-model-screen) holds training text fixed. Across 16 distinct 96k tokenizers with random embeddings, more characters per token correlated with **higher early loss**. Lower bits per UTF-8 byte (BPB) means better prediction. The same direction appears in both seeds and within the twelve SuperBPE fits.

![Character compression against loss for four matched recipes](../figures/compression-loss.svg)

| Cohort | ρ mean BPB | ρ seed 42 | ρ seed 73 | Permutations | p for mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four BPE and twelve SuperBPE | +0.837 | +0.755 | +0.901 | 331,776 | 0.000344 |
| SuperBPE only | +0.839 | +0.804 | +0.923 | 1,296 | 0.000772 |
| Separate coverage experiment | +0.975 | +0.975 | +0.564 | 120 | 0.0333 |

We re-encoded the exact 256 clean evaluation windows from Wikipedia, books, law and web (89,084 characters, 13,142 whitespace words, 93,176 bytes). The score is Spearman correlation between pooled CR and mean test BPB over two seeds. FR reverses the sign because these windows are fixed. Each tokenizer contributes once. Composed embeddings reuse a tokenizer and are excluded.

Within each combination of training mix and splitting rule, we enumerate all permutations of the mean scores and report the fraction with an absolute correlation at least as large as observed. The main test has four blocks of four. The SuperBPE subset has four blocks of three. The five coverage configurations form one small block and share fits with the main run. These exploratory p-values assume exchangeability within blocks. The subset and coverage checks are dependent sensitivity analyses.

Each run lasted only 256 updates on 4,096 windows. More compression also means fewer prediction targets. The results cannot establish a causal effect or predict a fully trained model’s ranking. For the [coverage runs](../coverage/README.md#what-did-the-models-learn), SuperBPE B and SuperBPE B Reuse tie on length and the ordering of their losses switches between seeds. Those runs include SuperBPE B Unicode (the v1.3.0 default). They predate the regional extension.

| Tokenizer | Eval tokens | CR ↑ | FR ↓ | Mean BPB ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE C · 65% Romanian · standard | 19,700 | 4.5220 | 1.4990 | 2.7518 |
| SuperBPE C · 70% Romanian · standard | 19,657 | 4.5319 | 1.4957 | 2.7521 |
| BPE 96k · 65% Romanian · standard | 21,758 | 4.0943 | 1.6556 | 2.7563 |
| BPE 96k (released) · 70% Romanian · standard | 21,758 | 4.0943 | 1.6556 | 2.7582 |
| BPE 96k · 65% Romanian · digits + hyphens | 21,079 | 4.2262 | 1.6039 | 2.7605 |
| SuperBPE B · 70% Romanian · standard | 19,426 | 4.5858 | 1.4782 | 2.7663 |
| SuperBPE B · 65% Romanian · standard | 19,554 | 4.5558 | 1.4879 | 2.7725 |
| BPE 96k · 70% Romanian · digits + hyphens | 21,066 | 4.2288 | 1.6030 | 2.7791 |
| SuperBPE A · 70% Romanian · standard | 19,353 | 4.6031 | 1.4726 | 2.7803 |
| SuperBPE C · 70% Romanian · digits + hyphens | 19,092 | 4.6660 | 1.4527 | 2.7859 |
| SuperBPE C · 65% Romanian · digits + hyphens | 19,132 | 4.6563 | 1.4558 | 2.7931 |
| SuperBPE B · 70% Romanian · digits + hyphens | 18,913 | 4.7102 | 1.4391 | 2.7961 |
| SuperBPE A · 65% Romanian · standard | 19,445 | 4.5813 | 1.4796 | 2.8003 |
| SuperBPE B · 65% Romanian · digits + hyphens | 19,003 | 4.6879 | 1.4460 | 2.8012 |
| SuperBPE A · 65% Romanian · digits + hyphens | 18,916 | 4.7095 | 1.4394 | 2.8185 |
| SuperBPE A · 70% Romanian · digits + hyphens | 18,856 | 4.7244 | 1.4348 | 2.8286 |

## Rai-150M at four prompt lengths

[Rai-150M-Base](https://huggingface.co/rai-llm/rai-150m-base/tree/9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a) uses the released RAI BPE 96k. We verified its tokenizer, configuration and weights by SHA-256. **Only that native vocabulary was passed to the model.** This experiment measures the effect of providing earlier text to the same model. A SuperBPE generation comparison needs separately trained weights.

We took 24 long documents each from Wikipedia, books and legal text. The same 64-token continuation is scored four times per document, with progressively more text visible before it. Each width thus predicts 4,608 target tokens covering 20,320 bytes. The longest sequence uses 4,032 of 4,096 positions.

| Prompt tokens | BPB ↓ | Top-1 ↑ | Overlap ↑ | Repetition ↓ | Generated IDs | EOS | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 1.1263 | 39.47% | 3.63% | 50.91% | 4,543 | 2 | 0 |
| 1,024 | 1.0255 | 43.58% | 5.81% | 47.67% | 4,586 | 1 | 1 |
| 2,048 | 1.0090 | 44.16% | 5.56% | 49.57% | 4,608 | 0 | 1 |
| 3,968 | 0.9944 | 45.23% | 6.43% | 46.92% | 4,553 | 1 | 1 |

**Prediction** uses the correct preceding tokens. BPB divides the summed negative log₂ probability of the target by its UTF-8 bytes. Top-1 gives the fraction of target IDs predicted correctly. **Generation** starts from the prompt alone and greedily emits up to 64 tokens, stopping before EOS. Overlap is clipped token 4-gram precision against the single reference. Repetition counts occurrences beyond the first in each output. Both divide by the number of generated 4-grams pooled over outputs. EOS counts early stops and exact counts full matches.

![Paired changes in next-token prediction and greedy generation](../figures/rai-context.svg)

| Change vs 256 | Δ BPB | Δ top-1 (pp) | Δ overlap (pp) | Δ repetition (pp) |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | -0.101 [-0.169, -0.051] | +4.102 [+1.519, +7.335] | +2.184 [-0.149, +5.559] | -3.247 [-8.652, +2.319] |
| 2,048 | -0.117 [-0.189, -0.064] | +4.688 [+1.953, +8.030] | +1.927 [-0.368, +5.288] | -1.345 [-7.060, +4.257] |
| 3,968 | -0.132 [-0.204, -0.077] | +5.751 [+3.060, +9.049] | +2.805 [+0.364, +6.242] | -3.991 [-10.435, +2.296] |
| 3,968 · omit repeat | -0.113 [-0.171, -0.069] | +4.820 [+2.553, +7.548] | +1.418 [+0.072, +2.997] | -3.276 [-9.676, +3.125] |

The intervals are paired 95% percentiles from 10,000 document resamples within domains, seed 42. They are pointwise intervals. More context improved prediction. The interval for repetition includes zero. Reference overlap measures literal reuse, and says little about the plausibility of other continuations.

The **one exact match** at each longer width comes from the same legal document (index 91, zero-based). Its full target occurs earlier in the visible prompt. Excluding that document at every width leaves 71 documents and zero exact matches. The BPB improvement persists. This is a post hoc sensitivity check.

| Prompt tokens | Wikipedia BPB | Books BPB | Legal BPB | BPB omitting repeat | Overlap omitting repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | 1.1283 | 1.4491 | 0.8389 | 1.1154 | 3.68% |
| 1,024 | 1.0608 | 1.3383 | 0.7172 | 1.0333 | 4.48% |
| 2,048 | 1.0482 | 1.3104 | 0.7073 | 1.0166 | 4.23% |
| 3,968 | 1.0243 | 1.2981 | 0.6989 | 1.0019 | 5.10% |

Documents must fit the largest prompt plus its target. Within each domain, sort by SHA-256 of normalized UTF-8 text. Use the first 64 hash bits modulo the number of possible target offsets to choose one per document. Skip cuts that break a Unicode character. Model runs used no template, BOS or padding, batch size four, BF16 and SDPA on an RTX 3090. Training overlap is unknown. This selected sample cannot measure factual correctness, reliable retrieval or an effective context limit.

### How much space would the same prompts need?

![Prompt savings for each of the 72 documents at four lengths](../figures/prompt-savings.svg)

Re-encoding the longest prompt texts with SuperBPE B Unicode + regional took **15.13% fewer tokens** than re-encoding them with the released BPE. These are counts only. We decoded each prompt and checked that every tokenizer recovered the text. A prompt cut out of a longer token stream can segment differently when encoded alone, so even the released BPE totals can differ slightly from 72 times the nominal width.

| Tokenizer | 256 prompt | 1,024 prompt | 2,048 prompt | 3,968 prompt | Saved at 3,968 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 15,631 | 62,428 | 125,153 | 241,264 | +15.55% |
| SuperBPE A · 65% Romanian · digits + hyphens | 15,608 | 62,451 | 125,260 | 241,489 | +15.47% |
| SuperBPE B · 70% Romanian · digits + hyphens | 15,657 | 62,597 | 125,526 | 242,114 | +15.25% |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 15,652 | 62,685 | 125,676 | 242,465 | +15.13% |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 15,671 | 62,751 | 125,805 | 242,649 | +15.07% |
| SuperBPE B · 65% Romanian · digits + hyphens | 15,682 | 62,790 | 125,897 | 242,749 | +15.03% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 15,682 | 62,790 | 125,897 | 242,749 | +15.03% |
| SuperBPE C · 70% Romanian · digits + hyphens | 15,836 | 63,391 | 127,005 | 245,211 | +14.17% |
| SuperBPE C · 65% Romanian · digits + hyphens | 15,862 | 63,548 | 127,361 | 245,896 | +13.93% |
| SuperBPE A · 70% Romanian · standard | 16,131 | 64,400 | 128,951 | 248,285 | +13.09% |
| SuperBPE A · 65% Romanian · standard | 16,124 | 64,452 | 129,111 | 248,550 | +13.00% |
| SuperBPE B · 70% Romanian · standard | 16,184 | 64,673 | 129,511 | 249,411 | +12.70% |
| SuperBPE B · 65% Romanian · standard | 16,209 | 64,865 | 129,897 | 250,119 | +12.45% |
| SuperBPE C · 70% Romanian · standard | 16,376 | 65,537 | 131,128 | 252,820 | +11.51% |
| SuperBPE C · 65% Romanian · standard | 16,409 | 65,704 | 131,493 | 253,518 | +11.26% |
| BPE 96k · 65% Romanian · digits + hyphens | 17,731 | 71,134 | 142,521 | 276,307 | +3.29% |
| BPE 96k (released) · 70% Romanian · standard | 18,429 | 73,725 | 147,453 | 285,693 | +0.00% |

### The same prompts across 29 tokenizers

The table above compares each row with released RAI BPE 96k. The chart below instead shows how much SuperBPE B Unicode + regional saves against each row at the longest setting. Salamandra 2B dropped a leading space on some prompts. The [full results](../leaderboards/context.md#four-views-of-each-document) also report averages on prompts that every tokenizer decoded exactly.

![Mean prompt lengths and paired intervals for savings at 3,968 tokens](../leaderboards/context.svg)

## Evidence and scope

The [Alostad and Almutairi study](https://doi.org/10.3390/bdcc10100356) motivates the efficiency metrics and rank tests. Their downstream outcome was classification macro-F1. We measure prediction loss and literal continuation overlap in Romanian. This work does not replicate the Arabic fine-tuning study.

[G2 counts](../g2-bakeoff/paired-counts.json.gz) · [Public counts](../parallel/spacing.json.gz) · [Word, character and prompt counts](denominators.json) · [Signed ranks](pairs.json.gz) · [Test statistics and intervals](statistics.json) · [Rai-150M per-document scores](rai-context.json)

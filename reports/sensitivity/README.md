# How sensitive is SuperBPE to Romanian rewrites?

**SuperBPE B Unicode kept most of its compression advantage when we rewrote the prompts.** Against RAI BPE 96k, savings fell from **12.33% to 10.82%**. The loss of 1.51 percentage points has a 95% interval of 0.84 to 2.17 points. Across both wordings the default saved 1,522 tokens out of 13,155.

[All 23 tokenizers and tests](tables.md) · [Results by topic](summary.csv) · [Estimates and intervals](statistics.json) · [Input counts](../romanian-pairs/counts.json.gz) · [Study design](../../data/romanian_pairs/README.md)

## Two ways to measure change

For each question, subtract the standard prompt’s token count from the variant’s. The **net change** averages these differences. The **absolute change** averages their magnitudes. If one prompt grows by two tokens and another shrinks by two, the net change is zero and the absolute change is two.

![Directions of token changes and paired differences with family bootstrap intervals](paired.svg)

| Measure over 450 pairs | SuperBPE B Unicode | RAI BPE 96k | Difference [95% interval] |
|---|---:|---:|---:|
| Net tokens per rewrite | +0.340 | +0.136 | +0.204 [+0.098, +0.311] |
| Absolute tokens per rewrite | 0.771 | 0.824 | −0.053 [−0.169, +0.058] |
| Share that got longer | 30.44% | 26.67% | +3.78 pp [−2.44, +10.22] |
| Growth in total tokens | +2.67% | +0.93% | +1.73 pp [+0.96, +2.50] |
| Growth in tokens per word | +6.41% | +4.61% | +1.80 pp [+0.99, +2.61] |

SuperBPE B Unicode had **17 more increases and 23 fewer decreases**. The 95th percentile of the absolute change was three tokens for both tokenizers. The data support a larger average net increase in this sample. The magnitude of a typical individual change is less clear.

The intervals above address individual estimates. In a separate screen across 40 paired signed-rank tests, the adjusted p-values for the RAI BPE 96k comparison were **0.0587 for net change** and **1.000 for absolute change**. Neither passed 0.05. These tests use ranks and account for multiple comparisons, while the chart estimates means one comparison at a time. [Statistical methods](#statistical-methods)

## Which edits matter?

In `Am un bilet pentru Mara. Pentru cine e biletul?`, substituting `pt` kept the count at 11 for both tokenizers. In `Trimiterea este la articolul 3 alineatul (2) litera b). Ce literă se indică?`, using `art. 3 alin. (2) lit. b)` raised the counts from 17 to 21 for SuperBPE B Unicode and from 19 to 22 for RAI BPE 96k. These are whole prompts from [the paired dataset](../../data/romanian_pairs/pairs.jsonl).

![Net and absolute differences by topic, with the number of independent templates](topics.svg)

Legal citations had the largest observed net difference, but only four template families. Leaving out one topic at a time gave **+0.167 to +0.237** extra net tokens per rewrite. None of the 14 omissions changed the direction. On the separate 26 [published pairs](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4), the estimate was +0.231 [−0.115, +0.577]. This smaller sample cannot resolve the difference.

## Where did the extra tokens come from?

| Stage for SuperBPE B Unicode | Standard | Variant | Effect on final length |
|---|---:|---:|---:|
| First-stage tokens | 6,330 | 6,347 | +17 |
| Tokens saved by learned merges | 590 | 454 | +136 |
| Final tokens | 5,740 | 5,893 | +153 |

Of the 590 learned binary merges, **406 survived** at the aligned location. Of the 184 losses, 169 touched an edit. On unchanged spans, 406 of 421 survived. The variant also gained 48 merges. [All 14 configurations and aligned spans](merges.md)

Rewriting a completed prompt invalidated 4,211 cached token positions across all pairs, 460 fewer than at stage one. Appending each ending to the common prefix removed 467 tokens across 900 branches, 30 more than at stage one. These counts describe the work a prefix cache can reuse. They do not measure elapsed time. [Cache and streaming results](merges.md)

## Which configuration balances compression and stability?

![Total token counts against mean absolute changes for 14 SuperBPE configurations](frontier.svg)

SuperBPE A with 70% Romanian and digit and hyphen splitting used the fewest tokens. SuperBPE B Unicode tied for the smallest observed absolute change. Both belonged to the **Pareto frontier**. No other tested configuration improved one of their two measures while matching or improving the other. The default remained on the frontier in 63.9% of family resamples. Small differences in the chosen examples can change membership.

Across the 12 original configurations, digit and hyphen splitting reduced mean absolute movement by 0.063 tokens [0.014, 0.110] compared with standard splitting. The 65% versus 70% Romanian recipe difference was −0.023 [−0.049, +0.002]. The recipes also differ in their other sources. On the separate 3,126-document benchmark, omitting one source at a time moved the default between ranks 2 and 4 for token count among the same 23 tokenizers. [Matched comparisons and source mix](tables.md#which-configuration-choices-matter)

### How does the ranking change outside the RAI family?

The same six configurations remain on the frontier when the comparison expands to 67 tokenizers. The three SuperBPE B profiles coincide on these inputs. Lab Unigram lost text on 60 variants and is shown separately from the frontier.

![Compression and stability across all 67 tokenizers](../leaderboards/rewrites-frontier.svg)

SuperBPE B Unicode tied for first on absolute change, both with and without the legacy spelling controls. When we divide the total absolute change by each tokenizer’s starting count, it ranks 29th. A tokenizer can start from a shorter prompt and still have a larger percentage change.

![Absolute and relative sensitivity on the 67-tokenizer panel](../leaderboards/rewrites.svg)

[Full tables and paired intervals](../leaderboards/rewrites.md) · [Short Romanian prompts](../leaderboards/rai108.md) · [Prefix reuse on the same rewrites](../leaderboards/context.md#replacing-completed-prompts)

## Additional experiments

| Question | What we measured |
|---|---|
| [How much does spelling or byte coverage matter?](noise.md) | Five tokenizers saw 288 passages under 26 conditions. Replacing 10% of eligible initials with Latin Extended-A letters gave SuperBPE B Unicode **0.097% partial UTF-8 tokens**. Emoji at the same positions gave **8.612%**. The Latin test targets a block covered by the extension. These are artificial edits. |
| [Do the models keep answering correctly?](downstream.md) | SuperBPE B Unicode started with fewer correct answers. Its accuracy fell 1.56 and 1.11 percentage points less than continued RAI BPE 96k for seeds 12 and 42. Both intervals include zero. Among questions both initially got right, SuperBPE B Unicode lost two more answers in each seed. |
| [Can training reward merges that survive edits?](pilot.md) | With a small 4,096 + 256 vocabulary, rewarding survival cost **0.13% more clean tokens** and saved **1.01%** after both edits. Wikipedia accounted for 343 of 383 saved tokens. The pilot leaves all released models unchanged. |

[![Costs of ranking merges by edit survival alongside frequency, with paired row intervals](pilot.svg)](pilot.md)

The [28-tokenizer edit study](../leaderboards/noise.md) extends the five-tokenizer test above. The curves show net changes from each tokenizer’s clean total. The [dose-by-dose fallback chart](../leaderboards/noise-fallback.svg) tracks partial UTF-8 tokens separately.

![How five types of edits change token counts across 28 tokenizers](../leaderboards/noise-curves.svg)

## How repeatable are the model scores?

We [repeated the small decoder experiment](../../docs/benchmarks.md#repeating-the-training-runs) with the same input windows, seeds, token counts and padding. Of 60 runs, 47 matched the original bits per byte (BPB) exactly. The largest absolute difference for a single run was 0.00714 BPB. Eight settings occur in both experiments, leaving 52 distinct settings. The [new replay](proxy-replay.csv) records the scores and checkpoint hashes separately from the [earlier replay](../experiment/replay.csv).

| Randomly initialized embeddings, mean of seeds 42 and 73 | Original BPB ↓ | New replay BPB ↓ |
|---|---:|---:|
| SuperBPE B | 2.80121 | 2.80121 |
| SuperBPE B Reuse | 2.80054 | 2.80257 |
| SuperBPE B Unicode | 2.80337 | 2.80361 |

These rows use the [coverage runs](../coverage/README.md). SuperBPE B Reuse and SuperBPE B switched order. With composed embeddings the two kept their original order. In the 44-run matrix, SuperBPE C with 65% Romanian and standard splitting again had the lowest mean BPB. A small gap in this experiment is weak evidence for choosing a vocabulary. The [Rai-150M answer comparison](downstream.md) uses different models and tasks.

## Statistical methods

- **Sample.** We use the [450 synthetic pairs](../romanian-pairs/README.md) designed to preserve the answer, grouped into 90 template families of five examples across 14 topics. The labels await independent review. The 100 answer-changing contrasts, 81 ambiguous or collapsed examples and 26 published pairs stay separate. Results are conditional on this selection and the fitted tokenizers.
- **Intervals.** Resample families with replacement within each topic, preserving its size. Each draw keeps both wordings, all five examples and every tokenizer together. Use 5,000 draws with seed 20270101 and the 2.5th and 97.5th percentiles. The published sample uses one family per pair within its four categories. The topic intervals are exploratory, especially for topics with only three or four families. The downstream, noise and training studies describe their own sampling units and seeds.
- **Denominators.** Growth is the percentage change in pooled counts. For token overhead, divide each side’s total tokens by its own word count before computing growth. For savings, divide the default token total by the comparison total on the same side, subtract from one and multiply by 100. Differences use unrounded estimates. Percentage-point differences are marked pp.
- **Ranking tests.** SuperBPE B Unicode, SuperBPE B Reuse and SuperBPE B with the same recipe and splitting produced identical token ID streams on all 1,314 inputs. Count them once for inference, retaining 21 columns. Friedman tests use the 90 family means and a Bonferroni correction across the two outcomes. Both reject equal ranks across the full roster. Kendall’s W was 0.182 for net and 0.072 for absolute change. These global results do not identify which tokenizers differ.
- **Individual tests.** Compare the default with each of 20 distinct alternatives on both outcomes. Apply Holm’s step-down correction across all 40 two-sided Wilcoxon tests. Omit zero differences, use midranks and compute exact sign flips for up to 50 nonzero family differences, otherwise use a tie-aware normal approximation. The signed-rank interpretation assumes independent families and symmetry of the differences under the null. The [JSON](statistics.json) includes raw p-values, rank-biserial effects, ties and adjusted p-values.
- **Practical equivalence.** Two one-sided tests use the paired family mean, topic weights fixed at their observed shares, within-topic sampling variances and Satterthwaite degrees of freedom. At 5%, the 90% interval must fall inside the chosen margin. Neither outcome establishes equivalence within ±0.10 tokens. Absolute change passes at ±0.25. We show all three exploratory margins, including ±0.05, in the [equivalence table](tables.md#global-and-equivalence-tests).
- **Configuration effects.** Average matched contrasts over the 2 training recipes × 2 splitting policies × 3 merge budgets. For each outcome fit topic, tokenizer and their interaction as fixed effects, with a random intercept per template family nested in topic. The input is a complete family × tokenizer matrix of five-example means. The balanced design permits a closed-form restricted maximum likelihood estimate using within-family contrasts and between-family variance. The [variance shares](tables.md#which-configuration-choices-matter) combine empirical variance of the fitted cells with estimated family and residual variances. They describe this design and cannot separate training seed effects. Intervals use family resampling independently of that model.

[Statistical references](../../docs/references.md#sensitivity-to-rewrites) · [Analysis code](../../benchmarks/sensitivity_stats.py) · [Plot and table generator](../../benchmarks/sensitivity.py)

## Reproduce

From the repository root, install the analysis dependencies. The four checks work offline with the bundled data and tokenizers. They recompute the statistics, retokenize the merge and noise inputs, and analyze saved answer scores.

```sh
python -m pip install -e ".[analysis]"
python -m benchmarks.sensitivity --check
python -m benchmarks.sensitivity_merges --check
python -m benchmarks.sensitivity_noise --check
python -m benchmarks.sensitivity_downstream --check
```

To regenerate the underlying data, see the [Romanian pairs](../../data/romanian_pairs/README.md), [Rai-150M evaluations](../../docs/g4.md#reproduce) and [training pilot](pilot.md#reproduction). The pilot requires a local training split. No pilot checkpoint is needed to use SuperBPE.

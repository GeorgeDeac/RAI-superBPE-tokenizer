# Does rewriting a question change whether Rai-150M gets it right?

[Saved G4 scores](../g4/scores.json.gz) · [Scoring protocol](../../docs/g4.md) · [Estimates and intervals](downstream.json) · [Analysis code](../../benchmarks/sensitivity_downstream.py)

All seven checkpoints answered fewer questions correctly after a rewrite. **The difference in the accuracy drop between SuperBPE B Unicode and continued RAI BPE 96k is uncertain.** Both matched comparisons allow a larger or a smaller drop. SuperBPE B Unicode started with lower accuracy on the standard questions and also scored lower on the variants. Both SuperBPE B Unicode runs used 96,512 IDs. The separate domain runs used seven additional IDs. These scores do not evaluate the 98,304-ID regional default.

![Accuracy changes and paired differences by seed with family bootstrap intervals](downstream.svg)

## Which questions changed score?

Each run covers the same 450 synthetic pairs intended to keep the answer fixed. A loss means only the standard wording passed the local short-answer grader. A gain means only the variant passed. Their sum counts correctness flips, even if the net change is small. A different response can receive the same grade. The accuracy change in percentage points (pp) is 100 × (gains − losses) / 450.

| Model · seed | Standard correct | Variant correct | Lost | Gained | Flips | Change, pp [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released Rai-150M | 200 | 190 | 30 | 20 | 50 (11.1%) | -2.22 [-7.56, +3.11] |
| RAI BPE 96k · 12 | 222 | 202 | 41 | 21 | 62 (13.8%) | -4.44 [-10.22, +1.11] |
| SuperBPE B Unicode · 12 | 135 | 122 | 33 | 20 | 53 (11.8%) | -2.89 [-8.00, +2.22] |
| SuperBPE B Domain +7 · 12 | 130 | 117 | 30 | 17 | 47 (10.4%) | -2.89 [-7.56, +1.56] |
| RAI BPE 96k · 42 | 205 | 189 | 38 | 22 | 60 (13.3%) | -3.56 [-9.11, +1.78] |
| SuperBPE B Unicode · 42 | 134 | 123 | 30 | 19 | 49 (10.9%) | -2.44 [-7.33, +2.22] |
| SuperBPE B Domain +7 · 42 | 127 | 117 | 31 | 21 | 52 (11.6%) | -2.22 [-7.11, +2.89] |

A model with fewer correct standard answers has fewer opportunities to lose one. That makes the flip count alone a poor measure of robustness. We check the common starting answers below.

## Did the models respond differently to the same edits?

Within each continuation seed, subtract the RAI BPE 96k accuracy from the SuperBPE B Unicode accuracy on each wording. The difference in differences is the variant gap minus the standard gap. A positive result means the gap moved in favor of SuperBPE B Unicode. The flip gap compares the shares of pairs that changed grade. All columns are in percentage points.

| Seed | Standard gap | Variant gap | Difference in differences [95%] | Flip gap [95%] |
| --- | ---: | ---: | ---: | ---: |
| 12 | -19.33 | -17.78 | +1.56 [-3.56, +6.67] | -2.00 [-7.56, +3.33] |
| 42 | -15.78 | -14.67 | +1.11 [-3.56, +5.78] | -2.44 [-7.33, +2.22] |

The primary outcome uses accepted first-line answers. As a scoring check, exact first-line matching gives differences in differences of +0.67 [-4.89, +6.22] pp for seed 12 and +0.67 [-4.67, +5.78] pp for seed 42.

### What if both models started with the same grade?

For losses we restrict the comparison to questions both models initially got right. For gains we use questions both initially got wrong. The last column still measures SuperBPE B Unicode minus continued RAI BPE 96k accuracy on the variant. More losses mean a negative gap.

| Seed | Event | Eligible pairs | SuperBPE B Unicode | RAI BPE 96k | Variant gap, pp [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 | Loss | 117 | 25 | 23 | -1.71 [-12.73, +7.90] |
| 12 | Gain | 210 | 17 | 18 | -0.48 [-5.21, +4.35] |
| 42 | Loss | 107 | 20 | 18 | -1.87 [-7.87, +3.81] |
| 42 | Gain | 218 | 14 | 14 | +0.00 [-5.02, +4.26] |

On the shared set of initially correct answers, SuperBPE B Unicode lost two more answers in each seed. These exploratory subsets depend on the models’ own scores and differ by seed. The bootstrap recounts eligible pairs in each draw. We retain all pairs in the primary comparison.

## Does the token change track the grade change?

Input counts include the beginning-of-sequence token, four examples and the complete question. These totals can differ from tokenizing questions in isolation. The total is the sum of variant minus standard input tokens. Equal lengths can still conceal different tokens and different grades. The last column gives the exploratory linear slope of signed correctness change (−1, 0, +1) against signed input length change, with an intercept and one observation per pair.

| Model · seed | Total token change | Flips / pairs at equal length | pp per token [95%] |
| --- | ---: | ---: | ---: |
| Released Rai-150M | +26 | 19 / 243 | -3.34 [-8.78, +1.13] |
| RAI BPE 96k · 12 | +26 | 25 / 243 | -2.76 [-8.63, +1.97] |
| SuperBPE B Unicode · 12 | +138 | 19 / 239 | -2.38 [-7.09, +2.05] |
| SuperBPE B Domain +7 · 12 | +138 | 16 / 239 | -2.94 [-7.35, +0.90] |
| RAI BPE 96k · 42 | +26 | 22 / 243 | -1.40 [-6.19, +3.02] |
| SuperBPE B Unicode · 42 | +138 | 16 / 239 | -4.15 [-9.54, +0.21] |
| SuperBPE B Domain +7 · 42 | +138 | 16 / 239 | -4.19 [-9.65, +0.17] |

We also subtracted the continued RAI BPE 96k changes from the SuperBPE B Unicode changes on each pair before fitting the slope. The estimates are +3.20 [-5.49, +13.68] pp per token for seed 12 and -1.98 [-10.59, +8.02] pp per token for seed 42. Both intervals include zero. Edits can change wording, length and difficulty together. These associations cannot identify a causal effect of token count.

## Separate check on 100 contrasts

Here the intended answer changes. Getting both right requires following the distinction. These counts are excluded from the rewrite estimates, as are the 26 published pairs and the retrieval and grammar tasks.

| Model · seed | Both correct | Standard only | Variant only | Neither |
| --- | ---: | ---: | ---: | ---: |
| Released Rai-150M | 10 | 18 | 28 | 44 |
| RAI BPE 96k · 12 | 10 | 22 | 24 | 44 |
| SuperBPE B Unicode · 12 | 8 | 14 | 15 | 63 |
| SuperBPE B Domain +7 · 12 | 5 | 14 | 16 | 65 |
| RAI BPE 96k · 42 | 11 | 16 | 16 | 57 |
| SuperBPE B Unicode · 42 | 7 | 14 | 15 | 64 |
| SuperBPE B Domain +7 · 42 | 7 | 14 | 18 | 61 |

## Interpretation and replay

The 95% percentile intervals resample 90 template families with replacement 10,000 times (NumPy default generator, seed 42). Each draw keeps the five pairs in a family, both wordings and all models together. We compute differences and refit slopes within each draw. Intervals are pointwise and describe variation across these templates. They do not establish equivalence or account for training variation, label errors or real-world traffic.

The synthetic keys still need independent review, and the grader may reject valid paraphrases. The two seeds change training order. All continuations share an initial checkpoint and 240 updates. The transfer also changes embeddings, so these results cannot isolate the tokenizer’s contribution.

Run the following offline from the repository root with the project’s analysis dependencies. Omit `--check` to regenerate the three files. The [G4 instructions](../../docs/g4.md#reproduce) cover inference and regrading separately.

```bash
python -m benchmarks.sensitivity_downstream --check
```

# Romanian grammar, short answers and retrieval with Rai-150M

[Method and replay](../../docs/g4.md) · [Per-prompt scores](scores.json.gz) · [Summary and preference changes](summary.json) · [Adaptation experiment](../../docs/domain.md)

How much correct work fits into a token budget? We measured the released Rai-150M with its own tokenizer, then compared three versions after 240 additional training steps per seed. RAI BPE retained the original vocabulary. SuperBPE B Unicode received transferred embeddings. SuperBPE B Domain +7 used the same transfer and seven extra maintenance terms. **A model trained from scratch with SuperBPE B Unicode could behave differently.**

## Short answers

Each run includes **1,152 prompts** from 576 answerable pairs. All models saw the same four worked examples and questions. Prompt length counts the whole input, including BOS. Strict scoring uses the first line. The accepted score also allows case variation, a final period and equivalent Romanian numeric formats. Case-sensitive identifiers retain their case.

![Mean prompt length and accepted answer share by tokenizer and seed](answers.svg)

| Model · seed | Mean input | Strict | Accepted | Accuracy | Accepted / 1k input | Input / accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released Rai-150M | 87.31 | 470 | 481 | 41.75% | 4.78 | 209.1 |
| RAI BPE 96k · 12 | 87.31 | 495 | 516 | 44.79% | 5.13 | 194.9 |
| SuperBPE B Unicode · 12 | 80.62 | 275 | 320 | 27.78% | 3.45 | 290.2 |
| SuperBPE B Domain +7 · 12 | 80.62 | 267 | 305 | 26.48% | 3.28 | 304.5 |
| RAI BPE 96k · 42 | 87.31 | 447 | 473 | 41.06% | 4.70 | 212.6 |
| SuperBPE B Unicode · 42 | 80.62 | 276 | 319 | 27.69% | 3.43 | 291.1 |
| SuperBPE B Domain +7 · 42 | 80.62 | 262 | 309 | 26.82% | 3.33 | 300.6 |

SuperBPE B Unicode shortened the prompts by **7.66%**. The transferred models answered fewer questions correctly per 1,000 input tokens than the continued RAI BPE model with either seed. The seven extra terms did not shorten these prompts further.

Tokens per accepted answer include the cost of unsuccessful attempts. This measures input volume. Actual serving cost also depends on generation length and runtime. These are base models, and the scorer can reject verbose answers that convey the right information.

## Did the same questions stay correct?

Columns count pairs. **Lost** means only the standard question passed. **Gained** means only the variant passed. The contrast set changes the intended answer, so both correct requires following the distinction. The 81 ambiguous or collapsed examples have no unique answer key and are excluded. The synthetic questions are provisional and share templates. [Inspect their families](../romanian-pairs/README.md).

### 26 published pairs from PR #4

| Model · seed | Standard | Variant | Both correct | Lost | Gained | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released Rai-150M | 12 | 13 | 12 | 0 | 1 | 13 |
| RAI BPE 96k · 12 | 13 | 13 | 13 | 0 | 0 | 13 |
| SuperBPE B Unicode · 12 | 9 | 9 | 8 | 1 | 1 | 16 |
| SuperBPE B Domain +7 · 12 | 9 | 9 | 8 | 1 | 1 | 16 |
| RAI BPE 96k · 42 | 12 | 13 | 12 | 0 | 1 | 13 |
| SuperBPE B Unicode · 42 | 9 | 10 | 8 | 1 | 2 | 15 |
| SuperBPE B Domain +7 · 42 | 9 | 10 | 8 | 1 | 2 | 15 |

### 450 meaning-preserving rewrites

| Model · seed | Standard | Variant | Both correct | Lost | Gained | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released Rai-150M | 200 | 190 | 170 | 30 | 20 | 230 |
| RAI BPE 96k · 12 | 222 | 202 | 181 | 41 | 21 | 207 |
| SuperBPE B Unicode · 12 | 135 | 122 | 102 | 33 | 20 | 295 |
| SuperBPE B Domain +7 · 12 | 130 | 117 | 100 | 30 | 17 | 303 |
| RAI BPE 96k · 42 | 205 | 189 | 167 | 38 | 22 | 223 |
| SuperBPE B Unicode · 42 | 134 | 123 | 104 | 30 | 19 | 297 |
| SuperBPE B Domain +7 · 42 | 127 | 117 | 96 | 31 | 21 | 302 |

### 100 contrasts where the correct answer changes

| Model · seed | Standard | Variant | Both correct | Lost | Gained | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released Rai-150M | 28 | 38 | 10 | 18 | 28 | 44 |
| RAI BPE 96k · 12 | 32 | 34 | 10 | 22 | 24 | 44 |
| SuperBPE B Unicode · 12 | 22 | 23 | 8 | 14 | 15 | 63 |
| SuperBPE B Domain +7 · 12 | 19 | 21 | 5 | 14 | 16 | 65 |
| RAI BPE 96k · 42 | 27 | 27 | 11 | 16 | 16 | 57 |
| SuperBPE B Unicode · 42 | 21 | 22 | 7 | 14 | 15 | 64 |
| SuperBPE B Domain +7 · 42 | 21 | 25 | 7 | 14 | 18 | 61 |

### How stable was the accuracy difference?

For the 900 synthetic prompts with unchanged meaning, each row subtracts the reference accuracy from the first model’s accuracy. We resampled the 90 template families together across models and wordings 10,000 times. Intervals describe variation across templates within a seed. They exclude uncertainty about training, the answer key and real-world usage.

| Model · seed | Reference · seed | Change (percentage points) | 95% interval |
| --- | ---: | ---: | ---: |
| SuperBPE B Unicode · 12 | RAI BPE 96k · 12 | -18.56 | -26.00 to -11.44 |
| SuperBPE B Domain +7 · 12 | SuperBPE B Unicode · 12 | -1.11 | -2.67 to +0.33 |
| SuperBPE B Unicode · 42 | RAI BPE 96k · 42 | -15.22 | -22.22 to -8.44 |
| SuperBPE B Domain +7 · 42 | SuperBPE B Unicode · 42 | -1.44 | -3.00 to +0.11 |

## G4 minimal pairs

Each value is a count out of ten reviewed pairs in five mirrored families. The model picks a sentence by summed log probability or log probability per UTF-8 byte. A flip is any change in preference, including ties, after removing diacritics. All ten pairs changed and remained valid in both conditions.

| Model · seed | Sum | Stripped | Flips | Per byte | Stripped | Flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released Rai-150M | 9 | 8 | 1 | 7 | 9 | 4 |
| RAI BPE 96k · 12 | 9 | 8 | 1 | 9 | 8 | 1 |
| SuperBPE B Unicode · 12 | 10 | 8 | 2 | 9 | 8 | 1 |
| SuperBPE B Domain +7 · 12 | 9 | 9 | 2 | 9 | 8 | 1 |
| RAI BPE 96k · 42 | 9 | 9 | 0 | 9 | 9 | 2 |
| SuperBPE B Unicode · 42 | 10 | 7 | 3 | 9 | 7 | 2 |
| SuperBPE B Domain +7 · 42 | 10 | 6 | 4 | 8 | 8 | 2 |

The archived reference audit independently recalculates all 82 token-level scoring records published in [G4 PR #8](https://github.com/Romanian-AI-Initiative/evaluation/pull/8). The seven rows here come from fresh Rai-150M runs. No Neurograf or Qwen weights were used to produce them.

## Can the model retrieve a room number?

We ask for the first entry in a growing list of numbered files. Each cell shows **correct answers out of 16 / mean actual input tokens**. Column headings are nominal RAI BPE budgets. Every model receives the same text at a given budget. Longer lists repeat the same keys with more distractors.

| Model · seed | 128 | 512 | 1024 | 2048 | 3968 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released Rai-150M | 0 / 118 | 0 / 508 | 0 / 1015 | 0 / 2042 | 0 / 3966 |
| RAI BPE 96k · 12 | 0 / 118 | 0 / 508 | 0 / 1015 | 0 / 2042 | 0 / 3966 |
| SuperBPE B Unicode · 12 | 0 / 83 | 0 / 353 | 0 / 704 | 0 / 1415 | 0 / 2747 |
| SuperBPE B Domain +7 · 12 | 0 / 83 | 0 / 353 | 0 / 704 | 0 / 1415 | 0 / 2747 |
| RAI BPE 96k · 42 | 0 / 118 | 0 / 508 | 0 / 1015 | 0 / 2042 | 0 / 3966 |
| SuperBPE B Unicode · 42 | 0 / 83 | 0 / 353 | 0 / 704 | 0 / 1415 | 0 / 2747 |
| SuperBPE B Domain +7 · 42 | 0 / 83 | 0 / 353 | 0 / 704 | 0 / 1415 | 0 / 2747 |

All models failed even on the shortest list. These results cannot establish an effective context length. The separate [continuation test](../efficiency/README.md#rai-150m-at-four-prompt-lengths) measures prediction of natural passages.

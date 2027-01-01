# Predictable bytes and Romanian SuperBPE merges

[Method and replay](../../docs/bytespan.md) · [Compression and utilization](metrics.csv) · [Edits](edits.csv) · [Byte model](byte-lm.csv) · [Evidence](evidence.json) · [Counts](counts.npz)

**SuperBPE B Frequency used the fewest tokens on clean Romanian** among five matched 96,000-ID fits. SuperBPE B Combined used 3,479 more tokens (+0.112%). On Romanian web text with both spelling edits, SuperBPE B Combined saved 2,806 tokens (-0.317%) and retained 1.17 percentage points more clean merges.

![Paired changes on clean Romanian and edited web text](comparison.svg)

## Clean text

The Romanian pool contains 4,652 documents and 16,897,339 normalized UTF-8 bytes from web, Wikipedia, books and legal text. The interval resamples documents within domains, using paired draws for each comparison with SuperBPE B Frequency. Shorter and longer count documents.

| Tokenizer | Tokens | Bytes/token | Change | 95% interval | Shorter | Longer |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Frequency | 3,104,479 | 5.4429 | +0.000% | — | 0 | 0 |
| SuperBPE B Surprisal | 3,105,770 | 5.4406 | +0.042% | +0.027% to +0.057% | 841 | 1,403 |
| SuperBPE B Entropy | 3,106,393 | 5.4395 | +0.062% | +0.051% to +0.073% | 807 | 1,384 |
| SuperBPE B Combined | 3,107,958 | 5.4368 | +0.112% | +0.093% to +0.131% | 861 | 1,498 |
| SuperBPE B Seeded | 3,106,492 | 5.4394 | +0.065% | +0.049% to +0.082% | 988 | 1,427 |

### Where the comparison changes

The two packaged references used a larger, multilingual training mix. The v1.4.0 default uses 3,808,302 tokens across the seven domains, 60,312 fewer than SuperBPE B Frequency. The Romanian-only fits spend more of the vocabulary on Romanian. Their advantage there reverses on English, code and maths. Only comparisons among the five refits isolate the scoring change.

| Tokenizer | IDs | Romanian | English | Code | Maths | All tokens |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Frequency | 96,000 | 3,104,479 | 207,830 | 281,168 | 275,137 | 3,868,614 |
| SuperBPE B Surprisal | 96,000 | 3,105,770 | 208,033 | 281,308 | 275,421 | 3,870,532 |
| SuperBPE B Entropy | 96,000 | 3,106,393 | 208,008 | 281,331 | 275,291 | 3,871,023 |
| SuperBPE B Combined | 96,000 | 3,107,958 | 207,859 | 281,164 | 275,122 | 3,872,103 |
| SuperBPE B Seeded | 96,000 | 3,106,492 | 207,745 | 281,143 | 274,967 | 3,870,347 |
| SuperBPE B · 65% Romanian · digits + hyphens | 96,000 | 3,120,881 | 183,407 | 266,468 | 245,446 | 3,816,202 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 98,304 | 3,115,161 | 183,306 | 266,019 | 243,816 | 3,808,302 |

## Spelling edits

Each edit starts from the same 1,526 web documents. Changes compare token totals with SuperBPE B Frequency after the same edit. Survival counts final learned IDs that retain their clean character span and ID after both edits. Each tokenizer has its own set of clean merges.

| Tokenizer | Diacritics removed | One swap | Both | Both tokens | Surviving / clean | Survival |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Frequency | +0.000% | +0.000% | +0.000% | 886,074 | 125,614 / 167,099 | 75.173% |
| SuperBPE B Surprisal | +0.043% | +0.039% | +0.043% | 886,457 | 124,546 / 165,889 | 75.078% |
| SuperBPE B Entropy | +0.126% | +0.075% | +0.127% | 887,197 | 124,579 / 166,165 | 74.973% |
| SuperBPE B Combined | -0.319% | +0.026% | -0.317% | 883,268 | 126,940 / 166,274 | 76.344% |
| SuperBPE B Seeded | +0.060% | +0.114% | +0.058% | 886,584 | 125,185 / 166,493 | 75.189% |

## Vocabulary use

![Final emissions for the 16,000 learned IDs in each fit](usage.svg)

The counts below pool all seven clean domains. Active rules appeared as final tokens. Content IDs exclude the 128 controls. Rare IDs appeared one to nine times. Both efficiency and effective vocabulary size use Rényi entropy of order 2.5.

| Tokenizer | Active rules | Active content IDs | Rare IDs | Unseen IDs | Efficiency | Effective IDs |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Frequency | 15,237 | 88,430 | 42,031 | 7,442 | 0.48620 | 264.31 |
| SuperBPE B Surprisal | 15,196 | 88,389 | 42,062 | 7,483 | 0.48574 | 262.91 |
| SuperBPE B Entropy | 15,170 | 88,358 | 42,102 | 7,514 | 0.48600 | 263.69 |
| SuperBPE B Combined | 15,200 | 88,390 | 42,160 | 7,482 | 0.48595 | 263.55 |
| SuperBPE B Seeded | 15,223 | 88,416 | 41,876 | 7,456 | 0.48652 | 265.28 |
| SuperBPE B · 65% Romanian · digits + hyphens | 15,134 | 88,365 | 40,277 | 7,507 | 0.48753 | 268.36 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 15,134 | 89,203 | 41,020 | 8,973 | 0.48623 | 267.45 |

## Training checks

Each fit starts with 2,607,090 stage-one tokens. Replaying every training document through the portable tokenizer reproduced the application count of every learned rule, including children hidden by later merges. Nested rules have at least one learned parent. New pieces count distinct byte spellings absent from SuperBPE B Frequency.

| Tokenizer | Fit merges applied | Nested rules | New pieces |
|---|---:|---:|---:|
| SuperBPE B Frequency | 531,883 | 3,821 | 0 |
| SuperBPE B Surprisal | 531,592 | 4,157 | 1,135 |
| SuperBPE B Entropy | 531,680 | 3,972 | 1,033 |
| SuperBPE B Combined | 531,104 | 4,006 | 1,306 |
| SuperBPE B Seeded | 528,138 | 3,767 | 1,349 |

SuperBPE B Seeded accepted 2,048 predictable rules with 82,596 supporting occurrences across ranks (minimum 5 votes), then learned 13,952 ordinary merges.

## Held-out byte model

![Four-gram and unigram loss with mean predictive entropy by domain](validation.svg)

The four-gram predicts Romanian web bytes well relative to a smoothed unigram, but loses to that unigram on legal text and code. Low predictive entropy can coexist with high loss when the model is confident about the wrong bytes. This check evaluates the training signal. Downstream model quality requires a separate language-model experiment for each tokenizer.

| Domain | Documents | Bytes | Unigram bits/byte | Four-gram bits/byte | Mean entropy (bits) |
|---|---:|---:|---:|---:|---:|
| Romanian web | 1,526 | 5,226,924 | 4.6294 | 2.6597 | 2.5712 |
| Wikipedia | 2,759 | 5,254,853 | 5.0451 | 3.3021 | 2.6171 |
| Books | 235 | 2,163,009 | 4.8249 | 2.9556 | 2.4542 |
| Legal | 132 | 4,252,553 | 4.6931 | 5.2537 | 2.8588 |
| English | 230 | 1,006,754 | 4.9255 | 3.9362 | 2.8306 |
| Code | 299 | 1,007,518 | 5.9080 | 5.9809 | 2.8800 |
| Maths | 195 | 1,042,734 | 5.6877 | 5.1185 | 2.9073 |

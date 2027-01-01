# How sensitive are token counts to spelling, spacing and Unicode edits?

Replacing 10% of eligible letters with emoji left **1.563%** of SuperBPE B Unicode + regional tokens with incomplete UTF-8 characters, down from **8.612%** for SuperBPE B Unicode. The default used 1,974 fewer tokens on those passages. With Latin Extended-A letters at the same 2,425 positions, the default’s partial-token share was **0.050%**.

These are synthetic edits to natural Romanian text. The doses describe the experiment only. They tell us neither how often these edits occur nor whether meaning survives or a model understands them.

![Two artificial substitution tests at six doses for all six tokenizers](noise.svg)

## Clean Romanian passages

Each tokenizer saw the same 288 normalized passages. A partial token starts or ends inside a UTF-8 code point. **Byte fallback** is the percentage of all tokens that are partial. Several partial tokens can represent one split character. Savings use total token counts on identical text.

| Tokenizer | Tokens | Bytes/token | Partial | Fallback | Passages with splits | Savings vs RAI BPE 96k (%) [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional | 47,863 | 4.863 | 22 | 0.046% | 5 | 12.22 [11.45, 13.03] |
| SuperBPE B Unicode | 47,930 | 4.856 | 46 | 0.096% | 5 | 12.10 [11.34, 12.91] |
| SuperBPE B Reuse | 48,001 | 4.849 | 166 | 0.346% | 14 | 11.97 [11.19, 12.79] |
| SuperBPE B | 48,001 | 4.849 | 188 | 0.392% | 17 | 11.97 [11.19, 12.79] |
| RAI BPE 96k | 54,527 | 4.269 | 212 | 0.389% | 18 | 0.00 [0.00, 0.00] |
| BPE 96k (matched parent) | 52,642 | 4.422 | 170 | 0.323% | 16 | 3.46 [2.89, 4.07] |

The four SuperBPE profiles share the same 80,000-entry prefix and 16,000 learned merges. SuperBPE B Reuse can resegment partial tokens with existing IDs. SuperBPE B Unicode has 512 additional entries. SuperBPE B Unicode + regional extends that vocabulary with 1,280 more Unicode rules and 512 pairs learned separately from six Wikipedia editions. The BPE 96k parent shares the 65% Romanian base training mix and digit and hyphen splitting rules. The released RAI BPE 96k uses a 70% Romanian mix and standard splitting.

## Artificial Unicode stress at a 10% dose

These comparisons use the same edited input for each tokenizer. Positive savings mean fewer tokens than SuperBPE B. A negative fallback difference means a smaller partial-token share, in percentage points. Brackets give paired 95% intervals.

| Test | Tokenizer | Tokens | Partial | Fallback | Savings vs SuperBPE B (%) | Fallback vs SuperBPE B (pp) |
|---|---|---:|---:|---:|---:|---:|
| Artificial Latin letters | SuperBPE B Unicode + regional | 51,722 | 26 | 0.050% | 4.49 [4.26, 4.76] | -8.784 [-9.289, -8.341] |
| Artificial Latin letters | SuperBPE B Unicode | 51,788 | 50 | 0.097% | 4.37 [4.14, 4.62] | -8.737 [-9.240, -8.277] |
| Artificial Latin letters | SuperBPE B Reuse | 54,155 | 4,206 | 7.767% | 0.00 [0.00, 0.00] | -1.067 [-1.213, -0.934] |
| Artificial Latin letters | SuperBPE B | 54,155 | 4,784 | 8.834% | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] |
| Artificial Latin letters | RAI BPE 96k | 60,129 | 4,740 | 7.883% | -11.03 [-11.89, -10.23] | -0.951 [-1.065, -0.841] |
| Artificial Latin letters | BPE 96k (matched parent) | 58,237 | 4,766 | 8.184% | -7.54 [-8.23, -6.86] | -0.650 [-0.731, -0.576] |
| Artificial emoji | SuperBPE B Unicode + regional | 52,070 | 814 | 1.563% | 3.84 [3.62, 4.09] | -7.419 [-7.893, -6.987] |
| Artificial emoji | SuperBPE B Unicode | 54,044 | 4,654 | 8.612% | 0.19 [0.10, 0.31] | -0.371 [-0.600, -0.192] |
| Artificial emoji | SuperBPE B Reuse | 54,149 | 4,842 | 8.942% | 0.00 [0.00, 0.00] | -0.041 [-0.097, -0.004] |
| Artificial emoji | SuperBPE B | 54,149 | 4,864 | 8.983% | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] |
| Artificial emoji | RAI BPE 96k | 60,074 | 4,820 | 8.023% | -10.94 [-11.81, -10.14] | -0.959 [-1.071, -0.854] |
| Artificial emoji | BPE 96k (matched parent) | 58,203 | 4,778 | 8.209% | -7.49 [-8.18, -6.81] | -0.773 [-0.873, -0.688] |

### How does fallback change at other doses?

The [29-tokenizer comparison](../leaderboards/noise.md#partial-utf-8-tokens) uses the same sites for both substitutions. Read the 10% columns against the table above. The other columns show whether the pattern holds as we replace more letters.

![Partial UTF-8 rates for Latin letters and emoji across 29 tokenizers](../leaderboards/noise-fallback.svg)

## Spelling and spacing

Each cell shows the percentage change in token count from that tokenizer’s clean total. Positive values mean the input used more tokens. The denominator for each dose is the number of eligible sites for that edit.

| Edit | Dose | Edits | SuperBPE B Unicode + regional | SuperBPE B Unicode | SuperBPE B Reuse | SuperBPE B | RAI BPE 96k | BPE 96k (matched parent) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy cedillas | 5% | 181 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Legacy cedillas | 10% | 362 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Legacy cedillas | 25% | 905 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Legacy cedillas | 50% | 1,810 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Legacy cedillas | 100% | 3,620 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Missing diacritics | 5% | 525 | 0.28% | 0.28% | 0.28% | 0.28% | 0.21% | 0.23% |
| Missing diacritics | 10% | 1,051 | 0.54% | 0.54% | 0.54% | 0.54% | 0.37% | 0.40% |
| Missing diacritics | 25% | 2,628 | 1.17% | 1.16% | 1.16% | 1.16% | 0.78% | 0.87% |
| Missing diacritics | 50% | 5,256 | 1.71% | 1.68% | 1.68% | 1.68% | 1.07% | 1.19% |
| Missing diacritics | 100% | 10,513 | 0.88% | 0.84% | 0.84% | 0.84% | 0.24% | 0.37% |
| Double spaces | 5% | 1,212 | 2.22% | 2.21% | 2.21% | 2.21% | 2.22% | 2.30% |
| Double spaces | 10% | 2,425 | 4.44% | 4.43% | 4.42% | 4.42% | 4.45% | 4.61% |
| Double spaces | 25% | 6,063 | 11.09% | 11.07% | 11.06% | 11.06% | 11.12% | 11.52% |
| Double spaces | 50% | 12,127 | 22.15% | 22.12% | 22.08% | 22.08% | 22.24% | 23.04% |
| Double spaces | 100% | 24,254 | 43.37% | 43.31% | 43.25% | 43.25% | 44.48% | 46.07% |

Each tokenizer returned **the same IDs as for clean text** at every legacy spelling dose, even when all 3,620 comma-below letters changed to cedillas. Removing half the Romanian diacritics cost more tokens than removing them all in this sample. Doubling spaces increased counts without adding partial tokens. The larger denominator alone lowered the fallback rate.

## Changes from clean text for SuperBPE B Unicode + regional

The paired intervals below compare each edited passage with its own clean version. Token count changes include the cost of any extra spaces. The fallback difference uses the token count for each version as its denominator.

| Edit | Dose | Token change (%) [95% interval] | Fallback change (pp) [95% interval] |
|---|---:|---:|---:|
| Legacy cedillas | 10% | 0.00 [0.00, 0.00] | 0.00000 [0.00000, 0.00000] |
| Legacy cedillas | 100% | 0.00 [0.00, 0.00] | 0.00000 [0.00000, 0.00000] |
| Missing diacritics | 10% | 0.54 [0.42, 0.66] | -0.00025 [-0.00060, -0.00003] |
| Missing diacritics | 100% | 0.88 [0.62, 1.14] | -0.00040 [-0.00098, -0.00005] |
| Double spaces | 10% | 4.44 [4.16, 4.72] | -0.00195 [-0.00478, -0.00019] |
| Double spaces | 100% | 43.37 [41.15, 45.67] | -0.01391 [-0.03367, -0.00134] |
| Artificial Latin letters | 10% | 8.06 [7.51, 8.66] | 0.00430 [-0.00525, 0.01765] |
| Artificial Latin letters | 100% | 77.38 [72.70, 82.18] | 0.01999 [-0.01402, 0.04886] |
| Artificial emoji | 10% | 8.79 [8.18, 9.43] | 1.51732 [1.35076, 1.69055] |
| Artificial emoji | 100% | 85.21 [80.12, 90.39] | 9.37321 [9.04528, 9.71715] |

## How do the same edits affect other tokenizers?

The curves show net change from each tokenizer’s clean total. Removing diacritics can shorten some encodings even when it makes others longer.

![Net token change as more sites are edited across five tests](../leaderboards/noise-curves.svg)

The next chart counts only increases on individual passages and averages them over the dose range. DeepSeek V4.1 Flash had the lowest average increase. SuperBPE B Unicode + regional used the fewest tokens across the 7,200 edited passages. [Rankings, paired intervals and decoding checks](../leaderboards/noise.md)

![Average increase by edit type and total tokens across all edited inputs](../leaderboards/noise.svg)

## Sampling, edits and uncertainty

We drew 96 documents without replacement from each of the [public Romanian sources](../../data/public/manifest.json) in order of Wikipedia, Wikisource books and Wikisource legal texts. Each contributed one uniformly positioned window of 768 code points after NFC and Romanian normalization (seed 7241). Shorter documents were excluded. Windows may cut words. The sample gives the three sources equal space and results apply to these passages.

Each edit family starts from clean text. We shuffle all eligible positions once with seed 7242 and take the requested percentage rounded down to whole edits. Higher doses keep earlier positions and replacements. All tokenizers see exactly the same edits.

- **Legacy cedillas** replace ș and ț with ş and ţ, including uppercase. Normalization reverses these edits.
- **Missing diacritics** map ă, â, î, ș and ț to a, a, i, s and t, preserving case.
- **Double spaces** duplicate a single ordinary space between a non-whitespace character and an ASCII letter.
- **Artificial Latin letters** and **artificial emoji** replace the ASCII letters following those same spaces. We draw uniformly with replacement from Latin Extended-A (U+0100–U+017F) excluding Romanian diacritics and their legacy forms, or from U+1F600–U+1F64F, respectively. The Latin test deliberately probes a block targeted by the extra coverage rules. These positions and alphabets limit generalization.

We resampled documents within source with replacement 2,000 times (seed 7243). Each draw keeps all tokenizers and conditions paired. Ratios use pooled counts on that draw. Intervals are the 2.5th and 97.5th percentiles, pointwise and conditional on the fixed edits. They omit variation across edit seeds and training runs.

All 44,928 encodings reconstructed both the normalized text and its UTF-8 bytes exactly. We used raw content encoding and rejected empty results and reserved or invalid IDs.

## Reproduce offline

Run from the repository root with the benchmark dependencies installed. The [benchmark](../../benchmarks/sensitivity_noise.py) checks public input metadata and model hashes. The [machine-readable results](noise.json) contain the clean condition and every dose, including counts, input hashes, paired estimates and 95% intervals. They contain no passages.

```sh
python -m benchmarks.sensitivity_noise --check
```

Replace `--check` with `--output out/sensitivity` to write fresh results.

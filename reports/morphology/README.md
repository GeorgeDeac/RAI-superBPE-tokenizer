# Romanian surface boundaries

**Synthetic pilot awaiting independent review.** 256 distinct forms × two contexts, with 484 target cuts. The UD clitic sample is separate. All scores below are percentages.

[Method and review workflow](../../docs/morphology.md) · [Annotations](../../data/morphology/forms.tsv) · [All counts and scores](metrics.csv) · [Per-form evidence](evidence.json)

## RAI comparison

SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens recovered 123 target cuts and made 317 extra cuts. RAI BPE 96k (released) recovered 116 and made 292 extra cuts. Their full F1 scores differ by +0.61 percentage points. Their order reverses when each is scored only on forms its own vocabulary covers.

| Tokenizer | P | R | Full F1 | Isolated F1 | Space F1 | Coverage | Covered P | Covered R | Covered F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 28.0 | 25.4 | 26.6 | 27.7 | 24.8 | 51.8 | 53.0 | 25.9 | 34.8 |
| SuperBPE B · 65% Romanian · digits + hyphens | 28.0 | 25.4 | 26.6 | 27.7 | 24.8 | 51.8 | 53.0 | 25.9 | 34.8 |
| BPE 96k · 65% Romanian · digits + hyphens | 29.1 | 24.0 | 26.3 | 28.0 | 23.3 | 54.7 | 55.5 | 25.9 | 35.3 |
| RAI BPE 96k (released) | 28.4 | 24.0 | 26.0 | 28.8 | 21.4 | 51.0 | 62.7 | 27.4 | 38.1 |

Each full score pools the cut counts. Coverage is the share of inputs whose target pieces all exist as individual tokens in context. Covered P, R and F1 use those inputs alone. These subsets vary across models.

![Full F1, covered F1 and vocabulary coverage](comparison.svg)

### How much can one form change the comparison?

We omitted each synthetic form in turn, removing both contexts together. The gap between SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens and RAI BPE 96k (released) ranged from +0.28 to +1.06 percentage points. This range describes sensitivity to individual items. Related forms may move together. The [annotation review](../../data/morphology/REVIEW.md) flagged the rare spelling `portvoce` (`ro236`). [Results for all 68 tokenizers](sensitivity.csv) use fractions.

| Tokenizer | Full F1 | F1 without `portvoce` | Lowest F1 | Highest F1 |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 26.62 | 26.36 | 26.07 | 26.86 |
| SuperBPE B · 65% Romanian · digits + hyphens | 26.62 | 26.36 | 26.07 | 26.86 |
| BPE 96k · 65% Romanian · digits + hyphens | 26.27 | 25.94 | 25.60 | 26.51 |
| RAI BPE 96k (released) | 26.01 | 25.68 | 25.68 | 26.24 |

## Where the cuts land

![Full F1 by context and category, plus intact stems](categories.svg)

### Independent clitic check

The [UD Romanian-RRT test split](../../data/ud/README.md) provides 47 additional surface types, each with one syntactic-word boundary. We keep its hyphen attachment. The final column counts inputs with a cut immediately before or after the hyphen, ignoring attachment and extra cuts. Both contexts contribute, for 94 inputs.

| Tokenizer | P | R | Full F1 | TP | FP | FN | Either side / 94 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 7.1 | 8.5 | 7.7 | 8 | 105 | 86 | 28 |
| SuperBPE B · 65% Romanian · digits + hyphens | 7.1 | 8.5 | 7.7 | 8 | 105 | 86 | 28 |
| BPE 96k · 65% Romanian · digits + hyphens | 7.5 | 8.5 | 8.0 | 8 | 99 | 86 | 27 |
| RAI BPE 96k (released) | 34.8 | 59.6 | 43.9 | 56 | 105 | 38 | 94 |

## External leaderboard

Ordered by full F1 on the synthetic panel. Ties use unrounded scores, then names. The Romanian normalization variant of Neurograf appears separately as a local modification.

| Tokenizer | P | R | Full F1 | Isolated F1 | Space F1 | Coverage | Covered P | Covered R | Covered F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 38.3 | 58.7 | 46.3 | 46.3 | 46.3 | 44.9 | 51.5 | 49.5 | 50.5 |
| RoGemma 2 9B · OpenLLM-Ro | 34.7 | 56.8 | 43.1 | 42.0 | 44.2 | 37.3 | 62.8 | 55.4 | 58.9 |
| Amazon Ergo | 34.4 | 56.4 | 42.7 | 39.6 | 46.1 | 35.4 | 64.3 | 57.5 | 60.7 |
| Qwen4 35B A3B · compat | 33.6 | 57.9 | 42.5 | 40.1 | 45.1 | 31.6 | 73.3 | 66.7 | 69.8 |
| Gemma 3 4B | 33.5 | 57.4 | 42.3 | 40.0 | 44.7 | 34.4 | 65.0 | 59.6 | 62.2 |
| Gemma 4 31B IT | 33.5 | 57.4 | 42.3 | 40.0 | 44.7 | 34.4 | 65.0 | 59.6 | 62.2 |
| Llama 3 8B | 31.3 | 63.4 | 41.9 | 40.4 | 43.4 | 24.6 | 68.6 | 65.4 | 67.0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 31.3 | 63.4 | 41.9 | 40.4 | 43.4 | 24.6 | 68.6 | 65.4 | 67.0 |
| Qwen 2.5 7B | 31.0 | 63.4 | 41.7 | 40.2 | 43.2 | 23.0 | 73.6 | 68.4 | 70.9 |
| Qwen 3 8B | 31.0 | 63.4 | 41.7 | 40.2 | 43.2 | 23.0 | 73.6 | 68.4 | 70.9 |
| GLM 5.4 | 31.8 | 59.5 | 41.5 | 39.8 | 43.3 | 25.4 | 71.4 | 67.0 | 69.1 |
| EuroLLM 9B | 31.5 | 52.3 | 39.3 | 41.1 | 37.6 | 39.5 | 54.8 | 54.5 | 54.6 |
| DeepSeek V4.1 Flash | 29.0 | 58.5 | 38.8 | 37.1 | 40.5 | 21.5 | 69.0 | 64.5 | 66.7 |
| Mistral Nemo · Tekken | 30.0 | 54.5 | 38.7 | 36.2 | 41.5 | 27.3 | 68.1 | 65.3 | 66.7 |
| Kimi K3.1 Pro | 28.6 | 58.7 | 38.5 | 37.5 | 39.4 | 21.5 | 67.0 | 64.1 | 65.6 |
| Salamandra 2B | 35.0 | 40.9 | 37.7 | 37.7 | 37.7 | 50.4 | 52.6 | 36.0 | 42.7 |
| NemoChonk Nano 95B A7B Preview | 29.4 | 52.3 | 37.6 | 35.2 | 40.2 | 27.3 | 67.0 | 61.0 | 63.8 |
| OpenAI o200k_base | 29.5 | 51.9 | 37.6 | 34.9 | 40.6 | 27.3 | 71.7 | 62.3 | 66.7 |
| RAI Lab 300M · released BPE 32,768 | 30.3 | 40.7 | 34.7 | 33.6 | 36.2 | 36.1 | 51.5 | 32.7 | 40.0 |
| Neurograf 80k · original | 29.2 | 22.3 | 25.3 | 29.0 | 19.4 | 51.2 | 60.4 | 26.5 | 36.9 |

| Tokenizer | P | R | Full F1 | Isolated F1 | Space F1 | Coverage | Covered P | Covered R | Covered F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Neurograf 80k · Romanian normalization | 29.2 | 22.3 | 25.3 | 29.0 | 19.4 | 51.2 | 60.4 | 26.5 | 36.9 |

## All local profiles and controls

| Tokenizer | P | R | Full F1 | Isolated F1 | Space F1 | Coverage | Covered P | Covered R | Covered F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lab Unigram 32,768 · 5% stripped copies | 45.2 | 46.7 | 45.9 | 45.9 | 45.9 | 43.0 | 94.0 | 50.5 | 65.7 |
| Lab BPE 32,768 · full Wikipedia refit | 30.3 | 40.7 | 34.7 | 33.6 | 36.2 | 36.1 | 51.5 | 32.7 | 40.0 |
| Lab BPE 32,768 · no augmentation | 30.0 | 40.7 | 34.6 | 32.8 | 37.0 | 35.2 | 47.0 | 31.3 | 37.6 |
| Lab BPE 32,768 · 5% stripped copies | 29.7 | 40.3 | 34.2 | 32.1 | 37.2 | 35.0 | 46.9 | 30.5 | 36.9 |
| Lab BPE 64,512 · 5% stripped copies | 31.2 | 35.7 | 33.3 | 33.2 | 33.5 | 46.1 | 42.7 | 24.3 | 31.0 |
| Pilot BPE 32k · Wikipedia · digits | 28.5 | 37.0 | 32.2 | 31.5 | 33.0 | 36.1 | 60.2 | 41.1 | 48.9 |
| Pilot BPE 32k · Wikipedia · standard | 28.3 | 36.6 | 31.9 | 31.5 | 32.5 | 36.3 | 59.4 | 39.9 | 47.7 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 28.2 | 36.6 | 31.9 | 30.9 | 33.3 | 35.7 | 57.4 | 39.7 | 47.0 |
| Pilot BPE 32k · Wikipedia · hyphens | 27.9 | 36.0 | 31.4 | 30.9 | 32.2 | 35.9 | 56.2 | 37.8 | 45.2 |
| Early BPE 64k · 47.5% Romanian · standard | 29.8 | 32.4 | 31.1 | 30.8 | 31.4 | 44.5 | 61.7 | 32.5 | 42.6 |
| BPE 64k · 47.5% Romanian · standard | 29.6 | 31.8 | 30.7 | 30.6 | 30.8 | 44.1 | 58.7 | 29.9 | 39.6 |
| BPE 96k · 47.5% Romanian · standard | 31.8 | 28.9 | 30.3 | 32.3 | 27.1 | 52.3 | 64.4 | 31.7 | 42.5 |
| Early BPE 96k · 47.5% Romanian · standard | 30.8 | 29.8 | 30.3 | 31.6 | 28.1 | 51.6 | 59.3 | 29.5 | 39.4 |
| Early BPE 128k · 47.5% Romanian · standard | 32.1 | 27.3 | 29.5 | 32.8 | 24.2 | 56.2 | 61.5 | 29.0 | 39.4 |
| BPE 128k · 47.5% Romanian · standard | 32.7 | 26.4 | 29.2 | 33.4 | 22.6 | 58.2 | 60.0 | 29.0 | 39.1 |
| Pilot BPE 96k · Wikipedia · standard | 30.0 | 26.4 | 28.1 | 31.3 | 23.2 | 53.3 | 56.1 | 32.1 | 40.8 |
| Pilot BPE 96k · Wikipedia · digits | 29.9 | 26.4 | 28.1 | 31.3 | 23.1 | 52.9 | 56.2 | 32.0 | 40.7 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 30.2 | 26.2 | 28.1 | 30.8 | 23.9 | 54.9 | 53.4 | 31.3 | 39.5 |
| SuperBPE A · 65% Romanian · standard | 28.0 | 28.1 | 28.0 | 27.2 | 29.4 | 45.5 | 58.8 | 28.7 | 38.6 |
| Pilot BPE 96k · Wikipedia · hyphens | 30.1 | 25.8 | 27.8 | 30.9 | 23.0 | 55.1 | 53.4 | 30.8 | 39.1 |
| SuperBPE A · 70% Romanian · standard | 28.5 | 27.1 | 27.8 | 28.3 | 26.9 | 47.3 | 59.1 | 29.7 | 39.5 |
| SuperBPE C · 65% Romanian · standard | 29.3 | 26.0 | 27.6 | 28.8 | 25.5 | 52.1 | 58.3 | 28.0 | 37.9 |
| SuperBPE A · 65% Romanian · digits + hyphens | 27.6 | 27.5 | 27.5 | 26.6 | 29.0 | 46.1 | 56.3 | 27.2 | 36.7 |
| SuperBPE B · 65% Romanian · standard | 28.8 | 26.2 | 27.5 | 28.4 | 25.9 | 51.4 | 56.9 | 27.8 | 37.4 |
| SuperBPE A · 70% Romanian · digits + hyphens | 28.1 | 26.9 | 27.5 | 27.6 | 27.3 | 47.7 | 54.8 | 28.3 | 37.3 |
| BPE 64k · 70% Romanian · standard | 27.6 | 27.3 | 27.4 | 28.2 | 26.2 | 45.9 | 61.7 | 31.1 | 41.4 |
| BPE 96k · 65% Romanian · digits | 29.0 | 25.4 | 27.1 | 28.8 | 24.3 | 53.9 | 59.5 | 28.7 | 38.7 |
| BPE 96k · 65% Romanian · standard | 29.0 | 25.4 | 27.1 | 28.8 | 24.3 | 53.9 | 59.5 | 28.7 | 38.7 |
| SuperBPE B · 70% Romanian · standard | 28.9 | 25.4 | 27.1 | 28.9 | 24.0 | 48.2 | 62.9 | 29.9 | 40.5 |
| SuperBPE C · 65% Romanian · digits + hyphens | 28.8 | 24.8 | 26.6 | 27.9 | 24.5 | 53.1 | 52.5 | 25.7 | 34.5 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 28.0 | 25.4 | 26.6 | 27.7 | 24.8 | 51.8 | 53.0 | 25.9 | 34.8 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 28.0 | 25.4 | 26.6 | 27.7 | 24.8 | 51.8 | 53.0 | 25.9 | 34.8 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 28.0 | 25.4 | 26.6 | 27.7 | 24.8 | 51.8 | 53.0 | 25.9 | 34.8 |
| SuperBPE B · 65% Romanian · digits + hyphens | 28.0 | 25.4 | 26.6 | 27.7 | 24.8 | 51.8 | 53.0 | 25.9 | 34.8 |
| SuperBPE C · 70% Romanian · standard | 28.7 | 24.6 | 26.5 | 28.5 | 23.1 | 49.8 | 62.1 | 28.1 | 38.7 |
| BPE 96k · 65% Romanian · digits + hyphens | 29.1 | 24.0 | 26.3 | 28.0 | 23.3 | 54.7 | 55.5 | 25.9 | 35.3 |
| BPE 96k · 65% Romanian · hyphens | 29.1 | 24.0 | 26.3 | 28.0 | 23.3 | 54.7 | 55.5 | 25.9 | 35.3 |
| BPE 96k · 70% Romanian · digits | 28.5 | 24.2 | 26.2 | 28.8 | 21.9 | 51.0 | 62.5 | 27.8 | 38.5 |
| BPE 128k · 70% Romanian · standard | 30.1 | 23.1 | 26.2 | 29.3 | 21.0 | 55.9 | 62.5 | 27.2 | 37.9 |
| SuperBPE B · 70% Romanian · digits + hyphens | 27.9 | 24.6 | 26.1 | 28.2 | 22.7 | 49.0 | 56.6 | 26.7 | 36.3 |
| RAI BPE 96k (released) | 28.4 | 24.0 | 26.0 | 28.8 | 21.4 | 51.0 | 62.7 | 27.4 | 38.1 |
| SuperBPE C · 70% Romanian · digits + hyphens | 28.0 | 23.6 | 25.6 | 27.9 | 21.8 | 50.2 | 56.2 | 25.7 | 35.2 |
| BPE 96k · 70% Romanian · digits + hyphens | 28.6 | 23.1 | 25.6 | 28.2 | 21.1 | 53.1 | 54.1 | 24.5 | 33.7 |
| BPE 96k · 70% Romanian · hyphens | 28.5 | 22.9 | 25.4 | 28.2 | 20.6 | 53.1 | 54.1 | 24.1 | 33.3 |
| Early BPE 64k · 70% Romanian · standard | 24.9 | 24.4 | 24.6 | 25.3 | 23.6 | 43.4 | 57.4 | 29.7 | 39.2 |
| Early BPE 96k · 70% Romanian · standard | 25.2 | 21.9 | 23.5 | 26.1 | 19.3 | 49.0 | 57.0 | 25.9 | 35.6 |
| Early BPE 128k · 70% Romanian · standard | 26.4 | 20.9 | 23.3 | 26.5 | 18.1 | 53.1 | 53.6 | 24.4 | 33.5 |

## Alignment audit

- Lab Unigram 32,768 · 5% stripped copies removed the requested leading space on 303 inputs. The word still aligned exactly.
- Salamandra 2B removed the requested leading space on 303 inputs. The word still aligned exactly.

Across both panels there were 15 cuts inside UTF-8 characters. Every word was reconstructed. The evidence includes vocabulary membership, ordered ID digests and every internal token cut.

Evidence SHA-256 `fef9b997a85ba62c2ecd9a1cf5a2d61b4a3b03706f7402589750f2ace79e5d78`

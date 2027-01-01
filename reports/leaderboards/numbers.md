# Three-digit strings

Each string from `000` through `999` was encoded alone, including leading zeros and no leading space. All 67 tokenizers decoded all strings exactly. Fifteen kept every triple in one token, including SuperBPE B Unicode. Thirty-seven kept none. The complete distribution matters when a tokenizer adds a separate word boundary or splits digits individually.

![Number of triples that fit in a single token alongside the total tokens for 1,000 strings](numbers.svg)

This exhaustive probe measures a representation choice. It says nothing about arithmetic accuracy, longer numbers or the effects of embedding a number in prose. Rank uses the number of intact triples.

| Rank | Tokenizer | One token | Total tokens | Longest sequence |
| ---: | --- | ---: | ---: | ---: |
| 1 | DeepSeek V4.1 Flash | 1000 | 1,000 | 1 |
| 1 | Inkling 2 Mini | 1000 | 1,000 | 1 |
| 1 | Kimi K3.1 Pro | 1000 | 1,000 | 1 |
| 1 | Llama 3 8B | 1000 | 1,000 | 1 |
| 1 | RoLlama 3.1 8B · OpenLLM-Ro | 1000 | 1,000 | 1 |
| 1 | NemoChonk Nano 95B A7B Preview | 1000 | 1,000 | 1 |
| 1 | OpenAI o200k_base | 1000 | 1,000 | 1 |
| 1 | Pilot BPE 96k · Wikipedia · digits + hyphens | 1000 | 1,000 | 1 |
| 1 | Pilot BPE 96k · Wikipedia · digits | 1000 | 1,000 | 1 |
| 1 | BPE 96k · 65% Romanian · digits + hyphens | 1000 | 1,000 | 1 |
| 1 | SuperBPE B · 65% Romanian · digits + hyphens | 1000 | 1,000 | 1 |
| 1 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 1000 | 1,000 | 1 |
| 1 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 1000 | 1,000 | 1 |
| 1 | SuperBPE C · 65% Romanian · digits + hyphens | 1000 | 1,000 | 1 |
| 1 | BPE 96k · 65% Romanian · digits | 1000 | 1,000 | 1 |
| 16 | BPE 96k · 70% Romanian · digits | 999 | 1,001 | 2 |
| 17 | BPE 96k · 70% Romanian · digits + hyphens | 997 | 1,003 | 2 |
| 18 | SuperBPE C · 70% Romanian · digits + hyphens | 950 | 1,050 | 2 |
| 19 | SuperBPE B · 70% Romanian · digits + hyphens | 824 | 1,176 | 2 |
| 20 | SuperBPE A · 65% Romanian · digits + hyphens | 798 | 1,202 | 2 |
| 21 | Lab BPE 64,512 · 5% stripped copies | 790 | 1,210 | 2 |
| 22 | Pilot BPE 32k · Wikipedia · digits | 557 | 1,443 | 2 |
| 23 | Pilot BPE 32k · Wikipedia · digits + hyphens | 544 | 1,456 | 2 |
| 24 | SuperBPE A · 70% Romanian · digits + hyphens | 515 | 1,485 | 2 |
| 25 | Lab BPE 32,768 · 5% stripped copies | 342 | 1,658 | 2 |
| 26 | Lab BPE 32,768 · no augmentation | 336 | 1,664 | 2 |
| 27 | Lab BPE 32,768 · full Wikipedia refit | 328 | 1,672 | 2 |
| 27 | RAI Lab 300M · released BPE 32,768 | 328 | 1,672 | 2 |
| 29 | GLM 5.4 | 177 | 1,823 | 2 |
| 30 | Lab Unigram 32,768 · 5% stripped copies | 33 | 1,967 | 2 |
| 31 | BPE 128k · 47.5% Romanian · standard | 0 | 3,000 | 3 |
| 31 | BPE 128k · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | BPE 64k · 47.5% Romanian · standard | 0 | 3,000 | 3 |
| 31 | BPE 64k · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | BPE 96k · 47.5% Romanian · standard | 0 | 3,000 | 3 |
| 31 | Early BPE 128k · 47.5% Romanian · standard | 0 | 3,000 | 3 |
| 31 | Early BPE 128k · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | Early BPE 64k · 47.5% Romanian · standard | 0 | 3,000 | 3 |
| 31 | Early BPE 64k · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | Early BPE 96k · 47.5% Romanian · standard | 0 | 3,000 | 3 |
| 31 | Early BPE 96k · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | Amazon Ergo | 0 | 3,000 | 3 |
| 31 | EuroLLM 9B | 0 | 4,000 | 4 |
| 31 | RoGemma 2 9B · OpenLLM-Ro | 0 | 3,000 | 3 |
| 31 | Gemma 3 4B | 0 | 3,000 | 3 |
| 31 | Gemma 4 31B IT | 0 | 3,000 | 3 |
| 31 | Mistral Nemo · Tekken | 0 | 3,000 | 3 |
| 31 | Neurograf 80k · original | 0 | 2,000 | 2 |
| 31 | Neurograf 80k · Romanian normalization | 0 | 2,000 | 2 |
| 31 | Pilot BPE 32k · Wikipedia · standard | 0 | 3,000 | 3 |
| 31 | Pilot BPE 32k · Wikipedia · hyphens | 0 | 3,000 | 3 |
| 31 | Pilot BPE 96k · Wikipedia · standard | 0 | 3,000 | 3 |
| 31 | Pilot BPE 96k · Wikipedia · hyphens | 0 | 3,000 | 3 |
| 31 | BPE 96k · 65% Romanian · standard | 0 | 3,000 | 3 |
| 31 | SuperBPE A · 65% Romanian · standard | 0 | 3,000 | 3 |
| 31 | SuperBPE B · 65% Romanian · standard | 0 | 3,000 | 3 |
| 31 | SuperBPE C · 65% Romanian · standard | 0 | 3,000 | 3 |
| 31 | BPE 96k · 65% Romanian · hyphens | 0 | 3,000 | 3 |
| 31 | Qwen 2.5 7B | 0 | 3,000 | 3 |
| 31 | Qwen 3 8B | 0 | 3,000 | 3 |
| 31 | Qwen4 35B A3B · compat | 0 | 3,000 | 3 |
| 31 | RAI BPE 96k (released) | 0 | 3,000 | 3 |
| 31 | SuperBPE A · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | SuperBPE B · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | SuperBPE C · 70% Romanian · standard | 0 | 3,000 | 3 |
| 31 | BPE 96k · 70% Romanian · hyphens | 0 | 3,000 | 3 |
| 31 | Salamandra 2B | 0 | 4,000 | 4 |

[Per-input counts and ID digests](features-counts.json.gz) · [Results](features.json) · [All comparisons and reproduction instructions](README.md)

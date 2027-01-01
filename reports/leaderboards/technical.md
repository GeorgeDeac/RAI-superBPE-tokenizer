# Technical Romanian across tokenizers

We used the [12 maintenance sentences](../../data/domain/proxy.json) and [two sets of 14 sentences](../../data/domain/holdout.json) from the vocabulary pilot. The first two groups use the target terminology. The last covers different technical terms. The rankings pool all 40 sentences, so the two larger groups carry slightly more weight.

![Technical tokens across the three holdouts](technical.svg)

The shortest encoding used 465 tokens. SuperBPE B Unicode + regional and SuperBPE B Unicode each used 474 tokens. All 68 reproduced the inputs exactly. Romanian normalization leaves these sentences unchanged. The tiny, targeted set cannot establish a general advantage on technical text.

## Targeted vocabulary controls

These [pilot variants](../../docs/domain.md) have access to domain vocabulary and stay separate from the open comparison. The input hashes and SuperBPE B Unicode counts match the [original experiment](../domain/compression.json). The token counts measure length alone. The seven-term model actually raised prediction loss on the target sentences.

| Total | Tokenizer | Target | New context | Other terms |
| ---: | --- | ---: | ---: | ---: |
| 474 | SuperBPE B Unicode | 150 | 169 | 155 |
| 437 | SuperBPE B Unicode + 7 terms | 128 | 154 | 155 |
| 415 | SuperBPE B Unicode + 7 space-prefixed terms | 118 | 142 | 155 |
| 415 | SuperBPE B Domain + 4,096 entries | 118 | 143 | 154 |

## All tokenizers

| Rank | Tokenizer | Total | Target | New context | Other terms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE B · 70% Romanian · digits + hyphens | 465 | 147 | 163 | 155 |
| 2 | SuperBPE B · 70% Romanian · standard | 466 | 147 | 164 | 155 |
| 3 | SuperBPE B · 65% Romanian · standard | 472 | 150 | 168 | 154 |
| 4 | SuperBPE A · 65% Romanian · standard | 474 | 148 | 170 | 156 |
| 4 | SuperBPE B · 65% Romanian · digits + hyphens | 474 | 150 | 169 | 155 |
| 4 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 474 | 150 | 169 | 155 |
| 4 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | 474 | 150 | 169 | 155 |
| 4 | **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 474 | 150 | 169 | 155 |
| 9 | SuperBPE A · 70% Romanian · standard | 475 | 147 | 171 | 157 |
| 9 | SuperBPE C · 70% Romanian · standard | 475 | 151 | 169 | 155 |
| 9 | SuperBPE A · 70% Romanian · digits + hyphens | 475 | 147 | 171 | 157 |
| 12 | SuperBPE A · 65% Romanian · digits + hyphens | 476 | 149 | 170 | 157 |
| 13 | SuperBPE C · 65% Romanian · standard | 477 | 153 | 169 | 155 |
| 13 | SuperBPE C · 65% Romanian · digits + hyphens | 477 | 153 | 169 | 155 |
| 13 | SuperBPE C · 70% Romanian · digits + hyphens | 477 | 151 | 169 | 157 |
| 16 | Early BPE 128k · 70% Romanian · standard | 480 | 157 | 169 | 154 |
| 17 | Early BPE 128k · 47.5% Romanian · standard | 486 | 155 | 171 | 160 |
| 18 | Neurograf 80k · original | 490 | 160 | 170 | 160 |
| 18 | Neurograf 80k · Romanian normalization | 490 | 160 | 170 | 160 |
| 20 | BPE 128k · 47.5% Romanian · standard | 491 | 160 | 173 | 158 |
| 20 | BPE 128k · 70% Romanian · standard | 491 | 163 | 173 | 155 |
| 22 | Early BPE 96k · 47.5% Romanian · standard | 498 | 159 | 175 | 164 |
| 23 | BPE 96k · 65% Romanian · hyphens | 500 | 164 | 178 | 158 |
| 24 | BPE 96k · 65% Romanian · digits + hyphens | 501 | 164 | 178 | 159 |
| 24 | BPE 96k · 70% Romanian · digits + hyphens | 501 | 163 | 178 | 160 |
| 24 | BPE 96k · 70% Romanian · hyphens | 501 | 163 | 178 | 160 |
| 27 | BPE 96k · 47.5% Romanian · standard | 503 | 162 | 175 | 166 |
| 27 | Early BPE 96k · 70% Romanian · standard | 503 | 162 | 176 | 165 |
| 29 | BPE 96k · 65% Romanian · standard | 505 | 167 | 179 | 159 |
| 29 | BPE 96k · 65% Romanian · digits | 505 | 167 | 179 | 159 |
| 31 | RAI BPE 96k (released) | 506 | 166 | 179 | 161 |
| 31 | BPE 96k · 70% Romanian · digits | 506 | 166 | 179 | 161 |
| 33 | Pilot BPE 96k · Wikipedia · hyphens | 510 | 167 | 178 | 165 |
| 34 | Pilot BPE 96k · Wikipedia · digits + hyphens | 511 | 168 | 178 | 165 |
| 35 | Pilot BPE 96k · Wikipedia · standard | 517 | 171 | 179 | 167 |
| 35 | Pilot BPE 96k · Wikipedia · digits | 517 | 171 | 179 | 167 |
| 37 | Early BPE 64k · 70% Romanian · standard | 520 | 164 | 183 | 173 |
| 38 | Early BPE 64k · 47.5% Romanian · standard | 527 | 166 | 185 | 176 |
| 39 | BPE 64k · 70% Romanian · standard | 531 | 172 | 189 | 170 |
| 40 | BPE 64k · 47.5% Romanian · standard | 532 | 171 | 186 | 175 |
| 41 | Lab BPE 64,512 · 5% stripped copies | 544 | 175 | 191 | 178 |
| 42 | Pilot BPE 32k · Wikipedia · hyphens | 594 | 189 | 211 | 194 |
| 43 | Lab BPE 32,768 · no augmentation | 596 | 195 | 210 | 191 |
| 43 | Lab BPE 32,768 · full Wikipedia refit | 596 | 196 | 209 | 191 |
| 43 | RAI Lab 300M · released BPE 32,768 | 596 | 196 | 209 | 191 |
| 46 | Lab BPE 32,768 · 5% stripped copies | 597 | 196 | 210 | 191 |
| 47 | Pilot BPE 32k · Wikipedia · digits + hyphens | 598 | 191 | 212 | 195 |
| 48 | Pilot BPE 32k · Wikipedia · standard | 600 | 192 | 212 | 196 |
| 49 | Pilot BPE 32k · Wikipedia · digits | 603 | 194 | 212 | 197 |
| 50 | Lab Unigram 32,768 · 5% stripped copies | 627 | 198 | 224 | 205 |
| 50 | Salamandra 2B | 627 | 197 | 224 | 206 |
| 52 | Amazon Ergo | 689 | 228 | 232 | 229 |
| 53 | RoGemma 2 9B · OpenLLM-Ro | 694 | 228 | 234 | 232 |
| 54 | EuroLLM 9B | 704 | 229 | 240 | 235 |
| 55 | Gemma 3 4B | 707 | 232 | 241 | 234 |
| 55 | Gemma 4 31B IT | 707 | 232 | 241 | 234 |
| 57 | Qwen4 35B A3B · compat | 725 | 238 | 252 | 235 |
| 58 | OpenAI o200k_base | 733 | 240 | 251 | 242 |
| 59 | Inkling 2 Mini | 742 | 246 | 252 | 244 |
| 60 | NemoChonk Nano 95B A7B Preview | 751 | 248 | 258 | 245 |
| 61 | Mistral Nemo · Tekken | 759 | 252 | 259 | 248 |
| 62 | GLM 5.4 | 783 | 262 | 269 | 252 |
| 63 | DeepSeek V4.1 Flash | 826 | 276 | 276 | 274 |
| 64 | Llama 3 8B | 842 | 286 | 283 | 273 |
| 64 | RoLlama 3.1 8B · OpenLLM-Ro | 842 | 286 | 283 | 273 |
| 66 | Qwen 2.5 7B | 849 | 290 | 286 | 273 |
| 66 | Qwen 3 8B | 849 | 290 | 286 | 273 |
| 68 | Kimi K3.1 Pro | 867 | 295 | 292 | 280 |

[Per-input counts and ID digests](features-counts.json.gz) · [Results](features.json) · [All comparisons and reproduction instructions](README.md)

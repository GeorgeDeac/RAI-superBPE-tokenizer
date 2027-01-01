# Romanian paired tokenizer counts

[Interpretation and methods](README.md) · [All slices](summary.csv) · [Family intervals](intervals.csv) · [Sign tests](tests.csv)

S and V stand for standard and variant. Raw Δ compares pooled token counts. TO compares pooled tokens per word (FR). CR counts characters per token. Partial counts IDs decoding to a replacement character in isolation. Same IDs counts pairs encoded identically. The bold row marks the default, SuperBPE B Unicode + regional.

## Synthetic equivalent pairs (450)

| Tokenizer | Standard | Variant | Raw Δ | TO | CR, S → V | FR, S → V | Partial, S → V | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 5,530 | 5,711 | +3.27% | +7.04% | 4.341 → 3.996 | 1.254 → 1.342 | 0 → 50 | 45 |
| SuperBPE A · 65% Romanian · digits + hyphens | 5,554 | 5,731 | +3.19% | +6.95% | 4.322 → 3.983 | 1.259 → 1.347 | 0 → 50 | 45 |
| SuperBPE B · 70% Romanian · digits + hyphens | 5,660 | 5,807 | +2.60% | +6.33% | 4.241 → 3.930 | 1.283 → 1.365 | 0 → 50 | 45 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 5,740 | 5,873 | +2.32% | +6.04% | 4.182 → 3.886 | 1.302 → 1.380 | 0 → 0 | 45 |
| SuperBPE B · 65% Romanian · digits + hyphens | 5,740 | 5,893 | +2.67% | +6.41% | 4.182 → 3.873 | 1.302 → 1.385 | 0 → 35 | 45 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 5,740 | 5,893 | +2.67% | +6.41% | 4.182 → 3.873 | 1.302 → 1.385 | 0 → 35 | 45 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 5,740 | 5,893 | +2.67% | +6.41% | 4.182 → 3.873 | 1.302 → 1.385 | 0 → 35 | 45 |
| SuperBPE C · 65% Romanian · digits + hyphens | 5,782 | 5,884 | +1.76% | +5.47% | 4.152 → 3.879 | 1.311 → 1.383 | 0 → 35 | 45 |
| SuperBPE C · 70% Romanian · digits + hyphens | 5,771 | 5,899 | +2.22% | +5.94% | 4.159 → 3.869 | 1.309 → 1.386 | 0 → 45 | 45 |
| SuperBPE A · 70% Romanian · standard | 5,823 | 6,020 | +3.38% | +7.15% | 4.122 → 3.791 | 1.320 → 1.415 | 0 → 50 | 45 |
| SuperBPE A · 65% Romanian · standard | 5,853 | 6,044 | +3.26% | +7.02% | 4.101 → 3.776 | 1.327 → 1.420 | 0 → 50 | 45 |
| SuperBPE B · 70% Romanian · standard | 6,012 | 6,184 | +2.86% | +6.61% | 3.993 → 3.691 | 1.363 → 1.453 | 0 → 50 | 45 |
| SuperBPE B · 65% Romanian · standard | 6,028 | 6,210 | +3.02% | +6.77% | 3.982 → 3.675 | 1.367 → 1.459 | 0 → 35 | 45 |
| SuperBPE C · 65% Romanian · standard | 6,071 | 6,211 | +2.31% | +6.03% | 3.954 → 3.675 | 1.377 → 1.460 | 0 → 35 | 45 |
| SuperBPE C · 70% Romanian · standard | 6,073 | 6,220 | +2.42% | +6.15% | 3.953 → 3.669 | 1.377 → 1.462 | 0 → 45 | 45 |
| BPE 96k · 65% Romanian · digits + hyphens | 6,263 | 6,269 | +0.10% | +3.74% | 3.833 → 3.641 | 1.420 → 1.473 | 0 → 35 | 45 |
| Neurograf 80k · original | 6,223 | 6,678 | +7.31% | +11.22% | 3.857 → 3.418 | 1.411 → 1.569 | 0 → 374 | 0 |
| BPE 128k · 70% Romanian · standard | 6,443 | 6,479 | +0.56% | +4.22% | 3.726 → 3.523 | 1.461 → 1.523 | 0 → 45 | 45 |
| BPE 96k (released) · 70% Romanian · standard | 6,547 | 6,608 | +0.93% | +4.61% | 3.666 → 3.454 | 1.485 → 1.553 | 0 → 45 | 45 |
| RAI Lab 300M · released BPE 32,768 | 6,928 | 7,411 | +6.97% | +10.87% | 3.465 → 3.080 | 1.571 → 1.742 | 0 → 389 | 0 |
| RoGemma 2 9B · OpenLLM-Ro | 8,608 | 8,394 | -2.49% | +1.07% | 2.789 → 2.719 | 1.952 → 1.973 | 0 → 0 | 0 |
| EuroLLM 9B | 8,587 | 8,538 | -0.57% | +3.05% | 2.795 → 2.673 | 1.947 → 2.007 | 0 → 30 | 0 |
| Llama 3 8B | 9,915 | 9,464 | -4.55% | -1.07% | 2.421 → 2.412 | 2.248 → 2.224 | 156 → 136 | 0 |
| Qwen 3 8B | 10,176 | 9,773 | -3.96% | -0.46% | 2.359 → 2.335 | 2.307 → 2.297 | 0 → 62 | 0 |
| UTF-8 bytes | 25,577 | 24,241 | -5.22% | -1.77% | 0.938 → 0.942 | 5.800 → 5.697 | 3101 → 2764 | 0 |

## Original PR #4 pilot (26)

| Tokenizer | Standard | Variant | Raw Δ | TO | CR, S → V | FR, S → V | Partial, S → V | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 303 | 316 | +4.29% | +10.68% | 4.607 → 3.984 | 1.165 → 1.290 | 0 → 0 | 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 303 | 317 | +4.62% | +11.03% | 4.607 → 3.972 | 1.165 → 1.294 | 0 → 0 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 304 | 316 | +3.95% | +10.31% | 4.592 → 3.984 | 1.169 → 1.290 | 0 → 0 | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 309 | 322 | +4.21% | +10.59% | 4.518 → 3.910 | 1.188 → 1.314 | 0 → 0 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 309 | 322 | +4.21% | +10.59% | 4.518 → 3.910 | 1.188 → 1.314 | 0 → 0 | 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 309 | 322 | +4.21% | +10.59% | 4.518 → 3.910 | 1.188 → 1.314 | 0 → 0 | 0 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 309 | 322 | +4.21% | +10.59% | 4.518 → 3.910 | 1.188 → 1.314 | 0 → 0 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 312 | 323 | +3.53% | +9.86% | 4.474 → 3.898 | 1.200 → 1.318 | 0 → 0 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 312 | 324 | +3.85% | +10.20% | 4.474 → 3.886 | 1.200 → 1.322 | 0 → 0 | 0 |
| SuperBPE A · 70% Romanian · standard | 312 | 325 | +4.17% | +10.54% | 4.474 → 3.874 | 1.200 → 1.327 | 0 → 0 | 0 |
| SuperBPE A · 65% Romanian · standard | 312 | 326 | +4.49% | +10.88% | 4.474 → 3.862 | 1.200 → 1.331 | 0 → 0 | 0 |
| SuperBPE B · 65% Romanian · standard | 318 | 332 | +4.40% | +10.79% | 4.390 → 3.792 | 1.223 → 1.355 | 0 → 0 | 0 |
| SuperBPE B · 70% Romanian · standard | 318 | 332 | +4.40% | +10.79% | 4.390 → 3.792 | 1.223 → 1.355 | 0 → 0 | 0 |
| SuperBPE C · 70% Romanian · standard | 321 | 335 | +4.36% | +10.75% | 4.349 → 3.758 | 1.235 → 1.367 | 0 → 0 | 0 |
| SuperBPE C · 65% Romanian · standard | 321 | 336 | +4.67% | +11.08% | 4.349 → 3.747 | 1.235 → 1.371 | 0 → 0 | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 344 | 346 | +0.58% | +6.74% | 4.058 → 3.639 | 1.323 → 1.412 | 0 → 0 | 0 |
| Neurograf 80k · original | 341 | 351 | +2.93% | +9.23% | 4.094 → 3.587 | 1.312 → 1.433 | 0 → 0 | 0 |
| BPE 128k · 70% Romanian · standard | 349 | 356 | +2.01% | +8.25% | 4.000 → 3.537 | 1.342 → 1.453 | 0 → 0 | 0 |
| BPE 96k (released) · 70% Romanian · standard | 355 | 362 | +1.97% | +8.22% | 3.932 → 3.478 | 1.365 → 1.478 | 0 → 0 | 0 |
| RAI Lab 300M · released BPE 32,768 | 393 | 405 | +3.05% | +9.36% | 3.552 → 3.109 | 1.512 → 1.653 | 0 → 0 | 0 |
| RoGemma 2 9B · OpenLLM-Ro | 461 | 447 | -3.04% | +2.90% | 3.028 → 2.817 | 1.773 → 1.824 | 0 → 0 | 0 |
| EuroLLM 9B | 461 | 449 | -2.60% | +3.36% | 3.028 → 2.804 | 1.773 → 1.833 | 0 → 0 | 0 |
| Llama 3 8B | 550 | 511 | -7.09% | -1.40% | 2.538 → 2.464 | 2.115 → 2.086 | 2 → 2 | 0 |
| Qwen 3 8B | 555 | 516 | -7.03% | -1.33% | 2.515 → 2.440 | 2.135 → 2.106 | 0 → 0 | 0 |
| UTF-8 bytes | 1,473 | 1,325 | -10.05% | -4.54% | 0.948 → 0.950 | 5.665 → 5.408 | 154 → 132 | 0 |

## Legacy cedilla control (45)

| Tokenizer | Standard | Variant | Raw Δ | TO | CR, S → V | FR, S → V | Partial, S → V | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPE 96k (released) · 70% Romanian · standard | 695 | 695 | +0.00% | +0.00% | 3.436 → 3.436 | 1.675 → 1.675 | 0 → 0 | 45 |
| SuperBPE B · 65% Romanian · digits + hyphens | 699 | 699 | +0.00% | +0.00% | 3.416 → 3.416 | 1.684 → 1.684 | 0 → 0 | 45 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 699 | 699 | +0.00% | +0.00% | 3.416 → 3.416 | 1.684 → 1.684 | 0 → 0 | 45 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 699 | 699 | +0.00% | +0.00% | 3.416 → 3.416 | 1.684 → 1.684 | 0 → 0 | 45 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 699 | 699 | +0.00% | +0.00% | 3.416 → 3.416 | 1.684 → 1.684 | 0 → 0 | 45 |
| SuperBPE B · 65% Romanian · digits + hyphens · literal | 699 | 1,048 | +49.93% | +49.93% | 3.416 → 2.279 | 1.684 → 2.525 | 0 → 314 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens · literal | 699 | 1,048 | +49.93% | +49.93% | 3.416 → 2.279 | 1.684 → 2.525 | 0 → 314 | 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens · literal | 699 | 1,048 | +49.93% | +49.93% | 3.416 → 2.279 | 1.684 → 2.525 | 0 → 314 | 0 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens · literal | 699 | 1,048 | +49.93% | +49.93% | 3.416 → 2.279 | 1.684 → 2.525 | 0 → 314 | 0 |
| BPE 96k (released) · 70% Romanian · standard · literal | 695 | 1,069 | +53.81% | +53.81% | 3.436 → 2.234 | 1.675 → 2.576 | 0 → 314 | 0 |

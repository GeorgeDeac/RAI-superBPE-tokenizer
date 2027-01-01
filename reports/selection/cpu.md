# CPU speed with the optimized native encoder

Five measured runs after warm-up on 90 Romanian documents, 309,695 bytes, six workers. Other CPU jobs ran concurrently. The test checks the token totals and failed round trips against the [original measurements](../throughput-58.json). For the new default, see the [59-tokenizer leaderboard](../leaderboards/throughput.md). See the [method](../../docs/encoding-optimization.md) and [all measured times](../encoding-optimization-58.json).

![Selected encoding and decoding speeds](cpu.svg)

| Encode rank | Tokenizer | Backend | Tokens | Encode MB/s ↑ | Decode MB/s ↑ | Decode rank | Failures |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | SuperBPE A · 65% Romanian · standard | cython | 60,450 | 26.53 | 21.64 | 2 | 0 |
| 2 | SuperBPE C · 65% Romanian · digits + hyphens | cython | 59,254 | 26.41 | 19.63 | 7 | 0 |
| 3 | SuperBPE B · 65% Romanian · digits + hyphens | cython | 58,560 | 24.86 | 20.78 | 3 | 0 |
| 4 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | cython | 58,514 | 24.78 | 19.71 | 6 | 0 |
| 5 | SuperBPE B · 70% Romanian · digits + hyphens | cython | 58,408 | 24.10 | 17.31 | 13 | 0 |
| 6 | SuperBPE A · 70% Romanian · digits + hyphens | cython | 58,277 | 23.89 | 22.97 | 1 | 0 |
| 7 | SuperBPE C · 70% Romanian · digits + hyphens | cython | 59,178 | 23.68 | 19.32 | 8 | 0 |
| 8 | SuperBPE A · 65% Romanian · digits + hyphens | cython | 58,389 | 22.15 | 19.04 | 10 | 0 |
| 9 | SuperBPE C · 65% Romanian · standard | cython | 61,471 | 21.40 | 17.92 | 11 | 0 |
| 10 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | cython | 58,560 | 20.28 | 19.22 | 9 | 0 |
| 11 | SuperBPE B · 65% Romanian · standard | cython | 60,740 | 18.99 | 17.19 | 14 | 0 |
| 12 | Salamandra 2B | tokenizers | 78,687 | 7.66 | 3.69 | 55 | 0 |
| 13 | RoGemma 2 9B · OpenLLM-Ro | tokenizers | 86,872 | 6.00 | 3.20 | 56 | 0 |
| 14 | Gemma 3 4B | tokenizers | 88,342 | 5.64 | 3.07 | 58 | 0 |
| 15 | EuroLLM 9B | tokenizers | 88,761 | 4.49 | 3.11 | 57 | 0 |
| 16 | Lab Unigram 32,768 · 5% stripped copies | tokenizers | 99,515 | 4.13 | 7.60 | 47 | 9 |
| 17 | Mistral Nemo · Tekken | tokenizers | 90,962 | 3.71 | 8.31 | 35 | 0 |
| 18 | Lab BPE 32,768 · no augmentation | tokenizers | 98,941 | 3.65 | 8.07 | 42 | 0 |
| 19 | Neurograf 80k · original | tokenizers | 94,642 | 3.56 | 8.30 | 36 | 0 |
| 20 | Llama 3 8B | tokenizers | 99,478 | 3.52 | 8.17 | 40 | 0 |
| 21 | Pilot BPE 96k · Wikipedia · standard | tokenizers | 94,438 | 3.51 | 7.37 | 48 | 0 |
| 22 | Lab BPE 32,768 · 5% stripped copies | tokenizers | 99,084 | 3.49 | 8.25 | 38 | 0 |
| 23 | Neurograf 80k · Romanian normalization | tokenizers | 94,642 | 3.47 | 8.39 | 33 | 0 |
| 24 | Lab BPE 32,768 · full Wikipedia refit | tokenizers | 99,013 | 3.46 | 7.29 | 49 | 0 |
| 25 | RAI Lab 300M · released BPE 32,768 | tokenizers | 99,013 | 3.37 | 7.91 | 43 | 0 |
| 26 | BPE 96k · 47.5% Romanian · standard | tokenizers | 69,874 | 3.30 | 9.81 | 17 | 0 |
| 27 | Pilot BPE 96k · Wikipedia · digits + hyphens | tokenizers | 91,748 | 3.28 | 8.46 | 32 | 0 |
| 28 | Pilot BPE 32k · Wikipedia · standard | tokenizers | 101,666 | 3.27 | 7.72 | 44 | 0 |
| 29 | Lab BPE 64,512 · 5% stripped copies | tokenizers | 94,169 | 3.27 | 8.24 | 39 | 0 |
| 30 | Early BPE 96k · 47.5% Romanian · standard | tokenizers | 70,333 | 3.26 | 8.64 | 30 | 0 |
| 31 | BPE 96k · 65% Romanian · digits | tokenizers | 67,169 | 3.24 | 9.33 | 23 | 0 |
| 32 | RAI BPE 96k (released) | tokenizers | 69,356 | 3.20 | 9.34 | 22 | 0 |
| 33 | BPE 96k · 70% Romanian · digits | tokenizers | 67,257 | 3.16 | 8.92 | 28 | 0 |
| 34 | RoLlama 3.1 8B · OpenLLM-Ro | tokenizers | 99,478 | 3.15 | 8.09 | 41 | 0 |
| 35 | Early BPE 64k · 47.5% Romanian · standard | tokenizers | 72,817 | 3.06 | 8.63 | 31 | 0 |
| 36 | Qwen 2.5 7B | tokenizers | 101,863 | 3.04 | 8.26 | 37 | 0 |
| 37 | Early BPE 96k · 70% Romanian · standard | tokenizers | 69,829 | 3.00 | 9.87 | 16 | 0 |
| 38 | BPE 64k · 70% Romanian · standard | tokenizers | 71,670 | 2.99 | 9.29 | 24 | 0 |
| 39 | BPE 128k · 70% Romanian · standard | tokenizers | 67,921 | 2.98 | 8.98 | 26 | 0 |
| 40 | Pilot BPE 32k · Wikipedia · digits + hyphens | tokenizers | 99,242 | 2.98 | 8.74 | 29 | 0 |
| 41 | BPE 128k · 47.5% Romanian · standard | tokenizers | 68,361 | 2.94 | 9.59 | 19 | 0 |
| 42 | BPE 96k · 65% Romanian · standard | tokenizers | 69,252 | 2.93 | 9.14 | 25 | 0 |
| 43 | BPE 96k · 70% Romanian · digits + hyphens | tokenizers | 66,607 | 2.93 | 8.97 | 27 | 0 |
| 44 | BPE 96k · 65% Romanian · hyphens | tokenizers | 68,587 | 2.90 | 9.98 | 15 | 0 |
| 45 | Early BPE 128k · 70% Romanian · standard | tokenizers | 68,327 | 2.88 | 9.78 | 18 | 0 |
| 46 | Early BPE 64k · 70% Romanian · standard | tokenizers | 72,244 | 2.86 | 9.40 | 21 | 0 |
| 47 | Pilot BPE 32k · Wikipedia · digits | tokenizers | 99,735 | 2.85 | 7.64 | 45 | 0 |
| 48 | BPE 96k · 70% Romanian · hyphens | tokenizers | 68,697 | 2.82 | 9.58 | 20 | 0 |
| 49 | Pilot BPE 96k · Wikipedia · hyphens | tokenizers | 93,859 | 2.78 | 7.62 | 46 | 0 |
| 50 | Early BPE 128k · 47.5% Romanian · standard | tokenizers | 68,784 | 2.74 | 7.15 | 50 | 0 |
| 51 | Qwen 3 8B | tokenizers | 101,863 | 2.73 | 6.52 | 54 | 0 |
| 52 | BPE 64k · 47.5% Romanian · standard | tokenizers | 72,404 | 2.59 | 8.36 | 34 | 0 |
| 53 | SuperBPE B · 70% Romanian · standard | cython | 60,547 | 2.59 | 17.43 | 12 | 0 |
| 54 | SuperBPE A · 70% Romanian · standard | cython | 60,314 | 2.59 | 19.77 | 5 | 0 |
| 55 | BPE 96k · 65% Romanian · digits + hyphens | tokenizers | 66,490 | 2.48 | 6.77 | 52 | 0 |
| 56 | Pilot BPE 96k · Wikipedia · digits | tokenizers | 92,337 | 2.47 | 6.95 | 51 | 0 |
| 57 | Pilot BPE 32k · Wikipedia · hyphens | tokenizers | 101,180 | 2.45 | 6.72 | 53 | 0 |
| 58 | SuperBPE C · 70% Romanian · standard | cython | 61,417 | 2.40 | 20.39 | 4 | 0 |

# CPU speed on the same Romanian documents

This historical comparison predates the new two-stage Cython encoder. See the [updated 58-tokenizer replay](../selection/cpu.md) and [interleaved Rust comparison](../../docs/encoding-optimization.md).

The [timing archive](../throughput.json) covers 90 normalized documents, with 69 from Wikipedia, 13 from books and 8 from legal text. The [harness](../../benchmarks/throughput.py) takes the first documents in each source through 100,000 UTF-8 bytes. Total input is 309,695 bytes. Speeds divide input bytes by median time in decimal MB/s, using five runs after warm-up.

![Selected tokenizers ordered by CPU encoding speed with paired decoding speeds](throughput.svg)

Salamandra 2B encoded fastest. SuperBPE B Unicode ranked 56th for batch encoding and fifth for per-document decoding. The backend, number of IDs and hardware all affect throughput. Lab Unigram 32,768 failed exact decoding on nine documents. Its speeds include those documents.

Recorded on Windows with AMD64 Family 23 Model 113 Stepping 0, AuthenticAMD, Python 3.12.8, tokenizers 0.23.3 and 6 Rayon threads. Small rank gaps can reflect timing noise. The [eight-domain runtime study](../coverage/README.md#runtime-and-integration) uses a separate workload. The table keeps the original measurements together so changes in system load do not alter the ranking.

| Encode rank | Tokenizer | Backend | IDs | Encode MB/s | Decode MB/s | Decode rank | Failures |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Salamandra 2B | tokenizers | 78,687 | 11.47 | 5.68 | 55 | 0 |
| 2 | RoGemma 2 9B · OpenLLM-Ro | tokenizers | 86,872 | 9.75 | 5.26 | 57 | 0 |
| 3 | Gemma 3 4B | tokenizers | 88,342 | 9.37 | 5.37 | 56 | 0 |
| 4 | EuroLLM 9B | tokenizers | 88,761 | 8.68 | 5.22 | 58 | 0 |
| 5 | Neurograf 80k · original | tokenizers | 94,642 | 7.43 | 14.59 | 43 | 0 |
| 6 | Lab BPE 32,768 · full Wikipedia refit | tokenizers | 99,013 | 7.32 | 14.66 | 40 | 0 |
| 7 | Mistral Nemo · Tekken | tokenizers | 90,962 | 7.11 | 15.33 | 35 | 0 |
| 8 | Lab Unigram 32,768 · 5% stripped copies | tokenizers | 99,515 | 6.87 | 15.58 | 34 | 9 |
| 9 | Lab BPE 32,768 · 5% stripped copies | tokenizers | 99,084 | 6.76 | 15.20 | 36 | 0 |
| 10 | Lab BPE 32,768 · no augmentation | tokenizers | 98,941 | 6.70 | 13.49 | 54 | 0 |
| 11 | Lab BPE 64,512 · 5% stripped copies | tokenizers | 94,169 | 6.63 | 15.02 | 37 | 0 |
| 12 | Neurograf 80k · Romanian normalization | tokenizers | 94,642 | 6.54 | 14.04 | 48 | 0 |
| 13 | RoLlama 3.1 8B · OpenLLM-Ro | tokenizers | 99,478 | 6.48 | 14.61 | 42 | 0 |
| 14 | Qwen 2.5 7B | tokenizers | 101,863 | 6.48 | 14.40 | 45 | 0 |
| 15 | RAI Lab 300M · released BPE 32,768 | tokenizers | 99,013 | 6.34 | 14.33 | 46 | 0 |
| 16 | Qwen 3 8B | tokenizers | 101,863 | 6.24 | 13.91 | 49 | 0 |
| 17 | BPE 96k · 70% Romanian · hyphens | tokenizers | 68,697 | 6.18 | 17.47 | 17 | 0 |
| 18 | BPE 96k · 70% Romanian · digits + hyphens | tokenizers | 66,607 | 6.16 | 16.92 | 24 | 0 |
| 19 | RAI BPE 96k (released) | tokenizers | 69,356 | 6.11 | 16.85 | 25 | 0 |
| 20 | Llama 3 8B | tokenizers | 99,478 | 6.10 | 13.88 | 50 | 0 |
| 21 | BPE 96k · 65% Romanian · digits | tokenizers | 67,169 | 5.98 | 17.32 | 19 | 0 |
| 22 | Pilot BPE 96k · Wikipedia · standard | tokenizers | 94,438 | 5.98 | 14.49 | 44 | 0 |
| 23 | Pilot BPE 96k · Wikipedia · digits | tokenizers | 92,337 | 5.67 | 14.64 | 41 | 0 |
| 24 | Pilot BPE 96k · Wikipedia · digits + hyphens | tokenizers | 91,748 | 5.67 | 14.84 | 38 | 0 |
| 25 | BPE 96k · 65% Romanian · standard | tokenizers | 69,252 | 5.65 | 18.07 | 15 | 0 |
| 26 | Early BPE 64k · 70% Romanian · standard | tokenizers | 72,244 | 5.61 | 15.68 | 33 | 0 |
| 27 | BPE 64k · 47.5% Romanian · standard | tokenizers | 72,404 | 5.60 | 16.64 | 28 | 0 |
| 28 | Early BPE 64k · 47.5% Romanian · standard | tokenizers | 72,817 | 5.59 | 16.70 | 26 | 0 |
| 29 | BPE 96k · 65% Romanian · digits + hyphens | tokenizers | 66,490 | 5.59 | 17.67 | 16 | 0 |
| 30 | SuperBPE C · 70% Romanian · digits + hyphens | cython | 59,178 | 5.58 | 37.86 | 9 | 0 |
| 31 | BPE 128k · 70% Romanian · standard | tokenizers | 67,921 | 5.58 | 17.26 | 20 | 0 |
| 32 | BPE 128k · 47.5% Romanian · standard | tokenizers | 68,361 | 5.57 | 16.60 | 29 | 0 |
| 33 | BPE 96k · 70% Romanian · digits | tokenizers | 67,257 | 5.56 | 17.17 | 21 | 0 |
| 34 | Pilot BPE 32k · Wikipedia · digits + hyphens | tokenizers | 99,242 | 5.53 | 13.65 | 52 | 0 |
| 35 | Early BPE 128k · 47.5% Romanian · standard | tokenizers | 68,784 | 5.52 | 16.01 | 31 | 0 |
| 36 | BPE 96k · 65% Romanian · hyphens | tokenizers | 68,587 | 5.46 | 16.10 | 30 | 0 |
| 37 | Early BPE 96k · 70% Romanian · standard | tokenizers | 69,829 | 5.42 | 17.05 | 22 | 0 |
| 38 | SuperBPE B · 65% Romanian · digits + hyphens | cython | 58,560 | 5.40 | 34.91 | 14 | 0 |
| 39 | BPE 96k · 47.5% Romanian · standard | tokenizers | 69,874 | 5.40 | 17.01 | 23 | 0 |
| 40 | Pilot BPE 32k · Wikipedia · hyphens | tokenizers | 101,180 | 5.39 | 14.09 | 47 | 0 |
| 41 | SuperBPE C · 65% Romanian · standard | cython | 61,471 | 5.36 | 40.96 | 2 | 0 |
| 42 | SuperBPE C · 65% Romanian · digits + hyphens | cython | 59,254 | 5.35 | 41.18 | 1 | 0 |
| 43 | SuperBPE A · 65% Romanian · digits + hyphens | cython | 58,389 | 5.33 | 38.32 | 6 | 0 |
| 44 | Early BPE 96k · 47.5% Romanian · standard | tokenizers | 70,333 | 5.24 | 17.34 | 18 | 0 |
| 45 | Early BPE 128k · 70% Romanian · standard | tokenizers | 68,327 | 5.18 | 15.96 | 32 | 0 |
| 46 | Pilot BPE 32k · Wikipedia · digits | tokenizers | 99,735 | 5.17 | 13.85 | 51 | 0 |
| 47 | BPE 64k · 70% Romanian · standard | tokenizers | 71,670 | 5.17 | 16.67 | 27 | 0 |
| 48 | Pilot BPE 32k · Wikipedia · standard | tokenizers | 101,666 | 5.13 | 13.55 | 53 | 0 |
| 49 | SuperBPE B · 70% Romanian · digits + hyphens | cython | 58,408 | 5.09 | 37.52 | 10 | 0 |
| 50 | SuperBPE C · 70% Romanian · standard | cython | 61,417 | 5.01 | 38.23 | 7 | 0 |
| 51 | Pilot BPE 96k · Wikipedia · hyphens | tokenizers | 93,859 | 4.98 | 14.67 | 39 | 0 |
| 52 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | cython | 58,560 | 4.93 | 39.17 | 3 | 0 |
| 53 | SuperBPE A · 70% Romanian · digits + hyphens | cython | 58,277 | 4.87 | 35.89 | 11 | 0 |
| 54 | SuperBPE B · 70% Romanian · standard | cython | 60,547 | 4.85 | 38.78 | 4 | 0 |
| 55 | SuperBPE A · 70% Romanian · standard | cython | 60,314 | 4.77 | 35.20 | 13 | 0 |
| 56 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | cython | 58,514 | 4.73 | 38.32 | 5 | 0 |
| 57 | SuperBPE B · 65% Romanian · standard | cython | 60,740 | 4.71 | 35.89 | 12 | 0 |
| 58 | SuperBPE A · 65% Romanian · standard | cython | 60,450 | 4.64 | 38.19 | 8 | 0 |

[All comparisons and reproduction instructions](README.md)

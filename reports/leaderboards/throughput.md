# CPU speed on the same Romanian documents

All 59 tokenizers ran in one session with other CPU work running concurrently. **SuperBPE B Unicode + regional** reached 13.12 MB/s for batch encoding (rank 6) and 33.72 MB/s for per-document decoding (rank 8). SuperBPE B Unicode reached 11.55 and 27.73 MB/s respectively. System load, backend and token counts affect these rates. Small rank gaps can reflect timing noise.

The [timing archive](../throughput.json) covers 90 normalized documents, with 69 from Wikipedia, 13 from books and 8 from legal text. The [harness](../../benchmarks/throughput.py) takes the first documents in each source through 100,000 UTF-8 bytes. Total input is 309,695 bytes. Speeds divide input bytes by median time in decimal MB/s, using five runs after warm-up.

![Selected tokenizers ordered by CPU encoding speed with paired decoding speeds](throughput.svg)

**SuperBPE A · 70% Romanian · digits + hyphens** encoded fastest. The SuperBPE rows use the two-stage Cython encoder. Lab Unigram 32,768 failed exact decoding on nine documents. Its speeds include those documents.

Recorded on Windows with AMD64 Family 23 Model 113 Stepping 0, AuthenticAMD, Python 3.12.8, tokenizers 0.23.3 and 6 Rayon threads. The [native encoder study](../selection/cpu.md), [interleaved Rust comparison](../../docs/encoding-optimization.md) and [eight-domain runtime study](../coverage/README.md#runtime-and-integration) use separate measurements.

| Encode rank | Tokenizer | Backend | IDs | Encode MB/s | Decode MB/s | Decode rank | Failures |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 70% Romanian · digits + hyphens | cython | 58,277 | 15.61 | 40.11 | 1 | 0 |
| 2 | SuperBPE C · 65% Romanian · standard | cython | 61,471 | 15.45 | 39.54 | 2 | 0 |
| 3 | SuperBPE B · 65% Romanian · digits + hyphens | cython | 58,560 | 14.94 | 38.63 | 3 | 0 |
| 4 | SuperBPE A · 65% Romanian · digits + hyphens | cython | 58,389 | 14.25 | 36.38 | 4 | 0 |
| 5 | SuperBPE B · 70% Romanian · digits + hyphens | cython | 58,408 | 13.25 | 34.18 | 7 | 0 |
| 6 | **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | cython | 58,431 | 13.12 | 33.72 | 8 | 0 |
| 7 | SuperBPE A · 65% Romanian · standard | cython | 60,450 | 12.66 | 31.42 | 10 | 0 |
| 8 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | cython | 58,560 | 12.58 | 35.79 | 5 | 0 |
| 9 | SuperBPE C · 65% Romanian · digits + hyphens | cython | 59,254 | 12.58 | 33.16 | 9 | 0 |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | cython | 59,178 | 12.15 | 30.91 | 11 | 0 |
| 11 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | cython | 58,514 | 11.55 | 27.73 | 12 | 0 |
| 12 | SuperBPE B · 65% Romanian · standard | cython | 60,740 | 10.82 | 17.89 | 15 | 0 |
| 13 | RoGemma 2 9B · OpenLLM-Ro | tokenizers | 86,872 | 10.80 | 5.61 | 56 | 0 |
| 14 | Salamandra 2B | tokenizers | 78,687 | 10.26 | 5.26 | 57 | 0 |
| 15 | Gemma 3 4B | tokenizers | 88,342 | 9.41 | 5.11 | 58 | 0 |
| 16 | EuroLLM 9B | tokenizers | 88,761 | 8.71 | 5.02 | 59 | 0 |
| 17 | Lab Unigram 32,768 · 5% stripped copies | tokenizers | 99,515 | 6.95 | 14.27 | 36 | 9 |
| 18 | Llama 3 8B | tokenizers | 99,478 | 6.73 | 13.46 | 45 | 0 |
| 19 | Neurograf 80k · original | tokenizers | 94,642 | 6.61 | 13.34 | 48 | 0 |
| 20 | Neurograf 80k · Romanian normalization | tokenizers | 94,642 | 6.27 | 13.27 | 49 | 0 |
| 21 | RAI Lab 300M · released BPE 32,768 | tokenizers | 99,013 | 6.06 | 14.73 | 34 | 0 |
| 22 | Qwen 3 8B | tokenizers | 101,863 | 6.02 | 14.02 | 38 | 0 |
| 23 | Lab BPE 32,768 · 5% stripped copies | tokenizers | 99,084 | 6.02 | 13.34 | 47 | 0 |
| 24 | BPE 96k · 65% Romanian · digits + hyphens | tokenizers | 66,490 | 5.91 | 17.25 | 16 | 0 |
| 25 | Lab BPE 32,768 · no augmentation | tokenizers | 98,941 | 5.87 | 13.42 | 46 | 0 |
| 26 | Mistral Nemo · Tekken | tokenizers | 90,962 | 5.79 | 13.81 | 40 | 0 |
| 27 | BPE 96k · 47.5% Romanian · standard | tokenizers | 69,874 | 5.77 | 16.56 | 20 | 0 |
| 28 | Lab BPE 32,768 · full Wikipedia refit | tokenizers | 99,013 | 5.72 | 13.83 | 39 | 0 |
| 29 | Early BPE 128k · 70% Romanian · standard | tokenizers | 68,327 | 5.60 | 16.11 | 25 | 0 |
| 30 | BPE 96k · 70% Romanian · hyphens | tokenizers | 68,697 | 5.59 | 16.38 | 23 | 0 |
| 31 | BPE 96k · 70% Romanian · digits | tokenizers | 67,257 | 5.46 | 16.60 | 19 | 0 |
| 32 | BPE 64k · 70% Romanian · standard | tokenizers | 71,670 | 5.44 | 17.04 | 17 | 0 |
| 33 | Pilot BPE 96k · Wikipedia · digits | tokenizers | 92,337 | 5.42 | 13.64 | 43 | 0 |
| 34 | Pilot BPE 96k · Wikipedia · digits + hyphens | tokenizers | 91,748 | 5.41 | 14.25 | 37 | 0 |
| 35 | Lab BPE 64,512 · 5% stripped copies | tokenizers | 94,169 | 5.40 | 12.83 | 52 | 0 |
| 36 | BPE 128k · 47.5% Romanian · standard | tokenizers | 68,361 | 5.38 | 14.46 | 35 | 0 |
| 37 | RAI BPE 96k (released) | tokenizers | 69,356 | 5.34 | 16.04 | 27 | 0 |
| 38 | Early BPE 96k · 47.5% Romanian · standard | tokenizers | 70,333 | 5.32 | 16.07 | 26 | 0 |
| 39 | Qwen 2.5 7B | tokenizers | 101,863 | 5.30 | 12.63 | 53 | 0 |
| 40 | BPE 96k · 70% Romanian · digits + hyphens | tokenizers | 66,607 | 5.30 | 16.03 | 28 | 0 |
| 41 | BPE 96k · 65% Romanian · standard | tokenizers | 69,252 | 5.25 | 16.46 | 22 | 0 |
| 42 | Early BPE 128k · 47.5% Romanian · standard | tokenizers | 68,784 | 5.23 | 16.21 | 24 | 0 |
| 43 | Pilot BPE 96k · Wikipedia · standard | tokenizers | 94,438 | 5.22 | 13.18 | 50 | 0 |
| 44 | Pilot BPE 96k · Wikipedia · hyphens | tokenizers | 93,859 | 5.21 | 13.07 | 51 | 0 |
| 45 | BPE 96k · 65% Romanian · hyphens | tokenizers | 68,587 | 5.21 | 16.46 | 21 | 0 |
| 46 | Pilot BPE 32k · Wikipedia · hyphens | tokenizers | 101,180 | 5.18 | 13.75 | 41 | 0 |
| 47 | Early BPE 64k · 47.5% Romanian · standard | tokenizers | 72,817 | 5.11 | 14.99 | 32 | 0 |
| 48 | BPE 64k · 47.5% Romanian · standard | tokenizers | 72,404 | 5.09 | 15.18 | 31 | 0 |
| 49 | Pilot BPE 32k · Wikipedia · digits | tokenizers | 99,735 | 5.07 | 12.61 | 54 | 0 |
| 50 | Pilot BPE 32k · Wikipedia · standard | tokenizers | 101,666 | 4.93 | 13.60 | 44 | 0 |
| 51 | Early BPE 64k · 70% Romanian · standard | tokenizers | 72,244 | 4.91 | 16.64 | 18 | 0 |
| 52 | Pilot BPE 32k · Wikipedia · digits + hyphens | tokenizers | 99,242 | 4.90 | 13.75 | 42 | 0 |
| 53 | BPE 128k · 70% Romanian · standard | tokenizers | 67,921 | 4.87 | 15.66 | 30 | 0 |
| 54 | SuperBPE C · 70% Romanian · standard | cython | 61,417 | 4.85 | 34.84 | 6 | 0 |
| 55 | RoLlama 3.1 8B · OpenLLM-Ro | tokenizers | 99,478 | 4.81 | 8.94 | 55 | 0 |
| 56 | Early BPE 96k · 70% Romanian · standard | tokenizers | 69,829 | 4.77 | 14.92 | 33 | 0 |
| 57 | BPE 96k · 65% Romanian · digits | tokenizers | 67,169 | 4.75 | 15.94 | 29 | 0 |
| 58 | SuperBPE B · 70% Romanian · standard | cython | 60,547 | 4.22 | 26.22 | 13 | 0 |
| 59 | SuperBPE A · 70% Romanian · standard | cython | 60,314 | 3.50 | 21.40 | 14 | 0 |

[All comparisons and reproduction instructions](README.md)

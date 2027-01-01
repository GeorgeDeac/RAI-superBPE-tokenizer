# What changes when the experiments are combined?

[Methods and reproduction](../../docs/research.md) · [All metrics](metrics.csv) · [Matched window and document counts](evidence.json.gz) · [Frozen decoder](frozen.json)

## Unicode allocation, regional rankings and repair

Read each pair of rows as the same tokenizer with the boundary pass off and on. All six vocabularies start with the same 96,512 IDs. The last 1,792 entries vary. The published regional ranking was learned **before** the 1,280 Unicode additions. New rotation and shared allocation rank pairs **after** those additions.

![Partial tokens before and after boundary repair](repair.svg)

Public counts cover 3,126 Romanian documents. G2 rates average five domains equally. Held-out counts cover web, English, code and maths. Regional tokens sum the German, Hungarian, Ukrainian, Bulgarian and Serbian Cyrillic FLORES sides.

| Tokenizer | Public tokens | G2 partial | G2 rate | Held-out partial | Regional tokens |
|---|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional | 2,236,619 | 779 | 0.02198% | 2,753 | 648,095 |
| SuperBPE B Unicode + regional + repair | 2,236,619 | 675 | 0.01883% | 2,647 | 648,095 |
| SuperBPE B Unicode + new rotation | 2,236,871 | 779 | 0.02198% | 2,753 | 645,025 |
| SuperBPE B Unicode + new rotation + repair | 2,236,871 | 675 | 0.01883% | 2,647 | 645,025 |
| SuperBPE B Unicode + shared | 2,237,427 | 779 | 0.02197% | 2,753 | 625,584 |
| SuperBPE B Unicode + shared + repair | 2,237,427 | 675 | 0.01883% | 2,647 | 625,584 |
| SuperBPE B optimized + regional | 2,236,656 | 858 | 0.02631% | 3,918 | 648,095 |
| SuperBPE B optimized + regional + repair | 2,236,656 | 628 | 0.01748% | 3,540 | 648,095 |
| SuperBPE B optimized + new rotation | 2,236,908 | 858 | 0.02630% | 3,918 | 645,025 |
| SuperBPE B optimized + new rotation + repair | 2,236,908 | 628 | 0.01748% | 3,540 | 645,025 |
| SuperBPE B optimized + shared | 2,237,464 | 858 | 0.02630% | 3,918 | 625,584 |
| SuperBPE B optimized + shared + repair | 2,237,464 | 628 | 0.01748% | 3,540 | 625,584 |

## ByteSpan-inspired refits at 96,000 IDs

The five new tokenizers share the first 80,000 entries and fit 16,000 merges on the same text. The two earlier tokenizers provide context. Morphology pools both contexts of 256 synthetic Romanian forms awaiting independent review. Rewrite sensitivity is the mean absolute token change on 450 meaning-preserving pairs.

| Tokenizer | Public tokens | G2 partial | Rewrite change | Boundary F1 | Coverage |
|---|---:|---:|---:|---:|---:|
| RAI BPE 96k | 2,652,516 | 9,417 | 0.824 | 26.01% | 50.98% |
| SuperBPE B | 2,241,911 | 4,922 | 0.771 | 26.62% | 51.76% |
| SuperBPE B Frequency | 2,234,017 | 4,922 | 0.791 | 26.44% | 51.76% |
| SuperBPE B Surprisal | 2,234,968 | 4,922 | 0.787 | 26.44% | 51.76% |
| SuperBPE B Entropy | 2,235,286 | 4,922 | 0.798 | 26.44% | 51.76% |
| SuperBPE B Combined | 2,237,276 | 4,922 | 0.776 | 26.44% | 51.76% |
| SuperBPE B Seeded | 2,235,009 | 4,922 | 0.773 | 26.44% | 51.76% |

[Full morphology leaderboard](../morphology/README.md) · [Edit survival and byte model](../bytespan/README.md)

## Equal-byte decoder training

![Paired differences in bits per byte for all training trials](loss.svg)

The first group compares with SuperBPE B Unicode + regional. The second compares with SuperBPE B Frequency. Negative differences favor the candidate. The 95% intervals capture window sampling variability at these seeds. They are pointwise, and two seeds cannot establish robustness to initialization. The comparisons use [different training windows from the historical runs](../../docs/research.md#what-the-decoder-sees).

### 98,304 IDs

| Tokenizer | Training tokens | Seed 42 | Seed 73 | Mean BPB | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional | 267,332 | 2.78658 | 2.78506 | 2.78582 | Reference |
| SuperBPE B Unicode + regional + repair | 267,332 | 2.78658 | 2.78506 | 2.78582 | +0.00000 [+0.00000, +0.00000] |
| SuperBPE B Unicode + new rotation | 267,333 | 2.79398 | 2.80017 | 2.79707 | +0.01126 [+0.00958, +0.01310] |
| SuperBPE B Unicode + new rotation + repair | 267,333 | 2.79398 | 2.80017 | 2.79707 | +0.01126 [+0.00958, +0.01310] |
| SuperBPE B Unicode + shared | 267,339 | 2.81302 | 2.78805 | 2.80054 | +0.01472 [+0.01235, +0.01698] |
| SuperBPE B Unicode + shared + repair | 267,339 | 2.81302 | 2.78805 | 2.80054 | +0.01472 [+0.01235, +0.01698] |
| SuperBPE B optimized + regional | 267,333 | 2.78248 | 2.77716 | 2.77982 | -0.00600 [-0.00788, -0.00413] |
| SuperBPE B optimized + regional + repair | 267,333 | 2.78984 | 2.79574 | 2.79279 | +0.00697 [+0.00528, +0.00867] |
| SuperBPE B optimized + new rotation | 267,334 | 2.78779 | 2.77654 | 2.78216 | -0.00366 [-0.00488, -0.00231] |
| SuperBPE B optimized + new rotation + repair | 267,334 | 2.78986 | 2.79771 | 2.79378 | +0.00797 [+0.00604, +0.00986] |
| SuperBPE B optimized + shared | 267,340 | 2.79617 | 2.80151 | 2.79884 | +0.01302 [+0.01096, +0.01518] |
| SuperBPE B optimized + shared + repair | 267,340 | 2.80432 | 2.79750 | 2.80091 | +0.01509 [+0.01308, +0.01723] |

### 96,000 IDs

| Tokenizer | Training tokens | Seed 42 | Seed 73 | Mean BPB | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|
| RAI BPE 96k | 327,334 | 2.75093 | 2.75654 | 2.75373 | -0.04513 [-0.05890, -0.03206] |
| SuperBPE B | 267,445 | 2.79222 | 2.78654 | 2.78938 | -0.00948 [-0.01458, -0.00395] |
| SuperBPE B Frequency | 263,753 | 2.80402 | 2.79371 | 2.79887 | Reference |
| SuperBPE B Surprisal | 263,800 | 2.77776 | 2.79920 | 2.78848 | -0.01039 [-0.01378, -0.00647] |
| SuperBPE B Entropy | 263,893 | 2.78831 | 2.79202 | 2.79017 | -0.00870 [-0.01100, -0.00646] |
| SuperBPE B Combined | 263,871 | 2.77613 | 2.80571 | 2.79092 | -0.00795 [-0.01154, -0.00358] |
| SuperBPE B Seeded | 264,059 | 2.79809 | 2.78487 | 2.79148 | -0.00739 [-0.01033, -0.00497] |

## How often did repair change the decoder input?

Compare each vocabulary with itself before and after repair. Each changed boundary replaces two target IDs. Counts cover one pass over the shared windows. Both seeds saw the same text.

| Vocabulary | Training windows / 4,096 | Training IDs changed | Evaluation windows / 256 | Evaluation IDs changed |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode + regional | 0 | 0 | 0 | 0 |
| SuperBPE B Unicode + new rotation | 0 | 0 | 0 | 0 |
| SuperBPE B Unicode + shared | 0 | 0 | 0 | 0 |
| SuperBPE B optimized + regional | 1 | 2 | 0 | 0 |
| SuperBPE B optimized + new rotation | 1 | 2 | 0 | 0 |
| SuperBPE B optimized + shared | 1 | 2 | 0 | 0 |

## Turning on repair after training

Each SuperBPE B Unicode + regional decoder trained with repair off. We scored the same weights twice. The second row isolates one window around the first ID change in each affected G2 document. It measures risk on deliberately selected cases and cannot estimate prevalence.

| Panel | Windows | Change in BPB | 95% paired interval |
|---|---:|---:|---:|
| Ordinary evaluation | 256 | +0.000000 | [+0.000000, +0.000000] |
| G2 with changed IDs | 29 | -0.015681 | [-0.023353, -0.008564] |

![Window-by-window change in decoder loss on G2](frozen.svg)

Both seeds favored repair on 16 windows and ordinary encoding on 9. The remaining windows included a tie or a change in direction. Small differences can reflect numerical precision. The pooled difference weights each window by its byte count.

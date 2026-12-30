# Curated gate

[Overview](README.md) · [Romanian G2](g2.md) · [Dependency distances](syntax.md) · [Merges and robustness](diagnostics.md) · [Methods](../../docs/linguistic.md) · [JSON](gate.json)

**24 of 25 passed.** The curated check requires at least 20% fewer pooled tokens than each baseline, exact round trips, preserved Romanian diacritics and no emitted control IDs. This run covers Wikipedia, legal texts and books only. It makes no claim about web or English holdouts.

Each cell gives the point reduction and a 95% paired interval from 1,000 document resamples. Only the point estimate enters the threshold test. Positive values mean fewer tokens.

| Model | Tokens | llama-3-8b | gemma-3-4b-pt | eurollm-9b | Result |
| --- | ---: | ---: | ---: | ---: | ---: |
| `quota-both-A` | 2,235,267 | 41.45% [39.11%, 43.43%] | 35.58% [33.03%, 37.95%] | 35.58% [33.17%, 37.83%] | Pass |
| `ro70-both-A` | 2,239,366 | 41.34% [39.10%, 43.39%] | 35.46% [33.07%, 37.54%] | 35.46% [33.22%, 37.45%] | Pass |
| **`quota-both-B`** | 2,241,911 | 41.27% [39.06%, 43.15%] | 35.39% [32.92%, 37.70%] | 35.39% [33.09%, 37.62%] | Pass |
| `ro70-both-B` | 2,242,420 | 41.26% [39.07%, 43.22%] | 35.37% [33.06%, 37.43%] | 35.38% [33.24%, 37.34%] | Pass |
| `quota-both-C` | 2,269,227 | 40.56% [38.44%, 42.33%] | 34.60% [32.20%, 36.91%] | 34.60% [32.36%, 36.84%] | Pass |
| `ro70-both-C` | 2,271,295 | 40.50% [38.41%, 42.38%] | 34.54% [32.35%, 36.51%] | 34.54% [32.50%, 36.42%] | Pass |
| `quota-baseline-A` | 2,332,905 | 38.89% [36.33%, 41.12%] | 32.76% [30.20%, 35.06%] | 32.77% [30.31%, 34.98%] | Pass |
| `ro70-baseline-A` | 2,336,254 | 38.80% [36.34%, 41.14%] | 32.67% [30.30%, 34.73%] | 32.67% [30.40%, 34.59%] | Pass |
| `ro70-baseline-B` | 2,341,885 | 38.65% [36.30%, 40.85%] | 32.51% [30.19%, 34.50%] | 32.51% [30.26%, 34.44%] | Pass |
| `quota-baseline-B` | 2,342,521 | 38.64% [36.20%, 40.79%] | 32.49% [30.03%, 34.73%] | 32.49% [30.14%, 34.63%] | Pass |
| `quota-baseline-C` | 2,371,093 | 37.89% [35.54%, 39.94%] | 31.66% [29.27%, 33.87%] | 31.67% [29.37%, 33.78%] | Pass |
| `ro70-baseline-C` | 2,373,149 | 37.84% [35.55%, 39.96%] | 31.60% [29.38%, 33.58%] | 31.61% [29.45%, 33.45%] | Pass |
| `quota-both` | 2,531,339 | 33.69% [31.92%, 35.19%] | 27.05% [24.98%, 29.31%] | 27.05% [25.10%, 29.26%] | Pass |
| `ro70-both` | 2,538,805 | 33.50% [31.79%, 35.03%] | 26.83% [24.97%, 28.72%] | 26.83% [25.07%, 28.68%] | Pass |
| `quota-digits` | 2,547,233 | 33.28% [31.51%, 34.80%] | 26.59% [24.47%, 28.93%] | 26.59% [24.61%, 28.84%] | Pass |
| `ro70-digits` | 2,554,769 | 33.08% [31.39%, 34.64%] | 26.37% [24.49%, 28.29%] | 26.37% [24.59%, 28.26%] | Pass |
| `bpe-128k-ro70` | 2,595,127 | 32.02% [30.12%, 33.74%] | 25.21% [23.36%, 26.92%] | 25.21% [23.48%, 26.78%] | Pass |
| `bpe-128k-ro48` | 2,608,362 | 31.67% [29.80%, 33.34%] | 24.83% [22.78%, 26.90%] | 24.83% [22.89%, 26.80%] | Pass |
| `quota-hyphen` | 2,629,904 | 31.11% [29.13%, 32.81%] | 24.20% [22.11%, 26.28%] | 24.21% [22.25%, 26.18%] | Pass |
| `ro70-hyphen` | 2,636,909 | 30.93% [28.94%, 32.74%] | 24.00% [22.04%, 25.81%] | 24.01% [22.21%, 25.66%] | Pass |
| `quota-baseline` | 2,645,566 | 30.70% [28.73%, 32.42%] | 23.75% [21.63%, 25.90%] | 23.76% [21.74%, 25.78%] | Pass |
| `ro70-baseline` | 2,652,516 | 30.52% [28.51%, 32.30%] | 23.55% [21.59%, 25.39%] | 23.56% [21.73%, 25.25%] | Pass |
| `bpe-96k-ro48` | 2,670,829 | 30.04% [28.10%, 31.78%] | 23.03% [20.90%, 25.16%] | 23.03% [21.01%, 25.06%] | Pass |
| `bpe-64k-ro70` | 2,751,987 | 27.91% [25.78%, 29.85%] | 20.69% [18.63%, 22.57%] | 20.69% [18.78%, 22.44%] | Pass |
| `bpe-64k-ro48` | 2,777,941 | 27.23% [25.17%, 29.04%] | 19.94% [17.71%, 22.20%] | 19.94% [17.82%, 22.10%] | **Fail** |

`bpe-64k-ro48` failed. Below 20% reduction against gemma-3-4b-pt. Below 20% reduction against eurollm-9b.

## Domain checks

Domain columns give characters per token. Errors count failed document round trips. Δ diacritics sums the absolute difference in letter counts by domain. The final column counts documents that emitted any control ID.

| Model | Wikipedia | Legal | Books | Errors | Δ diacritics | Controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quota-both-A` | 4.611 | 5.655 | 4.723 | 0 | 0 | 0 |
| `ro70-both-A` | 4.615 | 5.615 | 4.723 | 0 | 0 | 0 |
| **`quota-both-B`** | 4.607 | 5.623 | 4.707 | 0 | 0 | 0 |
| `ro70-both-B` | 4.615 | 5.595 | 4.717 | 0 | 0 | 0 |
| `quota-both-C` | 4.557 | 5.546 | 4.647 | 0 | 0 | 0 |
| `ro70-both-C` | 4.565 | 5.510 | 4.658 | 0 | 0 | 0 |
| `quota-baseline-A` | 4.342 | 5.434 | 4.713 | 0 | 0 | 0 |
| `ro70-baseline-A` | 4.348 | 5.400 | 4.711 | 0 | 0 | 0 |
| `ro70-baseline-B` | 4.343 | 5.378 | 4.696 | 0 | 0 | 0 |
| `quota-baseline-B` | 4.333 | 5.402 | 4.685 | 0 | 0 | 0 |
| `quota-baseline-C` | 4.288 | 5.330 | 4.617 | 0 | 0 | 0 |
| `ro70-baseline-C` | 4.293 | 5.299 | 4.628 | 0 | 0 | 0 |
| `quota-both` | 4.086 | 5.018 | 4.102 | 0 | 0 | 0 |
| `ro70-both` | 4.081 | 4.980 | 4.102 | 0 | 0 | 0 |
| `quota-digits` | 4.063 | 5.013 | 4.032 | 0 | 0 | 0 |
| `ro70-digits` | 4.059 | 4.973 | 4.034 | 0 | 0 | 0 |
| `bpe-128k-ro70` | 3.945 | 4.886 | 4.119 | 0 | 0 | 0 |
| `bpe-128k-ro48` | 3.923 | 4.890 | 4.061 | 0 | 0 | 0 |
| `quota-hyphen` | 3.871 | 4.843 | 4.094 | 0 | 0 | 0 |
| `ro70-hyphen` | 3.866 | 4.810 | 4.094 | 0 | 0 | 0 |
| `quota-baseline` | 3.851 | 4.839 | 4.025 | 0 | 0 | 0 |
| `ro70-baseline` | 3.848 | 4.804 | 4.027 | 0 | 0 | 0 |
| `bpe-96k-ro48` | 3.824 | 4.788 | 3.970 | 0 | 0 | 0 |
| `bpe-64k-ro70` | 3.700 | 4.648 | 3.881 | 0 | 0 | 0 |
| `bpe-64k-ro48` | 3.667 | 4.619 | 3.821 | 0 | 0 | 0 |

## Layout sensitivity

Runs of at least two spaces, tabs or nonbreaking spaces become one ordinary space. Newlines remain. The table gives pooled token reductions on those same documents, outside the gate decision.

| Model | Collapsed tokens | llama-3-8b | gemma-3-4b-pt | eurollm-9b |
| --- | ---: | ---: | ---: | ---: |
| `quota-both-A` | 2,195,082 | 41.91% | 35.47% | 35.13% |
| `ro70-both-A` | 2,190,249 | 42.03% | 35.61% | 35.27% |
| **`quota-both-B`** | 2,202,194 | 41.72% | 35.26% | 34.92% |
| `ro70-both-B` | 2,195,476 | 41.90% | 35.46% | 35.12% |
| `quota-both-C` | 2,229,449 | 41.00% | 34.46% | 34.11% |
| `ro70-both-C` | 2,224,487 | 41.13% | 34.60% | 34.26% |
| `quota-baseline-A` | 2,292,730 | 39.32% | 32.60% | 32.24% |
| `ro70-baseline-A` | 2,287,170 | 39.47% | 32.76% | 32.41% |
| `ro70-baseline-B` | 2,294,948 | 39.26% | 32.53% | 32.18% |
| `quota-baseline-B` | 2,302,806 | 39.06% | 32.30% | 31.95% |
| `quota-baseline-C` | 2,331,305 | 38.30% | 31.46% | 31.10% |
| `ro70-baseline-C` | 2,326,325 | 38.43% | 31.61% | 31.25% |
| `quota-both` | 2,491,196 | 34.07% | 26.76% | 26.38% |
| `ro70-both` | 2,491,283 | 34.07% | 26.76% | 26.38% |
| `quota-digits` | 2,507,091 | 33.65% | 26.29% | 25.91% |
| `ro70-digits` | 2,507,247 | 33.65% | 26.29% | 25.90% |
| `bpe-128k-ro70` | 2,547,643 | 32.58% | 25.10% | 24.71% |
| `bpe-128k-ro48` | 2,568,646 | 32.02% | 24.49% | 24.09% |
| `quota-hyphen` | 2,589,762 | 31.46% | 23.86% | 23.47% |
| `ro70-hyphen` | 2,589,387 | 31.47% | 23.88% | 23.48% |
| `quota-baseline` | 2,605,443 | 31.05% | 23.40% | 23.00% |
| `ro70-baseline` | 2,604,996 | 31.06% | 23.42% | 23.02% |
| `bpe-96k-ro48` | 2,630,923 | 30.37% | 22.65% | 22.25% |
| `bpe-64k-ro70` | 2,701,874 | 28.49% | 20.57% | 20.15% |
| `bpe-64k-ro48` | 2,736,561 | 27.58% | 19.55% | 19.13% |

# Curated gate

[Overview](README.md) · [Romanian G2](g2.md) · [Dependency distances](syntax.md) · [Merges and robustness](diagnostics.md) · [Methods](../../docs/linguistic.md) · [Stable IDs](../../docs/model-index.md) · [Flat JSON](gate.json) · [X coverage](../structured/coverage.json) · [X packing and gate](x.json)

Romanian shares refer to the tokenizer training mix by character count. SuperBPE A, B and C reserve 32k, 16k and 8k of their 96k entries for second-stage merges. B Reuse changes boundaries using existing IDs. B Unicode adds 512 IDs to B’s vocabulary. In the tables, bold marks the package default, **SuperBPE B Unicode · 65% Romanian · digits + hyphens**, when present.

One position holds one flat ID or a structured X tuple (base, ending, shape, mark). The four X rows follow the flat rows and use SuperBPE B Unicode as their base. X parallel and X adaptive use the same encoding and tie on all input measurements. Position counts measure sequence length only.

**26 of 27 flat tokenizers passed.** The curated check requires at least 20% fewer pooled tokens than each reference tokenizer, exact round trips, preserved Romanian diacritics and no emitted control IDs. This run covers Wikipedia, legal texts and books only. It makes no claim about web or English holdouts.

Each cell gives the point reduction and a 95% paired interval from 1,000 document resamples. Only the point estimate enters the threshold test. Positive values mean fewer positions.

The flat-ID threshold does not apply to structured X (—). Its reductions compare sequence lengths against the same references using the same paired draws. The integrity checks below still apply, with reserved IDs checked in the base field.

| Tokenizer | Positions | Llama 3 8B | Gemma 3 4B | EuroLLM 9B | Flat gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 41.45% [39.11%, 43.43%] | 35.58% [33.03%, 37.95%] | 35.58% [33.17%, 37.83%] | Pass |
| SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 41.34% [39.10%, 43.39%] | 35.46% [33.07%, 37.54%] | 35.46% [33.22%, 37.45%] | Pass |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,240,189 | 41.32% [39.11%, 43.19%] | 35.44% [33.04%, 37.76%] | 35.44% [33.14%, 37.66%] | Pass |
| SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 41.27% [39.06%, 43.15%] | 35.39% [32.92%, 37.70%] | 35.39% [33.09%, 37.62%] | Pass |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 41.27% [39.06%, 43.15%] | 35.39% [32.92%, 37.70%] | 35.39% [33.09%, 37.62%] | Pass |
| SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 41.26% [39.07%, 43.22%] | 35.37% [33.06%, 37.43%] | 35.38% [33.24%, 37.34%] | Pass |
| SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 40.56% [38.44%, 42.33%] | 34.60% [32.20%, 36.91%] | 34.60% [32.36%, 36.84%] | Pass |
| SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 40.50% [38.41%, 42.38%] | 34.54% [32.35%, 36.51%] | 34.54% [32.50%, 36.42%] | Pass |
| SuperBPE A · 65% Romanian · standard | 2,332,905 | 38.89% [36.33%, 41.12%] | 32.76% [30.20%, 35.06%] | 32.77% [30.31%, 34.98%] | Pass |
| SuperBPE A · 70% Romanian · standard | 2,336,254 | 38.80% [36.34%, 41.14%] | 32.67% [30.30%, 34.73%] | 32.67% [30.40%, 34.59%] | Pass |
| SuperBPE B · 70% Romanian · standard | 2,341,885 | 38.65% [36.30%, 40.85%] | 32.51% [30.19%, 34.50%] | 32.51% [30.26%, 34.44%] | Pass |
| SuperBPE B · 65% Romanian · standard | 2,342,521 | 38.64% [36.20%, 40.79%] | 32.49% [30.03%, 34.73%] | 32.49% [30.14%, 34.63%] | Pass |
| SuperBPE C · 65% Romanian · standard | 2,371,093 | 37.89% [35.54%, 39.94%] | 31.66% [29.27%, 33.87%] | 31.67% [29.37%, 33.78%] | Pass |
| SuperBPE C · 70% Romanian · standard | 2,373,149 | 37.84% [35.55%, 39.96%] | 31.60% [29.38%, 33.58%] | 31.61% [29.45%, 33.45%] | Pass |
| BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 33.69% [31.92%, 35.19%] | 27.05% [24.98%, 29.31%] | 27.05% [25.10%, 29.26%] | Pass |
| BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 33.50% [31.79%, 35.03%] | 26.83% [24.97%, 28.72%] | 26.83% [25.07%, 28.68%] | Pass |
| BPE 96k · 65% Romanian · digits | 2,547,233 | 33.28% [31.51%, 34.80%] | 26.59% [24.47%, 28.93%] | 26.59% [24.61%, 28.84%] | Pass |
| BPE 96k · 70% Romanian · digits | 2,554,769 | 33.08% [31.39%, 34.64%] | 26.37% [24.49%, 28.29%] | 26.37% [24.59%, 28.26%] | Pass |
| BPE 128k · 70% Romanian · standard | 2,595,127 | 32.02% [30.12%, 33.74%] | 25.21% [23.36%, 26.92%] | 25.21% [23.48%, 26.78%] | Pass |
| BPE 128k · 47.5% Romanian · standard | 2,608,362 | 31.67% [29.80%, 33.34%] | 24.83% [22.78%, 26.90%] | 24.83% [22.89%, 26.80%] | Pass |
| BPE 96k · 65% Romanian · hyphens | 2,629,904 | 31.11% [29.13%, 32.81%] | 24.20% [22.11%, 26.28%] | 24.21% [22.25%, 26.18%] | Pass |
| BPE 96k · 70% Romanian · hyphens | 2,636,909 | 30.93% [28.94%, 32.74%] | 24.00% [22.04%, 25.81%] | 24.01% [22.21%, 25.66%] | Pass |
| BPE 96k · 65% Romanian · standard | 2,645,566 | 30.70% [28.73%, 32.42%] | 23.75% [21.63%, 25.90%] | 23.76% [21.74%, 25.78%] | Pass |
| BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 30.52% [28.51%, 32.30%] | 23.55% [21.59%, 25.39%] | 23.56% [21.73%, 25.25%] | Pass |
| BPE 96k · 47.5% Romanian · standard | 2,670,829 | 30.04% [28.10%, 31.78%] | 23.03% [20.90%, 25.16%] | 23.03% [21.01%, 25.06%] | Pass |
| BPE 64k · 70% Romanian · standard | 2,751,987 | 27.91% [25.78%, 29.85%] | 20.69% [18.63%, 22.57%] | 20.69% [18.78%, 22.44%] | Pass |
| BPE 64k · 47.5% Romanian · standard | 2,777,941 | 27.23% [25.17%, 29.04%] | 19.94% [17.71%, 22.20%] | 19.94% [17.82%, 22.10%] | **Fail** |
| SuperBPE+ X | 2,056,297 | 46.14% [44.13%, 47.80%] | 40.74% [38.58%, 42.90%] | 40.74% [38.61%, 42.78%] | — |
| SuperBPE+ X learned | 2,037,968 | 46.62% [44.63%, 48.24%] | 41.26% [39.10%, 43.43%] | 41.27% [39.17%, 43.31%] | — |
| SuperBPE+ X adaptive | 2,046,606 | 46.39% [44.38%, 48.03%] | 41.02% [38.85%, 43.20%] | 41.02% [38.91%, 43.07%] | — |
| SuperBPE+ X parallel | 2,046,606 | 46.39% [44.38%, 48.03%] | 41.02% [38.85%, 43.20%] | 41.02% [38.91%, 43.07%] | — |

BPE 64k · 47.5% Romanian · standard failed. Below 20% reduction against Gemma 3 4B. Below 20% reduction against EuroLLM 9B.

## Domain checks

Domain columns give characters per position. Errors count failed document round trips. Δ diacritics sums the absolute difference in letter counts by domain. The final column counts documents that emitted any control ID.

| Tokenizer | Wikipedia | Legal | Books | Errors | Δ diacritics | Controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 4.611 | 5.655 | 4.723 | 0 | 0 | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 4.615 | 5.615 | 4.723 | 0 | 0 | 0 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 4.612 | 5.625 | 4.708 | 0 | 0 | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 4.607 | 5.623 | 4.707 | 0 | 0 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 4.607 | 5.623 | 4.707 | 0 | 0 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 4.615 | 5.595 | 4.717 | 0 | 0 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 4.557 | 5.546 | 4.647 | 0 | 0 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 4.565 | 5.510 | 4.658 | 0 | 0 | 0 |
| SuperBPE A · 65% Romanian · standard | 4.342 | 5.434 | 4.713 | 0 | 0 | 0 |
| SuperBPE A · 70% Romanian · standard | 4.348 | 5.400 | 4.711 | 0 | 0 | 0 |
| SuperBPE B · 70% Romanian · standard | 4.343 | 5.378 | 4.696 | 0 | 0 | 0 |
| SuperBPE B · 65% Romanian · standard | 4.333 | 5.402 | 4.685 | 0 | 0 | 0 |
| SuperBPE C · 65% Romanian · standard | 4.288 | 5.330 | 4.617 | 0 | 0 | 0 |
| SuperBPE C · 70% Romanian · standard | 4.293 | 5.299 | 4.628 | 0 | 0 | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 4.086 | 5.018 | 4.102 | 0 | 0 | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 4.081 | 4.980 | 4.102 | 0 | 0 | 0 |
| BPE 96k · 65% Romanian · digits | 4.063 | 5.013 | 4.032 | 0 | 0 | 0 |
| BPE 96k · 70% Romanian · digits | 4.059 | 4.973 | 4.034 | 0 | 0 | 0 |
| BPE 128k · 70% Romanian · standard | 3.945 | 4.886 | 4.119 | 0 | 0 | 0 |
| BPE 128k · 47.5% Romanian · standard | 3.923 | 4.890 | 4.061 | 0 | 0 | 0 |
| BPE 96k · 65% Romanian · hyphens | 3.871 | 4.843 | 4.094 | 0 | 0 | 0 |
| BPE 96k · 70% Romanian · hyphens | 3.866 | 4.810 | 4.094 | 0 | 0 | 0 |
| BPE 96k · 65% Romanian · standard | 3.851 | 4.839 | 4.025 | 0 | 0 | 0 |
| BPE 96k (released) · 70% Romanian · standard | 3.848 | 4.804 | 4.027 | 0 | 0 | 0 |
| BPE 96k · 47.5% Romanian · standard | 3.824 | 4.788 | 3.970 | 0 | 0 | 0 |
| BPE 64k · 70% Romanian · standard | 3.700 | 4.648 | 3.881 | 0 | 0 | 0 |
| BPE 64k · 47.5% Romanian · standard | 3.667 | 4.619 | 3.821 | 0 | 0 | 0 |
| SuperBPE+ X | 4.978 | 6.211 | 5.136 | 0 | 0 | 0 |
| SuperBPE+ X learned | 5.024 | 6.252 | 5.199 | 0 | 0 | 0 |
| SuperBPE+ X adaptive | 4.999 | 6.227 | 5.187 | 0 | 0 | 0 |
| SuperBPE+ X parallel | 4.999 | 6.227 | 5.187 | 0 | 0 | 0 |

## Layout sensitivity

Runs of at least two spaces, tabs or nonbreaking spaces become one ordinary space. Newlines remain. The table gives pooled position reductions on those same documents, outside the gate decision.

| Tokenizer | Collapsed positions | Llama 3 8B | Gemma 3 4B | EuroLLM 9B |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,195,082 | 41.91% | 35.47% | 35.13% |
| SuperBPE A · 70% Romanian · digits + hyphens | 2,190,249 | 42.03% | 35.61% | 35.27% |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,200,474 | 41.76% | 35.31% | 34.97% |
| SuperBPE B · 65% Romanian · digits + hyphens | 2,202,194 | 41.72% | 35.26% | 34.92% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,202,194 | 41.72% | 35.26% | 34.92% |
| SuperBPE B · 70% Romanian · digits + hyphens | 2,195,476 | 41.90% | 35.46% | 35.12% |
| SuperBPE C · 65% Romanian · digits + hyphens | 2,229,449 | 41.00% | 34.46% | 34.11% |
| SuperBPE C · 70% Romanian · digits + hyphens | 2,224,487 | 41.13% | 34.60% | 34.26% |
| SuperBPE A · 65% Romanian · standard | 2,292,730 | 39.32% | 32.60% | 32.24% |
| SuperBPE A · 70% Romanian · standard | 2,287,170 | 39.47% | 32.76% | 32.41% |
| SuperBPE B · 70% Romanian · standard | 2,294,948 | 39.26% | 32.53% | 32.18% |
| SuperBPE B · 65% Romanian · standard | 2,302,806 | 39.06% | 32.30% | 31.95% |
| SuperBPE C · 65% Romanian · standard | 2,331,305 | 38.30% | 31.46% | 31.10% |
| SuperBPE C · 70% Romanian · standard | 2,326,325 | 38.43% | 31.61% | 31.25% |
| BPE 96k · 65% Romanian · digits + hyphens | 2,491,196 | 34.07% | 26.76% | 26.38% |
| BPE 96k · 70% Romanian · digits + hyphens | 2,491,283 | 34.07% | 26.76% | 26.38% |
| BPE 96k · 65% Romanian · digits | 2,507,091 | 33.65% | 26.29% | 25.91% |
| BPE 96k · 70% Romanian · digits | 2,507,247 | 33.65% | 26.29% | 25.90% |
| BPE 128k · 70% Romanian · standard | 2,547,643 | 32.58% | 25.10% | 24.71% |
| BPE 128k · 47.5% Romanian · standard | 2,568,646 | 32.02% | 24.49% | 24.09% |
| BPE 96k · 65% Romanian · hyphens | 2,589,762 | 31.46% | 23.86% | 23.47% |
| BPE 96k · 70% Romanian · hyphens | 2,589,387 | 31.47% | 23.88% | 23.48% |
| BPE 96k · 65% Romanian · standard | 2,605,443 | 31.05% | 23.40% | 23.00% |
| BPE 96k (released) · 70% Romanian · standard | 2,604,996 | 31.06% | 23.42% | 23.02% |
| BPE 96k · 47.5% Romanian · standard | 2,630,923 | 30.37% | 22.65% | 22.25% |
| BPE 64k · 70% Romanian · standard | 2,701,874 | 28.49% | 20.57% | 20.15% |
| BPE 64k · 47.5% Romanian · standard | 2,736,561 | 27.58% | 19.55% | 19.13% |
| SuperBPE+ X | 2,016,750 | 46.63% | 40.71% | 40.40% |
| SuperBPE+ X learned | 1,998,435 | 47.11% | 41.25% | 40.94% |
| SuperBPE+ X adaptive | 2,007,069 | 46.88% | 40.99% | 40.69% |
| SuperBPE+ X parallel | 2,007,069 | 46.88% | 40.99% | 40.69% |

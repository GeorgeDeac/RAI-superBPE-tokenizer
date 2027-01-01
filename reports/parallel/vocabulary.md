# Equal vocabulary budgets on WMT16

[Full-size comparison](README.md) · [Protocol](../../docs/parallel.md#matching-vocabulary-sizes) · [Counts](sweep.json.gz) · [Intervals](summary.json)

![WMT16 trajectories and marginal savings by allocation](../figures/vocabulary.svg)

Each row keeps the indicated number of non-special vocabulary entries, including the alphabet. The RAI models reserve another 128 controls. We prune the learned vocabulary in order without retraining. The same 1,999 pairs are scored at every size. Use this to compare prefixes of existing fits. A separately trained model at that size may behave differently. The sweep uses the trained prefixes of SuperBPE A, SuperBPE B and SuperBPE C. The [full-size comparison](README.md#how-the-coverage-variants-compare-with-superbpe-b) measures SuperBPE B Reuse, SuperBPE B Unicode and SuperBPE B Unicode + regional separately. All three apply coverage rules after the learned merges of SuperBPE B.

## Common budget of 80,174 entries

| Configuration | RO mean | EN mean | RO vs EN | Stage two entries |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 22.38 | 23.91 | -6.40% [-7.43, -5.34] | 16,302 |
| SuperBPE A · 65% Romanian · digits + hyphens | 22.47 | 22.96 | -2.14% [-3.25, -1.01] | 16,302 |
| SuperBPE B · 70% Romanian · digits + hyphens | 25.55 | 26.06 | -1.93% [-3.14, -0.63] | 302 |
| SuperBPE B · 65% Romanian · digits + hyphens | 25.59 | 25.43 | +0.60% [-0.65, 1.97] | 302 |
| Neurograf 80k · original | 27.33 | 32.30 | -15.40% [-16.51, -14.28] | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 27.42 | 26.88 | +2.02% [0.69, 3.45] | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 27.42 | 26.88 | +2.02% [0.69, 3.45] | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 27.44 | 27.32 | +0.44% [-0.84, 1.85] | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 27.44 | 27.32 | +0.44% [-0.84, 1.85] | 0 |
| BPE 128k · 70% Romanian · standard | 28.11 | 27.71 | +1.42% [0.16, 2.78] | 0 |
| BPE 96k (released) · 70% Romanian · standard | 28.11 | 27.71 | +1.42% [0.16, 2.78] | 0 |
| Amazon Ergo | 43.00 | 27.81 | +54.65% [51.48, 57.88] | 0 |

## Romanian tokens per sentence

The first curves follow the three references and the 65% Romanian family. Neurograf ends at 80,174. Its missing entries are outside its vocabulary. The 128k RAI fit and Ergo extend beyond our grid.

| Entries | RAI 128k | Neurograf | Ergo | 65% parent | SuperBPE A | SuperBPE B | SuperBPE C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,000 | 30.796 | 29.665 | 49.517 | 30.199 | 30.199 | 30.199 | 30.199 |
| 34,007 | 30.566 | 29.480 | 49.077 | 30.000 | 30.000 | 30.000 | 30.000 |
| 36,014 | 30.371 | 29.255 | 48.590 | 29.786 | 29.786 | 29.786 | 29.786 |
| 38,022 | 30.200 | 29.053 | 48.350 | 29.608 | 29.608 | 29.608 | 29.608 |
| 40,029 | 30.030 | 28.904 | 47.987 | 29.450 | 29.450 | 29.450 | 29.450 |
| 42,036 | 29.879 | 28.771 | 47.613 | 29.284 | 29.284 | 29.284 | 29.284 |
| 44,044 | 29.717 | 28.630 | 47.356 | 29.130 | 29.130 | 29.130 | 29.130 |
| 46,051 | 29.565 | 28.525 | 46.930 | 28.983 | 28.983 | 28.983 | 28.983 |
| 48,058 | 29.448 | 28.420 | 46.605 | 28.861 | 28.861 | 28.861 | 28.861 |
| 50,065 | 29.316 | 28.333 | 46.348 | 28.712 | 28.712 | 28.712 | 28.712 |
| 52,072 | 29.191 | 28.242 | 46.082 | 28.594 | 28.594 | 28.594 | 28.594 |
| 54,080 | 29.084 | 28.142 | 45.805 | 28.464 | 28.464 | 28.464 | 28.464 |
| 56,087 | 28.987 | 28.066 | 45.552 | 28.340 | 28.340 | 28.340 | 28.340 |
| 58,094 | 28.891 | 27.980 | 45.285 | 28.263 | 28.263 | 28.263 | 28.263 |
| 60,102 | 28.812 | 27.887 | 44.953 | 28.154 | 28.154 | 28.154 | 28.154 |
| 62,109 | 28.718 | 27.818 | 44.737 | 28.058 | 28.058 | 28.058 | 28.058 |
| 63,872 | 28.646 | 27.760 | 44.487 | 27.975 | 27.975 | 27.975 | 27.975 |
| 64,116 | 28.633 | 27.754 | 44.459 | 27.968 | 26.264 | 27.968 | 27.968 |
| 66,123 | 28.567 | 27.687 | 44.224 | 27.903 | 24.532 | 27.903 | 27.903 |
| 68,130 | 28.482 | 27.629 | 44.056 | 27.822 | 23.971 | 27.822 | 27.822 |
| 70,138 | 28.411 | 27.575 | 43.910 | 27.765 | 23.557 | 27.765 | 27.765 |
| 72,145 | 28.329 | 27.525 | 43.695 | 27.681 | 23.249 | 27.681 | 27.681 |
| 74,152 | 28.269 | 27.468 | 43.507 | 27.618 | 22.988 | 27.618 | 27.618 |
| 76,160 | 28.218 | 27.416 | 43.334 | 27.543 | 22.771 | 27.543 | 27.543 |
| 78,167 | 28.155 | 27.366 | 43.152 | 27.482 | 22.599 | 27.482 | 27.482 |
| 79,872 | 28.115 | 27.332 | 43.034 | 27.436 | 22.486 | 27.436 | 27.436 |
| 80,174 | 28.106 | 27.326 | 43.002 | 27.422 | 22.470 | 25.585 | 27.422 |
| 87,872 | 27.890 | — | 42.395 | 27.233 | 21.997 | 22.776 | 27.233 |
| 90,000 | 27.833 | — | 42.259 | 27.166 | 21.879 | 22.493 | 23.846 |
| 92,000 | 27.793 | — | 42.179 | 27.115 | 21.791 | 22.275 | 23.280 |
| 94,000 | 27.761 | — | 42.104 | 27.073 | 21.712 | 22.104 | 22.858 |
| 95,872 | 27.724 | — | 41.980 | 27.041 | 21.643 | 21.980 | 22.579 |

## Savings against BPE 96k · 65% Romanian · digits + hyphens

Each SuperBPE variant uses the same first-stage split and training mix as the named parent. Savings are relative to its prefix at the same size, with paired 95% intervals. **Tie** means equal totals in that language. Before the first cross-word rule, both encoders use the same vocabulary and tie on every sentence.

| Content entries | Variant | Stage two | RO mean | EN mean | Saved RO | Saved EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 63,872 | SuperBPE A | 0 | 27.975 | 27.398 | Tie | Tie |
| 64,116 | SuperBPE A | 244 | 26.264 | 26.012 | 6.09% [5.87, 6.31] | 5.02% [4.65, 5.38] |
| 66,123 | SuperBPE A | 2,251 | 24.532 | 24.733 | 12.08% [11.73, 12.43] | 9.47% [8.95, 9.97] |
| 68,130 | SuperBPE A | 4,258 | 23.971 | 24.239 | 13.84% [13.49, 14.19] | 11.00% [10.41, 11.57] |
| 70,138 | SuperBPE A | 6,266 | 23.557 | 23.873 | 15.16% [14.77, 15.53] | 12.15% [11.52, 12.78] |
| 72,145 | SuperBPE A | 8,273 | 23.249 | 23.612 | 16.01% [15.60, 16.41] | 12.91% [12.23, 13.58] |
| 74,152 | SuperBPE A | 10,280 | 22.988 | 23.423 | 16.76% [16.32, 17.21] | 13.40% [12.66, 14.12] |
| 76,160 | SuperBPE A | 12,288 | 22.771 | 23.268 | 17.33% [16.86, 17.79] | 13.74% [12.96, 14.50] |
| 78,167 | SuperBPE A | 14,295 | 22.599 | 23.097 | 17.77% [17.30, 18.23] | 14.25% [13.45, 15.02] |
| 79,872 | SuperBPE A | 16,000 | 22.486 | 22.982 | 18.04% [17.56, 18.53] | 14.54% [13.71, 15.35] |
| 80,174 | SuperBPE A | 16,302 | 22.470 | 22.962 | 18.06% [17.58, 18.55] | 14.58% [13.75, 15.39] |
| 87,872 | SuperBPE A | 24,000 | 21.997 | 22.569 | 19.23% [18.69, 19.77] | 15.44% [14.58, 16.28] |
| 90,000 | SuperBPE A | 26,128 | 21.879 | 22.487 | 19.46% [18.92, 20.02] | 15.57% [14.70, 16.42] |
| 92,000 | SuperBPE A | 28,128 | 21.791 | 22.408 | 19.64% [19.09, 20.20] | 15.75% [14.87, 16.62] |
| 94,000 | SuperBPE A | 30,128 | 21.712 | 22.329 | 19.80% [19.26, 20.36] | 15.89% [15.02, 16.74] |
| 95,872 | SuperBPE A | 32,000 | 21.643 | 22.259 | 19.96% [19.43, 20.52] | 16.02% [15.16, 16.88] |
| 63,872 | SuperBPE B | 0 | 27.975 | 27.398 | Tie | Tie |
| 64,116 | SuperBPE B | 0 | 27.968 | 27.386 | Tie | Tie |
| 66,123 | SuperBPE B | 0 | 27.903 | 27.321 | Tie | Tie |
| 68,130 | SuperBPE B | 0 | 27.822 | 27.235 | Tie | Tie |
| 70,138 | SuperBPE B | 0 | 27.765 | 27.176 | Tie | Tie |
| 72,145 | SuperBPE B | 0 | 27.681 | 27.111 | Tie | Tie |
| 74,152 | SuperBPE B | 0 | 27.618 | 27.048 | Tie | Tie |
| 76,160 | SuperBPE B | 0 | 27.543 | 26.974 | Tie | Tie |
| 78,167 | SuperBPE B | 0 | 27.482 | 26.934 | Tie | Tie |
| 79,872 | SuperBPE B | 0 | 27.436 | 26.891 | Tie | Tie |
| 80,174 | SuperBPE B | 302 | 25.585 | 25.432 | 6.70% [6.45, 6.94] | 5.39% [5.01, 5.75] |
| 87,872 | SuperBPE B | 8,000 | 22.776 | 23.150 | 16.37% [15.95, 16.77] | 13.26% [12.63, 13.89] |
| 90,000 | SuperBPE B | 10,128 | 22.493 | 22.952 | 17.20% [16.78, 17.63] | 13.82% [13.17, 14.47] |
| 92,000 | SuperBPE B | 12,128 | 22.275 | 22.794 | 17.85% [17.40, 18.30] | 14.30% [13.63, 14.97] |
| 94,000 | SuperBPE B | 14,128 | 22.104 | 22.619 | 18.35% [17.88, 18.83] | 14.79% [14.13, 15.48] |
| 95,872 | SuperBPE B | 16,000 | 21.980 | 22.501 | 18.72% [18.25, 19.19] | 15.11% [14.42, 15.82] |
| 63,872 | SuperBPE C | 0 | 27.975 | 27.398 | Tie | Tie |
| 64,116 | SuperBPE C | 0 | 27.968 | 27.386 | Tie | Tie |
| 66,123 | SuperBPE C | 0 | 27.903 | 27.321 | Tie | Tie |
| 68,130 | SuperBPE C | 0 | 27.822 | 27.235 | Tie | Tie |
| 70,138 | SuperBPE C | 0 | 27.765 | 27.176 | Tie | Tie |
| 72,145 | SuperBPE C | 0 | 27.681 | 27.111 | Tie | Tie |
| 74,152 | SuperBPE C | 0 | 27.618 | 27.048 | Tie | Tie |
| 76,160 | SuperBPE C | 0 | 27.543 | 26.974 | Tie | Tie |
| 78,167 | SuperBPE C | 0 | 27.482 | 26.934 | Tie | Tie |
| 79,872 | SuperBPE C | 0 | 27.436 | 26.891 | Tie | Tie |
| 80,174 | SuperBPE C | 0 | 27.422 | 26.880 | Tie | Tie |
| 87,872 | SuperBPE C | 0 | 27.233 | 26.689 | Tie | Tie |
| 90,000 | SuperBPE C | 2,128 | 23.846 | 24.062 | 12.22% [11.88, 12.55] | 9.65% [9.14, 10.16] |
| 92,000 | SuperBPE C | 4,128 | 23.280 | 23.573 | 14.14% [13.78, 14.51] | 11.37% [10.79, 11.95] |
| 94,000 | SuperBPE C | 6,128 | 22.858 | 23.208 | 15.57% [15.18, 15.96] | 12.58% [11.98, 13.17] |
| 95,872 | SuperBPE C | 8,000 | 22.579 | 22.957 | 16.50% [16.10, 16.90] | 13.39% [12.75, 14.04] |

## Savings against BPE 96k · 70% Romanian · digits + hyphens

Each SuperBPE variant uses the same first-stage split and training mix as the named parent. Savings are relative to its prefix at the same size, with paired 95% intervals. **Tie** means equal totals in that language. Before the first cross-word rule, both encoders use the same vocabulary and tie on every sentence.

| Content entries | Variant | Stage two | RO mean | EN mean | Saved RO | Saved EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 63,872 | SuperBPE A | 0 | 27.987 | 27.911 | Tie | Tie |
| 64,116 | SuperBPE A | 244 | 26.249 | 26.709 | 6.18% [5.96, 6.41] | 4.28% [3.94, 4.61] |
| 66,123 | SuperBPE A | 2,251 | 24.492 | 25.567 | 12.23% [11.88, 12.58] | 8.13% [7.63, 8.61] |
| 68,130 | SuperBPE A | 4,258 | 23.906 | 25.147 | 14.08% [13.73, 14.44] | 9.43% [8.90, 9.94] |
| 70,138 | SuperBPE A | 6,266 | 23.488 | 24.832 | 15.36% [14.97, 15.75] | 10.27% [9.69, 10.82] |
| 72,145 | SuperBPE A | 8,273 | 23.165 | 24.538 | 16.29% [15.85, 16.73] | 11.03% [10.42, 11.62] |
| 74,152 | SuperBPE A | 10,280 | 22.895 | 24.351 | 17.04% [16.59, 17.50] | 11.51% [10.87, 12.13] |
| 76,160 | SuperBPE A | 12,288 | 22.692 | 24.163 | 17.61% [17.13, 18.08] | 11.98% [11.34, 12.60] |
| 78,167 | SuperBPE A | 14,295 | 22.518 | 24.013 | 18.09% [17.59, 18.58] | 12.30% [11.62, 12.95] |
| 79,872 | SuperBPE A | 16,000 | 22.405 | 23.919 | 18.35% [17.84, 18.86] | 12.45% [11.76, 13.12] |
| 80,174 | SuperBPE A | 16,302 | 22.376 | 23.906 | 18.44% [17.92, 18.96] | 12.48% [11.79, 13.16] |
| 87,872 | SuperBPE A | 24,000 | 21.924 | 23.498 | 19.46% [18.88, 20.05] | 13.28% [12.51, 14.00] |
| 90,000 | SuperBPE A | 26,128 | 21.813 | 23.412 | 19.72% [19.15, 20.29] | 13.35% [12.59, 14.08] |
| 92,000 | SuperBPE A | 28,128 | 21.732 | 23.324 | 19.86% [19.31, 20.44] | 13.49% [12.71, 14.24] |
| 94,000 | SuperBPE A | 30,128 | 21.659 | 23.245 | 20.00% [19.45, 20.58] | 13.57% [12.79, 14.34] |
| 95,872 | SuperBPE A | 32,000 | 21.573 | 23.170 | 20.25% [19.68, 20.83] | 13.74% [12.94, 14.53] |
| 63,872 | SuperBPE B | 0 | 27.987 | 27.911 | Tie | Tie |
| 64,116 | SuperBPE B | 0 | 27.979 | 27.902 | Tie | Tie |
| 66,123 | SuperBPE B | 0 | 27.905 | 27.828 | Tie | Tie |
| 68,130 | SuperBPE B | 0 | 27.822 | 27.765 | Tie | Tie |
| 70,138 | SuperBPE B | 0 | 27.750 | 27.673 | Tie | Tie |
| 72,145 | SuperBPE B | 0 | 27.673 | 27.580 | Tie | Tie |
| 74,152 | SuperBPE B | 0 | 27.598 | 27.517 | Tie | Tie |
| 76,160 | SuperBPE B | 0 | 27.542 | 27.451 | Tie | Tie |
| 78,167 | SuperBPE B | 0 | 27.492 | 27.381 | Tie | Tie |
| 79,872 | SuperBPE B | 0 | 27.442 | 27.321 | Tie | Tie |
| 80,174 | SuperBPE B | 302 | 25.554 | 26.057 | 6.86% [6.61, 7.10] | 4.61% [4.27, 4.96] |
| 87,872 | SuperBPE B | 8,000 | 22.686 | 23.990 | 16.67% [16.25, 17.09] | 11.46% [10.84, 12.05] |
| 90,000 | SuperBPE B | 10,128 | 22.392 | 23.792 | 17.59% [17.15, 18.04] | 11.94% [11.29, 12.57] |
| 92,000 | SuperBPE B | 12,128 | 22.196 | 23.610 | 18.15% [17.70, 18.61] | 12.43% [11.77, 13.08] |
| 94,000 | SuperBPE B | 14,128 | 22.025 | 23.464 | 18.65% [18.20, 19.11] | 12.76% [12.08, 13.42] |
| 95,872 | SuperBPE B | 16,000 | 21.876 | 23.368 | 19.12% [18.66, 19.60] | 13.01% [12.31, 13.69] |
| 63,872 | SuperBPE C | 0 | 27.987 | 27.911 | Tie | Tie |
| 64,116 | SuperBPE C | 0 | 27.979 | 27.902 | Tie | Tie |
| 66,123 | SuperBPE C | 0 | 27.905 | 27.828 | Tie | Tie |
| 68,130 | SuperBPE C | 0 | 27.822 | 27.765 | Tie | Tie |
| 70,138 | SuperBPE C | 0 | 27.750 | 27.673 | Tie | Tie |
| 72,145 | SuperBPE C | 0 | 27.673 | 27.580 | Tie | Tie |
| 74,152 | SuperBPE C | 0 | 27.598 | 27.517 | Tie | Tie |
| 76,160 | SuperBPE C | 0 | 27.542 | 27.451 | Tie | Tie |
| 78,167 | SuperBPE C | 0 | 27.492 | 27.381 | Tie | Tie |
| 79,872 | SuperBPE C | 0 | 27.442 | 27.321 | Tie | Tie |
| 80,174 | SuperBPE C | 0 | 27.436 | 27.316 | Tie | Tie |
| 87,872 | SuperBPE C | 0 | 27.223 | 27.096 | Tie | Tie |
| 90,000 | SuperBPE C | 2,128 | 23.788 | 24.798 | 12.45% [12.09, 12.82] | 8.22% [7.73, 8.70] |
| 92,000 | SuperBPE C | 4,128 | 23.191 | 24.370 | 14.48% [14.12, 14.86] | 9.61% [9.09, 10.13] |
| 94,000 | SuperBPE C | 6,128 | 22.773 | 24.051 | 15.89% [15.50, 16.28] | 10.58% [10.01, 11.15] |
| 95,872 | SuperBPE C | 8,000 | 22.475 | 23.771 | 16.91% [16.50, 17.33] | 11.51% [10.91, 12.09] |

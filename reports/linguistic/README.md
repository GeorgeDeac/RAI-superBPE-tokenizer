# Romanian tokenizer evaluation

[Romanian G2](g2.md) · [Dependency distances](syntax.md) · [Merges and robustness](diagnostics.md) · [Curated gate](gate.md) · [Methods](../../docs/linguistic.md)

**ro70-both-A** produced the shortest sequences on both benchmarks, with 776 tokens for 704 G2 words and 209,878 tokens on Romanian-RRT. **24 of 25** packaged models met the curated gate.

| Evaluation | Configurations | Data |
| --- | ---: | ---: |
| [Romanian G2](g2.md) | 56 | [JSON](g2.json) |
| [Dependency distances](syntax.md) | 56 | [JSON](syntax.json) |
| [Merges and robustness](diagnostics.md) | 25 | [JSON](diagnostics.json) |
| [Curated gate](gate.md) | 25 | [JSON](gate.json) |

## Packaged models

Ordered by G2 token count. Bold type marks the package default when included. Clitics and inflections count tokens overlapping a form in its sentence. The last two columns measure dependency distance and missed arcs in a 64-token window.

| Model | G2 tokens | Tokens/word | Clitics | Inflections | UD tokens | P99 | Missed @64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ro70-both-A` | 776 | 1.1023 | 1.57 | 1.38 | 209,878 | 23 | 42 |
| `quota-both-A` | 779 | 1.1065 | 1.60 | 1.40 | 211,468 | 24 | 40 |
| `ro70-both-B` | 783 | 1.1122 | 1.53 | 1.35 | 211,537 | 24 | 42 |
| `ro70-both-C` | 787 | 1.1179 | 1.47 | 1.31 | 215,661 | 24 | 45 |
| **`quota-both-B`** | 789 | 1.1207 | 1.50 | 1.35 | 212,926 | 24 | 40 |
| `ro70-baseline-A` | 789 | 1.1207 | 1.67 | 1.38 | 213,858 | 24 | 49 |
| `quota-baseline-A` | 792 | 1.1250 | 1.67 | 1.40 | 215,435 | 24 | 47 |
| `quota-both-C` | 794 | 1.1278 | 1.47 | 1.33 | 216,972 | 24 | 49 |
| `ro70-baseline-B` | 798 | 1.1335 | 1.73 | 1.33 | 215,735 | 24 | 50 |
| `quota-baseline-B` | 800 | 1.1364 | 1.73 | 1.35 | 216,973 | 24 | 48 |
| `ro70-baseline-C` | 800 | 1.1364 | 1.73 | 1.31 | 220,013 | 25 | 53 |
| `quota-baseline-C` | 804 | 1.1420 | 1.73 | 1.33 | 221,179 | 25 | 57 |
| `bpe-128k-ro70` | 882 | 1.2528 | 2.17 | 1.29 | 250,869 | 28 | 106 |
| `ro70-both` | 883 | 1.2543 | 1.43 | 1.31 | 249,911 | 28 | 93 |
| `ro70-digits` | 888 | 1.2614 | 2.20 | 1.31 | 252,474 | 28 | 95 |
| `quota-both` | 889 | 1.2628 | 1.43 | 1.31 | 250,429 | 28 | 93 |
| `quota-digits` | 893 | 1.2685 | 2.20 | 1.31 | 252,927 | 28 | 94 |
| `ro70-hyphen` | 895 | 1.2713 | 1.43 | 1.31 | 253,960 | 29 | 112 |
| `bpe-128k-ro48` | 897 | 1.2741 | 2.20 | 1.29 | 253,798 | 29 | 109 |
| `quota-hyphen` | 899 | 1.2770 | 1.43 | 1.31 | 254,418 | 29 | 113 |
| `ro70-baseline` | 900 | 1.2784 | 2.20 | 1.31 | 256,491 | 29 | 115 |
| `quota-baseline` | 903 | 1.2827 | 2.20 | 1.31 | 256,905 | 29 | 115 |
| `bpe-96k-ro48` | 921 | 1.3082 | 2.23 | 1.35 | 260,343 | 29 | 122 |
| `bpe-64k-ro70` | 940 | 1.3352 | 2.27 | 1.40 | 266,183 | 30 | 133 |
| `bpe-64k-ro48` | 959 | 1.3622 | 2.30 | 1.52 | 271,527 | 31 | 138 |

**`quota-both-B`** uses 14.98% fewer UD tokens than `quota-both`. Their clitic means are 1.50 and 1.43 respectively. A shorter sentence can still leave a particular word split across more pieces.

G2 uses a small set of written examples. UD pools three treebank splits to measure token distances. Neither measures model accuracy. A configuration can share the same vocabulary or output as another reference.

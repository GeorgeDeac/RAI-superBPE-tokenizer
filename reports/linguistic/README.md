# Romanian tokenizer evaluation

[Romanian G2](g2.md) · [Dependency distances](syntax.md) · [Merges and robustness](diagnostics.md) · [Curated gate](gate.md) · [Methods](../../docs/linguistic.md) · [Stable IDs](../../docs/model-index.md)

Romanian shares describe the base training mix by character count. SuperBPE A, SuperBPE B and SuperBPE C reserve 32k, 16k and 8k of their 96k entries for second-stage merges. SuperBPE B Reuse changes boundaries using existing IDs. SuperBPE B Unicode adds 512 IDs to the SuperBPE B vocabulary. SuperBPE B Unicode + regional keeps all 96,512 earlier IDs and adds 1,280 Unicode rules and 512 pairs learned separately from six Wikipedia editions, for a total of 98,304. In the tables, bold marks the package default, **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens**, when present.

**SuperBPE A · 70% Romanian · digits + hyphens** produced the shortest sequences on both benchmarks, with 776 tokens for 704 G2 words and 209,878 tokens on Romanian-RRT. **27 of 28** packaged models met the curated gate.

| Evaluation | Configurations | Data |
| --- | ---: | ---: |
| [Romanian G2](g2.md) | 59 | [JSON](g2.json) |
| [Dependency distances](syntax.md) | 59 | [JSON](syntax.json) |
| [Merges and robustness](diagnostics.md) | 28 | [JSON](diagnostics.json) |
| [Curated gate](gate.md) | 28 | [JSON](gate.json) |

## Packaged models

Ordered by G2 token count. Clitics and inflections count tokens overlapping a form in its sentence. The last two columns measure dependency distance and missed arcs in a 64-token window.

| Tokenizer | G2 tokens | Tokens/word | Clitics | Inflections | UD tokens | P99 | Missed @64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 70% Romanian · digits + hyphens | 776 | 1.1023 | 1.57 | 1.38 | 209,878 | 23 | 42 |
| SuperBPE A · 65% Romanian · digits + hyphens | 779 | 1.1065 | 1.60 | 1.40 | 211,468 | 24 | 40 |
| SuperBPE B · 70% Romanian · digits + hyphens | 783 | 1.1122 | 1.53 | 1.35 | 211,537 | 24 | 42 |
| SuperBPE C · 70% Romanian · digits + hyphens | 787 | 1.1179 | 1.47 | 1.31 | 215,661 | 24 | 45 |
| SuperBPE B · 65% Romanian · digits + hyphens | 789 | 1.1207 | 1.50 | 1.35 | 212,926 | 24 | 40 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 789 | 1.1207 | 1.50 | 1.35 | 212,926 | 24 | 40 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 789 | 1.1207 | 1.50 | 1.35 | 212,913 | 24 | 40 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 789 | 1.1207 | 1.50 | 1.35 | 212,885 | 24 | 40 |
| SuperBPE A · 70% Romanian · standard | 789 | 1.1207 | 1.67 | 1.38 | 213,858 | 24 | 49 |
| SuperBPE A · 65% Romanian · standard | 792 | 1.1250 | 1.67 | 1.40 | 215,435 | 24 | 47 |
| SuperBPE C · 65% Romanian · digits + hyphens | 794 | 1.1278 | 1.47 | 1.33 | 216,972 | 24 | 49 |
| SuperBPE B · 70% Romanian · standard | 798 | 1.1335 | 1.73 | 1.33 | 215,735 | 24 | 50 |
| SuperBPE B · 65% Romanian · standard | 800 | 1.1364 | 1.73 | 1.35 | 216,973 | 24 | 48 |
| SuperBPE C · 70% Romanian · standard | 800 | 1.1364 | 1.73 | 1.31 | 220,013 | 25 | 53 |
| SuperBPE C · 65% Romanian · standard | 804 | 1.1420 | 1.73 | 1.33 | 221,179 | 25 | 57 |
| BPE 128k · 70% Romanian · standard | 882 | 1.2528 | 2.17 | 1.29 | 250,869 | 28 | 106 |
| BPE 96k · 70% Romanian · digits + hyphens | 883 | 1.2543 | 1.43 | 1.31 | 249,911 | 28 | 93 |
| BPE 96k · 70% Romanian · digits | 888 | 1.2614 | 2.20 | 1.31 | 252,474 | 28 | 95 |
| BPE 96k · 65% Romanian · digits + hyphens | 889 | 1.2628 | 1.43 | 1.31 | 250,429 | 28 | 93 |
| BPE 96k · 65% Romanian · digits | 893 | 1.2685 | 2.20 | 1.31 | 252,927 | 28 | 94 |
| BPE 96k · 70% Romanian · hyphens | 895 | 1.2713 | 1.43 | 1.31 | 253,960 | 29 | 112 |
| BPE 128k · 47.5% Romanian · standard | 897 | 1.2741 | 2.20 | 1.29 | 253,798 | 29 | 109 |
| BPE 96k · 65% Romanian · hyphens | 899 | 1.2770 | 1.43 | 1.31 | 254,418 | 29 | 113 |
| BPE 96k (released) · 70% Romanian · standard | 900 | 1.2784 | 2.20 | 1.31 | 256,491 | 29 | 115 |
| BPE 96k · 65% Romanian · standard | 903 | 1.2827 | 2.20 | 1.31 | 256,905 | 29 | 115 |
| BPE 96k · 47.5% Romanian · standard | 921 | 1.3082 | 2.23 | 1.35 | 260,343 | 29 | 122 |
| BPE 64k · 70% Romanian · standard | 940 | 1.3352 | 2.27 | 1.40 | 266,183 | 30 | 133 |
| BPE 64k · 47.5% Romanian · standard | 959 | 1.3622 | 2.30 | 1.52 | 271,527 | 31 | 138 |

**SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** uses 14.99% fewer UD tokens than BPE 96k · 65% Romanian · digits + hyphens. Their clitic means are 1.50 and 1.43 respectively. A shorter sentence can still leave a particular word split across more pieces.

G2 uses a small set of written examples. UD pools three treebank splits to measure token distances. Neither measures model accuracy. A configuration can share the same vocabulary or output as another reference.

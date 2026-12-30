# Merges and robustness

[Overview](README.md) · [Romanian G2](g2.md) · [Dependency distances](syntax.md) · [Curated gate](gate.md) · [Methods](../../docs/linguistic.md) · [JSON](diagnostics.json)

## Second-stage savings

Each merge replaces two IDs with one. **Gross savings** compare final IDs to the shorter-vocabulary stage-one encoder. **Across words** counts those savings attributed to final tokens containing letters on both sides of whitespace. The [curated gate](gate.md) compares complete tokenizers.

| Model | Stage one | Final | Gross savings | Across words | Tail types used | Max width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quota-both-A` | 2,633,135 | 2,235,267 | 397,868 | 69.4% | 17,940 / 32,000 | 17 |
| `ro70-both-A` | 2,641,444 | 2,239,366 | 402,078 | 70.0% | 18,736 / 32,000 | 17 |
| **`quota-both-B`** | 2,575,158 | 2,241,911 | 333,247 | 70.1% | 9,803 / 16,000 | 17 |
| `ro70-both-B` | 2,580,545 | 2,242,420 | 338,125 | 70.9% | 10,383 / 16,000 | 17 |
| `quota-both-C` | 2,551,634 | 2,269,227 | 282,407 | 67.9% | 5,256 / 8,000 | 14 |
| `ro70-both-C` | 2,557,638 | 2,271,295 | 286,343 | 68.6% | 5,555 / 8,000 | 14 |
| `quota-baseline-A` | 2,744,359 | 2,332,905 | 411,454 | 68.4% | 17,988 / 32,000 | 17 |
| `ro70-baseline-A` | 2,751,987 | 2,336,254 | 415,733 | 69.0% | 18,788 / 32,000 | 17 |
| `ro70-baseline-B` | 2,693,526 | 2,341,885 | 351,641 | 69.2% | 10,448 / 16,000 | 17 |
| `quota-baseline-B` | 2,688,580 | 2,342,521 | 346,059 | 68.4% | 9,863 / 16,000 | 17 |
| `quota-baseline-C` | 2,665,649 | 2,371,093 | 294,556 | 65.8% | 5,302 / 8,000 | 14 |
| `ro70-baseline-C` | 2,671,425 | 2,373,149 | 298,276 | 66.5% | 5,596 / 8,000 | 14 |

All 37,512 model-document pairs matched both stage-one expansions, from the full BPE parent and from the final SuperBPE IDs. An independent priority queue reproduced 1,152 complete encodings. Width counts stage-one pieces.

### Frequent merges

The five most frequent final stage-two tokens per model. The visible ␠ marks an ordinary space.

| Model | First | Second | Third | Fourth | Fifth |
| --- | ---: | ---: | ---: | ---: | ---: |
| `quota-both-A` | `,␠` 3,799 | `,␠în` 2,853 | `␠din␠` 2,500 | `␠la␠` 2,323 | `␠a␠fost` 2,244 |
| `ro70-both-A` | `,␠` 3,796 | `,␠în` 2,833 | `␠din␠` 2,502 | `␠la␠` 2,302 | `␠a␠fost` 2,149 |
| **`quota-both-B`** | `,␠` 3,912 | `,␠în` 3,097 | `␠din␠` 2,500 | `␠a␠fost` 2,469 | `␠de␠la` 2,421 |
| `ro70-both-B` | `,␠` 3,934 | `,␠în` 3,036 | `␠din␠` 2,507 | `␠a␠fost` 2,450 | `␠de␠la` 2,383 |
| `quota-both-C` | `,␠` 3,939 | `,␠în` 3,595 | `␠a␠fost` 2,876 | `␠de␠la` 2,683 | `␠din␠` 2,517 |
| `ro70-both-C` | `,␠` 3,935 | `,␠în` 3,564 | `␠a␠fost` 2,876 | `␠de␠la` 2,684 | `␠din␠` 2,519 |
| `quota-baseline-A` | `,␠` 3,797 | `,␠în` 2,856 | `␠din␠` 2,500 | `␠la␠` 2,323 | `␠a␠fost` 2,213 |
| `ro70-baseline-A` | `,␠` 3,796 | `,␠în` 2,837 | `␠din␠` 2,502 | `␠la␠` 2,302 | `␠a␠fost` 2,150 |
| `ro70-baseline-B` | `,␠` 3,934 | `,␠în` 3,039 | `␠din␠` 2,507 | `␠a␠fost` 2,450 | `␠de␠la` 2,384 |
| `quota-baseline-B` | `,␠` 3,911 | `,␠în` 3,097 | `␠din␠` 2,505 | `␠a␠fost` 2,479 | `␠de␠la` 2,420 |
| `quota-baseline-C` | `,␠` 3,939 | `,␠în` 3,598 | `␠a␠fost` 2,889 | `␠de␠la` 2,683 | `␠din␠` 2,517 |
| `ro70-baseline-C` | `,␠` 3,935 | `,␠în` 3,590 | `␠a␠fost` 2,876 | `␠de␠la` 2,684 | `␠din␠` 2,519 |

## Prefix stability

Each percentage is the fraction of appends that change at least one previous ID. The prefix has at most 120 characters and the continuation adds 40. Reuse pools unchanged prefix IDs across all five groups. Max is the largest rollback in tokens.

Word (500) · Inside (500) · Sentence (500) · Colon (500) · Newline (500)

| Model | Word | Inside | Sentence | Colon | Newline | Reuse | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bpe-128k-ro48` | 0.0% | 96.6% | 0.0% | 0.0% | 0.0% | 98.97% | 3 |
| `bpe-128k-ro70` | 0.0% | 96.6% | 0.0% | 0.0% | 0.0% | 98.95% | 4 |
| `bpe-64k-ro48` | 0.0% | 94.4% | 0.0% | 0.0% | 0.0% | 99.04% | 4 |
| `bpe-64k-ro70` | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 99.01% | 4 |
| `bpe-96k-ro48` | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.99% | 3 |
| `quota-baseline` | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 99.00% | 4 |
| `quota-baseline-A` | 15.6% | 94.2% | 0.0% | 0.0% | 0.0% | 98.57% | 4 |
| `quota-baseline-B` | 14.2% | 94.8% | 0.0% | 0.0% | 0.0% | 98.59% | 4 |
| `quota-baseline-C` | 11.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.69% | 4 |
| `quota-both` | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.94% | 4 |
| `quota-both-A` | 16.0% | 94.2% | 0.0% | 0.0% | 0.0% | 98.50% | 4 |
| **`quota-both-B`** | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.51% | 4 |
| `quota-both-C` | 11.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.62% | 4 |
| `quota-digits` | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.95% | 4 |
| `quota-hyphen` | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.99% | 4 |
| `ro70-baseline` | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.98% | 4 |
| `ro70-baseline-A` | 16.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.53% | 4 |
| `ro70-baseline-B` | 14.2% | 95.8% | 0.0% | 0.0% | 0.0% | 98.57% | 4 |
| `ro70-baseline-C` | 11.4% | 95.8% | 0.0% | 0.0% | 0.0% | 98.67% | 4 |
| `ro70-both` | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.93% | 4 |
| `ro70-both-A` | 16.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.46% | 4 |
| `ro70-both-B` | 14.4% | 95.8% | 0.0% | 0.0% | 0.0% | 98.49% | 4 |
| `ro70-both-C` | 11.4% | 95.8% | 0.0% | 0.0% | 0.0% | 98.60% | 4 |
| `ro70-digits` | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.93% | 4 |
| `ro70-hyphen` | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.98% | 4 |

## Literal controls and numbers

Every model encoded all 128 control strings as content and decoded 1,000 numeric templates exactly. SuperBPE also preserved the digit groups produced by each stage-one model. These checks test tokenization only. The tokenizer never has to predict or calculate a result.

# Merges and robustness

[Overview](README.md) · [Romanian G2](g2.md) · [Dependency distances](syntax.md) · [Curated gate](gate.md) · [Methods](../../docs/linguistic.md) · [Stable IDs](../../docs/model-index.md) · [JSON](diagnostics.json)

Romanian shares describe the base training mix by character count. SuperBPE A, SuperBPE B and SuperBPE C reserve 32k, 16k and 8k of their 96k entries for second-stage merges. SuperBPE B Reuse changes boundaries using existing IDs. SuperBPE B Unicode adds 512 IDs to the SuperBPE B vocabulary. SuperBPE B Unicode + regional keeps all 96,512 earlier IDs and adds 1,280 Unicode rules and 512 pairs learned separately from six Wikipedia editions, for a total of 98,304. In the tables, bold marks the package default, **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens**, when present.

## Second-stage savings

Each merge replaces two IDs with one. **Gross savings** compare final IDs to the shorter-vocabulary stage-one encoder. **Across words** counts those savings attributed to final tokens containing letters on both sides of whitespace. The [curated gate](gate.md) compares complete tokenizers.

| Tokenizer | Stage one | Final | Gross savings | Across words | Tail types used | Max width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,633,135 | 2,235,267 | 397,868 | 69.4% | 17,940 / 32,000 | 17 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 2,575,158 | 2,236,619 | 338,539 | 69.1% | 10,423 / 18,304 | 17 |
| SuperBPE A · 70% Romanian · digits + hyphens | 2,641,444 | 2,239,366 | 402,078 | 70.0% | 18,736 / 32,000 | 17 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 2,575,158 | 2,240,189 | 334,969 | 69.8% | 9,973 / 16,512 | 17 |
| SuperBPE B · 65% Romanian · digits + hyphens | 2,575,158 | 2,241,911 | 333,247 | 70.1% | 9,803 / 16,000 | 17 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,575,158 | 2,241,911 | 333,247 | 70.1% | 9,803 / 16,000 | 17 |
| SuperBPE B · 70% Romanian · digits + hyphens | 2,580,545 | 2,242,420 | 338,125 | 70.9% | 10,383 / 16,000 | 17 |
| SuperBPE C · 65% Romanian · digits + hyphens | 2,551,634 | 2,269,227 | 282,407 | 67.9% | 5,256 / 8,000 | 14 |
| SuperBPE C · 70% Romanian · digits + hyphens | 2,557,638 | 2,271,295 | 286,343 | 68.6% | 5,555 / 8,000 | 14 |
| SuperBPE A · 65% Romanian · standard | 2,744,359 | 2,332,905 | 411,454 | 68.4% | 17,988 / 32,000 | 17 |
| SuperBPE A · 70% Romanian · standard | 2,751,987 | 2,336,254 | 415,733 | 69.0% | 18,788 / 32,000 | 17 |
| SuperBPE B · 70% Romanian · standard | 2,693,526 | 2,341,885 | 351,641 | 69.2% | 10,448 / 16,000 | 17 |
| SuperBPE B · 65% Romanian · standard | 2,688,580 | 2,342,521 | 346,059 | 68.4% | 9,863 / 16,000 | 17 |
| SuperBPE C · 65% Romanian · standard | 2,665,649 | 2,371,093 | 294,556 | 65.8% | 5,302 / 8,000 | 14 |
| SuperBPE C · 70% Romanian · standard | 2,671,425 | 2,373,149 | 298,276 | 66.5% | 5,596 / 8,000 | 14 |

SuperBPE B Unicode includes 512 additional merge rules. SuperBPE B Reuse moves the boundary between two tokens while keeping both positions, so it adds no tail entries or token savings.

SuperBPE B Unicode + regional adds 1,280 Unicode rules and 512 regional merges to SuperBPE B Unicode. On the same 3,126 documents these save 3,570 more tokens.

All 46,890 model-document pairs matched both stage-one expansions, from the full BPE parent and from the final SuperBPE IDs. An independent priority queue reproduced 1,440 complete encodings. Width counts stage-one pieces.

### Frequent merges

The five most frequent final stage-two tokens per model. The visible ␠ marks an ordinary space.

| Tokenizer | First | Second | Third | Fourth | Fifth |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | `,␠` 3,799 | `,␠în` 2,853 | `␠din␠` 2,500 | `␠la␠` 2,323 | `␠a␠fost` 2,244 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | `,␠` 3,912 | `,␠în` 3,097 | `␠din␠` 2,500 | `␠a␠fost` 2,469 | `␠de␠la` 2,421 |
| SuperBPE A · 70% Romanian · digits + hyphens | `,␠` 3,796 | `,␠în` 2,833 | `␠din␠` 2,502 | `␠la␠` 2,302 | `␠a␠fost` 2,149 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | `,␠` 3,912 | `,␠în` 3,097 | `␠din␠` 2,500 | `␠a␠fost` 2,469 | `␠de␠la` 2,421 |
| SuperBPE B · 65% Romanian · digits + hyphens | `,␠` 3,912 | `,␠în` 3,097 | `␠din␠` 2,500 | `␠a␠fost` 2,469 | `␠de␠la` 2,421 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | `,␠` 3,912 | `,␠în` 3,097 | `␠din␠` 2,500 | `␠a␠fost` 2,469 | `␠de␠la` 2,421 |
| SuperBPE B · 70% Romanian · digits + hyphens | `,␠` 3,934 | `,␠în` 3,036 | `␠din␠` 2,507 | `␠a␠fost` 2,450 | `␠de␠la` 2,383 |
| SuperBPE C · 65% Romanian · digits + hyphens | `,␠` 3,939 | `,␠în` 3,595 | `␠a␠fost` 2,876 | `␠de␠la` 2,683 | `␠din␠` 2,517 |
| SuperBPE C · 70% Romanian · digits + hyphens | `,␠` 3,935 | `,␠în` 3,564 | `␠a␠fost` 2,876 | `␠de␠la` 2,684 | `␠din␠` 2,519 |
| SuperBPE A · 65% Romanian · standard | `,␠` 3,797 | `,␠în` 2,856 | `␠din␠` 2,500 | `␠la␠` 2,323 | `␠a␠fost` 2,213 |
| SuperBPE A · 70% Romanian · standard | `,␠` 3,796 | `,␠în` 2,837 | `␠din␠` 2,502 | `␠la␠` 2,302 | `␠a␠fost` 2,150 |
| SuperBPE B · 70% Romanian · standard | `,␠` 3,934 | `,␠în` 3,039 | `␠din␠` 2,507 | `␠a␠fost` 2,450 | `␠de␠la` 2,384 |
| SuperBPE B · 65% Romanian · standard | `,␠` 3,911 | `,␠în` 3,097 | `␠din␠` 2,505 | `␠a␠fost` 2,479 | `␠de␠la` 2,420 |
| SuperBPE C · 65% Romanian · standard | `,␠` 3,939 | `,␠în` 3,598 | `␠a␠fost` 2,889 | `␠de␠la` 2,683 | `␠din␠` 2,517 |
| SuperBPE C · 70% Romanian · standard | `,␠` 3,935 | `,␠în` 3,590 | `␠a␠fost` 2,876 | `␠de␠la` 2,684 | `␠din␠` 2,519 |

## Prefix stability

Each percentage is the fraction of appends that change at least one previous ID. The prefix has at most 120 characters and the continuation adds 40. Prefix reuse pools unchanged prefix IDs across all five groups. Max is the largest rollback in tokens.

Word (500) · Inside (500) · Sentence (500) · Colon (500) · Newline (500)

| Tokenizer | Word | Inside | Sentence | Colon | Newline | Prefix reuse | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BPE 128k · 47.5% Romanian · standard | 0.0% | 96.6% | 0.0% | 0.0% | 0.0% | 98.97% | 3 |
| BPE 128k · 70% Romanian · standard | 0.0% | 96.6% | 0.0% | 0.0% | 0.0% | 98.95% | 4 |
| BPE 64k · 47.5% Romanian · standard | 0.0% | 94.4% | 0.0% | 0.0% | 0.0% | 99.04% | 4 |
| BPE 64k · 70% Romanian · standard | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 99.01% | 4 |
| BPE 96k · 47.5% Romanian · standard | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.99% | 3 |
| BPE 96k · 65% Romanian · standard | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 99.00% | 4 |
| SuperBPE A · 65% Romanian · standard | 15.6% | 94.2% | 0.0% | 0.0% | 0.0% | 98.57% | 4 |
| SuperBPE B · 65% Romanian · standard | 14.2% | 94.8% | 0.0% | 0.0% | 0.0% | 98.59% | 4 |
| SuperBPE C · 65% Romanian · standard | 11.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.69% | 4 |
| BPE 96k · 65% Romanian · digits + hyphens | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.94% | 4 |
| SuperBPE A · 65% Romanian · digits + hyphens | 16.0% | 94.2% | 0.0% | 0.0% | 0.0% | 98.50% | 4 |
| SuperBPE B · 65% Romanian · digits + hyphens | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.51% | 4 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.51% | 4 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.50% | 4 |
| **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.50% | 4 |
| SuperBPE C · 65% Romanian · digits + hyphens | 11.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.62% | 4 |
| BPE 96k · 65% Romanian · digits | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.95% | 4 |
| BPE 96k · 65% Romanian · hyphens | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.99% | 4 |
| BPE 96k (released) · 70% Romanian · standard | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.98% | 4 |
| SuperBPE A · 70% Romanian · standard | 16.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.53% | 4 |
| SuperBPE B · 70% Romanian · standard | 14.2% | 95.8% | 0.0% | 0.0% | 0.0% | 98.57% | 4 |
| SuperBPE C · 70% Romanian · standard | 11.4% | 95.8% | 0.0% | 0.0% | 0.0% | 98.67% | 4 |
| BPE 96k · 70% Romanian · digits + hyphens | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.93% | 4 |
| SuperBPE A · 70% Romanian · digits + hyphens | 16.0% | 95.2% | 0.0% | 0.0% | 0.0% | 98.46% | 4 |
| SuperBPE B · 70% Romanian · digits + hyphens | 14.4% | 95.8% | 0.0% | 0.0% | 0.0% | 98.49% | 4 |
| SuperBPE C · 70% Romanian · digits + hyphens | 11.4% | 95.8% | 0.0% | 0.0% | 0.0% | 98.60% | 4 |
| BPE 96k · 70% Romanian · digits | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.93% | 4 |
| BPE 96k · 70% Romanian · hyphens | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 98.98% | 4 |

The left side of the [29-tokenizer comparison](../leaderboards/context.md#prefix-reuse-on-public-text) uses the same 2,500 appends. The right side covers a separate test of 450 Romanian rewrites. Prefill counts the new IDs after the matching prefix.

![Rollback and prefill on appends and rewrites](../leaderboards/context-cache.svg)

## Literal controls and numbers

Every model encoded all 128 control strings as content and decoded 1,000 numeric templates exactly. SuperBPE also preserved the digit groups produced by each stage-one model. These checks test tokenization only. The tokenizer never has to predict or calculate a result.

The [three-digit comparison](../leaderboards/numbers.md) tests each string from `000` through `999` in isolation. It counts how many fit in one token across 68 tokenizers.

![Isolated numbers that fit in a single token and total tokens used](../leaderboards/numbers.svg)

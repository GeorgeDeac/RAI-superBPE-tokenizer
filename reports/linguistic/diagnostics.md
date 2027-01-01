# Merges and robustness

[Overview](README.md) · [Romanian G2](g2.md) · [Dependency distances](syntax.md) · [Curated gate](gate.md) · [Methods](../../docs/linguistic.md) · [Stable IDs](../../docs/model-index.md) · [Flat JSON](diagnostics.json) · [X coverage](../structured/coverage.json) · [X packing and gate](x.json)

Romanian shares refer to the tokenizer training mix by character count. SuperBPE A, B and C reserve 32k, 16k and 8k of their 96k entries for second-stage merges. B Reuse changes boundaries using existing IDs. B Unicode adds 512 IDs to B’s vocabulary. In the tables, bold marks the package default, **SuperBPE B Unicode · 65% Romanian · digits + hyphens**, when present.

One position holds one flat ID or a structured X tuple (base, ending, shape, mark). The four X rows follow the flat rows and use SuperBPE B Unicode as their base. X parallel and X adaptive use the same encoding and tie on all input measurements. Position counts measure sequence length only.

## Second-stage savings

For flat SuperBPE, each merge replaces two IDs with one. **Gross savings** compare final IDs to the shorter-vocabulary stage-one encoder. **Across words** counts those savings attributed to final tokens containing letters on both sides of whitespace. The [curated gate](gate.md) compares complete tokenizers.

| Tokenizer | Stage one | Final | Gross savings | Across words | Tail types used | Max width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,633,135 | 2,235,267 | 397,868 | 69.4% | 17,940 / 32,000 | 17 |
| SuperBPE A · 70% Romanian · digits + hyphens | 2,641,444 | 2,239,366 | 402,078 | 70.0% | 18,736 / 32,000 | 17 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,575,158 | 2,240,189 | 334,969 | 69.8% | 9,973 / 16,512 | 17 |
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

The Unicode count includes 512 additional merge rules. Reuse moves the boundary between two tokens while keeping both positions, so it adds no tail entries or token savings.

All 43,764 model-document pairs matched both stage-one expansions, from the full BPE parent and from the final SuperBPE IDs. An independent priority queue reproduced 1,344 complete encodings. Width counts stage-one pieces.

### Frequent merges

The five most frequent final stage-two tokens per model. The visible ␠ marks an ordinary space.

| Tokenizer | First | Second | Third | Fourth | Fifth |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | `,␠` 3,799 | `,␠în` 2,853 | `␠din␠` 2,500 | `␠la␠` 2,323 | `␠a␠fost` 2,244 |
| SuperBPE A · 70% Romanian · digits + hyphens | `,␠` 3,796 | `,␠în` 2,833 | `␠din␠` 2,502 | `␠la␠` 2,302 | `␠a␠fost` 2,149 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | `,␠` 3,912 | `,␠în` 3,097 | `␠din␠` 2,500 | `␠a␠fost` 2,469 | `␠de␠la` 2,421 |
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

## Structured X packing

X starts from the 2,240,189 final IDs of **SuperBPE B Unicode · 65% Romanian · digits + hyphens** on the same documents. It packs whole spans into tuples, so there is no additional ranked merge table. Each packed position covers at least two B IDs. The table counts these positions, their distinct tuple types and their maximum width in B IDs. Modified positions include all tuples with a nonzero modifier, even those covering just one B ID.

| Tokenizer | B IDs | Positions | Positions saved | Packed | Types | Max width | Modified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X | 2,240,189 | 2,056,297 | 183,892 | 170,071 | 49,934 | 7 | 346,388 |
| SuperBPE+ X learned | 2,240,189 | 2,037,968 | 202,221 | 185,934 | 56,744 | 7 | 484,561 |
| SuperBPE+ X adaptive | 2,240,189 | 2,046,606 | 193,583 | 177,296 | 53,957 | 7 | 177,296 |
| SuperBPE+ X parallel | 2,240,189 | 2,046,606 | 193,583 | 177,296 | 53,957 | 7 | 177,296 |

### Frequent packed spans

The five most frequent tuples covering multiple B IDs, shown as decoded text and occurrence count.

| Tokenizer | First | Second | Third | Fourth | Fifth |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X | `1.` 3,830 | `2.` 3,408 | `3.` 2,799 | `4.` 2,139 | `Art.` 1,720 |
| SuperBPE+ X learned | `1.` 3,830 | `2.` 3,408 | `3.` 2,799 | `4.` 2,139 | `Art.` 1,720 |
| SuperBPE+ X adaptive | `1.` 3,830 | `2.` 3,408 | `3.` 2,799 | `4.` 2,139 | `Art.` 1,720 |
| SuperBPE+ X parallel | `1.` 3,830 | `2.` 3,408 | `3.` 2,799 | `4.` 2,139 | `Art.` 1,720 |

## Prefix stability

Each boundary column gives the fraction of appends that change at least one previous position. The prefix has at most 120 characters and the continuation adds 40. Reuse pools unchanged positions across all five groups. Max is the largest rollback in positions.

For X, a change to any tuple field ends the reusable prefix at that position.

Word (500) · Inside (500) · Sentence (500) · Colon (500) · Newline (500)

| Tokenizer | Word | Inside | Sentence | Colon | Newline | Reuse | Max |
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
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% | 98.50% | 4 |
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
| SuperBPE+ X | 14.4% | 97.0% | 0.0% | 0.0% | 0.0% | 98.29% | 4 |
| SuperBPE+ X learned | 14.4% | 97.0% | 0.0% | 0.0% | 0.0% | 98.30% | 4 |
| SuperBPE+ X adaptive | 14.4% | 96.0% | 0.0% | 0.0% | 0.0% | 98.32% | 4 |
| SuperBPE+ X parallel | 14.4% | 96.0% | 0.0% | 0.0% | 0.0% | 98.32% | 4 |

## Literal controls and numbers

Every packaged model encoded all 128 control strings as content and decoded 1,000 numeric templates exactly. Flat SuperBPE also preserved the digit groups produced by each stage-one model. These checks test tokenization only. The tokenizer never has to predict or calculate a result.

X control checks examine the base ID. Each string from 000 to 999 fits in one position for all four X configurations. The table compares digit groups against stage one for flat SuperBPE and against B for X. A dash means there is no second stage to check.

| Tokenizer | Literal controls | Templates | Template positions | Group changes | Round-trip errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| BPE 128k · 47.5% Romanian · standard | 128 | 1,000 | 24,951 | — | 0 |
| BPE 128k · 70% Romanian · standard | 128 | 1,000 | 24,951 | — | 0 |
| BPE 64k · 47.5% Romanian · standard | 128 | 1,000 | 24,951 | — | 0 |
| BPE 64k · 70% Romanian · standard | 128 | 1,000 | 24,951 | — | 0 |
| BPE 96k · 47.5% Romanian · standard | 128 | 1,000 | 24,951 | — | 0 |
| BPE 96k · 65% Romanian · standard | 128 | 1,000 | 24,951 | — | 0 |
| SuperBPE A · 65% Romanian · standard | 128 | 1,000 | 23,451 | 0 | 0 |
| SuperBPE B · 65% Romanian · standard | 128 | 1,000 | 23,451 | 0 | 0 |
| SuperBPE C · 65% Romanian · standard | 128 | 1,000 | 23,451 | 0 | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 128 | 1,000 | 12,996 | — | 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 128 | 1,000 | 12,468 | 0 | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 128 | 1,000 | 11,496 | 0 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 128 | 1,000 | 11,496 | 0 | 0 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 128 | 1,000 | 11,496 | 0 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 128 | 1,000 | 11,496 | 0 | 0 |
| BPE 96k · 65% Romanian · digits | 128 | 1,000 | 12,996 | — | 0 |
| BPE 96k · 65% Romanian · hyphens | 128 | 1,000 | 24,951 | — | 0 |
| BPE 96k (released) · 70% Romanian · standard | 128 | 1,000 | 24,951 | — | 0 |
| SuperBPE A · 70% Romanian · standard | 128 | 1,000 | 22,951 | 0 | 0 |
| SuperBPE B · 70% Romanian · standard | 128 | 1,000 | 23,451 | 0 | 0 |
| SuperBPE C · 70% Romanian · standard | 128 | 1,000 | 23,451 | 0 | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 128 | 1,000 | 13,006 | — | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 128 | 1,000 | 13,421 | 0 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 128 | 1,000 | 12,371 | 0 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 128 | 1,000 | 11,753 | 0 | 0 |
| BPE 96k · 70% Romanian · digits | 128 | 1,000 | 12,998 | — | 0 |
| BPE 96k · 70% Romanian · hyphens | 128 | 1,000 | 24,951 | — | 0 |
| SuperBPE+ X | 128 | 1,000 | 9,996 | 0 | 0 |
| SuperBPE+ X learned | 128 | 1,000 | 9,996 | 0 | 0 |
| SuperBPE+ X adaptive | 128 | 1,000 | 9,996 | 0 | 0 |
| SuperBPE+ X parallel | 128 | 1,000 | 9,996 | 0 | 0 |

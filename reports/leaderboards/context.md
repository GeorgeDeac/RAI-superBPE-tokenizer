# Romanian prompts and prefix reuse

[Per-input counts](context-counts.json.gz) · [Totals and intervals](context.json) · [Original prompt study](../efficiency/README.md) · [Merge audit](../sensitivity/merges.md) · [Append probes](../linguistic/diagnostics.md)

**SuperBPE A · 70% Romanian · digits + hyphens** used the fewest IDs on the longest prompts (241,264). The default, **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens**, used 242,465 IDs, saving 15.13% against RAI BPE 96k (released) and 30.12% against Neurograf 80k · original, the shortest external tokenizer with exact reconstruction on all four widths.

Compared with SuperBPE B Unicode, the regional rules saved 184 IDs across the 72 longest prompts and 85 prefill IDs across the 2,500 public appends. Both tokenizers rolled back on 546 appends.

The default rolled back previous IDs on **546 of 2,500 appends** versus 479 for RAI BPE 96k (released). It still required fewer new IDs after reuse (23,430 versus 27,159). Most of its rollbacks came from appending inside words (474 of 546).

All tokenizers received identical visible strings with Romanian normalization (NFC and cedilla repair). Each retained its own tokenizer processing. We encoded content without added controls and decoded with special IDs visible. These comparisons measure IDs only. They do not measure model quality, latency, native streaming support or the cost of a particular cache implementation.

**† Decode audit.** Salamandra 2B dropped one leading space on 184 of 288 long prompts. Salamandra 2B dropped one leading space on 334 of 5,000 public prefix or full strings. Romanian normalization did not restore the missing spaces. We counted 0 unknown IDs overall. All primary rows retain all observations. The exact-only columns use common subsets across all tokenizers.

## Four views of each document

![Mean prompt lengths and paired savings at the longest width](context.svg)

We reused the 72 Rai-150M-Base documents, 24 each from Wikipedia, books and legal text. The four nested windows end immediately before the same continuation within each document. Headings give the released RAI BPE width before decoding. Re-encoding the isolated text can change even that tokenizer’s count. Means divide by 72. No target, chat template or padding enters the comparison.

Rows follow the 3,968-ID window totals. **Fit** counts prompts that need at most 4,096 positions, with no output reserve. This common budget is illustrative. **Default saving** is `100 × (1 − default total / row total)` at 3,968. Brackets give paired 95% percentile intervals from 10,000 document draws within domains (seed 42), shared across widths and tokenizers. **Exact mean** uses the 25 longest-width strings reproduced exactly by everyone.

| Tokenizer | 256 | 1,024 | 2,048 | 3,968 | Fit / 72 | Default saving (%) | Exact mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 217.10 | 867.06 | 1,738.24 | 3,350.89 | 72 | -0.50 [-1.00, +0.06] | 3,342.96 |
| SuperBPE A · 65% Romanian · digits + hyphens | 216.78 | 867.38 | 1,739.72 | 3,354.01 | 72 | -0.40 [-0.72, -0.10] | 3,343.16 |
| SuperBPE B · 70% Romanian · digits + hyphens | 217.46 | 869.40 | 1,743.42 | 3,362.69 | 72 | -0.14 [-0.47, +0.22] | 3,357.96 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 217.39 | 870.62 | 1,745.50 | 3,367.57 | 72 | Reference | 3,355.68 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 217.65 | 871.54 | 1,747.29 | 3,370.12 | 72 | +0.08 [+0.03, +0.13] | 3,359.68 |
| SuperBPE B · 65% Romanian · digits + hyphens | 217.81 | 872.08 | 1,748.57 | 3,371.51 | 72 | +0.12 [+0.04, +0.22] | 3,360.32 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 217.81 | 872.08 | 1,748.57 | 3,371.51 | 72 | +0.12 [+0.04, +0.22] | 3,360.32 |
| SuperBPE C · 70% Romanian · digits + hyphens | 219.94 | 880.43 | 1,763.96 | 3,405.71 | 72 | +1.12 [+0.64, +1.57] | 3,400.56 |
| SuperBPE C · 65% Romanian · digits + hyphens | 220.31 | 882.61 | 1,768.90 | 3,415.22 | 72 | +1.40 [+1.09, +1.68] | 3,404.92 |
| SuperBPE A · 70% Romanian · standard | 224.04 | 894.44 | 1,790.99 | 3,448.40 | 72 | +2.34 [+1.42, +3.41] | 3,507.72 |
| SuperBPE A · 65% Romanian · standard | 223.94 | 895.17 | 1,793.21 | 3,452.08 | 71 | +2.45 [+1.62, +3.39] | 3,508.72 |
| SuperBPE B · 70% Romanian · standard | 224.78 | 898.24 | 1,798.76 | 3,464.04 | 72 | +2.78 [+1.94, +3.75] | 3,526.76 |
| SuperBPE B · 65% Romanian · standard | 225.12 | 900.90 | 1,804.12 | 3,473.88 | 72 | +3.06 [+2.31, +3.93] | 3,528.76 |
| SuperBPE C · 70% Romanian · standard | 227.44 | 910.24 | 1,821.22 | 3,511.39 | 72 | +4.10 [+3.26, +5.00] | 3,572.44 |
| SuperBPE C · 65% Romanian · standard | 227.90 | 912.56 | 1,826.29 | 3,521.08 | 72 | +4.36 [+3.63, +5.16] | 3,577.20 |
| BPE 96k · 65% Romanian · digits + hyphens | 246.26 | 987.97 | 1,979.46 | 3,837.60 | 72 | +12.25 [+11.01, +13.45] | 3,774.36 |
| BPE 128k · 70% Romanian · standard | 250.39 | 1,001.99 | 2,003.85 | 3,883.60 | 72 | +13.29 [+11.97, +14.60] | 3,878.64 |
| RAI BPE 96k (released) | 255.96 | 1,023.96 | 2,047.96 | 3,967.96 | 72 | +15.13 [+13.86, +16.37] | 3,968.00 |
| Salamandra 2B † | 295.46 | 1,185.29 | 2,379.17 | 4,629.47 | 7 | +27.26 [+25.56, +28.85] | 4,591.60 |
| Neurograf 80k · original | 314.10 | 1,264.00 | 2,506.11 | 4,818.76 | 53 | +30.12 [+20.99, +38.23] | 4,251.56 |
| RoGemma 2 9B · OpenLLM-Ro | 331.47 | 1,329.03 | 2,667.00 | 5,208.06 | 6 | +35.34 [+32.91, +37.54] | 5,108.72 |
| OpenAI o200k_base | 329.88 | 1,326.26 | 2,667.18 | 5,225.94 | 6 | +35.56 [+33.05, +37.85] | 5,026.68 |
| RAI Lab 300M · released BPE 32,768 | 338.43 | 1,366.94 | 2,714.68 | 5,232.78 | 9 | +35.64 [+28.48, +42.25] | 4,629.52 |
| Gemma 4 31B IT | 336.64 | 1,351.24 | 2,710.67 | 5,298.10 | 5 | +36.44 [+34.04, +38.63] | 5,179.04 |
| EuroLLM 9B | 339.42 | 1,358.67 | 2,722.75 | 5,308.39 | 1 | +36.56 [+34.48, +38.50] | 5,236.52 |
| Mistral Nemo · Tekken | 342.72 | 1,376.75 | 2,762.79 | 5,405.67 | 3 | +37.70 [+35.41, +39.80] | 5,278.24 |
| DeepSeek V4.1 Flash | 370.31 | 1,488.42 | 2,988.03 | 5,864.54 | 6 | +42.58 [+39.83, +45.05] | 5,618.84 |
| Llama 3 8B | 376.17 | 1,510.36 | 3,032.17 | 5,953.03 | 3 | +43.43 [+40.85, +45.76] | 5,706.76 |
| Qwen 3 8B | 384.51 | 1,542.89 | 3,094.88 | 6,066.32 | 2 | +44.49 [+42.05, +46.67] | 5,879.80 |

## Prefix reuse on public text

![Rollback frequency and prefill after appends and rewrites](context-cache.svg)

For every update we independently encode both strings. If their longest common ID prefix has length `k`, a causal cache can reuse those first `k` positions. **Removed** is the old length minus `k`. **Prefill** is the new length minus `k`. A later matching suffix cannot be reused under this rule. Both means include zeros. **Rollback** counts updates removing any old ID. **Prefix reuse** divides total reused IDs by total old IDs. The 95th percentile uses the higher order statistic across all updates.

Each public prefix contains up to 120 characters. We appended 40 characters at five kinds of cuts, 500 per group. Documents can recur across groups, so these results are descriptive. Rows follow mean prefill. **Exact prefill** restricts the mean to the 2,333 updates where every tokenizer reproduced both strings.

| Tokenizer | Rollback | Removed | p95 / max | Reused / old IDs | Prefix reuse | Prefill | Exact prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 21.84% | 0.273 | 2 / 4 | 44,775 / 45,457 | 98.50% | 9.372 | 9.385 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 21.84% | 0.272 | 2 / 4 | 44,867 / 45,548 | 98.50% | 9.406 | 9.417 |
| SuperBPE A · 70% Romanian · digits + hyphens | 22.24% | 0.282 | 2 / 4 | 44,998 / 45,703 | 98.46% | 9.410 | 9.417 |
| SuperBPE B · 70% Romanian · digits + hyphens | 22.04% | 0.275 | 2 / 4 | 44,893 / 45,580 | 98.49% | 9.412 | 9.422 |
| SuperBPE B · 65% Romanian · digits + hyphens | 21.84% | 0.272 | 2 / 4 | 44,920 / 45,601 | 98.51% | 9.421 | 9.432 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 21.84% | 0.272 | 2 / 4 | 44,920 / 45,601 | 98.51% | 9.421 | 9.432 |
| SuperBPE A · 65% Romanian · digits + hyphens | 22.04% | 0.276 | 2 / 4 | 45,092 / 45,781 | 98.50% | 9.441 | 9.446 |
| SuperBPE C · 70% Romanian · digits + hyphens | 21.44% | 0.258 | 1 / 4 | 45,473 / 46,118 | 98.60% | 9.531 | 9.547 |
| SuperBPE C · 65% Romanian · digits + hyphens | 21.24% | 0.255 | 1 / 4 | 45,414 / 46,051 | 98.62% | 9.532 | 9.547 |
| SuperBPE A · 70% Romanian · standard | 22.24% | 0.282 | 2 / 4 | 47,416 / 48,122 | 98.53% | 9.819 | 9.832 |
| SuperBPE B · 70% Romanian · standard | 22.00% | 0.274 | 2 / 4 | 47,381 / 48,066 | 98.57% | 9.829 | 9.844 |
| SuperBPE B · 65% Romanian · standard | 21.80% | 0.272 | 2 / 4 | 47,426 / 48,105 | 98.59% | 9.843 | 9.862 |
| SuperBPE A · 65% Romanian · standard | 21.96% | 0.276 | 2 / 4 | 47,491 / 48,180 | 98.57% | 9.844 | 9.856 |
| SuperBPE C · 65% Romanian · standard | 21.24% | 0.255 | 1 / 4 | 47,939 / 48,576 | 98.69% | 9.959 | 9.981 |
| SuperBPE C · 70% Romanian · standard | 21.44% | 0.258 | 1 / 4 | 47,976 / 48,622 | 98.67% | 9.962 | 9.985 |
| BPE 96k · 65% Romanian · digits + hyphens | 19.04% | 0.216 | 1 / 4 | 50,412 / 50,952 | 98.94% | 10.368 | 10.375 |
| BPE 128k · 70% Romanian · standard | 19.32% | 0.220 | 1 / 4 | 51,923 / 52,472 | 98.95% | 10.593 | 10.608 |
| RAI BPE 96k (released) | 19.16% | 0.219 | 1 / 4 | 53,237 / 53,784 | 98.98% | 10.864 | 10.880 |
| Neurograf 80k · original | 19.12% | 0.220 | 1 / 3 | 53,022 / 53,571 | 98.98% | 10.865 | 10.835 |
| RAI Lab 300M · released BPE 32,768 | 18.80% | 0.219 | 1 / 3 | 54,289 / 54,836 | 99.00% | 11.121 | 11.051 |
| Salamandra 2B † | 19.16% | 0.206 | 1 / 3 | 58,623 / 59,138 | 99.13% | 11.976 | 11.970 |
| RoGemma 2 9B · OpenLLM-Ro | 18.68% | 0.202 | 1 / 2 | 63,149 / 63,654 | 99.21% | 12.800 | 12.814 |
| OpenAI o200k_base | 17.88% | 0.193 | 1 / 2 | 62,545 / 63,027 | 99.24% | 12.849 | 12.845 |
| EuroLLM 9B | 18.56% | 0.201 | 1 / 3 | 64,758 / 65,260 | 99.23% | 13.179 | 13.169 |
| Gemma 4 31B IT | 18.44% | 0.196 | 1 / 2 | 64,661 / 65,152 | 99.25% | 13.194 | 13.193 |
| Mistral Nemo · Tekken | 18.28% | 0.198 | 1 / 3 | 65,316 / 65,812 | 99.25% | 13.325 | 13.312 |
| DeepSeek V4.1 Flash | 16.92% | 0.184 | 1 / 2 | 68,214 / 68,674 | 99.33% | 14.028 | 14.013 |
| Llama 3 8B | 16.72% | 0.182 | 1 / 2 | 69,883 / 70,338 | 99.35% | 14.378 | 14.371 |
| Qwen 3 8B | 16.68% | 0.182 | 1 / 2 | 72,704 / 73,159 | 99.38% | 14.901 | 14.894 |

### Rollback rate by cut

Word cuts precede a space and a letter. Inside cuts fall between letters. Sentence and colon cuts precede a space and a letter after the corresponding punctuation. Newline cuts precede a letter.

| Tokenizer | Word | Inside | Sentence | Colon | Newline |
|---|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE A · 70% Romanian · digits + hyphens | 16.0% | 95.2% | 0.0% | 0.0% | 0.0% |
| SuperBPE B · 70% Romanian · digits + hyphens | 14.4% | 95.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE B · 65% Romanian · digits + hyphens | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 14.4% | 94.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE A · 65% Romanian · digits + hyphens | 16.0% | 94.2% | 0.0% | 0.0% | 0.0% |
| SuperBPE C · 70% Romanian · digits + hyphens | 11.4% | 95.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE C · 65% Romanian · digits + hyphens | 11.4% | 94.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE A · 70% Romanian · standard | 16.0% | 95.2% | 0.0% | 0.0% | 0.0% |
| SuperBPE B · 70% Romanian · standard | 14.2% | 95.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE B · 65% Romanian · standard | 14.2% | 94.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE A · 65% Romanian · standard | 15.6% | 94.2% | 0.0% | 0.0% | 0.0% |
| SuperBPE C · 65% Romanian · standard | 11.4% | 94.8% | 0.0% | 0.0% | 0.0% |
| SuperBPE C · 70% Romanian · standard | 11.4% | 95.8% | 0.0% | 0.0% | 0.0% |
| BPE 96k · 65% Romanian · digits + hyphens | 0.0% | 95.2% | 0.0% | 0.0% | 0.0% |
| BPE 128k · 70% Romanian · standard | 0.0% | 96.6% | 0.0% | 0.0% | 0.0% |
| RAI BPE 96k (released) | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% |
| Neurograf 80k · original | 0.0% | 95.6% | 0.0% | 0.0% | 0.0% |
| RAI Lab 300M · released BPE 32,768 | 0.0% | 94.0% | 0.0% | 0.0% | 0.0% |
| Salamandra 2B † | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% |
| RoGemma 2 9B · OpenLLM-Ro | 0.0% | 93.4% | 0.0% | 0.0% | 0.0% |
| OpenAI o200k_base | 0.0% | 89.4% | 0.0% | 0.0% | 0.0% |
| EuroLLM 9B | 0.0% | 92.8% | 0.0% | 0.0% | 0.0% |
| Gemma 4 31B IT | 0.0% | 92.2% | 0.0% | 0.0% | 0.0% |
| Mistral Nemo · Tekken | 0.0% | 91.4% | 0.0% | 0.0% | 0.0% |
| DeepSeek V4.1 Flash | 0.0% | 84.6% | 0.0% | 0.0% | 0.0% |
| Llama 3 8B | 0.0% | 83.6% | 0.0% | 0.0% | 0.0% |
| Qwen 3 8B | 0.0% | 83.4% | 0.0% | 0.0% | 0.0% |

## Replacing completed prompts

Rewriting changed how the default encoded **86 intact words** compared with 20 for RAI BPE 96k (released). The default required 4,344 new IDs across all replacements, 551 fewer than the released tokenizer.

The [450 synthetic equivalent pairs](../../data/romanian_pairs/README.md) include 45 identical pairs after normalization. We replace the standard prompt with the variant. Each row gives the total number of changed boundaries, affected intact words and shared prefix bytes outside the reusable ID prefix, followed by cache metrics. Removed IDs and prefill are means across all 450 replacements.

We aligned characters by minimum edit distance using the original merge audit’s tie rules and verified the byte pieces against both inputs. **Flips** count changes in whether an ID ends at each of 21,864 internal UTF-8 byte gaps whose two neighbors stay adjacent and equal. This includes gaps within split characters. **Words** count intact word spans touched by any old token whose aligned span and ID fail to survive together. The original probes treat hyphenated letter runs and numbers with decimal separators as single words. A token crossing into edited text can affect a whole word without flipping a boundary inside it.

| Tokenizer | Flips | Words / 3,740 | Bytes back | Removed | Prefix reuse | Prefill |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 135 | 111 | 645 | 9.022 | 26.58% | 9.424 |
| SuperBPE A · 65% Romanian · digits + hyphens | 134 | 116 | 640 | 9.036 | 26.79% | 9.429 |
| SuperBPE B · 70% Romanian · digits + hyphens | 102 | 89 | 626 | 9.236 | 26.57% | 9.562 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 102 | 86 | 620 | 9.358 | 26.64% | 9.653 |
| SuperBPE B · 65% Romanian · digits + hyphens | 102 | 86 | 620 | 9.358 | 26.64% | 9.698 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 102 | 86 | 620 | 9.358 | 26.64% | 9.698 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 102 | 86 | 620 | 9.358 | 26.64% | 9.698 |
| SuperBPE C · 65% Romanian · digits + hyphens | 90 | 66 | 620 | 9.491 | 26.13% | 9.718 |
| SuperBPE C · 70% Romanian · digits + hyphens | 90 | 66 | 620 | 9.464 | 26.20% | 9.749 |
| SuperBPE A · 70% Romanian · standard | 124 | 116 | 621 | 9.471 | 26.81% | 9.909 |
| SuperBPE A · 65% Romanian · standard | 121 | 116 | 616 | 9.498 | 26.98% | 9.922 |
| SuperBPE B · 70% Romanian · standard | 88 | 86 | 582 | 9.796 | 26.68% | 10.178 |
| SuperBPE B · 65% Romanian · standard | 94 | 91 | 586 | 9.807 | 26.79% | 10.211 |
| SuperBPE C · 65% Romanian · standard | 77 | 70 | 586 | 9.942 | 26.31% | 10.253 |
| SuperBPE C · 70% Romanian · standard | 77 | 66 | 586 | 9.933 | 26.40% | 10.260 |
| BPE 96k · 65% Romanian · digits + hyphens | 58 | 20 | 580 | 10.327 | 25.80% | 10.340 |
| Neurograf 80k · original | 43 | 20 | 512 | 10.342 | 25.21% | 10.471 |
| BPE 128k · 70% Romanian · standard | 40 | 20 | 496 | 10.684 | 25.38% | 10.764 |
| RAI BPE 96k (released) | 45 | 20 | 496 | 10.742 | 26.16% | 10.878 |
| RAI Lab 300M · released BPE 32,768 | 74 | 45 | 483 | 11.204 | 27.22% | 11.520 |
| Salamandra 2B | 43 | 19 | 474 | 12.222 | 28.01% | 12.340 |
| RoGemma 2 9B · OpenLLM-Ro | 54 | 20 | 477 | 14.102 | 26.28% | 13.593 |
| OpenAI o200k_base | 58 | 20 | 494 | 14.324 | 26.10% | 13.687 |
| Gemma 4 31B IT | 68 | 20 | 477 | 14.367 | 26.19% | 13.840 |
| EuroLLM 9B | 53 | 20 | 451 | 14.056 | 26.34% | 13.849 |
| Mistral Nemo · Tekken | 75 | 20 | 414 | 15.084 | 27.03% | 14.531 |
| Llama 3 8B | 80 | 19 | 389 | 16.069 | 27.07% | 15.209 |
| DeepSeek V4.1 Flash | 92 | 19 | 483 | 16.022 | 26.79% | 15.211 |
| Qwen 3 8B | 67 | 19 | 365 | 16.558 | 26.78% | 15.744 |

## Extending just the shared prefix

For each pair we encode its longest common character prefix in isolation, then compare it separately to each complete branch. These 900 appends include two starts per pair, even for the 97 empty prefixes and the normalized ties. Cache definitions match the public experiment.

| Tokenizer | Rollback | Removed | p95 / max | Reused / old IDs | Prefix reuse | Prefill |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | 46.11% | 0.509 | 1 / 2 | 3,026 / 3,484 | 86.85% | 9.128 |
| SuperBPE A · 65% Romanian · digits + hyphens | 46.11% | 0.507 | 1 / 2 | 3,048 / 3,504 | 86.99% | 9.152 |
| SuperBPE B · 70% Romanian · digits + hyphens | 47.78% | 0.521 | 1 / 2 | 3,071 / 3,540 | 86.75% | 9.329 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 47.78% | 0.519 | 1 / 2 | 3,117 / 3,584 | 86.97% | 9.440 |
| SuperBPE B · 65% Romanian · digits + hyphens | 47.78% | 0.519 | 1 / 2 | 3,117 / 3,584 | 86.97% | 9.462 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 47.78% | 0.519 | 1 / 2 | 3,117 / 3,584 | 86.97% | 9.462 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 47.78% | 0.519 | 1 / 2 | 3,117 / 3,584 | 86.97% | 9.462 |
| SuperBPE C · 65% Romanian · digits + hyphens | 47.78% | 0.517 | 1 / 2 | 3,081 / 3,546 | 86.89% | 9.539 |
| SuperBPE C · 70% Romanian · digits + hyphens | 47.78% | 0.517 | 1 / 2 | 3,083 / 3,548 | 86.89% | 9.541 |
| SuperBPE A · 70% Romanian · standard | 43.89% | 0.487 | 1 / 2 | 3,190 / 3,628 | 87.93% | 9.614 |
| SuperBPE A · 65% Romanian · standard | 43.89% | 0.484 | 1 / 2 | 3,212 / 3,648 | 88.05% | 9.650 |
| SuperBPE B · 70% Romanian · standard | 43.33% | 0.471 | 1 / 2 | 3,258 / 3,682 | 88.48% | 9.931 |
| SuperBPE B · 65% Romanian · standard | 43.33% | 0.474 | 1 / 2 | 3,281 / 3,708 | 88.48% | 9.952 |
| SuperBPE C · 70% Romanian · standard | 42.78% | 0.467 | 1 / 2 | 3,262 / 3,682 | 88.59% | 10.034 |
| SuperBPE C · 65% Romanian · standard | 42.78% | 0.467 | 1 / 2 | 3,250 / 3,670 | 88.56% | 10.036 |
| BPE 96k · 65% Romanian · digits + hyphens | 46.11% | 0.491 | 1 / 2 | 3,332 / 3,774 | 88.29% | 10.222 |
| Neurograf 80k · original | 41.33% | 0.421 | 1 / 2 | 3,219 / 3,598 | 89.47% | 10.317 |
| BPE 128k · 70% Romanian · standard | 40.00% | 0.424 | 1 / 2 | 3,342 / 3,724 | 89.74% | 10.644 |
| RAI BPE 96k (released) | 40.00% | 0.429 | 1 / 2 | 3,504 / 3,890 | 90.08% | 10.723 |
| RAI Lab 300M · released BPE 32,768 | 39.89% | 0.409 | 1 / 2 | 3,886 / 4,254 | 91.35% | 11.236 |
| Salamandra 2B | 35.67% | 0.369 | 1 / 2 | 4,382 / 4,714 | 92.96% | 12.168 |
| RoGemma 2 9B · OpenLLM-Ro | 35.22% | 0.371 | 1 / 2 | 4,636 / 4,970 | 93.28% | 13.723 |
| EuroLLM 9B | 33.22% | 0.346 | 1 / 2 | 4,637 / 4,948 | 93.71% | 13.827 |
| OpenAI o200k_base | 36.56% | 0.384 | 1 / 2 | 4,688 / 5,034 | 93.13% | 13.857 |
| Gemma 4 31B IT | 35.11% | 0.377 | 1 / 2 | 4,707 / 5,046 | 93.28% | 13.971 |
| Mistral Nemo · Tekken | 31.22% | 0.332 | 1 / 2 | 5,137 / 5,436 | 94.50% | 14.689 |
| DeepSeek V4.1 Flash | 33.89% | 0.362 | 1 / 2 | 5,432 / 5,758 | 94.34% | 15.446 |
| Llama 3 8B | 31.89% | 0.336 | 1 / 2 | 5,498 / 5,800 | 94.79% | 15.494 |
| Qwen 3 8B | 29.67% | 0.313 | 1 / 2 | 5,562 / 5,844 | 95.17% | 16.027 |

## Paired differences on synthetic inputs

Each estimate subtracts **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** from the row. Positive values mean more affected words (percentage points), more prefill IDs per completed replacement, or more removed IDs per branch. We resample the 90 template families within phenomena, retaining each pair and both branches together for all tokenizers. Brackets give pointwise 95% percentile intervals from 5,000 draws (seed 20270101). These intervals describe the sampled templates. They do not estimate traffic frequencies or adjust for multiple comparisons.

| Tokenizer | Words (pp) | Rewrite prefill | Removed per branch |
|---|---:|---:|---:|
| SuperBPE A · 70% Romanian · digits + hyphens | +0.668 [-0.129, +1.477] | -0.229 [-0.371, -0.087] | -0.010 [-0.032, +0.012] |
| SuperBPE A · 65% Romanian · digits + hyphens | +0.802 [+0.241, +1.449] | -0.224 [-0.367, -0.082] | -0.012 [-0.032, +0.007] |
| SuperBPE B · 70% Romanian · digits + hyphens | +0.080 [-0.559, +0.658] | -0.091 [-0.178, +0.000] | +0.002 [-0.007, +0.014] |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SuperBPE B · 65% Romanian · digits + hyphens | +0.000 [+0.000, +0.000] | +0.044 [+0.000, +0.100] | +0.000 [+0.000, +0.000] |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | +0.000 [+0.000, +0.000] | +0.044 [+0.000, +0.100] | +0.000 [+0.000, +0.000] |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | +0.000 [+0.000, +0.000] | +0.044 [+0.000, +0.100] | +0.000 [+0.000, +0.000] |
| SuperBPE C · 65% Romanian · digits + hyphens | -0.535 [-0.956, -0.163] | +0.064 [-0.022, +0.160] | -0.002 [-0.007, +0.000] |
| SuperBPE C · 70% Romanian · digits + hyphens | -0.535 [-1.083, -0.082] | +0.096 [+0.007, +0.198] | -0.002 [-0.007, +0.000] |
| SuperBPE A · 70% Romanian · standard | +0.802 [-0.026, +1.668] | +0.256 [+0.076, +0.438] | -0.032 [-0.060, -0.003] |
| SuperBPE A · 65% Romanian · standard | +0.802 [+0.241, +1.449] | +0.269 [+0.089, +0.451] | -0.034 [-0.059, -0.010] |
| SuperBPE B · 70% Romanian · standard | +0.000 [-0.624, +0.559] | +0.524 [+0.364, +0.691] | -0.048 [-0.070, -0.026] |
| SuperBPE B · 65% Romanian · standard | +0.134 [+0.000, +0.411] | +0.558 [+0.404, +0.716] | -0.044 [-0.067, -0.022] |
| SuperBPE C · 65% Romanian · standard | -0.428 [-0.818, -0.084] | +0.600 [+0.440, +0.764] | -0.052 [-0.074, -0.030] |
| SuperBPE C · 70% Romanian · standard | -0.535 [-1.145, -0.082] | +0.607 [+0.447, +0.771] | -0.052 [-0.074, -0.030] |
| BPE 96k · 65% Romanian · digits + hyphens | -1.765 [-2.646, -0.954] | +0.687 [+0.529, +0.851] | -0.028 [-0.061, -0.001] |
| Neurograf 80k · original | -1.765 [-2.646, -0.954] | +0.818 [+0.636, +1.007] | -0.098 [-0.139, -0.058] |
| BPE 128k · 70% Romanian · standard | -1.765 [-2.646, -0.954] | +1.111 [+0.867, +1.362] | -0.094 [-0.134, -0.058] |
| RAI BPE 96k (released) | -1.765 [-2.646, -0.954] | +1.224 [+1.002, +1.451] | -0.090 [-0.128, -0.056] |
| RAI Lab 300M · released BPE 32,768 | -1.096 [-2.106, -0.111] | +1.867 [+1.589, +2.167] | -0.110 [-0.152, -0.068] |
| Salamandra 2B | -1.791 [-2.663, -0.984] | +2.687 [+2.371, +3.013] | -0.150 [-0.192, -0.109] |
| RoGemma 2 9B · OpenLLM-Ro | -1.765 [-2.646, -0.954] | +3.940 [+3.567, +4.322] | -0.148 [-0.189, -0.108] |
| OpenAI o200k_base | -1.765 [-2.646, -0.954] | +4.033 [+3.653, +4.433] | -0.134 [-0.179, -0.094] |
| Gemma 4 31B IT | -1.765 [-2.646, -0.954] | +4.187 [+3.811, +4.569] | -0.142 [-0.182, -0.103] |
| EuroLLM 9B | -1.765 [-2.646, -0.954] | +4.196 [+3.844, +4.558] | -0.173 [-0.218, -0.131] |
| Mistral Nemo · Tekken | -1.765 [-2.646, -0.954] | +4.878 [+4.524, +5.247] | -0.187 [-0.234, -0.141] |
| Llama 3 8B | -1.791 [-2.663, -0.984] | +5.556 [+5.069, +6.064] | -0.183 [-0.223, -0.148] |
| DeepSeek V4.1 Flash | -1.791 [-2.663, -0.984] | +5.558 [+5.071, +6.073] | -0.157 [-0.201, -0.116] |
| Qwen 3 8B | -1.791 [-2.663, -0.984] | +6.091 [+5.611, +6.598] | -0.206 [-0.248, -0.166] |

## Reproduction

From the repository root, install the analysis extra and run `python -m benchmarks.compare_context --check` to rebuild the statistics offline, verify the overlapping RAI counts and compare both figures, the summary and this report. Use `--render` to rewrite the derived files. A fresh CPU run with `python -m benchmarks.compare_context` also needs the parallel extra and pinned tokenizer files in `external/` and `out/parallel-inputs/`. Override these with `--external-dir` and `--inputs`.

The archive orders prompts by increasing width then original document order, rewrites by the saved pair IDs, branches by pair then standard and variant, and public appends by the five groups above. It records column names, input fingerprints, library versions and zero-based decode mismatch indices. Synthetic decode checks use standard, variant and shared prefix once per pair. Public checks use prefix then full text for each update. The summary SHA-256 covers canonical uncompressed counts.

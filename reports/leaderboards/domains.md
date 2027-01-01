# Compression and byte fallback by domain and language

**SuperBPE A · 70% Romanian · digits + hyphens** used the fewest tokens on Romanian web text (863,281), 19.5% fewer than the shortest external encoding from Neurograf 80k · original (1,072,855). Across all four held-out sets, **SuperBPE A · 65% Romanian · digits + hyphens** used the fewest tokens (1,561,423). Romanian web text accounts for 63.1% of the input bytes.

![Bytes per token and fallback rates for 29 tokenizers on four held-out files](domains.svg)

## Held-out documents

The regional rules reduced the pooled count from 1,573,642 IDs for SuperBPE B Unicode to 1,571,683 for SuperBPE B Unicode + regional. Isolated decoding flagged 2,937 tokens, down from 5,981.

Every tokenizer received the same **2,250 documents** from Romanian web text (1,526), English (230), code (299) and mathematics (195). Each cell gives **input bytes per token / fallback percentage**. Higher compression and lower fallback are preferable. Bold cells mark the fewest tokens in that column, including ties. Pooled rates use totals over all documents.

The final column lists **changed / remaining / UNK**. The first count is inputs whose full decoding differs from the text supplied. The second counts mismatches that remain after NFC and Romanian cedilla-to-comma mapping on both sides. The third counts unknown token occurrences. A short encoding with mismatches may lose information. Only Salamandra 2B had a mismatch after normalization, on one code document.

| Tokenizer | RO web | English | Code | Math | Pooled | Tokens | Changed / remaining / UNK |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE A · 65% Romanian · digits + hyphens | 6.013 / 0.052% | **5.549 / 0.268%** | 3.752 / 0.931% | **4.306 / 2.05%** | **5.305 / 0.538%** | 1,561,423 | 0 / 0 / 0 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 5.950 / 0.008% | 5.492 / 0.178% | 3.787 / 0.519% | 4.277 / 0.476% | 5.271 / 0.187% | 1,571,683 | 0 / 0 / 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 5.947 / 0.016% | 5.491 / 0.197% | 3.784 / 0.666% | 4.254 / 1.51% | 5.264 / 0.380% | 1,573,642 | 0 / 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 5.947 / 0.028% | 5.489 / 0.245% | 3.781 / 0.793% | 4.248 / 1.74% | 5.262 / 0.450% | 1,574,291 | 0 / 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 5.947 / 0.037% | 5.489 / 0.248% | 3.781 / 0.801% | 4.248 / 1.78% | 5.262 / 0.462% | 1,574,291 | 0 / 0 / 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | **6.055 / 0.069%** | 5.320 / 0.278% | 3.748 / 1.25% | 3.853 / 3.59% | 5.204 / 0.892% | 1,591,959 | 0 / 0 / 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 5.988 / 0.044% | 5.286 / 0.252% | 3.763 / 1.05% | 3.855 / 3.20% | 5.173 / 0.771% | 1,601,498 | 0 / 0 / 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 5.816 / 0.034% | 5.383 / 0.232% | 3.763 / 0.760% | 4.162 / 1.72% | 5.164 / 0.442% | 1,604,037 | 0 / 0 / 0 |
| SuperBPE A · 65% Romanian · standard | 5.897 / 0.050% | 5.398 / 0.260% | 3.655 / 0.905% | 4.055 / 1.91% | 5.159 / 0.519% | 1,605,608 | 0 / 0 / 0 |
| SuperBPE B · 65% Romanian · standard | 5.827 / 0.035% | 5.340 / 0.239% | 3.673 / 0.757% | 3.999 / 1.67% | 5.112 / 0.444% | 1,620,590 | 0 / 0 / 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 5.853 / 0.039% | 5.196 / 0.236% | 3.745 / 0.978% | 3.820 / 2.89% | 5.086 / 0.695% | 1,628,823 | 0 / 0 / 0 |
| SuperBPE A · 70% Romanian · standard | 5.938 / 0.067% | 5.183 / 0.271% | 3.648 / 1.21% | 3.654 / 3.39% | 5.064 / 0.865% | 1,635,997 | 0 / 0 / 0 |
| SuperBPE B · 70% Romanian · standard | 5.869 / 0.041% | 5.143 / 0.245% | 3.658 / 1.02% | 3.650 / 3.03% | 5.028 / 0.747% | 1,647,574 | 0 / 0 / 0 |
| SuperBPE C · 65% Romanian · standard | 5.700 / 0.031% | 5.234 / 0.224% | 3.654 / 0.724% | 3.920 / 1.60% | 5.017 / 0.422% | 1,651,212 | 0 / 0 / 0 |
| SuperBPE C · 70% Romanian · standard | 5.733 / 0.038% | 5.058 / 0.226% | 3.639 / 0.937% | 3.619 / 2.74% | 4.944 / 0.673% | 1,675,669 | 0 / 0 / 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 4.968 / 0.025% | 4.702 / 0.200% | 3.569 / 0.689% | 3.655 / 1.44% | 4.517 / 0.368% | 1,833,776 | 0 / 0 / 0 |
| BPE 128k · 70% Romanian · standard | 4.957 / 0.018% | 4.619 / 0.190% | 3.547 / 0.743% | 3.366 / 2.31% | 4.439 / 0.529% | 1,866,318 | 0 / 0 / 0 |
| RAI BPE 96k (released) | 4.862 / 0.027% | 4.522 / 0.199% | 3.463 / 0.792% | 3.313 / 2.37% | 4.352 / 0.552% | 1,903,308 | 0 / 0 / 0 |
| Neurograf 80k · original | 4.872 / 0.066% | 3.737 / 0.210% | 2.702 / 1.11% | 2.900 / 3.01% | 3.993 / 0.782% | 2,074,678 | 0 / 0 / 0 |
| Salamandra 2B | 4.009 / 0.215% | 4.271 / 0.263% | 3.226 / 0.993% | 3.144 / 3.20% | 3.794 / 0.786% | 2,183,553 | 1 / 1 / 0 |
| OpenAI o200k_base | 3.559 / 0.007% | 4.835 / 0.055% | 3.818 / 0.329% | 3.642 / 1.94% | 3.719 / 0.298% | 2,227,233 | 0 / 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 3.605 / 0% | 4.694 / 0% | 3.433 / 0% | 3.424 / 0.067% | 3.662 / 0.009% | 2,262,411 | 0 / 0 / 0 |
| Gemma 4 31B IT | 3.544 / 0.001% | 4.680 / 0.001% | 3.415 / 0.021% | 3.395 / 1.17% | 3.614 / 0.161% | 2,292,293 | 0 / 0 / 0 |
| Mistral Nemo · Tekken | 3.398 / 0.065% | 4.637 / 0.063% | 3.600 / 0.393% | 3.429 / 2.61% | 3.542 / 0.435% | 2,339,077 | 0 / 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 4.125 / 0.074% | 3.398 / 0.190% | 2.371 / 1.01% | 2.742 / 3.58% | 3.497 / 0.820% | 2,368,567 | 0 / 0 / 0 |
| EuroLLM 9B | 3.568 / 0.161% | 4.356 / 0.062% | 2.976 / 0.247% | 3.110 / 2.59% | 3.495 / 0.508% | 2,370,088 | 0 / 0 / 0 |
| DeepSeek V4.1 Flash | 3.131 / 0.121% | 4.819 / 0.014% | 3.705 / 0.201% | 3.710 / 0.710% | 3.407 / 0.189% | 2,431,215 | 0 / 0 / 0 |
| Llama 3 8B | 3.119 / 0.114% | 4.782 / 0.057% | **3.820 / 0.265%** | 3.633 / 1.46% | 3.399 / 0.284% | 2,437,330 | 0 / 0 / 0 |
| Qwen 3 8B | 3.076 / 0.008% | 4.662 / 0.040% | 3.706 / 0.156% | 3.458 / 0.868% | 3.329 / 0.131% | 2,488,729 | 0 / 0 / 0 |

## FLORES-200 across 204 language and script subsets

**Gemma 4 31B IT** used the fewest tokens across all 409,836 sentences (20,639,725). Its fallback rate was 0.582%. **OpenAI o200k_base** led the most individual subsets (87 of 204). The default **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** used the fewest tokens on Romanian and English in this panel.

Across all subsets, SuperBPE B Unicode + regional used 42,164,138 tokens with 47.97% flagged, compared with 44,464,927 and 54.13% for SuperBPE B Unicode. The default’s rate was 0% on Romanian and 68.40% across the Devanagari subsets.

![Bytes per token above the fallback rate for each script group and tokenizer](domains-languages.svg)

This comparison includes the five models in the [RAI coverage study](../coverage/domains.md) and all eleven external references. The dev and devtest splits supply the same 997 and 1,012 positions per subset. Romanian and English appear separately. The other 125 Latin, 22 Arabic, 12 Cyrillic, 10 Devanagari and 33 remaining subsets follow the script tags in FLORES. All 204 subsets enter the pool exactly once. Longer encodings carry more weight in the pooled fallback percentage. **Shortest** counts subsets where the tokenizer used the fewest tokens, crediting every tie.

| Tokenizer | Romanian | English | All subsets | Tokens | Shortest | Changed / remaining / UNK |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B IT | 3.675 / 0% | 4.857 / 0% | **3.831 / 0.582%** | 20,639,725 | 42 | 0 / 0 / 0 |
| RoGemma 2 9B · OpenLLM-Ro | 3.731 / 0% | 4.870 / 0% | 3.509 / 0.739% | 22,535,532 | 23 | 0 / 0 / 0 |
| OpenAI o200k_base | 3.583 / 0% | 4.911 / 0% | 3.496 / 18.97% | 22,619,705 | 87 | 0 / 0 / 0 |
| DeepSeek V4.1 Flash | 3.121 / 0.037% | 4.881 / 0% | 2.968 / 18.79% | 26,643,736 | 3 | 0 / 0 / 0 |
| Mistral Nemo · Tekken | 3.511 / 0.044% | 4.740 / 0.018% | 2.849 / 30.60% | 27,756,584 | 10 | 0 / 0 / 0 |
| Qwen 3 8B | 3.055 / 0% | 4.777 / 0% | 2.626 / 23.78% | 30,109,806 | 0 | 11,274 / 0 / 0 |
| Llama 3 8B | 3.093 / 0.036% | 4.860 / 0% | 2.447 / 40.75% | 32,309,666 | 0 | 0 / 0 / 0 |
| EuroLLM 9B | 3.787 / 0.012% | 4.568 / 0.014% | 2.336 / 37.39% | 33,854,602 | 1 | 0 / 0 / 0 |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | **6.376 / 0%** | **5.596 / 0.004%** | 1.875 / 47.97% | 42,164,138 | 2 | 18,772 / 0 / 0 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 6.374 / 0% | 5.596 / 0.004% | 1.778 / 54.13% | 44,464,927 | 0 | 18,772 / 0 / 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 6.373 / 0.033% | 5.595 / 0.035% | 1.765 / 54.04% | 44,796,468 | 0 | 18,772 / 0 / 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 6.373 / 0.033% | 5.595 / 0.039% | 1.765 / 55.21% | 44,796,468 | 0 | 18,772 / 0 / 0 |
| RAI Lab 300M · released BPE 32,768 | 4.647 / 0.024% | 3.456 / 0.021% | 1.744 / 53.60% | 45,338,071 | 0 | 0 / 0 / 0 |
| RAI BPE 96k (released) | 5.078 / 0.027% | 4.614 / 0.036% | 1.724 / 56.62% | 45,880,556 | 0 | 18,772 / 0 / 0 |
| Neurograf 80k · original | 5.159 / 0.030% | 3.788 / 0.032% | 1.717 / 57.90% | 46,043,538 | 0 | 0 / 0 / 0 |
| Salamandra 2B | 4.303 / 0.070% | 4.455 / 0.028% | 1.604 / 67.99% | 49,293,051 | 36 | 0 / 0 / 0 |

## What the rates measure

- **Compression** divides UTF-8 bytes supplied to the tokenizer by total content IDs. The held-out reader applies NFC and Romanian normalization uniformly. FLORES sentences have edge whitespace trimmed before each tokenizer applies its own rules. The numerator stays fixed across models. UTF-8 width varies by script, so compare tokenizers on the same text.
- **Round trips** use full sequences without inserted controls. RAI normalization changes 18,772 FLORES sentences, including non-Romanian text. A match after normalization does not guarantee literal fidelity. The counts measure tokenization only.
- **Fallback** counts occurrences of non-UNK IDs that decode to a string containing U+FFFD in isolation, divided by all IDs. One split character can contribute several flags yet decode perfectly in context. A literal U+FFFD can also trigger a flag. The inputs include 261 such characters in math and two in Marathi. Zero flags alone cannot establish losslessness.
- **Source data.** We use the five RAI models’ verified byte-boundary counts and reconstruction checks from [the original evidence](../coverage/domains.csv) where there is no literal U+FFFD. We reran math and Marathi for these models using the same isolated-ID test as the references. On SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens, intact replacement characters added 184 flags in math and 2 in Marathi relative to the byte-boundary test.

## Reproduce on CPU

The [CSV](domains.csv) contains per-subset and per-domain counts, rates and SHA-256 digests of ordered (token count, flagged count) pairs as little-endian unsigned 32-bit integers. The [summary](domains.json) records the script groups, pooled counts and input locks. Neither includes text. Check the tables and charts offline with the repository’s `[analysis]` extra.

```sh
python -m benchmarks.compare_domains --check
```

For a [full replay](../../benchmarks/compare_domains.py) install `[parallel]`. Place the [external tokenizers](../../src/rai_superbpe/external.json) at `external/<id>/tokenizer.json` and the [pinned archive and references](../../data/parallel.json) at `out/parallel-inputs` (`flores.tgz`, `gemma4.json`, `deepseek.json`, `o200k.tiktoken`). Supply the four JSONL files matching [the heldout locks](../experiment/input_hashes.json). The replay checks fresh Romanian and English FLORES lengths against the [parallel counts](../parallel/counts.json.gz) sentence by sentence and checks available historical RAI document counts.

```sh
python -m benchmarks.compare_domains --extra-domains /path/to/eval --output out/leaderboards/domains
```

Use `--check` in place of `--output out/leaderboards/domains` to compare a replay with the saved files.

# RAI SuperBPE

[![Hugging Face tokenizers](https://img.shields.io/badge/Hugging%20Face-Tokenizers-FFD21E?logo=huggingface&logoColor=FFD21E&style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer) [![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315EA8?style=flat-square)](LICENSE)

RAI SuperBPE is a two-stage tokenizer for the language models of the **[Romanian AI initiative (RAI)](https://www.romania-ai.com/)**. We built it at [capablanca.ai](https://capablanca.ai) to fit more Romanian text into each model’s context window.

The first stage uses byte pair encoding (BPE) to learn word fragments and whole words from UTF-8 bytes. The second stage learns which tokens to merge across spaces, so a common phrase like `de la` can take a single token.

On **3,126 Romanian documents**, the default **SuperBPE B Unicode** used **15.54% fewer tokens** than the released RAI BPE 96k. Each token carried **4.96 characters** on average, up from 4.19. The same text took **1.40 tokens per word**, down from 1.66.

<!-- romanian-summary -->
| Romanian input | RAI BPE 96k tokens | SuperBPE B Unicode tokens | Tokens saved | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| [3,126 Romanian documents](#romanian-documents) | 2,652,516 | 2,240,189 | **15.54%** | 14.47–16.62% |
| [2,009 FLORES-200 sentences](reports/parallel/README.md#flores-200) | 60,224 | 47,976 | **20.34%** | 19.92–20.75% |
| [1,999 WMT16 news sentences](reports/parallel/README.md#wmt16-news) | 55,420 | 43,938 | **20.72%** | 20.19–21.28% |
<!-- /romanian-summary -->

Each row compares identical Romanian inputs. We estimate the 95% intervals by resampling [whole documents](reports/comparison.md#paired-savings-for-the-default-superbpe-b-unicode) or [articles](docs/parallel.md#reading-the-estimates) and comparing both tokenizers on each sample.

[Quick start](#quick-start) · [Architecture](#how-superbpe-works) · [67-tokenizer leaderboard](#romanian-leaderboard) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Short answers](#rai-150m-after-vocabulary-transfer) · [Benchmarks](#benchmark-plots) · [Transformers](#hugging-face-transformers) · [Training](#training) · [References](#credits-and-references)

## What’s new since RAI BPE 96k

- **Romanian words and phrases** such as `Și-a` and `de la` can each fit in one token. SuperBPE B Unicode also encodes every three-digit string from `000` to `999` as one token.
- **Fewer characters split across tokens.** On [G2](#byte-fallback-on-the-shared-g2-corpus), the mean byte fallback rate fell from **0.2052%** with RAI BPE to **0.0411%** with SuperBPE B Unicode. All 540,020 Romanian diacritics stayed intact.
- **Spelling** is configurable. By default, the tokenizer composes accents and maps legacy `ş/ţ` to `ș/ț`, including uppercase. It leaves missing diacritics alone. [Literal mode](docs/runtime.md#choosing-normalization) preserves the original bytes.
- **Faster CPU batches.** The new optional Cython encoder returned the same IDs and ran **8.59× as fast** as the previous build in the [90-document comparison](#cpu-speed-and-streaming). SuperBPE B Unicode ranked fourth for encoding and sixth for decoding in a separate 58-tokenizer replay.
- **Streaming updates** reused **99.86%** of existing token IDs. Extending 512 prompts was **6.63× as fast** as encoding the full text again, with identical results. [Streaming API](docs/runtime.md#exact-appends)
- **Training tools** let you fit BPE and SuperBPE on the same data, [preserve shared token IDs](docs/runtime.md#encoding-and-decoding) and [initialize phrase embeddings](docs/runtime.md#initializing-a-new-model) from their component tokens.
- **[Full ecosystem support](#ecosystem-support)** includes the Transformers fast API, Hugging Face Hub, Datasets, PyTorch, NumPy, JAX, TensorFlow, MLX, ONNX Runtime, vLLM and SGLang.

**Why SuperBPE B Unicode?** Its 96,512 entries include 512 extra merges that keep more UTF-8 characters intact. It ranked third among 67 tokenizers for Romanian compression and had the lowest G2 byte fallback rate among our 14 SuperBPE configurations. Each token is one integer, so a model can use a standard embedding table and output head. [Choose a tokenizer for your model](#choosing-a-tokenizer-for-your-model).

The experimental [SuperBPE+ X learned](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) variant used **9.03% fewer positions** than SuperBPE B Unicode on the same 3,126 documents. Each position [carries three extra fields](docs/benchmarks.md#experimental-branch), which require additional embeddings, prediction heads, training and serving adapters.

### What if we retrain?

The [new experiments](reports/selection/README.md) compare **12 candidates** with SuperBPE B Unicode, released RAI BPE 96k and Neurograf 80k. The best choice depends on which vocabulary changes a model can support.

| Tokenizer | Active IDs | Romanian tokens ↓ | G2 fallback ↓ | Overhead without diacritics ↓ |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode · default | 96,512 | 2,240,189 | 0.04108% | +0.986% |
| SuperBPE B balanced refit | 96,512 | 2,238,571 | 0.04107% | **+0.869%** |
| SuperBPE B Unicode +1,792 | 98,304 | 2,239,829 | **0.02128%** | +0.986% |
| SuperBPE B Unicode + regional | 98,304 | 2,236,619 | 0.02198% | +1.006% |
| SuperBPE B balanced + extensions | 98,304 | **2,235,001** | 0.02197% | +0.889% |

The [Unicode-only extension](docs/unicode-upgrade.md) nearly halved G2 fallback without lengthening any of the 3,126 documents. Allocating 512 of those rows to [regional vocabulary](docs/regional.md) saved **3,570 Romanian tokens** and cut the pooled token count by **15.88%** on [five FLORES-200 languages](reports/selection/README.md#translation-held-out-text-and-proxy-training) compared with SuperBPE B Unicode. The balanced refit with both extensions used 266 fewer tokens than SuperBPE A, the published leader. That small lead is uncertain. Its paired 95% interval for savings spans **−0.175% to +0.234%**.

<details>
<summary>📊 &nbsp;<strong>Compare compression, byte fallback and emoji coverage</strong> &nbsp;<kbd>6 configurations</kbd></summary>

[![Public savings, G2 fallback and the emoji substitution test](reports/selection/coverage.svg)](reports/selection/README.md)

On [Romanian FLORES-200 and WMT16](reports/selection/README.md#translation-held-out-text-and-proxy-training), SuperBPE B Unicode + regional saved 11 and 4 tokens respectively. SuperBPE B balanced + extensions used 96 and 21 more. The [broader emoji check](docs/unicode-upgrade.md) also exposed gaps that the synthetic substitutions missed.

</details>

**Existing models should keep their trained tokenizer.** Refits change the meanings of existing IDs. Append-only extensions preserve them but need trained rows for new IDs. [How to build and evaluate these candidates](docs/selection.md)

## How SuperBPE works

Consider **“Și-a luat o carte de la bibliotecă în 2026.”** The released RAI tokenizer needs **15 tokens** for this sentence. The default SuperBPE tokenizer needs **9**.

1. **First stage · 80,000 entries.** The Romanian splitting rules let SuperBPE B keep `Și-a` together and group the digits of `2026` into `202` and `6`. At this point the sentence takes **12 tokens**.
2. **Second stage · 16,000 entries.** Each new merge must appear in at least 100 training documents. In this example, `o carte` becomes one token, `de la` becomes another, and the token for `în` absorbs the space before the year. Those three merges bring the count down to **9**.

**SuperBPE B Unicode adds 512 entries** for byte sequences that the 96k SuperBPE B tokenizer splits. For example, ` Č` goes from two tokens to one. The example sentence above still takes nine tokens. Decoding uses the same standard integer IDs and requires no additional model head.

Each block below represents one token. Dots mark spaces.

[![The example sentence splits into 15 tokens with released RAI BPE, 12 with the matching single-stage BPE and 9 with SuperBPE B Unicode.](reports/figures/segmentation.svg)](reports/figures/segmentation.svg)

Each of the [12 original SuperBPE variants](docs/model-index.md) has **96,000 vocabulary entries**. SuperBPE A reserves 32,000 for the second stage, SuperBPE B reserves 16,000 and SuperBPE C reserves 8,000. We trained each with either 65% or 70% Romanian text by character count, using standard splitting or the Romanian digit and hyphen rules. SuperBPE B Reuse and SuperBPE B Unicode both extend the version of SuperBPE B trained on 65% Romanian text with digit and hyphen rules.

## Romanian leaderboard

**SuperBPE takes the first 14 places** on 3,126 Romanian Wikipedia articles, books and legal documents. SuperBPE A leads with **15.73% fewer tokens** than the released RAI BPE 96k.

SuperBPE B Unicode used just **0.22% more tokens** than the leader. It kept all 1,000 three-digit strings intact, compared with 798 for SuperBPE A.

The table shows selected rows from the full ranking of 67 tokenizers. **Fertility** counts tokens per whitespace word. **Compression rate** counts Unicode characters per token. Both use the full text, including repeated spaces. A negative percentage means fewer tokens than the released RAI tokenizer. Equal totals share a rank. [Paired comparisons for all 67](reports/efficiency/comparisons.md#romanian-documents)

<!-- highlights -->
| Rank | Tokenizer | Tokens ↓ | Tokens / word ↓ | Chars / token ↑ | vs RAI 96k |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | 4.969 | -15.73% |
| 2 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | 4.960 | -15.58% |
| 3 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,240,189 | 1.399 | 4.958 | -15.54% |
| 4 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 4 | SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 6 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | 4.953 | -15.46% |
| 7 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | 4.895 | -14.45% |
| 8 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | 4.890 | -14.37% |
| 15 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | 4.388 | -4.57% |
| 19 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | 4.280 | -2.16% |
| 26 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | 4.187 | Reference |
| 30 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | 4.036 | +3.75% |
| 39 | Neurograf 80k · original | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 44 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 48 | OpenAI o200k_base | 3,371,211 | 2.105 | 3.295 | +27.09% |
| 55 | Gemma 4 31B IT | 3,469,812 | 2.167 | 3.201 | +30.81% |
| 56 | EuroLLM 9B | 3,469,953 | 2.167 | 3.201 | +30.82% |
| 59 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | 3.159 | +32.57% |
| 62 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | 2.964 | +41.28% |
| 63 | Llama 3 8B | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 66 | Qwen 3 8B | 3,931,456 | 2.455 | 2.825 | +48.22% |
<!-- /highlights -->

<details>
<summary>🏆 &nbsp;<strong>View the full Romanian leaderboard</strong> &nbsp;<kbd>67 tokenizers</kbd></summary>

The same 1,601,151 whitespace-separated words go through every tokenizer with the original spacing preserved. Equal token counts share a rank.

<!-- documents -->
| Rank | Tokenizer | Tokens ↓ | Tokens / word ↓ | Chars / token ↑ | vs RAI 96k |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | 4.969 | -15.73% |
| 2 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | 4.960 | -15.58% |
| 3 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,240,189 | 1.399 | 4.958 | -15.54% |
| 4 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 4 | SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 6 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | 4.953 | -15.46% |
| 7 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | 4.895 | -14.45% |
| 8 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | 4.890 | -14.37% |
| 9 | SuperBPE A · 65% Romanian · standard | 2,332,905 | 1.457 | 4.761 | -12.05% |
| 10 | SuperBPE A · 70% Romanian · standard | 2,336,254 | 1.459 | 4.754 | -11.92% |
| 11 | SuperBPE B · 70% Romanian · standard | 2,341,885 | 1.463 | 4.743 | -11.71% |
| 12 | SuperBPE B · 65% Romanian · standard | 2,342,521 | 1.463 | 4.742 | -11.69% |
| 13 | SuperBPE C · 65% Romanian · standard | 2,371,093 | 1.481 | 4.684 | -10.61% |
| 14 | SuperBPE C · 70% Romanian · standard | 2,373,149 | 1.482 | 4.680 | -10.53% |
| 15 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | 4.388 | -4.57% |
| 16 | BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 1.586 | 4.375 | -4.29% |
| 17 | BPE 96k · 65% Romanian · digits | 2,547,233 | 1.591 | 4.360 | -3.97% |
| 18 | BPE 96k · 70% Romanian · digits | 2,554,769 | 1.596 | 4.348 | -3.69% |
| 19 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | 4.280 | -2.16% |
| 20 | BPE 128k · 47.5% Romanian · standard | 2,608,362 | 1.629 | 4.258 | -1.66% |
| 21 | Early BPE 128k · 70% Romanian · standard | 2,620,677 | 1.637 | 4.238 | -1.20% |
| 22 | BPE 96k · 65% Romanian · hyphens | 2,629,904 | 1.643 | 4.223 | -0.85% |
| 23 | BPE 96k · 70% Romanian · hyphens | 2,636,909 | 1.647 | 4.212 | -0.59% |
| 24 | Early BPE 128k · 47.5% Romanian · standard | 2,644,439 | 1.652 | 4.200 | -0.30% |
| 25 | BPE 96k · 65% Romanian · standard | 2,645,566 | 1.652 | 4.198 | -0.26% |
| 26 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | 4.187 | Reference |
| 27 | BPE 96k · 47.5% Romanian · standard | 2,670,829 | 1.668 | 4.159 | +0.69% |
| 28 | Early BPE 96k · 70% Romanian · standard | 2,675,336 | 1.671 | 4.152 | +0.86% |
| 29 | Early BPE 96k · 47.5% Romanian · standard | 2,705,268 | 1.690 | 4.106 | +1.99% |
| 30 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | 4.036 | +3.75% |
| 31 | Early BPE 64k · 70% Romanian · standard | 2,770,865 | 1.731 | 4.009 | +4.46% |
| 32 | BPE 64k · 47.5% Romanian · standard | 2,777,941 | 1.735 | 3.998 | +4.73% |
| 33 | Early BPE 64k · 47.5% Romanian · standard | 2,808,976 | 1.754 | 3.954 | +5.90% |
| 34 | Salamandra 2B | 3,032,028 | 1.894 | 3.663 | +14.31% |
| 35 | Pilot BPE 96k · Wikipedia · digits + hyphens | 3,080,807 | 1.924 | 3.605 | +16.15% |
| 36 | Pilot BPE 96k · Wikipedia · digits | 3,096,415 | 1.934 | 3.587 | +16.74% |
| 37 | Lab BPE 64,512 · 5% stripped copies | 3,173,031 | 1.982 | 3.500 | +19.62% |
| 38 | Pilot BPE 96k · Wikipedia · hyphens | 3,179,953 | 1.986 | 3.493 | +19.88% |
| 39 | Neurograf 80k · Romanian normalization | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 39 | Neurograf 80k · original | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 41 | Pilot BPE 96k · Wikipedia · standard | 3,195,479 | 1.996 | 3.476 | +20.47% |
| 42 | Amazon Ergo | 3,304,528 | 2.064 | 3.361 | +24.58% |
| 43 | Lab Unigram 32,768 · 5% stripped copies † | 3,358,385 | 2.097 | 3.307 | +26.61% |
| 44 | Lab BPE 32,768 · full Wikipedia refit | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 44 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 46 | Lab BPE 32,768 · no augmentation | 3,360,855 | 2.099 | 3.305 | +26.70% |
| 47 | Lab BPE 32,768 · 5% stripped copies | 3,363,326 | 2.101 | 3.302 | +26.80% |
| 48 | OpenAI o200k_base | 3,371,211 | 2.105 | 3.295 | +27.09% |
| 49 | Pilot BPE 32k · Wikipedia · digits + hyphens | 3,378,168 | 2.110 | 3.288 | +27.36% |
| 50 | RoGemma 2 9B · OpenLLM-Ro | 3,378,865 | 2.110 | 3.287 | +27.38% |
| 51 | Pilot BPE 32k · Wikipedia · digits | 3,390,441 | 2.118 | 3.276 | +27.82% |
| 52 | NemoChonk Nano 95B A7B Preview | 3,432,677 | 2.144 | 3.236 | +29.41% |
| 53 | Qwen4 35B A3B · compat | 3,468,842 | 2.166 | 3.202 | +30.78% |
| 54 | Gemma 3 4B | 3,469,751 | 2.167 | 3.201 | +30.81% |
| 55 | Gemma 4 31B IT | 3,469,812 | 2.167 | 3.201 | +30.81% |
| 56 | EuroLLM 9B | 3,469,953 | 2.167 | 3.201 | +30.82% |
| 57 | Pilot BPE 32k · Wikipedia · hyphens | 3,470,240 | 2.167 | 3.201 | +30.83% |
| 58 | Pilot BPE 32k · Wikipedia · standard | 3,482,555 | 2.175 | 3.189 | +31.29% |
| 59 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | 3.159 | +32.57% |
| 60 | Inkling 2 Mini | 3,572,631 | 2.231 | 3.109 | +34.69% |
| 61 | GLM 5.4 | 3,587,403 | 2.241 | 3.096 | +35.25% |
| 62 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | 2.964 | +41.28% |
| 63 | Llama 3 8B | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 63 | RoLlama 3.1 8B · OpenLLM-Ro | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 65 | Kimi K3.1 Pro | 3,856,817 | 2.409 | 2.880 | +45.40% |
| 66 | Qwen 2.5 7B | 3,931,456 | 2.455 | 2.825 | +48.22% |
| 66 | Qwen 3 8B | 3,931,456 | 2.455 | 2.825 | +48.22% |
<!-- /documents -->

† **Lab Unigram** replaced some characters, including tabs and nonbreaking spaces, with the unknown token (`<unk>`) in 332 of 3,126 documents. Its total includes those documents. All 14 SuperBPE configurations preserved the exact text they received in every document.

[How repeated spaces affect token counts](reports/parallel/README.md#repeated-spaces-in-romanian-documents) · [Romanian spelling and decoding tests for 58 of the 67 tokenizers](reports/comparison.md) · [Tokenizer sources](THIRD_PARTY.md)

</details>

## Benchmark plots

[**Benchmark and test index**](docs/benchmark-index.md) · [Evaluate a new checkpoint](docs/experiments.md) · [Reproduce the published results](#reproduce-the-results)

<!-- benchmark-candidates -->
<!-- /benchmark-candidates -->

[Compare tokenizers by task](reports/leaderboards/README.md) to see how the rankings change with spelling, text type, prompt length and CPU workload. The tables use the full set of tokenizers measured on each task. The expandable charts below follow the corresponding RAI comparisons.

[Romanian documents](#romanian-documents) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Informal Romanian](#informal-romanian-and-spelling) · [Translations](#romanian-and-english-on-the-same-content) · [FLORES+](#flores-bake-off) · [Rai-150M transfer](#rai-150m-after-vocabulary-transfer) · [Model loss](#compression-and-model-quality) · [Prompt savings](#how-much-space-does-superbpe-save-on-long-prompts) · [Generation](#rai-150m-generation) · [CPU speed](#cpu-speed-and-streaming)

### Romanian documents

SuperBPE B Unicode saved **412,327 tokens** across Wikipedia, books and legislation. With this mix of text, 256 tokens hold about **183 words** with SuperBPE B Unicode and **155** with released RAI BPE. That gives the same window room for roughly **18.4% more text**. [How we estimate capacity](reports/comparison.md#matched-romanian-evaluation)

The savings varied by document. SuperBPE B Unicode shortened **3,049 of 3,126 documents**, tied on 37 and needed more tokens on 40. Against a single-stage BPE trained on the **same mix with the same digit and hyphen rules**, it saved **11.50%** overall. [Paired results by tokenizer](reports/comparison.md#paired-savings-for-the-default-superbpe-b-unicode)

[![Romanian token counts on 3,126 documents. SuperBPE A leads with 2,235,267 tokens and SuperBPE B Unicode uses 2,240,189.](reports/figures/public.svg)](reports/figures/public.svg)

<details>
<summary>📐 &nbsp;<strong>Explore spacing, grammar and context windows</strong> &nbsp;<kbd>3 charts</kbd></summary>

Legal documents account for 98.88% of the repeated whitespace removed in this test. Collapsing those runs reduces SuperBPE B Unicode’s token count by 1.77% and Neurograf’s by 18.70%.

[![Token counts on the same documents after collapsing repeated spaces.](reports/figures/layout.svg)](reports/figures/layout.svg)

Across 24 samples of news, administration, forum posts and literature, SuperBPE B Unicode uses **789 tokens** and the released tokenizer uses **900**. [Results by writing style](reports/linguistic/g2.md#domains)

[![Tokens per word on 704 Romanian words across four writing styles.](reports/figures/g2.svg)](reports/figures/g2.svg)

On the Romanian RRT treebank, 99% of measured grammatical dependencies span at most **24 tokens** with SuperBPE B Unicode and **29** with the released BPE. This measures the distance between related words. Choosing an attention window still requires model tests. [Method](docs/linguistic.md#dependencies-and-sliding-windows)

[![The 99th percentile of Romanian dependency distances for selected tokenizers.](reports/figures/ud.svg)](reports/figures/ud.svg)

</details>

### Byte fallback on the shared G2 corpus

**SuperBPE B Unicode used 16.04% fewer tokens overall** than released RAI BPE 96k and shortened **3,729 of 3,806 documents**. It averaged **5.148 characters per token** and **1.267 tokens per word**, compared with **4.279** and **1.520** for RAI BPE. The [G2 bake-off](reports/g2-bakeoff/README.md) averages five domains equally and uses a shared word-counting rule. Three domains overlap the Romanian leaderboard above.

G2 evaluated the existing checkpoints. We trained both stages of SuperBPE B on the [65% Romanian mix](docs/training-data.md#65-romanian). The [56-candidate comparison](reports/g2-bakeoff/table.md) first used 54 registry entries and two local profiles. The [replay with all 56 registered](reports/g2-bakeoff/README.md#registered-replay) uses the adapters proposed in [PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6).

[![Characters per token and tokens per word with 95% intervals for 11 G2 candidates](reports/figures/g2-rates.svg)](reports/g2-bakeoff/README.md#compression-and-paired-changes)

**Byte fallback** measures a different issue. A tokenizer can split a character like `Č` across tokens. The full sequence decodes correctly, but each fragment alone produces a replacement character. G2 counts the percentage of partial tokens in each domain and averages the five rates.

| Tokenizer | Vocabulary | Mean fallback ↓ | Fallback rank | Fertility rank | Split characters ↓ | Total tokens ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode · local, default | 96,512 | **0.0411%** | 10 | 4 | **685** | **2,568,982** |
| SuperBPE B Reuse · local | 96,000 | 0.1041% | 18 | 5 (tie) | 2,214 | 2,570,711 |
| SuperBPE B (96k) | 96,000 | 0.1168% | 21 | 5 (tie) | 2,414 | 2,570,711 |
| RAI BPE 96k | 96,000 | 0.2052% | 32 | 26 | 4,650 | 3,059,690 |

**SuperBPE B Unicode** cut mean fallback by **64.8%** relative to SuperBPE B. It shortened 204 documents, left 3,602 unchanged and saved **1,729 tokens (0.067%)** overall. **SuperBPE B Reuse** cut fallback by **10.8%** without changing a single document’s token count. All three profiles recovered every normalized document and preserved all 540,020 Romanian diacritics. G2 helped guide these changes, so we also tested other languages and domains.

**What happens without diacritics?** Removing them increased SuperBPE B Unicode’s tokens per word by **0.99%** on average across domains (95% interval **0.80% to 1.14%**). Legacy `ş/ţ` cost **0%** extra because the tokenizer maps them to `ș/ț`.

[![Document counts for SuperBPE B Unicode versus RAI BPE, the two coverage profiles and both spelling changes](reports/figures/g2-paired.svg)](reports/efficiency/comparisons.md#shared-g2-corpus)

<details>
<summary>📊 &nbsp;<strong>View the G2 rankings and spelling tests</strong> &nbsp;<kbd>56 tokenizers</kbd></summary>

[![Token overhead with diacritics removed or replaced by cedillas for 12 tokenizers](reports/g2-bakeoff/spelling.svg)](reports/efficiency/comparisons.md#spelling)

The [paired study](reports/efficiency/README.md#paired-tests) compares tokenizers on each document. Rankings were fairly consistent across documents (Friedman test, Kendall’s W = 0.768 on the public corpus and 0.845 on G2). The tables include rank-biserial effects and Bonferroni-adjusted Wilcoxon tests for [the public corpus](reports/efficiency/comparisons.md#romanian-documents), [G2](reports/efficiency/comparisons.md#shared-g2-corpus) and [spelling changes](reports/efficiency/comparisons.md#spelling).

On G2, every document that changed length with SuperBPE B Unicode got shorter (rank-biserial r = −1 for fertility, adjusted p = 9.77 × 10⁻³²). Most documents tied, so the median saving was zero.

SuperBPE B Unicode had the lowest fallback rate among the 14 RAI SuperBPE configurations. Nine candidates had lower rates overall, including three that lost text on decoding.

[![All 56 candidates ranked by byte fallback alongside fertility](reports/g2-bakeoff/leaderboard.svg)](reports/g2-bakeoff/table.md#byte-fallback)

</details>

<details>
<summary>🌍 &nbsp;<strong>Compare byte coverage across languages and domains</strong> &nbsp;<kbd>3 charts</kbd></summary>

**SuperBPE B Reuse** moves a byte boundary between two existing tokens. For example, it encodes ` ■` as a space and a whole square. **SuperBPE B Unicode** can merge two fragments into one new token, as it does for ` Č`. [Choosing a profile for an existing or new model](#choosing-a-tokenizer-for-your-model)

[![G2 byte fallback by domain with paired measurements for the two new profiles, SuperBPE B and RAI BPE](reports/coverage/g2.svg)](reports/coverage/g2.md)

[Replacing nonbreaking spaces](reports/g2-bakeoff/README.md#why-spacing-matters) brought 96k SuperBPE B and RAI BPE close to the same fallback rate. The main ranking keeps those spaces intact.

[![Fallback before and after the nonbreaking space control](reports/g2-bakeoff/fallback.svg)](reports/g2-bakeoff/README.md#why-spacing-matters)

Across [409,836 sentences in 204 FLORES language and script sets](reports/coverage/domains.md#all-204-flores-language-and-script-variants), SuperBPE B Unicode shortened **101,410** sentences relative to SuperBPE B and lengthened **none**. SuperBPE B Reuse kept every sentence the same length. Many non-Latin scripts still have high fallback.

On 2,250 held-out web, English, code and mathematics documents, SuperBPE B Unicode reduced the share of partial tokens from **0.4507% to 0.3684%** and saved 649 tokens relative to SuperBPE B. On the Romanian side of FLORES-200, partial tokens fell from **16 to zero**.

[![Partial UTF-8 tokens in Romanian, English, code, web and mathematics](reports/coverage/domains.svg)](reports/coverage/domains.md)

[How we chose the rules](docs/training.md#rebuild-the-byte-coverage-profiles) · [Speed, compatibility and model quality](reports/coverage/README.md) · [Paired confidence intervals](reports/coverage/g2.md#paired-comparisons)

</details>

<details>
<summary>🌍 &nbsp;<strong>Compare web text, English, code and math across tokenizers</strong> &nbsp;<kbd>28 tokenizers · 204 FLORES subsets</kbd></summary>

On the same 2,250 documents, SuperBPE B Unicode used **1,573,642 tokens**, second to SuperBPE A trained on 65% Romanian with digit and hyphen splitting. Llama 3 8B used the fewest tokens for code. Romanian web text accounts for 63.1% of the input bytes, so it has the most influence on the combined ranking.

[![Compression and fallback across 28 tokenizers on four held-out domains](reports/leaderboards/domains.svg)](reports/leaderboards/domains.md)

**Why 0.380% here and 0.3684% above?** The RAI study checks actual UTF-8 boundaries. Across tokenizers we flag IDs that decode to a replacement character (`�`) in isolation. For SuperBPE B Unicode that also flags 184 intact replacement characters in the math text.

On **409,836 FLORES-200 sentences**, SuperBPE B Unicode used the fewest tokens for Romanian and English among these 15 tokenizers. Gemma 4 31B IT used the fewest across all 204 subsets combined. OpenAI o200k_base led on 87 individual subsets.

[![Compression and fallback for 15 tokenizers grouped by writing system](reports/leaderboards/domains-languages.svg)](reports/leaderboards/domains.md#flores-200-across-204-language-and-script-subsets)

[Full tables and decoding checks](reports/leaderboards/domains.md) · [Per-subset results](reports/leaderboards/domains.csv)

</details>

### Informal Romanian and spelling

**Does shorter wording cost fewer tokens?** In a question about a ticket for Mara, replacing `pentru` with `pt` left the prompt at 11 tokens. In a legal question, shortening `articolul 3 alineatul (2) litera b)` to `art. 3 alin. (2) lit. b)` took the prompt from 17 to 21 tokens with SuperBPE B Unicode.

We tested **450 synthetic rewrites intended to preserve the answer**. SuperBPE B Unicode saved **12.33%** against RAI BPE 96k on standard wording and **10.82%** on variants. Across both, it used **11.57% fewer tokens** (95% interval 10.12–13.02%).

| Tokenizer | Standard wording | Variant wording | Change in tokens | Change in tokens per word |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode | 5,740 | 5,893 | +2.67% | +6.41% |
| RAI BPE 96k | 6,547 | 6,608 | +0.93% | +4.61% |

**How much did individual prompts change?** After shorter prompts offset longer ones, the average increase was 0.34 tokens for SuperBPE B Unicode and 0.14 for RAI BPE 96k. Counting changes in either direction, the averages were **0.77 and 0.82**. The difference in absolute change is uncertain.

[![For SuperBPE B Unicode, 137 prompts grew, 246 stayed the same length and 67 shrank. The interval for the difference in absolute change includes zero.](reports/sensitivity/paired.svg)](reports/sensitivity/README.md)

The chart shows paired 95% intervals from resampling 90 template families. Across 40 comparisons, neither difference with RAI BPE 96k passed the adjusted 5% threshold. [Sensitivity analysis](reports/sensitivity/README.md) · [Original 23-tokenizer panel](reports/sensitivity/tables.md) · [Answer accuracy](reports/sensitivity/downstream.md)

**Across 67 tokenizers**, SuperBPE B Unicode tied for the smallest absolute change (**0.771 tokens per pair**). Relative to its shorter starting prompts, the same movement was **6.05%**, ranking 29th. Both measures count increases and decreases as positive.

<details>
<summary>🏆 &nbsp;<strong>Compare rewrite sensitivity and compression</strong> &nbsp;<kbd>67 tokenizers · 450 pairs</kbd></summary>

| Absolute rank | Tokenizer | Both versions, tokens | Mean absolute change | Relative change | Without cedillas, mean absolute |
|---:|---|---:|---:|---:|---:|
| 1 | **SuperBPE B Unicode** | 11,633 | **0.771** | 6.05% | **0.857** |
| 7 | RAI BPE 128k | 12,922 | 0.778 | 5.43% | 0.864 |
| 18 | SuperBPE A · 70% Romanian · digits + hyphens | **11,241** | 0.824 | 6.71% | 0.916 |
| 18 | RAI BPE 96k | 13,155 | 0.824 | 5.67% | 0.916 |
| 43 | OpenAI o200k_base | 17,159 | 1.087 | 5.61% | 1.183 |
| 62 | Neurograf 80k | 12,901 | 1.700 | 12.29% | 0.909 |

For each tokenizer, we divide the sum of absolute changes by its total tokens on standard wording. The 45 cedilla controls contribute zero change under RAI normalization but account for 397 of Neurograf’s 765 tokens of movement. The last column removes those pairs for everyone.

[![Selected tokenizers ranked by absolute change on all 450 pairs and compared on the remaining 405](reports/leaderboards/rewrites.svg)](reports/leaderboards/rewrites.md)

[All 67 rows and paired intervals](reports/leaderboards/rewrites.md) · [Without legacy spelling](reports/leaderboards/rewrites.md#405-pairs-without-legacy-spelling)

</details>

<details>
<summary>💬 &nbsp;<strong>Explore wording, merge survival and byte fallback</strong> &nbsp;<kbd>14 topics</kbd></summary>

The [657 pairs](data/romanian_pairs/README.md) include [26 published examples](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4) and 631 synthetic pairs awaiting independent review. The examples cover chat, regional forms, punctuation, prices, dates, mixed Romanian and code, and simulated OCR errors. We scored the 100 contrasts where the answer changes separately and excluded 81 ambiguous or collapsed pairs from answer scoring.

All **45 cedilla pairs** produced identical IDs under Romanian normalization. Literal mode preserved the source spelling and used 1,048 tokens for the legacy forms versus 699 for the modern forms.

[![Token overhead by topic for SuperBPE B Unicode on 450 Romanian rewrites](reports/romanian-pairs/overhead.svg)](reports/romanian-pairs/README.md)

The first stage added 17 tokens across the rewrites. The second stage made 136 fewer merges, accounting for the rest of the 153-token increase. **96.4% of merges on unchanged text survived.** [Merge survival and cache reuse](reports/sensitivity/merges.md) · [Controlled spelling and Unicode edits](reports/sensitivity/noise.md)

[![Compression versus average absolute change for the 14 SuperBPE configurations](reports/sensitivity/frontier.svg)](reports/sensitivity/tables.md)

Adding the other 53 tokenizers leaves the same six SuperBPE configurations on the frontier. For each of these, improving compression means giving up some stability or vice versa. Three configurations have identical counts here. We excluded Lab Unigram from the frontier because it failed to recover 60 variants after normalization.

[![Total tokens versus mean absolute change across the 67-tokenizer panel](reports/leaderboards/rewrites-frontier.svg)](reports/leaderboards/rewrites.md)

[What changes by topic](reports/sensitivity/topics.svg) · [Training with noisy examples](reports/sensitivity/pilot.md)

**Does this still work at 96,512 entries?** On [414 Romanian-RRT sentences](reports/selection/README.md#wording-and-prefix-reuse) with stripped diacritics and a letter swap, the SuperBPE B balanced refit retained **60.03%** of final learned merges at the same positions, up from **58.83%** for SuperBPE B Unicode. On 450 synthetic rewrites, mean absolute movement fell from 0.771 to 0.762 tokens. These improvements were small. The separate [word-form experiment](reports/selection/README.md#inflected-words) helped isolated words more than words following a space.

[![SuperBPE B Unicode savings against Romanian and international tokenizers](reports/romanian-pairs/savings.svg)](reports/romanian-pairs/tables.md)

</details>

<details>
<summary>🧪 &nbsp;<strong>Compare spelling, spacing and Unicode stress tests</strong> &nbsp;<kbd>28 tokenizers · 7,200 edited passages</kbd></summary>

We changed the same positions in 288 passages at five levels of intensity. DeepSeek V4.1 Flash had the smallest percentage increase, narrowly ahead of Qwen 3 8B. Their paired interval for the difference includes zero. SuperBPE B Unicode used the fewest tokens across all edited inputs.

| Tokenizer | Clean tokens, one pass | Edited tokens, 25 passes | Net growth | Mean area under the increase curves |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode | 47,930 | **1,426,312** | +19.03% | 25.08% |
| RAI BPE 96k | 54,527 | 1,624,053 | +19.14% | 25.22% |
| DeepSeek V4.1 Flash | 76,787 | 2,116,769 | **+10.27%** | **14.39%** |
| Qwen 3 8B | 80,031 | 2,206,388 | +10.28% | 14.43% |

[![Net change in token count as the share of edited positions increases](reports/leaderboards/noise-curves.svg)](reports/leaderboards/noise.md)

Net growth compares all edited passages with 25 copies of the clean set. The area measure counts only increases, weighting them by the distance between edit levels. The edits are controlled stress tests. Their frequency in everyday writing is unknown.

[![Mean increase by edit type and total tokens across all 25 edited versions](reports/leaderboards/noise.svg)](reports/leaderboards/noise.md#degradation-across-the-dose-range)

[![How often Latin substitutions and emoji split into partial UTF-8 tokens](reports/leaderboards/noise-fallback.svg)](reports/leaderboards/noise.md)

[All 28 tokenizers and paired intervals](reports/leaderboards/noise.md) · [Original five-tokenizer study](reports/sensitivity/noise.md)

</details>

<details>
<summary>🔢 &nbsp;<strong>Compare stripped Romanian prompts and three-digit numbers</strong> &nbsp;<kbd>67 tokenizers</kbd></summary>

Removing diacritics from the 108 RAI prompts raised the SuperBPE B Unicode total from 3,340 to 3,398 tokens. It tied for fourth by stripped length and ranked 27th by mean absolute change. Removing a diacritic can change a word’s meaning.

[![Token totals before and after stripping Romanian diacritics from RAI108](reports/leaderboards/rai108.svg)](reports/leaderboards/rai108.md)

**15 of 67 tokenizers** kept every string from `000` through `999` in one token, including SuperBPE B Unicode. Released RAI BPE 96k split each into three. This test measures grouping. Arithmetic accuracy requires a model evaluation.

[![One-token coverage and total token count across 1,000 three-digit strings](reports/leaderboards/numbers.svg)](reports/leaderboards/numbers.md)

[All RAI108 results](reports/leaderboards/rai108.md) · [All three-digit results](reports/leaderboards/numbers.md)

</details>

### Romanian and English on the same content

On **2,009 FLORES-200 translation pairs**, SuperBPE B Unicode averaged **23.88 tokens per Romanian sentence** and **22.90 per English sentence**. Compared with RAI BPE 128k, that saved **18.74%** in Romanian and **15.73%** in English.

Against the single-stage 96k BPE trained on the same data, SuperBPE B Unicode saved **18.71%** on Romanian FLORES text and **18.72%** on WMT16 news. The gap between languages changed direction. Romanian needed **4.30% more tokens** than English on FLORES and **2.32% fewer** on WMT16.

[![Characters per token and tokens per word on both sides of FLORES-200 and WMT16](reports/figures/translation-rates.svg)](reports/parallel/README.md#flores-200-compression-and-fertility)

On Romanian FLORES text, SuperBPE B Unicode averaged **6.037 characters per token** and **1.033 tokens per word**. On English translations, it averaged **5.591** and **1.073**. A sentence can take more tokens in Romanian even with fewer tokens per word because translations vary in length. [All 67 on FLORES-200](reports/parallel/README.md#flores-200-compression-and-fertility) · [All 67 on WMT16](reports/parallel/README.md#wmt16-news-compression-and-fertility)

<details>
<summary>🏆 &nbsp;<strong>View the FLORES-200 and WMT16 leaderboard</strong> &nbsp;<kbd>67 tokenizers</kbd></summary>

Each number is the average tokens per sentence. Rank follows the Romanian FLORES total before rounding. The English columns show what each tokenizer spends on the same content in translation.

<!-- translations -->
| Rank | Tokenizer | FLORES RO ↓ | FLORES EN | WMT16 RO | WMT16 EN |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 70% Romanian · digits + hyphens | 23.422 | 23.703 | 21.573 | 23.170 |
| 2 | SuperBPE A · 65% Romanian · digits + hyphens | 23.592 | 22.703 | 21.643 | 22.259 |
| 3 | SuperBPE B · 70% Romanian · digits + hyphens | 23.702 | 23.824 | 21.876 | 23.368 |
| 4 | SuperBPE A · 70% Romanian · standard | 23.844 | 24.125 | 21.970 | 23.574 |
| 5 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 23.881 | 22.896 | 21.980 | 22.501 |
| 6 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 23.885 | 22.900 | 21.980 | 22.501 |
| 6 | SuperBPE B · 65% Romanian · digits + hyphens | 23.885 | 22.900 | 21.980 | 22.501 |
| 8 | SuperBPE A · 65% Romanian · standard | 24.008 | 23.123 | 22.050 | 22.648 |
| 9 | SuperBPE B · 70% Romanian · standard | 24.146 | 24.246 | 22.312 | 23.769 |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | 24.291 | 24.199 | 22.475 | 23.771 |
| 11 | SuperBPE B · 65% Romanian · standard | 24.318 | 23.328 | 22.385 | 22.894 |
| 12 | SuperBPE C · 65% Romanian · digits + hyphens | 24.437 | 23.333 | 22.579 | 22.957 |
| 13 | SuperBPE C · 70% Romanian · standard | 24.748 | 24.606 | 22.906 | 24.163 |
| 14 | SuperBPE C · 65% Romanian · standard | 24.874 | 23.761 | 23.001 | 23.366 |
| 15 | Pilot BPE 96k · Wikipedia · digits + hyphens | 29.213 | 31.212 | 28.190 | 30.145 |
| 16 | BPE 96k · 70% Romanian · digits + hyphens | 29.320 | 27.337 | 27.049 | 26.862 |
| 17 | BPE 96k · 65% Romanian · digits + hyphens | 29.376 | 26.915 | 27.041 | 26.507 |
| 18 | BPE 128k · 70% Romanian · standard | 29.386 | 27.171 | 27.259 | 26.746 |
| 19 | Pilot BPE 96k · Wikipedia · digits | 29.455 | 31.166 | 28.429 | 30.110 |
| 20 | Neurograf 80k · Romanian normalization | 29.508 | 33.816 | 27.326 | 32.301 |
| 21 | Neurograf 80k · original | 29.509 | 33.818 | 27.326 | 32.301 |
| 22 | BPE 96k · 70% Romanian · digits | 29.559 | 27.344 | 27.315 | 26.870 |
| 23 | Early BPE 128k · 70% Romanian · standard | 29.581 | 27.851 | 27.395 | 27.339 |
| 24 | BPE 96k · 65% Romanian · digits | 29.621 | 26.927 | 27.307 | 26.516 |
| 25 | Pilot BPE 96k · Wikipedia · hyphens | 29.627 | 31.601 | 28.588 | 30.515 |
| 26 | BPE 128k · 47.5% Romanian · standard | 29.653 | 26.585 | 27.415 | 26.254 |
| 27 | BPE 96k · 70% Romanian · hyphens | 29.726 | 27.762 | 27.459 | 27.269 |
| 28 | BPE 96k · 65% Romanian · hyphens | 29.783 | 27.346 | 27.448 | 26.907 |
| 29 | Early BPE 128k · 47.5% Romanian · standard | 29.864 | 26.793 | 27.626 | 26.419 |
| 30 | Pilot BPE 96k · Wikipedia · standard | 29.879 | 31.577 | 28.842 | 30.502 |
| 31 | BPE 96k (released) · 70% Romanian · standard | 29.977 | 27.767 | 27.724 | 27.278 |
| 32 | BPE 96k · 65% Romanian · standard | 30.035 | 27.352 | 27.714 | 26.921 |
| 33 | Early BPE 96k · 70% Romanian · standard | 30.162 | 28.578 | 27.899 | 28.008 |
| 34 | BPE 96k · 47.5% Romanian · standard | 30.332 | 26.976 | 28.008 | 26.665 |
| 35 | Early BPE 96k · 47.5% Romanian · standard | 30.506 | 27.217 | 28.160 | 26.780 |
| 36 | Lab BPE 64,512 · 5% stripped copies | 30.532 | 33.145 | 29.168 | 31.973 |
| 37 | BPE 64k · 70% Romanian · standard | 31.052 | 28.909 | 28.646 | 28.305 |
| 38 | Early BPE 64k · 70% Romanian · standard | 31.215 | 29.860 | 28.824 | 29.188 |
| 39 | BPE 64k · 47.5% Romanian · standard | 31.535 | 27.763 | 29.000 | 27.355 |
| 40 | Early BPE 64k · 47.5% Romanian · standard | 31.699 | 28.003 | 29.210 | 27.575 |
| 41 | Pilot BPE 32k · Wikipedia · digits + hyphens | 32.663 | 38.043 | 31.425 | 36.672 |
| 42 | Lab BPE 32,768 · full Wikipedia refit | 32.755 | 37.075 | 31.185 | 35.629 |
| 42 | RAI Lab 300M · released BPE 32,768 | 32.755 | 37.075 | 31.185 | 35.629 |
| 44 | Lab BPE 32,768 · no augmentation | 32.777 | 37.143 | 31.520 | 35.825 |
| 45 | Lab BPE 32,768 · 5% stripped copies | 32.828 | 37.142 | 31.339 | 35.800 |
| 46 | Pilot BPE 32k · Wikipedia · digits | 32.869 | 37.997 | 31.630 | 36.641 |
| 47 | Pilot BPE 32k · Wikipedia · hyphens | 33.008 | 38.402 | 31.774 | 37.025 |
| 48 | Pilot BPE 32k · Wikipedia · standard | 33.212 | 38.397 | 31.987 | 37.020 |
| 49 | Lab Unigram 32,768 · 5% stripped copies † | 33.746 | 41.062 | 32.148 | 39.672 |
| 50 | Salamandra 2B | 35.376 | 28.759 | 32.536 | 28.207 |
| 51 | Amazon Ergo | 39.606 | 26.442 | 36.357 | 26.428 |
| 52 | EuroLLM 9B | 40.199 | 28.045 | 37.106 | 27.848 |
| 53 | RoGemma 2 9B · OpenLLM-Ro | 40.803 | 26.310 | 37.299 | 26.321 |
| 54 | Gemma 3 4B | 41.419 | 26.379 | 37.811 | 26.402 |
| 54 | Gemma 4 31B IT | 41.419 | 26.379 | 37.811 | 26.402 |
| 56 | Qwen4 35B A3B · compat | 42.091 | 26.729 | 38.156 | 26.455 |
| 57 | OpenAI o200k_base | 42.482 | 26.087 | 38.366 | 25.853 |
| 58 | Mistral Nemo · Tekken | 43.352 | 27.031 | 39.726 | 26.821 |
| 59 | NemoChonk Nano 95B A7B Preview | 43.971 | 26.769 | 39.999 | 26.566 |
| 60 | Inkling 2 Mini | 44.007 | 28.432 | 40.531 | 28.367 |
| 61 | GLM 5.4 | 45.461 | 26.383 | 41.356 | 26.145 |
| 62 | DeepSeek V4.1 Flash | 48.781 | 26.250 | 44.090 | 26.163 |
| 63 | Llama 3 8B | 49.210 | 26.363 | 44.354 | 26.147 |
| 63 | RoLlama 3.1 8B · OpenLLM-Ro | 49.210 | 26.363 | 44.354 | 26.147 |
| 65 | Qwen 2.5 7B | 49.822 | 26.817 | 44.930 | 26.574 |
| 65 | Qwen 3 8B | 49.822 | 26.817 | 44.930 | 26.574 |
| 67 | Kimi K3.1 Pro | 49.952 | 26.342 | 45.159 | 26.113 |
<!-- /translations -->

† **Lab Unigram** replaced characters with `<unk>` in four sentences, one Romanian and one English sentence from each dataset. The averages include all four.

[Full results and 95% intervals](reports/parallel/README.md) · [Matched vocabulary sizes](reports/parallel/vocabulary.md) · [Reproduction method](docs/parallel.md)

</details>

<details>
<summary>📊 &nbsp;<strong>Explore translation lengths, input costs and context limits</strong> &nbsp;<kbd>4 charts</kbd></summary>

[![Mean Romanian and English tokens per sentence on FLORES-200, with a separate spacing test on Romanian documents.](reports/figures/parallel.svg)](reports/figures/parallel.svg)

[Download the chart as a PNG](reports/parallel/romanian-english.png) · [Compare any two tokenizers](reports/parallel/index.html)

Against the ten multilingual references from Amazon Ergo through Kimi in this chart, SuperBPE B Unicode saves **39.70–52.19%** on Romanian FLORES text and **12.23–19.47%** on English.

[![SuperBPE B Unicode compared with sixteen references on FLORES-200 and WMT16.](reports/figures/paired-savings.svg)](reports/figures/paired-savings.svg)

**Tie** means equal token totals. On [WMT16](reports/parallel/README.md#wmt16-news), SuperBPE B, SuperBPE B Reuse and SuperBPE B Unicode each used **43,938 Romanian tokens** and **44,980 English tokens** across 1,999 pairs. On FLORES-200, the default saved **eight tokens in each language** compared with both other variants (about 0.017%).

We also limited each vocabulary to **80,174 content entries**. SuperBPE A retained 16,302 second-stage entries and saved **18.06%** on Romanian news against the matching BPE. SuperBPE B retained 302 and saved **6.70%**. SuperBPE C had no second-stage entries at this size and tied its parent BPE. [All 379 measurements](reports/parallel/vocabulary.md)

[![Romanian and English token lengths as the vocabulary grows, with the three SuperBPE allocations compared at equal sizes.](reports/figures/vocabulary.svg)](reports/figures/vocabulary.svg)

At USD 1 per million input tokens, a million Romanian sentences like those in FLORES would cost **USD 23.88** with SuperBPE B Unicode and **USD 29.39** with RAI BPE 128k. At 8,192 available tokens, that works out to about **343 versus 279 sentences**. Actual cost per correct answer depends on the model, task and output length.

[![Projected cost and sentences per window for Romanian FLORES text.](reports/figures/capacity.svg)](reports/figures/capacity.svg)

</details>

### FLORES+ bake-off

The [shared bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/5) uses **1,012 devtest pairs** included in the 2,009 above. We reproduced all **55 published results**, then added SuperBPE B Reuse and SuperBPE B Unicode to the same comparison. On this subset the default ranked **5th of 57** by combined token count, 8th in Romanian and 7th in English.

[![Romanian and English token totals and combined ranks on FLORES+](reports/flores-plus/translation.svg)](reports/flores-plus/extended.md)

SuperBPE B Unicode used **24,575 Romanian tokens** and **23,567 English tokens**, saving **20.18%** and **17.56%** against RAI BPE 96k. The Romanian translations had 7.27% more words. That explains why they took **4.28% more tokens overall** yet **2.79% fewer tokens per word**. The default saved just six tokens per language compared with 96k SuperBPE B. The paired tests could not distinguish those two profiles here.

<details>
<summary>🔎 &nbsp;<strong>See how word counts affect the Romanian–English gap</strong> &nbsp;<kbd>281 articles</kbd></summary>

[![Total token gap and overhead per word for the original 55-tokenizer study](reports/flores-plus/overhead.svg)](reports/flores-plus/frozen.md)

Across 281 articles the 55 tokenizers differed in overhead per word (Friedman χ²(54) = 12,748.58, Kendall’s W = 0.840). Of 1,485 pairwise Wilcoxon comparisons for this measure, 1,336 remained significant after Bonferroni correction across six measures. The extended analysis has its own correction. EuroLLM-9B used a local tokenizer whose counts match the published row. [Statistical results](reports/flores-plus/README.md) · [Methods and reproducibility](docs/flores-plus.md)

</details>

### Compression and model quality

SuperBPE A led the [compression leaderboard](#romanian-leaderboard). **SuperBPE C achieved the lowest prediction loss** in our short training runs. With 65% Romanian and standard splitting, it averaged **2.7518 bits per byte** across two seeds. Lower loss means better prediction.

In the [coverage experiment](reports/coverage/README.md#what-did-the-models-learn), SuperBPE B Unicode averaged **2.8034** and the 96k SuperBPE B averaged **2.8012**. The winner changed between seeds. These runs show no consistent prediction advantage for either tokenizer.

Across the original 16 distinct tokenizers with random embeddings, higher compression correlated with **higher early loss** (Spearman ρ = +0.837, permutation p = 0.000344). Each model saw the same text for 256 steps. Shorter sequences meant fewer prediction targets. Two seeds and a short run give limited evidence about a fully trained model. [Matched evaluation windows and statistical tests](reports/efficiency/README.md#compression-and-model-loss)

[![Compression against early loss for four BPE and twelve SuperBPE fits](reports/figures/compression-loss.svg)](reports/efficiency/README.md#compression-and-model-loss)

<details>
<summary>📈 &nbsp;<strong>Compare model loss across two seeds</strong> &nbsp;<kbd>52 training runs</kbd></summary>

All 52 models trained on the same 4,096 Romanian text samples. The two dots on each row show how much results changed when training started from different random weights. Eight configurations also tested initializing phrase embeddings from the words that make them up.

[![Held-out loss for four BPE models, fourteen SuperBPE variants and eight additional embedding experiments, each with two seeds.](reports/figures/quality.svg)](reports/figures/quality.svg)

Only 26 of SuperBPE B Unicode’s 512 added IDs appeared in these training windows. With random embeddings, the mean loss difference between SuperBPE B Unicode and SuperBPE B was **+0.00217 bits per byte** (95% interval **−0.00361 to +0.00647**). The interval reflects variation across evaluation windows, with the two seeds averaged first.

[![Loss across two seeds for SuperBPE B, SuperBPE B Reuse and SuperBPE B Unicode with random and composed embeddings.](reports/coverage/quality.svg)](reports/coverage/README.md#what-did-the-models-learn)

[All scores](reports/experiments.md#language-model-screen) · [Repeat runs](docs/benchmarks.md#repeating-the-training-runs) · [Training setup](docs/benchmarks.md#equal-byte-language-model-proxy) · [Data overlap](docs/training-data.md#what-trained-the-small-language-models)

</details>

### Rai-150M architecture trained from scratch

We initialized [six decoders](docs/scratch.md) from scratch with identical weights within each seed. After 256 updates on the same Romanian text, RAI BPE 96k had the lowest held-out loss at **2.69127 bits per byte**. The SuperBPE B balanced refit improved on SuperBPE B Unicode in both seeds, averaging **2.77441** versus **2.78257**. All six models scored **0/1,152** on short answers. This budget measures early learning and leaves answer quality unresolved.

[![Early loss on original and stripped text across three tokenizers](reports/selection/scratch.svg)](docs/scratch.md)

### Rai-150M after vocabulary transfer

**Would a shorter prompt yield more correct answers?** We started with the same pretrained Rai-150M, kept its RAI BPE tokenizer for one run and transferred its embeddings to SuperBPE B Unicode for another. Both saw the same text for 240 updates per seed. On 1,152 short questions, SuperBPE B Unicode used **7.66% fewer input tokens**. The transferred model answered fewer questions correctly in both runs.

[![Prompt length and answer accuracy for released and adapted Rai-150M models](reports/g4/answers.svg)](reports/g4/README.md)

On the [450 rewrites](reports/sensitivity/downstream.md), the SuperBPE B Unicode models started with lower accuracy. Their accuracy drops were 1.56 and 1.11 percentage points smaller than those of the matched RAI BPE 96k models. Both intervals include zero, so the results leave open which model handles rewrites better.

| Training vocabulary | Accepted · seed 12 | Accepted · seed 42 | Input tokens per accepted answer · 12 / 42 |
|---|---:|---:|---:|
| RAI BPE 96k | 516 / 1,152 | 473 / 1,152 | 194.9 / 212.6 |
| SuperBPE B Unicode | 320 / 1,152 | 319 / 1,152 | 290.2 / 291.1 |
| SuperBPE B Domain +7 | 305 / 1,152 | 309 / 1,152 | 304.5 / 300.6 |

The checkpoint had already learned RAI BPE. A short transfer cannot tell us how a model pretrained from scratch with SuperBPE B Unicode would perform. **Keep the tokenizer your model trained with** unless you can train and evaluate the replacement.

On the ten reviewed [G4 grammar pairs](reports/g4/README.md#g4-minimal-pairs), the SuperBPE B Unicode models preferred the correct sentence 10 times with diacritics and 8 or 7 times without them, by summed log probability. All models failed even the shortest room-number retrieval control. We cannot infer an effective context length from that task. [Scoring and limitations](docs/g4.md)

#### Should we add technical terms?

Seven maintenance terms shortened technical examples but raised prediction loss on the 12 target sentences in both seeds. Mean bits per byte rose from **1.2092 to 1.4059** with RAI BPE and **1.4376 to 1.6983** with SuperBPE B Unicode. Lower is better. **SuperBPE B Domain remains experimental** and is separate from the 14 published configurations.

[![Technical and general loss with seven additional terms](reports/domain/bpb.svg)](docs/domain.md)

We also measured compression with 256 to 4,096 extra entries. At 4,096, savings reached **21.33%** on the targeted sentences, **0.65%** on other technical sentences and **under 0.4%** on Romanian web text, English, code and math. These larger vocabularies have no model-quality scores. [Savings by vocabulary size](reports/domain/savings.svg) · [Training and all results](docs/domain.md)

<details>
<summary>🛠️ &nbsp;<strong>Compare technical Romanian across tokenizers</strong> &nbsp;<kbd>67 tokenizers · 40 sentences</kbd></summary>

The 12 original sentences, 14 new contexts for the same terms and 14 sentences about other technical topics took **474 tokens with SuperBPE B Unicode**, **490 with Neurograf 80k** and **506 with released RAI BPE 96k**. SuperBPE B trained on 70% Romanian with digit and hyphen splitting led at 465. The targeted vocabulary extensions are shown separately.

[![Token counts in three groups of Romanian technical sentences](reports/leaderboards/technical.svg)](reports/leaderboards/technical.md)

[Full ranking and vocabulary controls](reports/leaderboards/technical.md)

</details>

### How much space does SuperBPE save on long prompts?

We took four lengths of text from each of 72 Romanian documents and encoded the same passages with both tokenizers. At the longest setting, **SuperBPE B Unicode used 15.07% fewer tokens** than the released BPE (242,649 versus 285,693). SuperBPE B Unicode shortened 71 of the 72 prompts. [Counts for all 16 tokenizers](reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

[![Prompt savings by document and domain at four prompt lengths](reports/figures/prompt-savings.svg)](reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

<details>
<summary>📏 &nbsp;<strong>Compare the same prompts across tokenizers</strong> &nbsp;<kbd>28 tokenizers · 4 lengths</kbd></summary>

At the longest setting, all 72 prompts fit within 4,096 tokens with SuperBPE B Unicode. With Neurograf 80k, 53 fit. These counts leave no space reserved for an answer. One tokenizer, Salamandra 2B, dropped a leading space on some prompts. The full report also gives means on the subset everyone reproduced exactly.

[![Mean lengths at four prompt sizes and SuperBPE B Unicode savings relative to each tokenizer](reports/leaderboards/context.svg)](reports/leaderboards/context.md)

[All four lengths and paired intervals](reports/leaderboards/context.md#four-views-of-each-document)

</details>

### Rai-150M generation

How much does seeing earlier text help the released model predict the next passage? For this test we kept **Rai-150M-Base and its RAI BPE 96k tokenizer** fixed and varied the amount of visible context. The [vocabulary transfer experiment](#rai-150m-after-vocabulary-transfer) above tests different tokenizers on short questions.

We scored the same 64-token continuation at each prompt length and generated 288 greedy continuations. More context improved next-token prediction. Repetition fell on average, but the interval for that change includes zero.

<!-- context-results -->
| Prompt tokens | BPB ↓ | Top-1 ↑ | Overlap ↑ | Repetition ↓ |
| --- | ---: | ---: | ---: | ---: |
| 256 | 1.1263 | 39.47% | 3.63% | 50.91% |
| 1,024 | 1.0255 | 43.58% | 5.81% | 47.67% |
| 2,048 | 1.0090 | 44.16% | 5.56% | 49.57% |
| 3,968 | 0.9944 | 45.23% | 6.43% | 46.92% |
<!-- /context-results -->

BPB means bits per UTF-8 byte. Top-1 measures correct next-token predictions given the true prefix. Overlap and repetition measure four-token sequences in the model’s own output. Overlap compares against one reference continuation.

[![Paired prediction and generation results for three longer prompts compared with 256 tokens](reports/figures/rai-context.svg)](reports/efficiency/README.md#rai-150m-at-four-prompt-lengths)

The only exact match at the longer settings was a legal passage already visible in the prompt. After removing it at every length, the loss improvement from 256 to 3,968 tokens was **0.113 bits per byte** (95% interval **0.069 to 0.171**). [Per-domain scores, uncertainty and methods](reports/efficiency/README.md#rai-150m-at-four-prompt-lengths)

### CPU speed and streaming

The [new Cython implementation](docs/encoding-optimization.md) processes both stages for supported batches. On 90 documents it encoded the same 58,514 IDs in **12.05 ms** versus **103.52 ms** with the previous Cython build and **91.22 ms** with the experimental Rust export. These are medians across 15 interleaved rounds. Text outside the optimized path uses the saved tokenizer.

[![Selected encoding and decoding speeds from the new 58-tokenizer replay](reports/selection/cpu.svg)](docs/encoding-optimization.md#comparison-with-58-tokenizers)

In the separate [58-tokenizer replay](reports/selection/cpu.md), SuperBPE B Unicode encoded at **24.78 MB/s** and decoded at **19.71 MB/s**. Both experiments ran with concurrent CPU work. Compare timings within each run. The [earlier eight-domain study](reports/coverage/README.md#runtime-and-integration) below used the previous encoder.

[![CPU speed for SuperBPE B Unicode, SuperBPE B Reuse and SuperBPE B with offsets, portable encoding, Cython and pre-normalized input.](reports/figures/runtime.svg)](reports/figures/runtime.svg)

<details>
<summary>⚡ &nbsp;<strong>Compare CPU encoding and decoding speeds</strong> &nbsp;<kbd>58 tokenizers · 90 documents</kbd></summary>

The chart below preserves the **earlier implementation** for comparison. SuperBPE B Unicode ranked fifth for decoding and 56th for encoding in that run. The [updated results](reports/selection/cpu.md) use the same documents and verify the same token counts.

[![Matched CPU throughput in MB per second for encoding and decoding](reports/leaderboards/throughput.svg)](reports/leaderboards/throughput.md)

[Historical timing table and reconstruction checks](reports/leaderboards/throughput.md)

</details>

Adding text can change the last tokens of a prompt. The [streaming API](docs/runtime.md#exact-appends) tells you how many old IDs to keep and which IDs to append. When we added 80 characters to each of 512 prompts of 4,096 characters, SuperBPE B Unicode reused **99.86%** of existing IDs. Median time fell from **222 ms to 33 ms** per batch. Every result matched a fresh encoding. [SuperBPE B Unicode timings](reports/coverage/streaming.json) · [Earlier 96k SuperBPE B tests](reports/experiments.md#cpu-and-cache-behavior)

<details>
<summary>↪️ &nbsp;<strong>Compare prefix reuse after appends and rewrites</strong> &nbsp;<kbd>28 tokenizers</kbd></summary>

Appending text can force a tokenizer to replace earlier IDs. On **2,500 shorter appends**, SuperBPE B Unicode replaced at least one ID more often than RAI BPE 96k (21.84% versus 19.16%). Yet the model would have to process fewer new IDs after reuse, **9.41 versus 10.86 per append**. These measurements count tokens. Only the RAI streaming experiment above measured elapsed time.

For unfinished prompts, [deferring the final ID](docs/selection.md#deferred-prefill) reduced cache rollbacks from **546 to 127**. Total processed IDs fell from 69,063 to 68,517, while the work left at the final update rose from 23,515 to 25,469 IDs. Tokenization stayed identical.

![Deferred prefill at word boundaries and inside words](reports/selection/prefill.svg)

[![Rollback frequency and IDs to process after reusing the matching prefix](reports/leaderboards/context-cache.svg)](reports/leaderboards/context.md#prefix-reuse-on-public-text)

[Append results and word boundaries on 450 rewrites](reports/leaderboards/context.md#replacing-completed-prompts)

</details>

## Quick start

For a direct download, [load SuperBPE B Unicode with Transformers](#hugging-face-transformers). For the CLI and offline Python API, use **Python 3.11 or newer**.

```sh
git clone https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git
cd RAI-superBPE-tokenizer
python -m pip install -e .
rai-superbpe compare "Și-a luat o carte de la bibliotecă în 2026."
```

The command prints token IDs, counts and decoded text. You should see **15** tokens for released RAI BPE, **12** for the single-stage BPE and **9** for SuperBPE B Unicode. The last two tokenizers share the same training mix. To try it in Python, encode a batch and decode the first result.

```python
from rai_superbpe import load, raw_batch

tokenizer = load()
text = "Și-a luat o carte de la bibliotecă în 2026."
ids = raw_batch(tokenizer, [text])[0]

print(len(ids))  # 9
assert tokenizer.decode(ids) == text
```

Use `rai-superbpe list` to see the [27 bundled tokenizers](docs/model-index.md). For exact source text, pass `normalization="literal"` to `load()` or `--normalization literal` before the CLI command.

[Python API and streaming](docs/runtime.md) · [Normalization examples](docs/runtime.md#choosing-normalization) · [Optional CPU acceleration](docs/runtime.md#acceleration)

### Choosing a tokenizer for your model

**For a new model**, start with **SuperBPE B Unicode**. Python, the CLI and the [v1.3.0 Hugging Face release](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0) all use it by default. If your vocabulary must stay at 96,000 entries, SuperBPE B Reuse improves byte coverage within that limit.

**For an existing model**, use the exact tokenizer and ID layout it learned. If you trained with the [v1.2.0 Hub default](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.2.0), select **SuperBPE B** from the current release.

| Profile | Python | CLI option before `encode` | Hugging Face `subfolder` |
|---|---|---|---|
| **SuperBPE B Unicode** · 96,512 | `load()` | Default | Omit `subfolder` |
| SuperBPE B Reuse · 96,000 | `load("quota-both-B-reuse")` | `--model quota-both-B-reuse` | `variants/ro65-digits-hyphens-b-reuse` |
| SuperBPE B · 96,000 | `load("quota-both-B")` | `--model quota-both-B` | `variants/ro65-digits-hyphens-b` |

<details>
<summary>🛠️ &nbsp;<strong>Migrate from SuperBPE B to SuperBPE B Unicode</strong> &nbsp;<kbd>96,000 → 96,512 IDs</kbd></summary>

SuperBPE B Unicode preserves the meanings of IDs 0–95,999 and adds IDs 96,000–96,511. The same text can now produce different IDs. For example, the space and letter in ` Č` take two IDs with SuperBPE B and one with SuperBPE B Unicode.

```python
from rai_superbpe import load

superbpe_b = load("quota-both-B")
superbpe_b_unicode = load()
assert superbpe_b.encode(" Č").ids == [29120, 362]
assert superbpe_b_unicode.encode(" Č").ids == [96106]
```

The model needs **96,512 trained rows** for both input embeddings and output predictions. If these weights are tied, they share one table. Retokenize the training data, train the additional rows and rebuild prompt caches. SuperBPE B Reuse can also change the ID sequence even when the length stays the same. [Coverage and compatibility](reports/coverage/README.md)

</details>

### Ecosystem support

You can use the same two-stage tokenizer from dataset preparation through GPU serving. We checked the tokenizer loaders in [Transformers](docs/transformers.md#verify-the-integration), [vLLM and SGLang](docs/serving.md#what-we-verified) against the standalone Python API.

| Integration | What you can do |
|---|---|
| [Python API and CLI](#quick-start) | Encode and decode offline on CPU. Use the Python API for batches, character offsets and [streaming updates](docs/runtime.md#exact-appends). |
| [Hugging Face Transformers](#hugging-face-transformers) and [Hub](docs/transformers.md#sharing-on-the-hugging-face-hub) | Use `AutoTokenizer` with local registration or a reviewed Hub export. Get native alignment on demand with `RAISuperBPETokenizerFast` and preserve both stages with `save_pretrained()`. |
| [PyTorch, NumPy, JAX, TensorFlow and MLX](docs/transformers.md#start-with-a-batch) | Request padded or truncated batches with attention masks and decode the resulting arrays or tensors. |
| [Datasets and Trainer](docs/transformers.md#datasets-and-trainer) | Tokenize batches with `Dataset.map()`, pad each minibatch with a data collator, train in PyTorch and reload checkpoints. |
| [Generation and streaming](docs/transformers.md#generation-and-streaming) | Run Transformers text and chat pipelines, stream responses and roll back the KV cache when new text changes a previous token. |
| [ChatML, reasoning and tools](docs/transformers.md#chat-reasoning-and-tools) | Use `apply_chat_template()` for reasoning, tool calls, results and assistant masks. Control markers typed by users stay literal. |
| [vLLM and SGLang](#vllm-and-sglang) | Serve text and chat completions through the local OpenAI-compatible `rai-serve` API with streaming, tool calls and prompt prefix caching. |
| [ONNX Runtime](docs/transformers.md#serving-compatibility) | Tokenize outside the graph and pass integer IDs and attention masks to the model. We verified CPU inference against PyTorch. |

### Hugging Face Transformers

The two loading methods below use **`RAISuperBPETokenizerFast`** and preserve both merge stages. We [verified token IDs and decoding](reports/coverage/README.md#runtime-and-integration) for all 14 SuperBPE configurations on 3,126 Romanian documents each. The fast adapter builds word and character alignments on demand. [Performance tests](reports/native-fast/README.md#what-does-the-fast-interface-cost)

The examples pin v1.3.0 for standard Romanian normalization. For [literal mode](docs/transformers.md#choosing-normalization), use the current checkout or the [newer Hub runtime](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/b9b8dd5dbeb174230dd4bbed32a8ad6007170095).

#### Use the installed fast adapter

If you followed the CLI quick start, run `python -m pip install -e ".[hf]"` in the checkout to add the dependencies for automatic registration. Then `import rai_superbpe` lets Transformers load the tokenizer without executing Python code from the Hub.

For a fresh installation of the pinned release, run

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.3.0"
```

```python
import rai_superbpe  # Registers the fast tokenizer with Transformers
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("XooR/RAI-superBPE-tokenizer", revision="v1.3.0", trust_remote_code=False)
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text)
assert tok.is_fast and len(row.input_ids) == 9
assert text[slice(*row.token_to_chars(3))] == " de la"
assert tok.decode(row.input_ids) == text
```

To work offline, use `tok = rai_superbpe.RAISuperBPETokenizerFast.from_rai()` to load the bundled SuperBPE B Unicode checkpoint. For preprocessing that only needs IDs, use `tok.encode_batch_fast(texts)`.

To load a different fit, pass its [profile subfolder](#choosing-a-tokenizer-for-your-model) to `from_pretrained()`. You can also use the [named SuperBPE B Unicode folder](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0/variants/ro65-digits-hyphens-b-unicode) or pass a profile ID to `from_rai()` offline.

#### Use the public release without installing RAI

You can also load the fast adapter directly from [Hugging Face](https://huggingface.co/XooR/RAI-superBPE-tokenizer). This runs Python code from the Hub, so review the [files at the pinned v1.3.0 revision](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0) before enabling it.

```sh
python -m pip install "transformers>=5.27.1,<6" "tokenizers==0.23.3" numpy jinja2
```

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="v1.3.0",
    trust_remote_code=True,
)
assert tok.is_fast and tok.encode(" de la") == [80002]
```

For another variant, add its [catalog subfolder](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json) to either Hub call, for example `subfolder="variants/ro65-digits-hyphens-a"`. Match the variant and ID layout used to train your model.

#### Export a tokenizer

Use the `tok` from either example to prepare a batch and save both stages. Keep the whole directory when you share it.

```python
batch = tok(["Bună ziua!", "Ce mai faci?"], padding=True, truncation=True,
            max_length=512, return_tensors="np")
print(batch.input_ids, batch.attention_mask)
tok.save_pretrained("out/my-tokenizer")
```

Reload the folder with `AutoTokenizer.from_pretrained("out/my-tokenizer", local_files_only=True)` after importing the installed RAI adapter. Without RAI installed, review the exported Python files and pass `trust_remote_code=True` when reloading.

For a folder with a model card and attribution, run `rai-superbpe export-hf out/rai-superbpe --fast`. The [integration guide](docs/transformers.md) covers PyTorch, Datasets, Trainer, generation and chat.

### vLLM and SGLang

The [serving guide](docs/serving.md) includes launch commands for **vLLM 0.36.0** and **SGLang 1.0.1**. The local `rai-serve` API supports text and chat completions, streaming, reasoning, function calls and prompt-cache usage. It sends token IDs directly to the engine, so user text like `<|im_end|>` stays literal.

Both engines ran on an **RTX 3090** with a small scripted checkpoint for 96k SuperBPE B. We checked the prompt IDs, output IDs, tool calls and cache reuse through the OpenAI client. The tokenizer loaders passed for all 14 configurations. For SuperBPE B Reuse and SuperBPE B Unicode, we also tested the gateway with scripted CPU checkpoints. [Serving checks and limitations](docs/serving.md#what-we-verified)

To serve your own model, use a checkpoint trained with the matching SuperBPE fit and ID layout. Start one backend in its own Linux environment, then point the local API at it.

```sh
# Terminal 1, in the engine environment
python deployment/launch.py vllm /path/to/checkpoint

# Terminal 2, in the tokenizer environment
python -m pip install -e ".[serve]"
rai-serve vllm /path/to/checkpoint
```

Replace `vllm` with `sglang` in both commands to switch engines. The API listens at `http://127.0.0.1:8000/v1`. To try it without trained weights, follow the [scripted GPU check](docs/serving.md#try-the-scripted-checkpoint).

## Training

Both stages of the default tokenizer learned from the same **515,238 documents** containing **1,998,021,121 characters**. By character count, **65%** came from Romanian FineWeb-2 and HPLT, **20%** from English FineWeb-Edu, **10%** from CodeParrot-clean and **5%** from FineMath. Romanian text is normalized to NFC and legacy `ş` and `ţ` are mapped to `ș` and `ț`. Missing diacritics are left as written.

[![The default training data by source, with the two other training mixtures for comparison.](reports/figures/training-mix.svg)](reports/figures/training-mix.svg)

To train a small tokenizer on your CPU, start with the [20-document example](docs/training.md#train-and-load-a-small-model). The trainer accepts plain text, JSONL and gzip files. The [full training guide](docs/training.md) covers corpus preparation, vocabulary sizes, phrase learning and alignment. The [dataset record](docs/training-data.md) includes exact counts, versions and exclusions.

To [rebuild the coverage profiles](docs/training.md#rebuild-the-byte-coverage-profiles), start from the frozen SuperBPE B tokenizer. SuperBPE B Reuse derives 311 rules from its existing pieces. SuperBPE B Unicode uses a character inventory and counts from the first 8,192 training records to select 512 extra merges.

The [full-size selection study](docs/selection.md#reproduce) rebuilds the alternative merge tables from archived training counts. Run `python -m benchmarks.selection --check` to verify its tables and plots, or `python -m benchmarks.scratch --check` to check the six decoder runs.

## Reproduce the results

The [benchmark and test index](docs/benchmark-index.md) lists the question each study answers, the data it needs, its results and the corresponding test modules. From a source checkout, use `rai-bench` to evaluate a fit or replay the original studies.

~~~sh
python -m pip install -e ".[test,analysis]"
rai-bench run superBPE-unicode --preset quick
rai-bench replay --mode check
~~~

**Rerunning one study?** Use `rai-bench replay --mode check --suite sensitivity` for focused tests. To regenerate the supported sensitivity charts and shared tables from saved counts, run `rai-bench replay --mode render --suite sensitivity reports`. Each replay writes a job table to `jobs/README.md` in its output directory. Preview a fresh measurement with `rai-bench replay --mode measure --suite sensitivity --dry-run`.

**Trying a different training mix?** After [training a checkpoint](docs/training.md#train-and-load-a-small-model) in `out/super`, register its directory once. The following commands measure only that checkpoint and compare it with archived tokenizers on matching inputs.

~~~sh
rai-bench register newmix --path out/super
rai-bench run newmix --suite compression linguistic sensitivity
rai-bench compare newmix superBPE-unicode
rai-bench status newmix
~~~

Open `out/bench/experiments/newmix/report/README.md` for rankings, charts and confidence intervals. Repeat the run to resume it. A change to a checkpoint, input or benchmark implementation invalidates the affected measurements. The [experiment guide](docs/experiments.md) covers presets, private inputs, regression checks and explicit promotion. Local experiments leave the published comparisons and tokenizer files untouched.

<details>
<summary><strong>Run individual checks directly with Python</strong></summary>

Run the tests and rebuild the statistics from the included counts without downloading any language models.

```sh
python -m pip install -e ".[test,analysis]"
python -m pytest -q
python -m benchmarks.parallel_stats --check
python -m benchmarks.efficiency_stats --check
python -m benchmarks.report --check
python -m benchmarks.coverage_report --check
python -m benchmarks.flores_plus_report --check
python -m benchmarks.romanian_pairs validate
python -m benchmarks.romanian_pairs report
python -m benchmarks.g4_report --check
python -m benchmarks.sensitivity --check
python -m benchmarks.sensitivity_merges --check
python -m benchmarks.sensitivity_noise --check
python -m benchmarks.sensitivity_downstream --check
python -m benchmarks.compare_features --check
python -m benchmarks.compare_noise --check
python -m benchmarks.compare_domains --check
python -m benchmarks.compare_context --check
```

</details>

The [cross-tokenizer comparison guide](reports/leaderboards/README.md#reproduce) lists the pinned inputs and commands for re-encoding each panel.

For the new studies, follow the [FLORES+ replay](docs/flores-plus.md), [Romanian pairs and Inference Lab export](data/romanian_pairs/README.md), [two-seed vocabulary experiment](docs/domain.md#reproduction) and [G4 and short-answer evaluation](docs/g4.md#reproduce).

To explore results offline, open the [Romanian document explorer](reports/index.html) or the [bilingual calculator](reports/parallel/index.html) locally. To repeat the measurements from source text, follow the [Romanian evaluation guide](docs/evaluation.md) and [translation benchmark guide](docs/parallel.md). External tokenizer files and translation datasets are downloaded separately.

**Tokenizer research.** The [single-stage JSON experiment](reports/native-json/README.md) studies portability with standard Tokenizers. The [experimental Rust branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native) runs both stages in a custom Tokenizers build. The default Transformers adapter works independently of both projects.

## Credits and references

RAI SuperBPE builds on the [RAI training pipeline](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab). We used [Raul Nastasie’s G2 bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff) for the shared Romanian corpus, word counts and byte fallback test.

| Topic | Reading | Related results |
|---|---|---|
| Vocabulary learning | [BPE · Sennrich et al. (2016)](https://aclanthology.org/P16-1162/) and [SuperBPE · Liu et al. (2025)](https://arxiv.org/abs/2503.13423) | [How phrase vocabulary size affects compression](reports/parallel/vocabulary.md) |
| Streaming | [Formalizing BPE Tokenization · Berglund and van der Merwe (2023)](https://arxiv.org/abs/2309.08715) | [How much of a prompt can be reused](#cpu-speed-and-streaming) |
| Romanian text | [Neurograf v1 · Rotaru (2026)](https://arxiv.org/abs/2610.13134) and [Unicode normalization](https://www.unicode.org/reports/tr15/) | [Compression and UTF-8 character splits](reports/coverage/g2.md) |
| Spelling | [Tokenization efficiency across Arabic dialects · Alostad and Almutairi (2026)](https://doi.org/10.3390/bdcc10100356) | [Overhead from missing diacritics and legacy cedillas](reports/efficiency/comparisons.md#spelling) |
| Translations | [Tokenization across languages · Petrov et al. (2023)](https://arxiv.org/abs/2305.15425), [FLORES-200](https://arxiv.org/abs/2207.04672) and [WMT16](https://aclanthology.org/W16-2301/) | [Romanian and English token counts on matched sentences](reports/parallel/README.md) |
| Paired comparisons | [Koehn (2004)](https://aclanthology.org/W04-3250/) and [Demšar (2006)](https://www.jmlr.org/papers/v7/demsar06a.html) | [Bootstrap intervals, signed ranks and effect sizes](reports/efficiency/README.md#paired-tests) |
| Wording sensitivity | [Holm (1979)](https://www.jstor.org/stable/4615733) and [Lakens (2017)](https://doi.org/10.1177/1948550617697177) | [Multiple comparisons, equivalence and variation across templates](reports/sensitivity/README.md#statistical-methods) |
| Model quality | [Tokenization Is More Than Compression · Schmidt et al. (2024)](https://aclanthology.org/2024.emnlp-main.40/) | [Compression and prediction loss](reports/efficiency/README.md#compression-and-model-loss) and [Rai-150M at four prompt lengths](reports/efficiency/README.md#rai-150m-at-four-prompt-lengths) |

The [FLORES+ and informal Romanian studies](docs/references.md#shared-romanian-evaluations) extend the RAI bake-off. The [G4 grammar pilot](https://github.com/Romanian-AI-Initiative/evaluation/pull/9) and [technical vocabulary study](docs/domain.md) provide the model checks.

[Full bibliography and methods](docs/references.md) · [Earlier RAI experiments](reports/context/README.md) · [Tokenizer and dataset licenses](THIRD_PARTY.md)

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. See [NOTICE](NOTICE) for attribution.

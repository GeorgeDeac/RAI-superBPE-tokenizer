# RAI SuperBPE

[![Hugging Face tokenizers](https://img.shields.io/badge/Hugging%20Face-Tokenizers-FFD21E?logo=huggingface&logoColor=FFD21E&style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer) [![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315EA8?style=flat-square)](LICENSE)

RAI SuperBPE is a two-stage tokenizer developed at [capablanca.ai](https://capablanca.ai/) for the **[Romanian AI initiative (RAI)](https://www.romania-ai.com/)**.

The first stage uses byte pair encoding (BPE) to learn word fragments and whole words from UTF-8 bytes. The second learns to merge tokens across spaces. A common phrase like `de la` can then take a single token, leaving room for more Romanian text in the same context window.

On **3,126 Romanian documents**, the default **SuperBPE B Unicode + regional** used **15.68% fewer tokens** than released RAI BPE 96k. It averaged **4.97 characters per token** and **1.40 tokens per word**, compared with 4.19 and 1.66 for RAI BPE.

<!-- romanian-summary -->
| Romanian input | RAI BPE 96k tokens | SuperBPE B Unicode + regional tokens | Tokens saved | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| [3,126 Romanian documents](#romanian-documents) | 2,652,516 | 2,236,619 | **15.68%** | 14.61–16.75% |
| [2,009 FLORES-200 sentences](reports/parallel/README.md#flores-200) | 60,224 | 47,965 | **20.36%** | 19.94–20.77% |
| [1,999 WMT16 news sentences](reports/parallel/README.md#wmt16-news) | 55,420 | 43,934 | **20.73%** | 20.20–21.28% |
<!-- /romanian-summary -->

Each row compares identical Romanian inputs. We estimate the 95% intervals by resampling [whole documents](reports/comparison.md#paired-savings-for-the-default-tokenizer) or [articles](docs/parallel.md#reading-the-estimates) and comparing both tokenizers on each sample.

[Quick start](#quick-start) · [Features](#whats-new-since-rai-bpe-96k) · [Changelog](#changelog) · [Architecture](#how-superbpe-works) · [68-tokenizer leaderboard](#romanian-leaderboard) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Short answers](#rai-150m-after-vocabulary-transfer) · [Benchmarks](#benchmark-plots) · [Transformers](#hugging-face-transformers) · [Training](#training) · [Research](#tokenizer-research) · [References](#credits-and-references)

## What’s new since RAI BPE 96k

- **Romanian words and phrases.** [SuperBPE B Unicode + regional](#how-superbpe-works) can encode `Și-a` and `de la` in one token each. It also keeps [every three-digit string](reports/leaderboards/numbers.md) from `000` to `999` intact. RAI BPE 96k uses three tokens for each of those numbers.
- **Fewer split characters.** On the [G2 corpus](#byte-fallback-on-the-shared-g2-corpus), the default split 344 characters across tokens, compared with 4,650 for RAI BPE 96k. Mean byte fallback fell from **0.2052% to 0.0220%**.
- **Control over spelling.** By default, the tokenizer composes accents and maps legacy `ş/ţ` to `ș/ț`, including uppercase forms. It leaves missing diacritics alone. [Literal mode](docs/runtime.md#choosing-normalization) preserves the original bytes.
- **CPU speed.** On the [same 90 documents](reports/leaderboards/throughput.md), the optional Cython backend encoded at **13.12 MB/s** and decoded at **33.72 MB/s**. RAI BPE 96k reached 5.34 and 16.04 MB/s respectively.
- **Streaming prompts.** When we extended 512 cached prompts, [incremental updates](#cpu-speed-and-streaming) reused **99.86%** of existing IDs and ran **4.20× as fast** as encoding each prompt from scratch. Both methods returned identical IDs.
- **Training tools.** Train BPE and SuperBPE on the same text, [keep shared token IDs](docs/runtime.md#encoding-and-decoding) and [initialize phrase embeddings](docs/runtime.md#initializing-a-new-model) from their component tokens.
- **[Ecosystem support](#ecosystem-support).** The package supports Hugging Face Hub, Transformers, Datasets, PyTorch, NumPy, JAX, TensorFlow, MLX and ONNX Runtime. The [serving guide](docs/serving.md#what-we-verified) covers vLLM and SGLang.

## Changelog

### What changed in v1.5.0

**SuperBPE B Unicode + regional keeps the same 98,304 IDs and default encoding as v1.4.0.** Existing models can upgrade without retokenizing their data.

- [Optional UTF-8 boundary repair](#recovering-characters-with-existing-ids) avoids some split characters without adding tokens. It is off by default. Enabling it can change ID sequences, so keep the setting consistent across training, inference and cached prompts.
- [New comparisons](#what-the-extra-vocabulary-buys) measure translation cost, vocabulary use, Unicode and regional coverage, and Romanian word boundaries. The [decoder study](#learning-merges-from-predictable-bytes) compares 19 settings across two seeds each. The alternative fits remain research checkpoints.
- The [Unicode explorer](#explore-the-bytes) shows how the tokenizer builds each piece from bytes. The [research suite](#tokenizer-research) lets you rerun measurements or regenerate figures from saved results.

### What changed in v1.4.0

**SuperBPE B Unicode + regional** became the [default tokenizer](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.4.0). It preserved the meanings of IDs 0–96,511 and added [1,280 Unicode and 512 regional merges](#how-the-98304-entries-were-built), bringing the vocabulary to **98,304 entries**.

- Compared with SuperBPE B Unicode, it saved **3,570 tokens** across 807 Romanian documents. The other 2,319 kept the same length. On [five regional languages](reports/selection/README.md#translation-held-out-text-and-proxy-training) it saved **15.88%** overall.
- Mean [G2 byte fallback](#byte-fallback-on-the-shared-g2-corpus) fell from **0.0411% to 0.0220%**. The new rules encode `🙂` in one token instead of three.
- The release added [literal mode](docs/runtime.md#choosing-normalization) and a faster [CPU encoder](#cpu-speed-and-streaming). The optional Cython encoder ranked sixth of 59 on the 90-document test.

**Using an existing model?** Keep the tokenizer and ID layout it learned. [Choose a compatible version or migrate](#choosing-a-tokenizer-for-your-model).

<details>
<summary>📊 &nbsp;<strong>Why choose this vocabulary?</strong> &nbsp;<kbd>12 candidates tested</kbd></summary>

The [selection study](reports/selection/README.md) compares 12 candidates with the previous default, released RAI BPE 96k and Neurograf 80k. The combined Unicode and regional extensions preserve existing ID meanings and reduce both token count and byte fallback.

| Tokenizer | Active IDs | Romanian tokens ↓ | G2 fallback ↓ | Overhead without diacritics ↓ |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode · v1.3.0 | 96,512 | 2,240,189 | 0.04108% | +0.986% |
| SuperBPE B balanced refit | 96,512 | 2,238,571 | 0.04107% | **+0.869%** |
| SuperBPE B Unicode +1,792 | 98,304 | 2,239,829 | **0.02128%** | +0.986% |
| **SuperBPE B Unicode + regional** · default | 98,304 | 2,236,619 | 0.02198% | +1.006% |
| SuperBPE B balanced + extensions | 98,304 | **2,235,001** | 0.02197% | +0.889% |

The [Unicode-only extension](docs/unicode-upgrade.md) had slightly lower byte fallback. The balanced refit with both extensions saved another 1,618 Romanian tokens over the new default, but changed existing ID meanings and lengthened some documents. G2 informed these choices. See the [recipe and limitations](docs/selection.md).

[![Public savings, G2 fallback and the emoji substitution test](reports/selection/coverage.svg)](reports/selection/README.md)

On [Romanian FLORES-200 and WMT16](reports/selection/README.md#translation-held-out-text-and-proxy-training), SuperBPE B Unicode + regional saved 11 and 4 tokens respectively compared with SuperBPE B Unicode. SuperBPE B balanced + extensions used 96 and 21 more. The [broader emoji check](docs/unicode-upgrade.md) also exposed gaps that the synthetic substitutions missed.

</details>

### v1.3.0 · SuperBPE B Unicode became the default

Python, the CLI and the [Hugging Face root](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0) switched to **SuperBPE B Unicode**. IDs 0–95,999 kept their meanings. The 512 new IDs brought the vocabulary to **96,512**. Models trained with the previous default can still load SuperBPE B with `load("quota-both-B")`.

### v1.2.0 · Two ways to reduce byte fallback

[SuperBPE B Reuse and SuperBPE B Unicode](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.2.0/variants) brought the catalog to **14 configurations**. SuperBPE B Reuse moves token boundaries without changing token counts. SuperBPE B Unicode adds 512 merges that keep more characters intact. SuperBPE B remained the 96,000-entry default.

### v1.1.0 · Fast tokenizer for Transformers

All 12 original variants gained a [fast Transformers adapter](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/v1.1.0/README.md#hugging-face-transformers) with word and character alignment on demand. The installed package registers the adapter locally. Transformers users can also load it from a reviewed Hub revision.

### v1.0.0 · First release

The [original package](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/8f9c756ca1ff197d3162c0396a3691c9b6bd34c1/README.md) bundled 12 SuperBPE variants and 13 BPE tokenizers for offline use. The default **SuperBPE B** used **15.48% fewer tokens** than RAI BPE 96k on 3,126 Romanian documents. Both tokenizers had 96,000 entries.

## How SuperBPE works

Consider **“Și-a luat o carte de la bibliotecă în 2026.”** The released RAI tokenizer needs **15 tokens** for this sentence. The default SuperBPE tokenizer needs **9**.

1. **First stage · 80,000 entries.** The Romanian splitting rules let SuperBPE B keep `Și-a` together and group the digits of `2026` into `202` and `6`. At this point the sentence takes **12 tokens**.
2. **Second stage · 16,000 base merges.** Each pair in the original SuperBPE B fit appeared in at least 100 training documents. In this example, `o carte` becomes one token, `de la` becomes another, and the token for `în` absorbs the space before the year. Those three merges bring the count down to **9**.

**The default adds 2,304 rules to the second stage.** Two Unicode extensions help keep characters intact. We learned the final 512 merges separately from six Wikipedia editions. For example, `нд` now takes one token. The sentence above still takes nine. [How the 98,304 entries were built](#training)

Each block below represents one token. Dots mark spaces.

[![The example sentence splits into 15 tokens with released RAI BPE, 12 with the matching single-stage BPE and 9 with SuperBPE B Unicode + regional.](reports/figures/segmentation.svg)](reports/figures/segmentation.svg)

Each of the [12 original SuperBPE variants](docs/model-index.md) has **96,000 vocabulary entries**. SuperBPE A reserves 32,000 for the second stage, SuperBPE B reserves 16,000 and SuperBPE C reserves 8,000. We trained each with either 65% or 70% Romanian text by character count, using standard splitting or the Romanian digit and hyphen rules. All three coverage profiles extend the same SuperBPE B fit with digit and hyphen splitting. In the leaderboard, **65% Romanian base** describes that original sample. The separate Wikipedia excerpts are excluded from the percentage.

## Romanian leaderboard

**SuperBPE takes the first 15 places** on 3,126 Romanian Wikipedia articles, books and legal documents. SuperBPE A leads with **15.73% fewer tokens** than the released RAI BPE 96k.

SuperBPE B Unicode + regional came second, just **1,352 tokens** behind SuperBPE A (0.06%). The [paired interval](reports/comparison.md#paired-savings-for-the-default-tokenizer) includes a tie. The default kept all 1,000 three-digit strings intact, compared with 798 for SuperBPE A.

The table shows selected rows from the full ranking of 68 tokenizers. **Fertility** counts tokens per whitespace word. **Compression rate** counts Unicode characters per token. Both use the full text, including repeated spaces. A negative percentage means fewer tokens than the released RAI tokenizer. Equal totals share a rank. [Paired comparisons for all 68](reports/efficiency/comparisons.md#romanian-documents)

<!-- highlights -->
| Rank | Tokenizer | Tokens ↓ | Tokens / word ↓ | Chars / token ↑ | vs RAI 96k |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | 4.969 | -15.73% |
| 2 | **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 2,236,619 | 1.397 | 4.966 | -15.68% |
| 3 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | 4.960 | -15.58% |
| 4 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | 2,240,189 | 1.399 | 4.958 | -15.54% |
| 5 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 5 | SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 7 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | 4.953 | -15.46% |
| 8 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | 4.895 | -14.45% |
| 9 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | 4.890 | -14.37% |
| 16 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | 4.388 | -4.57% |
| 20 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | 4.280 | -2.16% |
| 27 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | 4.187 | Reference |
| 31 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | 4.036 | +3.75% |
| 40 | Neurograf 80k · original | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 45 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 49 | OpenAI o200k_base | 3,371,211 | 2.105 | 3.295 | +27.09% |
| 56 | Gemma 4 31B IT | 3,469,812 | 2.167 | 3.201 | +30.81% |
| 57 | EuroLLM 9B | 3,469,953 | 2.167 | 3.201 | +30.82% |
| 60 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | 3.159 | +32.57% |
| 63 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | 2.964 | +41.28% |
| 64 | Llama 3 8B | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 67 | Qwen 3 8B | 3,931,456 | 2.455 | 2.825 | +48.22% |
<!-- /highlights -->

<details>
<summary>🏆 &nbsp;<strong>View the full Romanian leaderboard</strong> &nbsp;<kbd>68 tokenizers</kbd></summary>

The same 1,601,151 whitespace-separated words go through every tokenizer with the original spacing preserved. Equal token counts share a rank.

<!-- documents -->
| Rank | Tokenizer | Tokens ↓ | Tokens / word ↓ | Chars / token ↑ | vs RAI 96k |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | 4.969 | -15.73% |
| 2 | **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 2,236,619 | 1.397 | 4.966 | -15.68% |
| 3 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | 4.960 | -15.58% |
| 4 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | 2,240,189 | 1.399 | 4.958 | -15.54% |
| 5 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 5 | SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 7 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | 4.953 | -15.46% |
| 8 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | 4.895 | -14.45% |
| 9 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | 4.890 | -14.37% |
| 10 | SuperBPE A · 65% Romanian · standard | 2,332,905 | 1.457 | 4.761 | -12.05% |
| 11 | SuperBPE A · 70% Romanian · standard | 2,336,254 | 1.459 | 4.754 | -11.92% |
| 12 | SuperBPE B · 70% Romanian · standard | 2,341,885 | 1.463 | 4.743 | -11.71% |
| 13 | SuperBPE B · 65% Romanian · standard | 2,342,521 | 1.463 | 4.742 | -11.69% |
| 14 | SuperBPE C · 65% Romanian · standard | 2,371,093 | 1.481 | 4.684 | -10.61% |
| 15 | SuperBPE C · 70% Romanian · standard | 2,373,149 | 1.482 | 4.680 | -10.53% |
| 16 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | 4.388 | -4.57% |
| 17 | BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 1.586 | 4.375 | -4.29% |
| 18 | BPE 96k · 65% Romanian · digits | 2,547,233 | 1.591 | 4.360 | -3.97% |
| 19 | BPE 96k · 70% Romanian · digits | 2,554,769 | 1.596 | 4.348 | -3.69% |
| 20 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | 4.280 | -2.16% |
| 21 | BPE 128k · 47.5% Romanian · standard | 2,608,362 | 1.629 | 4.258 | -1.66% |
| 22 | Early BPE 128k · 70% Romanian · standard | 2,620,677 | 1.637 | 4.238 | -1.20% |
| 23 | BPE 96k · 65% Romanian · hyphens | 2,629,904 | 1.643 | 4.223 | -0.85% |
| 24 | BPE 96k · 70% Romanian · hyphens | 2,636,909 | 1.647 | 4.212 | -0.59% |
| 25 | Early BPE 128k · 47.5% Romanian · standard | 2,644,439 | 1.652 | 4.200 | -0.30% |
| 26 | BPE 96k · 65% Romanian · standard | 2,645,566 | 1.652 | 4.198 | -0.26% |
| 27 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | 4.187 | Reference |
| 28 | BPE 96k · 47.5% Romanian · standard | 2,670,829 | 1.668 | 4.159 | +0.69% |
| 29 | Early BPE 96k · 70% Romanian · standard | 2,675,336 | 1.671 | 4.152 | +0.86% |
| 30 | Early BPE 96k · 47.5% Romanian · standard | 2,705,268 | 1.690 | 4.106 | +1.99% |
| 31 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | 4.036 | +3.75% |
| 32 | Early BPE 64k · 70% Romanian · standard | 2,770,865 | 1.731 | 4.009 | +4.46% |
| 33 | BPE 64k · 47.5% Romanian · standard | 2,777,941 | 1.735 | 3.998 | +4.73% |
| 34 | Early BPE 64k · 47.5% Romanian · standard | 2,808,976 | 1.754 | 3.954 | +5.90% |
| 35 | Salamandra 2B | 3,032,028 | 1.894 | 3.663 | +14.31% |
| 36 | Pilot BPE 96k · Wikipedia · digits + hyphens | 3,080,807 | 1.924 | 3.605 | +16.15% |
| 37 | Pilot BPE 96k · Wikipedia · digits | 3,096,415 | 1.934 | 3.587 | +16.74% |
| 38 | Lab BPE 64,512 · 5% stripped copies | 3,173,031 | 1.982 | 3.500 | +19.62% |
| 39 | Pilot BPE 96k · Wikipedia · hyphens | 3,179,953 | 1.986 | 3.493 | +19.88% |
| 40 | Neurograf 80k · Romanian normalization | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 40 | Neurograf 80k · original | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 42 | Pilot BPE 96k · Wikipedia · standard | 3,195,479 | 1.996 | 3.476 | +20.47% |
| 43 | Amazon Ergo | 3,304,528 | 2.064 | 3.361 | +24.58% |
| 44 | Lab Unigram 32,768 · 5% stripped copies † | 3,358,385 | 2.097 | 3.307 | +26.61% |
| 45 | Lab BPE 32,768 · full Wikipedia refit | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 45 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 47 | Lab BPE 32,768 · no augmentation | 3,360,855 | 2.099 | 3.305 | +26.70% |
| 48 | Lab BPE 32,768 · 5% stripped copies | 3,363,326 | 2.101 | 3.302 | +26.80% |
| 49 | OpenAI o200k_base | 3,371,211 | 2.105 | 3.295 | +27.09% |
| 50 | Pilot BPE 32k · Wikipedia · digits + hyphens | 3,378,168 | 2.110 | 3.288 | +27.36% |
| 51 | RoGemma 2 9B · OpenLLM-Ro | 3,378,865 | 2.110 | 3.287 | +27.38% |
| 52 | Pilot BPE 32k · Wikipedia · digits | 3,390,441 | 2.118 | 3.276 | +27.82% |
| 53 | NemoChonk Nano 95B A7B Preview | 3,432,677 | 2.144 | 3.236 | +29.41% |
| 54 | Qwen4 35B A3B · compat | 3,468,842 | 2.166 | 3.202 | +30.78% |
| 55 | Gemma 3 4B | 3,469,751 | 2.167 | 3.201 | +30.81% |
| 56 | Gemma 4 31B IT | 3,469,812 | 2.167 | 3.201 | +30.81% |
| 57 | EuroLLM 9B | 3,469,953 | 2.167 | 3.201 | +30.82% |
| 58 | Pilot BPE 32k · Wikipedia · hyphens | 3,470,240 | 2.167 | 3.201 | +30.83% |
| 59 | Pilot BPE 32k · Wikipedia · standard | 3,482,555 | 2.175 | 3.189 | +31.29% |
| 60 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | 3.159 | +32.57% |
| 61 | Inkling 2 Mini | 3,572,631 | 2.231 | 3.109 | +34.69% |
| 62 | GLM 5.4 | 3,587,403 | 2.241 | 3.096 | +35.25% |
| 63 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | 2.964 | +41.28% |
| 64 | Llama 3 8B | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 64 | RoLlama 3.1 8B · OpenLLM-Ro | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 66 | Kimi K3.1 Pro | 3,856,817 | 2.409 | 2.880 | +45.40% |
| 67 | Qwen 2.5 7B | 3,931,456 | 2.455 | 2.825 | +48.22% |
| 67 | Qwen 3 8B | 3,931,456 | 2.455 | 2.825 | +48.22% |
<!-- /documents -->

† **Lab Unigram** replaced some characters, including tabs and nonbreaking spaces, with the unknown token (`<unk>`) in 332 of 3,126 documents. Its total includes those documents. All 15 SuperBPE configurations preserved the exact text they received in every document.

[How repeated spaces affect token counts](reports/parallel/README.md#repeated-spaces-in-romanian-documents) · [Romanian spelling and decoding tests for 59 of the 68 tokenizers](reports/comparison.md) · [Tokenizer sources](THIRD_PARTY.md)

</details>

## Benchmark plots

[**Benchmark and test index**](docs/benchmark-index.md) · [Evaluate a new checkpoint](docs/experiments.md) · [Reproduce the published results](#reproduce-the-results)

<!-- benchmark-candidates -->
<!-- /benchmark-candidates -->

[Compare tokenizers by task](reports/leaderboards/README.md) to see how the rankings change with spelling, text type, prompt length and CPU workload. The tables use the full set of tokenizers measured on each task. The expandable charts below follow the corresponding RAI comparisons.

[Romanian documents](#romanian-documents) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Informal Romanian](#informal-romanian-and-spelling) · [Translations](#romanian-and-english-on-the-same-content) · [FLORES+](#flores-bake-off) · [Rai-150M transfer](#rai-150m-after-vocabulary-transfer) · [Model loss](#compression-and-model-quality) · [Prompt savings](#how-much-space-does-superbpe-save-on-long-prompts) · [Generation](#rai-150m-generation) · [CPU speed](#cpu-speed-and-streaming)

### Romanian documents

SuperBPE B Unicode + regional saved **415,897 tokens** across Wikipedia, books and legislation. With this mix, 256 tokens hold about **183 words** with the default and **155** with released RAI BPE. That gives the same window room for roughly **18.6% more text**. [How we estimate capacity](reports/comparison.md#matched-romanian-evaluation)

Compared with RAI BPE, the default shortened **3,056 of 3,126 documents**, tied on 36 and lengthened 34. Against a single-stage BPE with the same base training mix and digit and hyphen rules, it saved **11.64%** overall. That comparison includes the larger vocabulary and the separate Wikipedia fit. [Paired results by tokenizer](reports/comparison.md#paired-savings-for-the-default-tokenizer)

[![Romanian token counts on 3,126 documents. SuperBPE A leads with 2,235,267 tokens and SuperBPE B Unicode + regional uses 2,236,619.](reports/figures/public.svg)](reports/figures/public.svg)

<details>
<summary>📐 &nbsp;<strong>Explore spacing, grammar and context windows</strong> &nbsp;<kbd>3 charts</kbd></summary>

Legal documents account for 98.88% of the repeated whitespace removed in this test. Collapsing those runs reduces SuperBPE B Unicode + regional’s token count by 1.78% and Neurograf’s by 18.70%.

[![Token counts on the same documents after collapsing repeated spaces.](reports/figures/layout.svg)](reports/figures/layout.svg)

Across 24 samples of news, administration, forum posts and literature, SuperBPE B Unicode + regional uses **789 tokens** and the released tokenizer uses **900**. [Results by writing style](reports/linguistic/g2.md#domains)

[![Tokens per word on 704 Romanian words across four writing styles.](reports/figures/g2.svg)](reports/figures/g2.svg)

On the Romanian RRT treebank, 99% of measured grammatical dependencies span at most **24 tokens** with SuperBPE B Unicode + regional and **29** with the released BPE. This measures the distance between related words. Choosing an attention window still requires model tests. [Method](docs/linguistic.md#dependencies-and-sliding-windows)

[![The 99th percentile of Romanian dependency distances for selected tokenizers.](reports/figures/ud.svg)](reports/figures/ud.svg)

</details>

### Byte fallback on the shared G2 corpus

**SuperBPE B Unicode + regional used 16.15% fewer tokens** than released RAI BPE 96k and shortened **3,736 of 3,806 documents**. It averaged **5.152 characters per token** and **1.266 tokens per word**. The [G2 bake-off](reports/g2-bakeoff/README.md) weights five domains equally for these rates. Three overlap the Romanian leaderboard.

We scored [57 candidates](reports/g2-bakeoff/table.md). The three marked **local** were measured alongside the 54 ready entries in the original registry. [PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) now includes all three. The [archived replay](reports/g2-bakeoff/README.md#registered-replay) verified 56 entries before SuperBPE B Unicode + regional joined the registry proposed in that PR.

[![Characters per token and tokens per word with 95% intervals for selected G2 candidates](reports/figures/g2-rates.svg)](reports/g2-bakeoff/README.md#compression-and-paired-changes)

**Byte fallback** measures a different issue. A tokenizer can split a character like `Č` across tokens. The full sequence decodes correctly, but each fragment alone produces a replacement character. G2 counts the percentage of partial tokens in each domain and averages the five rates.

| Tokenizer | Vocabulary | Mean fallback ↓ | Fallback rank | Fertility rank | Split characters ↓ | Total tokens ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **SuperBPE B Unicode + regional** · local | 98,304 | **0.0220%** | 7 | 4 | **344** | **2,565,402** |
| SuperBPE B Unicode · local | 96,512 | 0.0411% | 11 | 5 | 685 | 2,568,982 |
| SuperBPE B Reuse · local | 96,000 | 0.1041% | 19 | 6 (tie) | 2,214 | 2,570,711 |
| SuperBPE B (96k) | 96,000 | 0.1168% | 22 | 6 (tie) | 2,414 | 2,570,711 |
| RAI BPE 96k | 96,000 | 0.2052% | 33 | 27 | 4,650 | 3,059,690 |

Compared with SuperBPE B Unicode, the new default reduced mean fallback by **46.50%** and saved **3,580 tokens** across 815 documents without lengthening any. All four profiles recovered every normalized document. G2 helped guide these changes, so we also tested other languages and domains.

Removing diacritics increased the default’s tokens per word by **1.01%** on average across domains (95% interval **0.83% to 1.16%**). Legacy `ş/ţ` cost **0%** extra because the tokenizer maps them to `ș/ț`.

[![Paired G2 document counts against the new default and changes in spelling](reports/figures/g2-paired.svg)](reports/efficiency/comparisons.md#shared-g2-corpus)

<details>
<summary>📊 &nbsp;<strong>View the G2 rankings and spelling tests</strong> &nbsp;<kbd>57 tokenizers</kbd></summary>

[![Token overhead with diacritics removed or replaced by cedillas for selected tokenizers](reports/g2-bakeoff/spelling.svg)](reports/efficiency/comparisons.md#spelling)

The [paired study](reports/efficiency/README.md#paired-tests) reports Friedman tests, rank-biserial effects and Bonferroni-adjusted Wilcoxon tests for [Romanian documents](reports/efficiency/comparisons.md#romanian-documents), [G2](reports/efficiency/comparisons.md#shared-g2-corpus) and [spelling changes](reports/efficiency/comparisons.md#spelling).

Six candidates had lower fallback rates. All six used more tokens per word and three lost text on decoding.

[![All 57 candidates ranked by byte fallback alongside fertility](reports/g2-bakeoff/leaderboard.svg)](reports/g2-bakeoff/table.md#byte-fallback)

</details>

<details>
<summary>🌍 &nbsp;<strong>Compare byte coverage across languages and domains</strong> &nbsp;<kbd>3 charts</kbd></summary>

**SuperBPE B Reuse** moves a byte boundary between two existing tokens. For example, it encodes ` ■` as a space and a whole square. **SuperBPE B Unicode** can merge two fragments into one new token, as it does for ` Č`. [Choosing a profile for an existing or new model](#choosing-a-tokenizer-for-your-model)

[![G2 byte fallback by domain with paired measurements for the three extensions, SuperBPE B and RAI BPE](reports/coverage/g2.svg)](reports/coverage/g2.md)

[Replacing nonbreaking spaces](reports/g2-bakeoff/README.md#why-spacing-matters) brought 96k SuperBPE B and RAI BPE close to the same fallback rate. The main ranking keeps those spaces intact.

[![Fallback before and after the nonbreaking space control](reports/g2-bakeoff/fallback.svg)](reports/g2-bakeoff/README.md#why-spacing-matters)

The new default cut the pooled count by **15.88%** on German, Hungarian, Ukrainian, Serbian and Bulgarian relative to SuperBPE B Unicode. The [full FLORES comparison](reports/coverage/domains.md) covers 409,836 sentences in 204 language and script subsets.

On 2,250 held-out web, English, code and mathematics documents, the share of partial tokens fell from **0.3684% to 0.1752%**. On Romanian FLORES-200, the default had no partial tokens.

[![Partial UTF-8 tokens in Romanian, English, code, web and mathematics](reports/coverage/domains.svg)](reports/coverage/domains.md)

[How we chose the rules](docs/training.md#rebuild-the-byte-coverage-profiles) · [Speed, compatibility and model quality](reports/coverage/README.md) · [Paired confidence intervals](reports/coverage/g2.md#paired-comparisons)

</details>

<details>
<summary>🌍 &nbsp;<strong>Compare web text, English, code and math across tokenizers</strong> &nbsp;<kbd>29 tokenizers · 204 FLORES subsets</kbd></summary>

Across those 2,250 documents, SuperBPE B Unicode + regional used **1,571,683 tokens**. SuperBPE A trained on 65% Romanian with digit and hyphen splitting led at 1,561,423. Romanian web text accounts for 63.1% of the input bytes.

[![Compression and fallback across 29 tokenizers on four held-out domains](reports/leaderboards/domains.svg)](reports/leaderboards/domains.md)

**Why 0.187% here and 0.1752% above?** The RAI study checks actual UTF-8 boundaries. Across tokenizers we flag IDs that decode to a replacement character (`�`) in isolation. That also counts intact replacement characters in the input.

Among 16 tokenizers, SuperBPE B Unicode + regional used the fewest tokens for Romanian and English. Across all 204 subsets it used **42,164,138**, down from 44,464,927 with SuperBPE B Unicode. Gemma 4 31B IT led at 20,639,725. The default still split many characters outside Latin scripts.

[![Compression and fallback for 16 tokenizers grouped by writing system](reports/leaderboards/domains-languages.svg)](reports/leaderboards/domains.md#flores-200-across-204-language-and-script-subsets)

[Full tables and decoding checks](reports/leaderboards/domains.md) · [Per-subset results](reports/leaderboards/domains.csv)

</details>

### Informal Romanian and spelling

**Does shorter wording cost fewer tokens?** In a question about a ticket for Mara, replacing `pentru` with `pt` left the prompt at 11 tokens. In a legal question, shortening `articolul 3 alineatul (2) litera b)` to `art. 3 alin. (2) lit. b)` took the prompt from 17 to 21 tokens with SuperBPE B Unicode + regional.

Across **450 synthetic rewrites intended to preserve the answer**, the default saved **12.33%** against RAI BPE 96k on standard wording and **11.12%** on variants. Across both, it used **11.72% fewer tokens** (95% interval 10.27–13.16%).

| Tokenizer | Standard wording | Variant wording | Change in tokens | Change in tokens per word |
|---|---:|---:|---:|---:|
| **SuperBPE B Unicode + regional** | 5,740 | 5,873 | +2.32% | +6.04% |
| SuperBPE B Unicode | 5,740 | 5,893 | +2.67% | +6.41% |
| RAI BPE 96k | 6,547 | 6,608 | +0.93% | +4.61% |

**How much did individual prompts change?** After shorter prompts offset longer ones, the average increase was 0.296 tokens for SuperBPE B Unicode + regional and 0.136 for RAI BPE 96k. Counting changes in either direction, the averages were **0.749 and 0.824**. The paired 95% interval for the difference in absolute change includes zero.

[![Paired estimates of net and absolute change for 450 rewrites](reports/sensitivity/paired.svg)](reports/sensitivity/README.md)

The chart shows paired 95% intervals from resampling 90 template families. Across 42 comparisons, neither difference with RAI BPE 96k passed the adjusted 5% threshold. [Sensitivity analysis](reports/sensitivity/README.md) · [24-tokenizer panel](reports/sensitivity/tables.md) · [Answer accuracy](reports/sensitivity/downstream.md)

**Across 68 tokenizers**, SuperBPE B Unicode + regional had the smallest observed absolute change. Relative to its shorter starting prompts, the same movement was **5.87%**, ranking 23rd. It also ranked first by absolute change when we excluded the 45 legacy spelling controls.

<details>
<summary>🏆 &nbsp;<strong>Compare rewrite sensitivity and compression</strong> &nbsp;<kbd>68 tokenizers · 450 pairs</kbd></summary>

[![Selected tokenizers ranked by absolute change on all 450 pairs and compared on the remaining 405](reports/leaderboards/rewrites.svg)](reports/leaderboards/rewrites.md)

[All 68 rows and paired intervals](reports/leaderboards/rewrites.md) · [Without legacy spelling](reports/leaderboards/rewrites.md#405-pairs-without-legacy-spelling)

</details>

<details>
<summary>💬 &nbsp;<strong>Explore wording, merge survival and byte fallback</strong> &nbsp;<kbd>14 topics</kbd></summary>

The [657 pairs](data/romanian_pairs/README.md) include [26 published examples](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4) and 631 synthetic pairs awaiting independent review. The examples cover chat, regional forms, punctuation, prices, dates, mixed Romanian and code, and simulated OCR errors. We scored the 100 contrasts where the answer changes separately and excluded 81 ambiguous or collapsed pairs from answer scoring.

All **45 cedilla pairs** produced identical IDs under Romanian normalization. Literal mode preserved the source spelling and used 1,048 tokens for the legacy forms versus 699 for the modern forms.

[![Token overhead by topic for SuperBPE B Unicode + regional on 450 Romanian rewrites](reports/romanian-pairs/overhead.svg)](reports/romanian-pairs/README.md)

The first stage added 17 tokens across the rewrites. The second stage made 136 fewer learned merges. The new Unicode rules saved 20 tokens on 15 variants containing emoji, leaving a net increase of 133. None of the 512 regional merges fired on these pairs. **96.4% of merges on unchanged text survived.** [Merge survival and cache reuse](reports/sensitivity/merges.md) · [Controlled edits](reports/sensitivity/noise.md)

[![Compression versus average absolute change for the 15 SuperBPE configurations](reports/sensitivity/frontier.svg)](reports/sensitivity/tables.md)

[![Total tokens versus mean absolute change across the 68-tokenizer panel](reports/leaderboards/rewrites-frontier.svg)](reports/leaderboards/rewrites.md)

[What changes by topic](reports/sensitivity/topics.svg) · [Training with noisy examples](reports/sensitivity/pilot.md)

[![SuperBPE B Unicode + regional savings against Romanian and international tokenizers](reports/romanian-pairs/savings.svg)](reports/romanian-pairs/tables.md)

</details>

<details>
<summary>🧪 &nbsp;<strong>Compare spelling, spacing and Unicode stress tests</strong> &nbsp;<kbd>29 tokenizers · 7,200 edited passages</kbd></summary>

We changed the same positions in 288 passages at five levels of intensity. DeepSeek V4.1 Flash had the smallest percentage increase. SuperBPE B Unicode + regional used the fewest tokens across all 7,200 edited inputs. At 10% emoji substitution, partial tokens fell from **8.612% to 1.563%** compared with SuperBPE B Unicode.

| Tokenizer | Clean tokens, one pass | Edited tokens, 25 passes | Net growth | Mean area under the increase curves |
|---|---:|---:|---:|---:|
| **SuperBPE B Unicode + regional** | 47,863 | **1,388,724** | +16.06% | 21.16% |
| SuperBPE B Unicode | 47,930 | 1,426,312 | +19.03% | 25.08% |
| RAI BPE 96k | 54,527 | 1,624,053 | +19.14% | 25.22% |
| DeepSeek V4.1 Flash | 76,787 | 2,116,769 | **+10.27%** | **14.39%** |
| Qwen 3 8B | 80,031 | 2,206,388 | +10.28% | 14.43% |

[![Net change in token count as the share of edited positions increases](reports/leaderboards/noise-curves.svg)](reports/leaderboards/noise.md)

Net growth compares all edited passages with 25 copies of the clean set. The area measure counts only increases, weighting them by the distance between edit levels. The edits are controlled stress tests. Their frequency in everyday writing is unknown.

[![Mean increase by edit type and total tokens across all 25 edited versions](reports/leaderboards/noise.svg)](reports/leaderboards/noise.md#degradation-across-the-dose-range)

[![How often Latin substitutions and emoji split into partial UTF-8 tokens](reports/leaderboards/noise-fallback.svg)](reports/leaderboards/noise.md)

[All 29 tokenizers and paired intervals](reports/leaderboards/noise.md) · [RAI study](reports/sensitivity/noise.md)

</details>

<details>
<summary>🔢 &nbsp;<strong>Compare stripped Romanian prompts and three-digit numbers</strong> &nbsp;<kbd>68 tokenizers</kbd></summary>

Removing diacritics from the 108 RAI prompts raised the SuperBPE B Unicode + regional total from 3,340 to 3,398 tokens. It tied for fourth by stripped length and ranked 27th by mean absolute change. Removing a diacritic can change a word’s meaning.

[![Token totals before and after stripping Romanian diacritics from RAI108](reports/leaderboards/rai108.svg)](reports/leaderboards/rai108.md)

**16 of 68 tokenizers** kept every string from `000` through `999` in one token, including SuperBPE B Unicode + regional. Released RAI BPE 96k split each into three. This test measures grouping. Arithmetic accuracy requires a model evaluation.

[![One-token coverage and total token count across 1,000 three-digit strings](reports/leaderboards/numbers.svg)](reports/leaderboards/numbers.md)

[All RAI108 results](reports/leaderboards/rai108.md) · [All three-digit results](reports/leaderboards/numbers.md)

</details>

### Romanian and English on the same content

On **2,009 FLORES-200 translation pairs**, SuperBPE B Unicode + regional used **47,965 Romanian tokens** and **45,994 English tokens**. On **1,999 WMT16 news pairs** it used **43,934 and 44,976** respectively. Romanian took 4.29% more tokens on FLORES and 2.32% fewer on WMT16.

Compared with the single-stage 96k BPE trained on the same base mix, the default saved **18.73%** on Romanian FLORES text and **18.72%** on WMT16 news.

[![Characters per token and tokens per word on both sides of FLORES-200 and WMT16](reports/figures/translation-rates.svg)](reports/parallel/README.md#flores-200-compression-and-fertility)

On Romanian FLORES text, SuperBPE B Unicode + regional averaged **6.038 characters per token** and **1.033 tokens per word**. On English translations, it averaged **5.591** and **1.073**. A sentence can take more tokens in Romanian even with fewer tokens per word because translations vary in length. [All 68 on FLORES-200](reports/parallel/README.md#flores-200-compression-and-fertility) · [All 68 on WMT16](reports/parallel/README.md#wmt16-news-compression-and-fertility)

<details>
<summary>🏆 &nbsp;<strong>View the FLORES-200 and WMT16 leaderboard</strong> &nbsp;<kbd>68 tokenizers</kbd></summary>

Each number is the average tokens per sentence. Rank follows the Romanian FLORES total before rounding. The English columns show what each tokenizer spends on the same content in translation.

<!-- translations -->
| Rank | Tokenizer | FLORES RO ↓ | FLORES EN | WMT16 RO | WMT16 EN |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 70% Romanian · digits + hyphens | 23.422 | 23.703 | 21.573 | 23.170 |
| 2 | SuperBPE A · 65% Romanian · digits + hyphens | 23.592 | 22.703 | 21.643 | 22.259 |
| 3 | SuperBPE B · 70% Romanian · digits + hyphens | 23.702 | 23.824 | 21.876 | 23.368 |
| 4 | SuperBPE A · 70% Romanian · standard | 23.844 | 24.125 | 21.970 | 23.574 |
| 5 | **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** | 23.875 | 22.894 | 21.978 | 22.499 |
| 6 | SuperBPE B Unicode · 65% Romanian · digits + hyphens | 23.881 | 22.896 | 21.980 | 22.501 |
| 7 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 23.885 | 22.900 | 21.980 | 22.501 |
| 7 | SuperBPE B · 65% Romanian · digits + hyphens | 23.885 | 22.900 | 21.980 | 22.501 |
| 9 | SuperBPE A · 65% Romanian · standard | 24.008 | 23.123 | 22.050 | 22.648 |
| 10 | SuperBPE B · 70% Romanian · standard | 24.146 | 24.246 | 22.312 | 23.769 |
| 11 | SuperBPE C · 70% Romanian · digits + hyphens | 24.291 | 24.199 | 22.475 | 23.771 |
| 12 | SuperBPE B · 65% Romanian · standard | 24.318 | 23.328 | 22.385 | 22.894 |
| 13 | SuperBPE C · 65% Romanian · digits + hyphens | 24.437 | 23.333 | 22.579 | 22.957 |
| 14 | SuperBPE C · 70% Romanian · standard | 24.748 | 24.606 | 22.906 | 24.163 |
| 15 | SuperBPE C · 65% Romanian · standard | 24.874 | 23.761 | 23.001 | 23.366 |
| 16 | Pilot BPE 96k · Wikipedia · digits + hyphens | 29.213 | 31.212 | 28.190 | 30.145 |
| 17 | BPE 96k · 70% Romanian · digits + hyphens | 29.320 | 27.337 | 27.049 | 26.862 |
| 18 | BPE 96k · 65% Romanian · digits + hyphens | 29.376 | 26.915 | 27.041 | 26.507 |
| 19 | BPE 128k · 70% Romanian · standard | 29.386 | 27.171 | 27.259 | 26.746 |
| 20 | Pilot BPE 96k · Wikipedia · digits | 29.455 | 31.166 | 28.429 | 30.110 |
| 21 | Neurograf 80k · Romanian normalization | 29.508 | 33.816 | 27.326 | 32.301 |
| 22 | Neurograf 80k · original | 29.509 | 33.818 | 27.326 | 32.301 |
| 23 | BPE 96k · 70% Romanian · digits | 29.559 | 27.344 | 27.315 | 26.870 |
| 24 | Early BPE 128k · 70% Romanian · standard | 29.581 | 27.851 | 27.395 | 27.339 |
| 25 | BPE 96k · 65% Romanian · digits | 29.621 | 26.927 | 27.307 | 26.516 |
| 26 | Pilot BPE 96k · Wikipedia · hyphens | 29.627 | 31.601 | 28.588 | 30.515 |
| 27 | BPE 128k · 47.5% Romanian · standard | 29.653 | 26.585 | 27.415 | 26.254 |
| 28 | BPE 96k · 70% Romanian · hyphens | 29.726 | 27.762 | 27.459 | 27.269 |
| 29 | BPE 96k · 65% Romanian · hyphens | 29.783 | 27.346 | 27.448 | 26.907 |
| 30 | Early BPE 128k · 47.5% Romanian · standard | 29.864 | 26.793 | 27.626 | 26.419 |
| 31 | Pilot BPE 96k · Wikipedia · standard | 29.879 | 31.577 | 28.842 | 30.502 |
| 32 | BPE 96k (released) · 70% Romanian · standard | 29.977 | 27.767 | 27.724 | 27.278 |
| 33 | BPE 96k · 65% Romanian · standard | 30.035 | 27.352 | 27.714 | 26.921 |
| 34 | Early BPE 96k · 70% Romanian · standard | 30.162 | 28.578 | 27.899 | 28.008 |
| 35 | BPE 96k · 47.5% Romanian · standard | 30.332 | 26.976 | 28.008 | 26.665 |
| 36 | Early BPE 96k · 47.5% Romanian · standard | 30.506 | 27.217 | 28.160 | 26.780 |
| 37 | Lab BPE 64,512 · 5% stripped copies | 30.532 | 33.145 | 29.168 | 31.973 |
| 38 | BPE 64k · 70% Romanian · standard | 31.052 | 28.909 | 28.646 | 28.305 |
| 39 | Early BPE 64k · 70% Romanian · standard | 31.215 | 29.860 | 28.824 | 29.188 |
| 40 | BPE 64k · 47.5% Romanian · standard | 31.535 | 27.763 | 29.000 | 27.355 |
| 41 | Early BPE 64k · 47.5% Romanian · standard | 31.699 | 28.003 | 29.210 | 27.575 |
| 42 | Pilot BPE 32k · Wikipedia · digits + hyphens | 32.663 | 38.043 | 31.425 | 36.672 |
| 43 | Lab BPE 32,768 · full Wikipedia refit | 32.755 | 37.075 | 31.185 | 35.629 |
| 43 | RAI Lab 300M · released BPE 32,768 | 32.755 | 37.075 | 31.185 | 35.629 |
| 45 | Lab BPE 32,768 · no augmentation | 32.777 | 37.143 | 31.520 | 35.825 |
| 46 | Lab BPE 32,768 · 5% stripped copies | 32.828 | 37.142 | 31.339 | 35.800 |
| 47 | Pilot BPE 32k · Wikipedia · digits | 32.869 | 37.997 | 31.630 | 36.641 |
| 48 | Pilot BPE 32k · Wikipedia · hyphens | 33.008 | 38.402 | 31.774 | 37.025 |
| 49 | Pilot BPE 32k · Wikipedia · standard | 33.212 | 38.397 | 31.987 | 37.020 |
| 50 | Lab Unigram 32,768 · 5% stripped copies † | 33.746 | 41.062 | 32.148 | 39.672 |
| 51 | Salamandra 2B | 35.376 | 28.759 | 32.536 | 28.207 |
| 52 | Amazon Ergo | 39.606 | 26.442 | 36.357 | 26.428 |
| 53 | EuroLLM 9B | 40.199 | 28.045 | 37.106 | 27.848 |
| 54 | RoGemma 2 9B · OpenLLM-Ro | 40.803 | 26.310 | 37.299 | 26.321 |
| 55 | Gemma 3 4B | 41.419 | 26.379 | 37.811 | 26.402 |
| 55 | Gemma 4 31B IT | 41.419 | 26.379 | 37.811 | 26.402 |
| 57 | Qwen4 35B A3B · compat | 42.091 | 26.729 | 38.156 | 26.455 |
| 58 | OpenAI o200k_base | 42.482 | 26.087 | 38.366 | 25.853 |
| 59 | Mistral Nemo · Tekken | 43.352 | 27.031 | 39.726 | 26.821 |
| 60 | NemoChonk Nano 95B A7B Preview | 43.971 | 26.769 | 39.999 | 26.566 |
| 61 | Inkling 2 Mini | 44.007 | 28.432 | 40.531 | 28.367 |
| 62 | GLM 5.4 | 45.461 | 26.383 | 41.356 | 26.145 |
| 63 | DeepSeek V4.1 Flash | 48.781 | 26.250 | 44.090 | 26.163 |
| 64 | Llama 3 8B | 49.210 | 26.363 | 44.354 | 26.147 |
| 64 | RoLlama 3.1 8B · OpenLLM-Ro | 49.210 | 26.363 | 44.354 | 26.147 |
| 66 | Qwen 2.5 7B | 49.822 | 26.817 | 44.930 | 26.574 |
| 66 | Qwen 3 8B | 49.822 | 26.817 | 44.930 | 26.574 |
| 68 | Kimi K3.1 Pro | 49.952 | 26.342 | 45.159 | 26.113 |
<!-- /translations -->

† **Lab Unigram** replaced characters with `<unk>` in four sentences, one Romanian and one English sentence from each dataset. The averages include all four.

[Full results and 95% intervals](reports/parallel/README.md) · [Matched vocabulary sizes](reports/parallel/vocabulary.md) · [Reproduction method](docs/parallel.md)

</details>

<details>
<summary>📊 &nbsp;<strong>Explore translation lengths, input costs and context limits</strong> &nbsp;<kbd>4 charts</kbd></summary>

[![Mean Romanian and English tokens per sentence on FLORES-200, with a separate spacing test on Romanian documents.](reports/figures/parallel.svg)](reports/figures/parallel.svg)

[Download the chart as a PNG](reports/parallel/romanian-english.png) · [Compare any two tokenizers](reports/parallel/index.html)

[![SuperBPE B Unicode + regional compared with other tokenizers on FLORES-200 and WMT16.](reports/figures/paired-savings.svg)](reports/figures/paired-savings.svg)

**Tie** means equal token totals. On [WMT16](reports/parallel/README.md#wmt16-news), SuperBPE B, SuperBPE B Reuse and SuperBPE B Unicode each used **43,938 Romanian tokens** and **44,980 English tokens**. The new default saved four tokens in each language. On FLORES-200 it saved 11 Romanian and four English tokens over SuperBPE B Unicode.

We also limited each vocabulary to **80,174 content entries**. SuperBPE A retained 16,302 second-stage entries and saved **18.06%** on Romanian news against the matching BPE. SuperBPE B retained 302 and saved **6.70%**. SuperBPE C had no second-stage entries at this size and tied its parent BPE. [All 379 measurements](reports/parallel/vocabulary.md)

[![Romanian and English token lengths as the vocabulary grows, with the three SuperBPE allocations compared at equal sizes.](reports/figures/vocabulary.svg)](reports/figures/vocabulary.svg)

At USD 1 per million input tokens, a million Romanian sentences like those in FLORES would cost **USD 23.88** with SuperBPE B Unicode + regional and **USD 29.39** with RAI BPE 128k. At 8,192 available tokens, that works out to about **343 versus 279 sentences**. Actual cost per correct answer depends on the model, task and output length.

[![Projected cost and sentences per window for Romanian FLORES text.](reports/figures/capacity.svg)](reports/figures/capacity.svg)

</details>

### FLORES+ bake-off

The [shared bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/5) uses **1,012 devtest pairs** included in the 2,009 above. We reproduced all **55 published results**, then added three local profiles. The new default ranked **5th of 58** by combined token count, eighth in Romanian and seventh in English.

[![Romanian and English token totals and combined ranks on FLORES+](reports/flores-plus/translation.svg)](reports/flores-plus/extended.md)

SuperBPE B Unicode + regional used **24,568 Romanian tokens** and **23,565 English tokens**. The Romanian translations had 7.27% more words. They took **4.26% more tokens overall** yet **2.81% fewer tokens per word**. Compared with SuperBPE B Unicode, the default saved nine tokens across both languages.

<details>
<summary>🔎 &nbsp;<strong>See how word counts affect the Romanian–English gap</strong> &nbsp;<kbd>281 articles</kbd></summary>

[![Total token gap and overhead per word for the original 55-tokenizer study](reports/flores-plus/overhead.svg)](reports/flores-plus/frozen.md)

Across 281 articles the 55 tokenizers differed in overhead per word (Friedman χ²(54) = 12,748.58, Kendall’s W = 0.840). Of 1,485 pairwise Wilcoxon comparisons for this measure, 1,336 remained significant after Bonferroni correction across six measures. The extended analysis has its own correction. EuroLLM-9B used a local tokenizer whose counts match the published row. [Statistical results](reports/flores-plus/README.md) · [Methods and reproducibility](docs/flores-plus.md)

</details>

### Compression and model quality

SuperBPE A led the [compression leaderboard](#romanian-leaderboard). **SuperBPE C achieved the lowest prediction loss** in our short training runs. With 65% Romanian and standard splitting, it averaged **2.7518 bits per byte** across two seeds. Lower loss means better prediction.

In the [new two-seed runs](reports/default/proxy.json), SuperBPE B Unicode + regional averaged **2.7916 bits per byte** with random embeddings and **2.7731** when initialized from component tokens. The matching RAI BPE 96k control scored **2.7562**. A lower score means better prediction. These short runs test early learning.

Across the original 16 distinct tokenizers with random embeddings, higher compression correlated with **higher early loss** (Spearman ρ = +0.837, permutation p = 0.000344). Each model saw the same text for 256 steps. Shorter sequences meant fewer prediction targets. Two seeds and a short run give limited evidence about a fully trained model. [Matched evaluation windows and statistical tests](reports/efficiency/README.md#compression-and-model-loss)

[![Compression against early loss for four BPE and twelve SuperBPE fits](reports/figures/compression-loss.svg)](reports/efficiency/README.md#compression-and-model-loss)

<details>
<summary>📈 &nbsp;<strong>Compare model loss across two seeds</strong> &nbsp;<kbd>28 configurations</kbd></summary>

Each row uses the same 4,096 training windows. The dots show the two seeds. Nine SuperBPE tokenizers also ran with embeddings composed from their component tokens. The [full table](reports/experiments.md#language-model-screen) reports differences against the RAI BPE control from each study.

[![Held-out loss across four BPE and 15 SuperBPE tokenizers with nine extra embedding experiments](reports/figures/quality.svg)](reports/experiments.md#language-model-screen)

Only 26 of SuperBPE B Unicode’s 512 added IDs appeared in these training windows. With random embeddings, the mean loss difference between SuperBPE B Unicode and SuperBPE B was **+0.00217 bits per byte** (95% interval **−0.00361 to +0.00647**). The interval reflects variation across evaluation windows, with the two seeds averaged first.

[![Loss across two seeds for SuperBPE B, SuperBPE B Reuse and SuperBPE B Unicode with random and composed embeddings.](reports/coverage/quality.svg)](reports/coverage/README.md#what-did-the-models-learn)

[All scores](reports/experiments.md#language-model-screen) · [Repeat runs](docs/benchmarks.md#repeating-the-training-runs) · [Training setup](docs/benchmarks.md#equal-byte-language-model-proxy) · [Data overlap](docs/training-data.md#what-trained-the-small-language-models)

</details>

### Rai-150M architecture trained from scratch

We trained [eight decoders](docs/scratch.md) from identical starting weights within each seed, all with room for 98,304 entries. After 256 updates, RAI BPE 96k had the lowest mean loss at **2.68678 bits per byte**. SuperBPE B Unicode + regional led the SuperBPE group at **2.77508**, ahead of the balanced refit (2.78412) and SuperBPE B Unicode (2.78437). Only **38 of the 1,792 new IDs** appeared in training. All eight scored **0/1,152** on short answers, so this test cannot distinguish answer quality.

[![Early loss on original and stripped text across four tokenizers](reports/selection/scratch.svg)](docs/scratch.md)

### Rai-150M after vocabulary transfer

**This transfer study used the previous 96,512-entry SuperBPE B Unicode tokenizer.** We started with the same pretrained Rai-150M, kept its RAI BPE tokenizer for one run and transferred its embeddings to SuperBPE B Unicode for another. Both saw the same text for 240 updates per seed. On 1,152 short questions, SuperBPE B Unicode used **7.66% fewer input tokens**. The transferred model answered fewer questions correctly in both runs.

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

Seven maintenance terms shortened technical examples but raised prediction loss on the 12 target sentences in both seeds. Mean bits per byte rose from **1.2092 to 1.4059** with RAI BPE and **1.4376 to 1.6983** with SuperBPE B Unicode. Lower is better. **SuperBPE B Domain remains experimental** and is separate from the 15 published configurations.

[![Technical and general loss with seven additional terms](reports/domain/bpb.svg)](docs/domain.md)

We also measured compression with 256 to 4,096 extra entries. At 4,096, savings reached **21.33%** on the targeted sentences, **0.65%** on other technical sentences and **under 0.4%** on Romanian web text, English, code and math. These larger vocabularies have no model-quality scores. [Savings by vocabulary size](reports/domain/savings.svg) · [Training and all results](docs/domain.md)

<details>
<summary>🛠️ &nbsp;<strong>Compare technical Romanian across tokenizers</strong> &nbsp;<kbd>68 tokenizers · 40 sentences</kbd></summary>

The 12 original sentences, 14 new contexts for the same terms and 14 sentences about other technical topics took **474 tokens with SuperBPE B Unicode + regional and SuperBPE B Unicode**, **490 with Neurograf 80k** and **506 with released RAI BPE 96k**. SuperBPE B trained on 70% Romanian with digit and hyphen splitting led at 465. The targeted vocabulary extensions are shown separately.

[![Token counts in three groups of Romanian technical sentences](reports/leaderboards/technical.svg)](reports/leaderboards/technical.md)

[Full ranking and vocabulary controls](reports/leaderboards/technical.md)

</details>

### How much space does SuperBPE save on long prompts?

We took four lengths of text from each of 72 Romanian documents. At the longest setting, **SuperBPE B Unicode + regional used 15.13% fewer tokens** than released RAI BPE (242,465 versus 285,693). [Measurements at each length](reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

[![Prompt savings by document and domain at four prompt lengths](reports/figures/prompt-savings.svg)](reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

<details>
<summary>📏 &nbsp;<strong>Compare the same prompts across tokenizers</strong> &nbsp;<kbd>29 tokenizers · 4 lengths</kbd></summary>

At the longest setting, all 72 prompts fit within 4,096 tokens with SuperBPE B Unicode + regional. With Neurograf 80k, 53 fit. These counts leave no space reserved for an answer. One tokenizer, Salamandra 2B, dropped a leading space on some prompts. The full report also gives means on the subset everyone reproduced exactly.

[![Mean lengths at four prompt sizes and SuperBPE B Unicode + regional savings relative to each tokenizer](reports/leaderboards/context.svg)](reports/leaderboards/context.md)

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

On the same 90 Romanian documents, SuperBPE B Unicode + regional encoded at **13.12 MB/s** and decoded at **33.72 MB/s** using the optional Cython extension. SuperBPE B Unicode reached 11.55 and 27.73 MB/s. These six-worker measurements reflect concurrent CPU load. [Reproduction method](docs/evaluation.md)

[![Four SuperBPE B profiles on the same eight-domain batch, with and without normalization and offsets](reports/figures/runtime.svg)](reports/default/runtime.json)

<details>
<summary>⚡ &nbsp;<strong>Compare CPU encoding and decoding speeds</strong> &nbsp;<kbd>59 tokenizers · 90 documents</kbd></summary>

The default ranked sixth for encoding and eighth for decoding. A [separate comparison with the previous Cython and Rust builds](docs/encoding-optimization.md) measured the 96,512-entry SuperBPE B Unicode tokenizer.

[![Matched CPU throughput in MB per second for encoding and decoding](reports/leaderboards/throughput.svg)](reports/leaderboards/throughput.md)

[Timing table and reconstruction checks](reports/leaderboards/throughput.md)

</details>

Adding text can change the last tokens of a prompt. The [streaming API](docs/runtime.md#exact-appends) tells you how many old IDs to keep and which IDs to append. Adding 80 characters to each of 512 prompts of 4,096 characters reused **99.86%** of existing IDs with SuperBPE B Unicode + regional. Median time fell from **80.3 ms to 19.1 ms** per batch, a **4.20× speedup**. Every result matched a fresh encoding. [Timings for all four profiles](reports/default/streaming.json)

<details>
<summary>↪️ &nbsp;<strong>Compare prefix reuse after appends and rewrites</strong> &nbsp;<kbd>29 tokenizers</kbd></summary>

Appending text can force a tokenizer to replace earlier IDs. On **2,500 shorter appends**, SuperBPE B Unicode + regional replaced at least one ID more often than RAI BPE 96k (21.84% versus 19.16%). Yet the model would have to process fewer new IDs after reuse, **9.37 versus 10.86 per append**. These measurements count tokens. Only the RAI streaming experiment above measured elapsed time.

For unfinished prompts, [deferring the final ID](docs/selection.md#deferred-prefill) reduced cache rollbacks from **546 to 128**. Total processed IDs fell from 68,887 to 68,341, while the work left at the final update rose from 23,430 to 25,384 IDs. Tokenization stayed identical.

![Deferred prefill at word boundaries and inside words](reports/selection/prefill.svg)

[![Rollback frequency and IDs to process after reusing the matching prefix](reports/leaderboards/context-cache.svg)](reports/leaderboards/context.md#prefix-reuse-on-public-text)

[Append results and word boundaries on 450 rewrites](reports/leaderboards/context.md#replacing-completed-prompts)

</details>

## Quick start

For a direct download, [load SuperBPE B Unicode + regional with Transformers](#hugging-face-transformers). For the CLI and offline Python API, use **Python 3.11 or newer**.

```sh
git clone https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git
cd RAI-superBPE-tokenizer
python -m pip install -e .
rai-superbpe compare "Și-a luat o carte de la bibliotecă în 2026."
```

The command prints token IDs, counts and decoded text. You should see **15** tokens for released RAI BPE, **12** for the single-stage BPE and **9** for SuperBPE B Unicode + regional. The last two share the same base training mix. SuperBPE B Unicode + regional also uses [512 merges learned from Wikipedia](#training). To try it in Python, encode a batch and decode the first result.

```python
from rai_superbpe import load, raw_batch

tokenizer = load()
text = "Și-a luat o carte de la bibliotecă în 2026."
ids = raw_batch(tokenizer, [text])[0]

print(len(ids))  # 9
assert tokenizer.decode(ids) == text
```

Use `rai-superbpe list` to see the [28 bundled tokenizers](docs/model-index.md). For exact source text, pass `normalization="literal"` to `load()` or `--normalization literal` before the CLI command.

[Python API and streaming](docs/runtime.md) · [Normalization examples](docs/runtime.md#choosing-normalization) · [Optional CPU acceleration](docs/runtime.md#acceleration)

### Choosing a tokenizer for your model

**For a new model**, Python, the CLI and the [v1.5.0 Hub root](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0) all select **SuperBPE B Unicode + regional**. If the vocabulary must stay at 96,000 entries, SuperBPE B Reuse improves byte coverage within that limit.

**For an existing model**, match the tokenizer, normalization and ID layout it learned. The [v1.3.0 root](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0) used SuperBPE B Unicode. The [v1.2.0 root](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.2.0) used SuperBPE B. Both remain available by name.

| Profile | Python | CLI option before `encode` | Hugging Face `subfolder` |
|---|---|---|---|
| **SuperBPE B Unicode + regional** · 98,304 | `load()` | Default | Omit `subfolder` |
| SuperBPE B Unicode · 96,512 | `load("quota-both-B-unicode")` | `--model quota-both-B-unicode` | `variants/ro65-digits-hyphens-b-unicode` |
| SuperBPE B Reuse · 96,000 | `load("quota-both-B-reuse")` | `--model quota-both-B-reuse` | `variants/ro65-digits-hyphens-b-reuse` |
| SuperBPE B · 96,000 | `load("quota-both-B")` | `--model quota-both-B` | `variants/ro65-digits-hyphens-b` |

<details>
<summary>🛠️ &nbsp;<strong>Migrate from SuperBPE B Unicode</strong> &nbsp;<kbd>96,512 → 98,304 IDs</kbd></summary>

SuperBPE B Unicode + regional preserves IDs 0–96,511 and adds IDs 96,512–98,303. The same text can now produce a different sequence.

```python
from rai_superbpe import load

previous = load("quota-both-B-unicode")
regional = load()
assert previous.encode("🙂").ids == [13399, 375, 352]
assert regional.encode("🙂").ids == [96516]
assert regional.encode("нд").ids == [98303]
```

Train the **1,792 new rows** in both the input embeddings and output head, or once in a tied table. Retokenize datasets and rebuild prompt caches. SuperBPE B Reuse can also change the IDs even when the sequence length stays fixed. [Compatibility and coverage](reports/coverage/README.md)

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

The two loading methods below use **`RAISuperBPETokenizerFast`** and preserve both merge stages. We [verified token IDs and decoding](docs/transformers.md#verify-the-integration) for all 15 SuperBPE configurations on 3,126 Romanian documents each. The fast adapter builds word and character alignments on demand. [Performance tests](reports/native-fast/README.md#what-does-the-fast-interface-cost)

The examples pin v1.5.0 and use standard Romanian normalization. Pass `normalization="literal"` for [exact source text](docs/transformers.md#choosing-normalization).

#### Use the installed fast adapter

If you followed the CLI quick start, run `python -m pip install -e ".[hf]"` in the checkout to add the dependencies for automatic registration. Then `import rai_superbpe` lets Transformers load the tokenizer without executing Python code from the Hub.

For a fresh installation of the pinned release, run

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.5.0"
```

```python
import rai_superbpe  # Registers the fast tokenizer with Transformers
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("XooR/RAI-superBPE-tokenizer", revision="v1.5.0", trust_remote_code=False)
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text)
assert tok.is_fast and tok.vocab_size == 98_304 and len(row.input_ids) == 9
assert text[slice(*row.token_to_chars(3))] == " de la"
assert tok.decode(row.input_ids) == text
```

To work offline, use `tok = rai_superbpe.RAISuperBPETokenizerFast.from_rai()` to load the bundled SuperBPE B Unicode + regional checkpoint. For preprocessing that only needs IDs, use `tok.encode_batch_fast(texts)`.

To load a different fit, pass its [profile subfolder](#choosing-a-tokenizer-for-your-model) to `from_pretrained()`. You can also use the [named SuperBPE B Unicode + regional folder](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0/variants/ro65-digits-hyphens-b-unicode-regional) or pass a profile ID to `from_rai()` offline.

#### Use the public release without installing RAI

You can also load the fast adapter directly from [Hugging Face](https://huggingface.co/XooR/RAI-superBPE-tokenizer). This runs Python code from the Hub, so review the [files at the pinned v1.5.0 revision](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0) before enabling it.

```sh
python -m pip install "transformers>=5.27.1,<6" "tokenizers==0.23.3" numpy jinja2
```

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="v1.5.0",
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

Both engines ran on an **RTX 3090** with a small scripted checkpoint for 96k SuperBPE B. We checked the prompt IDs, output IDs, tool calls and cache reuse through the OpenAI client. The tokenizer loaders passed for the 14 configurations available in v1.3.0. For SuperBPE B Reuse and SuperBPE B Unicode, we also tested the gateway with scripted CPU checkpoints. The regional default passed Transformers parity checks. Live engine testing with regional weights remains open. [Serving checks and limitations](docs/serving.md#what-we-verified)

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

We trained both stages of the original 96,000-entry SuperBPE B tokenizer on **515,238 documents** (1,998,021,121 characters). The **65% Romanian base** label refers to the share of characters from Romanian FineWeb-2 and HPLT. English FineWeb-Edu supplied **20%**, CodeParrot-clean **10%** and FineMath **5%**.

[![Base training mixes by character count, excluding the separate Wikipedia sample](reports/figures/training-mix.svg)](reports/figures/training-mix.svg)

### How the 98,304 entries were built

SuperBPE B Unicode + regional keeps the original 96,000 IDs and adds 2,304 entries. The first stage includes reserved IDs.

<!-- vocabulary-components -->
| Component | Training input | New entries | Running total |
| --- | --- | ---: | ---: |
| Stage 1 · BPE | Base sample of 515,238 documents | 80,000 | 80,000 |
| Stage 2 · SuperBPE | Pairs found in at least 100 of those documents | 16,000 | 96,000 |
| Unicode coverage | Character inventory and counts from the first 8,192 documents | 512 | 96,512 |
| Extended Unicode coverage | Curated characters and counts from the same subset | 1,280 | 97,792 |
| Regional vocabulary | Excerpts from 325 articles across 6 Wikipedia editions | 512 | 98,304 |
<!-- /vocabulary-components -->

**The final 512 merges account for 0.52% of the vocabulary.** Only these merges used a separate training sample. We fitted them on excerpts from [325 Wikipedia articles](docs/training-data.md#regional-pair-training) in Romanian, German, Hungarian, Ukrainian, Bulgarian and Serbian. We sampled about 500,000 UTF-8 bytes per language and required each pair to appear in at least three articles in one language.

We ranked pairs within each language by the number of articles containing them, then by frequency. Each language took a turn contributing a new pair. [ByteSpan](https://arxiv.org/pdf/2506.18639#page=7) describes a similar rotation across languages. Our [regional fit](docs/regional.md#how-the-six-languages-share-the-vocabulary) used pairs of existing SuperBPE B Unicode tokens.

The tokenizer still encodes text in **two stages**. After BPE produces the initial tokens, one ranked table applies all 18,304 second-stage rules, including the Unicode and regional additions. IDs 0–96,511 keep their earlier meanings, although a new merge can shorten the sequence.

### Train or rebuild a tokenizer

To train a small tokenizer on your CPU, start with the [20-document example](docs/training.md#train-and-load-a-small-model). The trainer accepts plain text, JSONL and gzip files. The [full training guide](docs/training.md) covers corpus preparation, vocabulary sizes, phrase learning and alignment. The [dataset record](docs/training-data.md) includes exact counts, versions and exclusions.

To [rebuild the default](docs/training.md#rebuild-the-default-tokenizer), start with SuperBPE B Unicode, append [1,280 Unicode rules](docs/unicode-upgrade.md), then add the [512 regional pairs](docs/regional.md). The [earlier coverage profiles](docs/training.md#rebuild-the-byte-coverage-profiles) include SuperBPE B Reuse, a separate alternative that keeps the original 96,000 IDs.

The [full-size selection study](docs/selection.md#reproduce) rebuilds the alternative merge tables from archived training counts. Run `python -m benchmarks.selection --check` to verify its tables and plots, or `python -m benchmarks.scratch --check` to check the eight decoder runs.

## Tokenizer research

**SuperBPE B Unicode + regional remains the default.** We tested whether ideas from [TOFU](https://arxiv.org/abs/2612.35311) and [ByteSpan](https://arxiv.org/abs/2506.18639) could improve Unicode coverage, spelling robustness and decoder loss. The [research guide](docs/research.md) separates changes to the encoder from changes that require training new vocabulary rows.

### Recovering characters with existing IDs

A space before `⁄` can leave a fraction slash split across two tokens. With the optional repair pass, the same two positions hold a space and a complete slash. **550 rules** do this without adding IDs. On the shared G2 corpus, partial tokens fell from 779 to 675. The rate averaged across five domains fell from **0.02198% to 0.01883%**. All 438,286 inputs in the [repair study](reports/repair/README.md) kept their lengths and decoded bytes.

[![Partial tokens before and after repair across six 98,304-ID checkpoints](reports/interactions/repair.svg)](reports/interactions/README.md)

With v1.5.0 or later, pass `repair_boundaries=True` to `rai_superbpe.load()` or `RAISuperBPETokenizerFast.from_rai()`. The Hub root uses ordinary encoding. Saving a repaired tokenizer preserves the setting. Use the same mode for training, inference and prefix caches. See [runtime and Transformers support](docs/repair.md) and the [frozen decoder check](reports/interactions/README.md#turning-on-repair-after-training).

### What the extra vocabulary buys

| Experiment | Observation | Implication |
|---|---|---|
| [Translation cost](reports/premiums/README.md) | Romanian used 18.82% more UTF-8 bytes and 4.29% more tokens than English on 2,009 aligned sentences. | Romanian used 12.23% fewer tokens per byte. Hungarian used 2.17 times the English rate. |
| [Vocabulary exposure](reports/utilization/summary.md) | On public Romanian, SuperBPE B Unicode + regional used 62,586 distinct IDs and released RAI BPE 96k used 58,743. | In a short decoder run, 44.61% versus 33.51% of evaluation targets had fewer than ten training lookups. |
| [Unicode allocation](reports/optimized-unicode/README.md) | Ranking 1,280 slots by training evidence raised active new IDs from 476 to 664. | Held-out partial tokens rose from 2,753 to 3,918, mostly in maths. [Targeting 80 emoji](reports/repair-probe/README.md) helped only on that alphabet. |
| [Regional allocation](reports/adaptive-regional/README.md) | A minimum per language plus a shared pool saved 3.53% across five regional FLORES translations. | Adding a cross-language reward saved 3.47% there and performed best across all 204 subsets, but German and Hungarian got longer. |
| [Romanian word boundaries](reports/morphology/README.md) | On 256 synthetic forms, SuperBPE B Unicode + regional scored 26.62% F1 and RAI BPE 96k scored 26.01%. | The order reversed on the [separate clitic sample](docs/morphology.md). The synthetic panel awaits human review. |

### Learning merges from predictable bytes

A four-gram byte model scored training text for [five matched fits](reports/bytespan/README.md). Each kept 80,000 initial IDs and learned 16,000 merges. **SuperBPE B Frequency** used the fewest tokens on clean Romanian. **SuperBPE B Combined** cost 0.112% more there but saved 0.317% on web text after a letter swap and diacritic removal. The byte model runs only during fitting.

[![Token cost on clean Romanian and edited web text](reports/bytespan/comparison.svg)](reports/bytespan/README.md)

The [joint study](reports/interactions/README.md) compares **19 tokenizer settings and 38 decoder runs**. It uses separate controls for the 98,304-ID extensions and the 96,000-ID fits.

**At 98,304 IDs**, the training-ranked Unicode fit with the published regional ranking lowered mean loss from 2.78582 to 2.77982 bits per byte. Adding repair to that fit changed two training IDs in one window and raised mean loss to 2.79279. On the released vocabulary, repair changed no IDs in these training or evaluation windows.

**At 96,000 IDs**, SuperBPE B Surprisal had the lowest mean loss among the five refits (2.78848), but beat SuperBPE B Frequency on only one seed. SuperBPE B Entropy and SuperBPE B Seeded beat frequency on both. RAI BPE 96k still had the lowest mean loss in the group (2.75373). Two seeds give limited evidence about repeatability.

[![Paired differences in decoder bits per byte at each vocabulary size](reports/interactions/loss.svg)](reports/interactions/README.md#equal-byte-decoder-training)

### Explore the bytes

Download [the offline Unicode explorer](reports/unicode-explorer/index.html) and open it locally. Inspect 951 characters, compare six RAI configurations, and step through a merge tree. Neurograf 80k and Qwen 3 8B have saved character comparisons. The [explorer guide](docs/unicode-explorer.md) explains the difference between a complete character and a single token.

[![Unicode coverage by script and tokenizer](reports/unicode-explorer/coverage.svg)](docs/unicode-explorer.md)

[All experiments and inputs](docs/benchmark-index.md) · [Run the research suite](docs/research.md#reproduce-the-studies) · [All 68 morphology comparisons](reports/morphology/README.md)

## Reproduce the results

The [benchmark and test index](docs/benchmark-index.md) lists the question each study answers, the data it needs, its results and the corresponding test modules. From a source checkout, use `rai-bench` to evaluate a fit or replay the original studies.

~~~sh
python -m pip install -e ".[test,analysis]"
rai-bench run superBPE-regional --preset quick
rai-bench replay --mode check
~~~

**Rerunning one study?** Use `rai-bench replay --mode check --suite sensitivity` for focused tests. To regenerate the supported sensitivity charts and shared tables from saved counts, run `rai-bench replay --mode render --suite sensitivity reports`. Each replay writes a job table to `jobs/README.md` in its output directory. Preview a fresh measurement with `rai-bench replay --mode measure --suite sensitivity --dry-run`.

**Trying a different training mix?** After [training a checkpoint](docs/training.md#train-and-load-a-small-model) in `out/super`, register its directory once. The following commands measure only that checkpoint and compare it with archived tokenizers on matching inputs.

~~~sh
rai-bench register newmix --path out/super
rai-bench run newmix --suite compression linguistic sensitivity
rai-bench compare newmix superBPE-regional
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

**Tokenizer research.** The [single-stage JSON experiment](reports/native-json/README.md) studies portability with standard Tokenizers. The [experimental Rust branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native) runs both stages in a custom Tokenizers build. The default Transformers adapter works independently of both projects. The experimental [SuperBPE+ X learned](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) variant used **9.03% fewer positions** than SuperBPE B Unicode on the same 3,126 documents. Each position [carries three extra fields](docs/benchmarks.md#experimental-branch), which require additional embeddings, prediction heads, training and serving adapters.

## Credits and references

RAI SuperBPE builds on the [RAI training pipeline](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab). We used [Raul Nastasie’s G2 bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff) for the shared Romanian corpus, word counts and byte fallback test.

The [base training mix](docs/training-data.md#source-datasets) draws on [FineWeb-2](https://arxiv.org/abs/2506.20920), [HPLT 2.0](https://arxiv.org/abs/2503.10267), [FineWeb-Edu](https://arxiv.org/abs/2406.17557), [CodeParrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) and [FineMath](https://arxiv.org/abs/2502.02737). [Wikimedia contributors](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) supplied the articles for the separate [regional fit](docs/training-data.md#regional-pair-training).

| Topic | Reading | Related results |
|---|---|---|
| Vocabulary learning | [BPE · Gage (1994)](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm), [subword units · Sennrich et al. (2016)](https://aclanthology.org/P16-1162/) and [SuperBPE · Liu et al. (2025)](https://arxiv.org/abs/2503.13423) | [How phrase vocabulary size affects compression](reports/parallel/vocabulary.md) |
| Regional vocabulary | [ByteSpan · Goriely et al. (2025)](https://arxiv.org/abs/2506.18639), [VoCap · Zheng et al. (2021)](https://aclanthology.org/2021.emnlp-main.257/) and [vocabulary overlap · Limisiewicz et al. (2023)](https://aclanthology.org/2023.findings-acl.350/) | [Six languages versus Romanian alone at the same budget](docs/regional.md#what-changed) |
| Vocabulary extension | [Continued BPE · Purason et al. (2026)](https://aclanthology.org/2026.findings-eacl.341/) | [How RAI selects new pairs on a frozen vocabulary](docs/regional.md#how-the-six-languages-share-the-vocabulary) |
| Streaming | [Formalizing BPE Tokenization · Berglund and van der Merwe (2023)](https://arxiv.org/abs/2309.08715) | [How much of a prompt can be reused](#cpu-speed-and-streaming) |
| Romanian text | [Neurograf v1 · Rotaru (2026)](https://arxiv.org/abs/2610.13134), [Unicode normalization](https://www.unicode.org/reports/tr15/) and [Romanian cedillas · Unicode §7.1](https://unicode.org/versions/Unicode17.0.0/core-spec/chapter-7/#G25377) | [Compression and UTF-8 character splits](reports/coverage/g2.md) |
| Byte coverage | [TOFU · Liang et al. (2026, preprint)](https://arxiv.org/abs/2612.35311) and [Unicode Emoji 16.0](https://unicode.org/Public/emoji/16.0/emoji-test.txt) | [Partial tokens across domains and emoji tests](docs/unicode-upgrade.md#what-changed) |
| Spelling | [Tokenization efficiency across Arabic dialects · Alostad and Almutairi (2026)](https://doi.org/10.3390/bdcc10100356) | [Overhead from missing diacritics and legacy cedillas](reports/efficiency/comparisons.md#spelling) |
| Translations | [Tokenization across languages · Petrov et al. (2023)](https://arxiv.org/abs/2305.15425), [FLORES-200](https://arxiv.org/abs/2207.04672) and [WMT16](https://aclanthology.org/W16-2301/) | [Romanian and English token counts on matched sentences](reports/parallel/README.md) |
| Paired comparisons | [Koehn (2004)](https://aclanthology.org/W04-3250/) and [Demšar (2006)](https://www.jmlr.org/papers/v7/demsar06a.html) | [Bootstrap intervals, signed ranks and effect sizes](reports/efficiency/README.md#paired-tests) |
| Wording sensitivity | [Language variation · Wegmann et al. (2025)](https://aclanthology.org/2025.findings-acl.572/), [Holm (1979)](https://www.jstor.org/stable/4615733) and [Lakens (2017)](https://doi.org/10.1177/1948550617697177) | [Multiple comparisons, equivalence and variation across templates](reports/sensitivity/README.md#statistical-methods) |
| Vocabulary transfer | [Fast Vocabulary Transfer · Gee et al. (2022)](https://aclanthology.org/2022.emnlp-industry.41/) | [Reusing Rai-150M embeddings](docs/domain.md#paired-design) and [testing grammar after transfer](docs/g4.md) |
| Model quality | [Tokenization Is More Than Compression · Schmidt et al. (2024)](https://aclanthology.org/2024.emnlp-main.40/) | [Compression and prediction loss](reports/efficiency/README.md#compression-and-model-loss) and [Rai-150M at four prompt lengths](reports/efficiency/README.md#rai-150m-at-four-prompt-lengths) |

The [FLORES+ and informal Romanian studies](docs/references.md#shared-romanian-evaluations) extend the RAI bake-off. The [G4 grammar pilot](https://github.com/Romanian-AI-Initiative/evaluation/pull/9) and [technical vocabulary study](docs/domain.md) provide the model checks.

[Full bibliography and methods](docs/references.md) · [Earlier RAI experiments](reports/context/README.md) · [Tokenizer and dataset licenses](THIRD_PARTY.md)

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. See [NOTICE](NOTICE) for attribution.

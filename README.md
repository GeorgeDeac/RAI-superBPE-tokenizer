# RAI SuperBPE

[![Hugging Face tokenizers](https://img.shields.io/badge/Hugging%20Face-Tokenizers-FFD21E?logo=huggingface&logoColor=FFD21E&style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer) [![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315EA8?style=flat-square)](LICENSE)

RAI SuperBPE is a tokenizer built for the **[Romanian AI initiative (RAI)](https://www.romania-ai.com/)**. It encodes Romanian text in fewer tokens while matching the original RAI tokenizer’s vocabulary size of 96,000 entries.

SuperBPE learns its vocabulary in **two stages**. The first starts with UTF-8 bytes and uses byte pair encoding (BPE) to merge frequently occurring pairs into word fragments and whole words. The second learns which neighboring tokens to merge across spaces. For example, it can combine `de` and `la` into a single token for `de la`. Each such merge frees one position in the model’s context window.

This repository includes **12 trained SuperBPE variants** developed at [capablanca.ai](https://capablanca.ai), the original RAI BPE tokenizer and the code to train and compare them locally with Python and a CPU.

> **Experimental Rust branch.** Both stages now run inside Hugging Face Tokenizers. The [standalone export](#native-rust-export) matched the trained IDs and character offsets in **2,832,768 comparisons** across all 12 variants without Python fallback. It requires a [SuperBPE-enabled Tokenizers wheel](docs/rust-native.md). The public Hub checkpoints and the default adapter on `main` are unchanged.

**Using Transformers?** [Load the exact fast tokenizer](#hugging-face-transformers) with the RAI package and no remote code, or review and load the adapter from the Hub. The [experimental stock export](#experimental-stock-transformers-export) runs with Transformers alone. It can change token IDs, so keep the two-stage adapter for training and serving.

> **Why SuperBPE B is the default.** B uses one integer ID per token, which fits standard training and serving tools. The learned variant of [experimental SuperBPE+ X](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) used **9.02% fewer context positions than B** on 3,126 Romanian documents. X [packs three extra fields into each position](docs/benchmarks.md#experimental-branch), so existing models need additional embeddings, output heads, training and custom serving adapters.

[Ecosystem](#ecosystem-support) · [Leaderboards](#romanian-leaderboard) · [Plots](#benchmark-plots) · [Quick start](#quick-start) · [Transformers](#hugging-face-transformers) · [Serving](#vllm-and-sglang) · [Training](#training) · [Reproduce the results](#reproduce-the-results)

## What’s new since RAI BPE 96k

- **Shorter Romanian inputs.** The default **SuperBPE B** uses **15.48% fewer tokens** on 3,126 documents at the same vocabulary size. It keeps `Și-a` and every three-digit string from `000` to `999` as single tokens.
- **CPU speed.** With [optional Cython acceleration](docs/runtime.md#acceleration), B decoded **2.41× as fast** as the released RAI BPE (43.65 vs 18.08 MB/s). Encoding was slower (5.18 vs 5.86 MB/s) on the [same 90 documents](reports/native-fast/README.md#wider-regression-checks).
- **Streaming prompts.** [Batched updates](docs/runtime.md#exact-appends) produce the same tokens as a full pass and identify which cached tokens to replace. B took **32 ms** to extend 512 cached prompts versus **246 ms** to re-encode them in full in the [v1.1.0 run](reports/native-fast/README.md#wider-regression-checks).
- **Training new models.** You can [preserve existing IDs](docs/runtime.md#encoding-and-decoding) for shared tokens and [initialize phrase embeddings](docs/runtime.md#initializing-a-new-model) from their component tokens.
- **Fast tokenizer API.** Access word, character and sequence positions through `PreTrainedTokenizerFast`. Ordinary batches build alignment objects only for the rows you inspect. In our [90-document test](reports/native-fast/README.md#what-does-the-fast-interface-cost), B returned offsets **7.20× faster** than the previous fast adapter and built all native alignments **4.00× faster**. Standalone tokenization leaves PyTorch and Transformers unloaded.
- **[Full ecosystem support](#ecosystem-support).** Use SuperBPE with Hugging Face, PyTorch, NumPy, JAX, TensorFlow, MLX, ONNX Runtime, vLLM and SGLang.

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

## How SuperBPE works

Consider **“Și-a luat o carte de la bibliotecă în 2026.”** The released RAI tokenizer needs **15 tokens** for this sentence. The default SuperBPE tokenizer needs **9**.

1. **First stage · 80,000 entries.** The Romanian splitting rules let SuperBPE B keep `Și-a` together and group the digits of `2026` into `202` and `6`. At this point the sentence takes **12 tokens**.
2. **Second stage · 16,000 entries.** Each new merge must appear in at least 100 training documents. In this example, `o carte` becomes one token, `de la` becomes another, and the token for `în` absorbs the space before the year. Those three merges bring the count down to **9**.

Each variant has **96,000 vocabulary entries**. SuperBPE A reserves 32,000 for the second stage, SuperBPE B reserves 16,000 and SuperBPE C reserves 8,000. We trained each with either 65% or 70% Romanian text by character count, using standard splitting or the Romanian digit and hyphen rules.

## Romanian leaderboard

**SuperBPE takes the first 12 places** on 3,126 Romanian Wikipedia articles, books and legal documents. SuperBPE A leads with **15.73% fewer tokens** than the released RAI BPE 96k.

B uses just 6,644 more tokens than A across the entire collection and keeps all 1,000 three-digit strings intact. The top-ranked A keeps 798.

The table highlights selected tokenizers at their ranks among all 65. A negative percentage means fewer tokens than the released RAI tokenizer.

<!-- highlights -->
| Rank | Tokenizer | Tokens ↓ | Tokens / word | vs RAI 96k |
| --- | --- | ---: | ---: | ---: |
| 1 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | -15.73% |
| 2 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | -15.58% |
| 3 | **SuperBPE B · 65% Romanian · digits + hyphens** | 2,241,911 | 1.400 | -15.48% |
| 4 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | -15.46% |
| 5 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | -14.45% |
| 6 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | -14.37% |
| 13 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | -4.57% |
| 17 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | -2.16% |
| 24 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | Reference |
| 28 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | +3.75% |
| 37 | Neurograf 80k · original | 3,189,656 | 1.992 | +20.25% |
| 42 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | +26.67% |
| 46 | OpenAI o200k_base | 3,371,211 | 2.105 | +27.09% |
| 53 | Gemma 4 31B IT | 3,469,812 | 2.167 | +30.81% |
| 54 | EuroLLM 9B | 3,469,953 | 2.167 | +30.82% |
| 57 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | +32.57% |
| 60 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | +41.28% |
| 61 | Llama 3 8B | 3,817,562 | 2.384 | +43.92% |
| 64 | Qwen 3 8B | 3,931,456 | 2.455 | +48.22% |
<!-- /highlights -->

<details>
<summary><strong>Full Romanian leaderboard · all 65 configurations</strong></summary>

The same 1,601,151 whitespace-separated words go through every tokenizer with the original spacing preserved. Equal token counts share a rank.

<!-- documents -->
| Rank | Tokenizer | Tokens ↓ | Tokens / word | vs RAI 96k |
| --- | --- | ---: | ---: | ---: |
| 1 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | -15.73% |
| 2 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | -15.58% |
| 3 | **SuperBPE B · 65% Romanian · digits + hyphens** | 2,241,911 | 1.400 | -15.48% |
| 4 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | -15.46% |
| 5 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | -14.45% |
| 6 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | -14.37% |
| 7 | SuperBPE A · 65% Romanian · standard | 2,332,905 | 1.457 | -12.05% |
| 8 | SuperBPE A · 70% Romanian · standard | 2,336,254 | 1.459 | -11.92% |
| 9 | SuperBPE B · 70% Romanian · standard | 2,341,885 | 1.463 | -11.71% |
| 10 | SuperBPE B · 65% Romanian · standard | 2,342,521 | 1.463 | -11.69% |
| 11 | SuperBPE C · 65% Romanian · standard | 2,371,093 | 1.481 | -10.61% |
| 12 | SuperBPE C · 70% Romanian · standard | 2,373,149 | 1.482 | -10.53% |
| 13 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | -4.57% |
| 14 | BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 1.586 | -4.29% |
| 15 | BPE 96k · 65% Romanian · digits | 2,547,233 | 1.591 | -3.97% |
| 16 | BPE 96k · 70% Romanian · digits | 2,554,769 | 1.596 | -3.69% |
| 17 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | -2.16% |
| 18 | BPE 128k · 47.5% Romanian · standard | 2,608,362 | 1.629 | -1.66% |
| 19 | Early BPE 128k · 70% Romanian · standard | 2,620,677 | 1.637 | -1.20% |
| 20 | BPE 96k · 65% Romanian · hyphens | 2,629,904 | 1.643 | -0.85% |
| 21 | BPE 96k · 70% Romanian · hyphens | 2,636,909 | 1.647 | -0.59% |
| 22 | Early BPE 128k · 47.5% Romanian · standard | 2,644,439 | 1.652 | -0.30% |
| 23 | BPE 96k · 65% Romanian · standard | 2,645,566 | 1.652 | -0.26% |
| 24 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | Reference |
| 25 | BPE 96k · 47.5% Romanian · standard | 2,670,829 | 1.668 | +0.69% |
| 26 | Early BPE 96k · 70% Romanian · standard | 2,675,336 | 1.671 | +0.86% |
| 27 | Early BPE 96k · 47.5% Romanian · standard | 2,705,268 | 1.690 | +1.99% |
| 28 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | +3.75% |
| 29 | Early BPE 64k · 70% Romanian · standard | 2,770,865 | 1.731 | +4.46% |
| 30 | BPE 64k · 47.5% Romanian · standard | 2,777,941 | 1.735 | +4.73% |
| 31 | Early BPE 64k · 47.5% Romanian · standard | 2,808,976 | 1.754 | +5.90% |
| 32 | Salamandra 2B | 3,032,028 | 1.894 | +14.31% |
| 33 | Pilot BPE 96k · Wikipedia · digits + hyphens | 3,080,807 | 1.924 | +16.15% |
| 34 | Pilot BPE 96k · Wikipedia · digits | 3,096,415 | 1.934 | +16.74% |
| 35 | Lab BPE 64,512 · 5% stripped copies | 3,173,031 | 1.982 | +19.62% |
| 36 | Pilot BPE 96k · Wikipedia · hyphens | 3,179,953 | 1.986 | +19.88% |
| 37 | Neurograf 80k · Romanian normalization | 3,189,656 | 1.992 | +20.25% |
| 37 | Neurograf 80k · original | 3,189,656 | 1.992 | +20.25% |
| 39 | Pilot BPE 96k · Wikipedia · standard | 3,195,479 | 1.996 | +20.47% |
| 40 | Amazon Ergo | 3,304,528 | 2.064 | +24.58% |
| 41 | Lab Unigram 32,768 · 5% stripped copies † | 3,358,385 | 2.097 | +26.61% |
| 42 | Lab BPE 32,768 · full Wikipedia refit | 3,359,883 | 2.098 | +26.67% |
| 42 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | +26.67% |
| 44 | Lab BPE 32,768 · no augmentation | 3,360,855 | 2.099 | +26.70% |
| 45 | Lab BPE 32,768 · 5% stripped copies | 3,363,326 | 2.101 | +26.80% |
| 46 | OpenAI o200k_base | 3,371,211 | 2.105 | +27.09% |
| 47 | Pilot BPE 32k · Wikipedia · digits + hyphens | 3,378,168 | 2.110 | +27.36% |
| 48 | RoGemma 2 9B · OpenLLM-Ro | 3,378,865 | 2.110 | +27.38% |
| 49 | Pilot BPE 32k · Wikipedia · digits | 3,390,441 | 2.118 | +27.82% |
| 50 | NemoChonk Nano 95B A7B Preview | 3,432,677 | 2.144 | +29.41% |
| 51 | Qwen4 35B A3B · compat | 3,468,842 | 2.166 | +30.78% |
| 52 | Gemma 3 4B | 3,469,751 | 2.167 | +30.81% |
| 53 | Gemma 4 31B IT | 3,469,812 | 2.167 | +30.81% |
| 54 | EuroLLM 9B | 3,469,953 | 2.167 | +30.82% |
| 55 | Pilot BPE 32k · Wikipedia · hyphens | 3,470,240 | 2.167 | +30.83% |
| 56 | Pilot BPE 32k · Wikipedia · standard | 3,482,555 | 2.175 | +31.29% |
| 57 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | +32.57% |
| 58 | Inkling 2 Mini | 3,572,631 | 2.231 | +34.69% |
| 59 | GLM 5.4 | 3,587,403 | 2.241 | +35.25% |
| 60 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | +41.28% |
| 61 | Llama 3 8B | 3,817,562 | 2.384 | +43.92% |
| 61 | RoLlama 3.1 8B · OpenLLM-Ro | 3,817,562 | 2.384 | +43.92% |
| 63 | Kimi K3.1 Pro | 3,856,817 | 2.409 | +45.40% |
| 64 | Qwen 2.5 7B | 3,931,456 | 2.455 | +48.22% |
| 64 | Qwen 3 8B | 3,931,456 | 2.455 | +48.22% |
<!-- /documents -->

† **Lab Unigram** replaced some characters, including tabs and nonbreaking spaces, with the unknown token (`<unk>`) in 332 of 3,126 documents. Its total includes those documents. All 12 SuperBPE variants preserved the exact text they received in every document.

[How repeated spaces affect token counts](reports/parallel/README.md#repeated-spaces-in-romanian-documents) · [Romanian spelling and decoding tests for 56 of the 65 tokenizers](reports/comparison.md) · [Tokenizer sources](THIRD_PARTY.md)

</details>

### Romanian and English on the same content

On **2,009 FLORES-200 translation pairs**, SuperBPE B uses **18.72% fewer Romanian tokens** and **15.72% fewer English tokens** than RAI BPE 128k. The extra tokens needed for Romanian compared with English drop from 8.15% to **4.30%**.

Comparing B with the single-stage BPE trained on the same data isolates the effect of the second stage. B saves **18.69%** on the Romanian side of FLORES and **18.72%** on a second set of **1,999 WMT16 news pairs**.

<details>
<summary><strong>Translation leaderboard · all 65 configurations on FLORES-200 and WMT16</strong></summary>

Each number is the average tokens per sentence. Rank follows the Romanian FLORES total before rounding. The English columns show what each tokenizer spends on the same content in translation.

<!-- translations -->
| Rank | Tokenizer | FLORES RO ↓ | FLORES EN | WMT16 RO | WMT16 EN |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SuperBPE A · 70% Romanian · digits + hyphens | 23.42 | 23.70 | 21.57 | 23.17 |
| 2 | SuperBPE A · 65% Romanian · digits + hyphens | 23.59 | 22.70 | 21.64 | 22.26 |
| 3 | SuperBPE B · 70% Romanian · digits + hyphens | 23.70 | 23.82 | 21.88 | 23.37 |
| 4 | SuperBPE A · 70% Romanian · standard | 23.84 | 24.13 | 21.97 | 23.57 |
| 5 | **SuperBPE B · 65% Romanian · digits + hyphens** | 23.88 | 22.90 | 21.98 | 22.50 |
| 6 | SuperBPE A · 65% Romanian · standard | 24.01 | 23.12 | 22.05 | 22.65 |
| 7 | SuperBPE B · 70% Romanian · standard | 24.15 | 24.25 | 22.31 | 23.77 |
| 8 | SuperBPE C · 70% Romanian · digits + hyphens | 24.29 | 24.20 | 22.47 | 23.77 |
| 9 | SuperBPE B · 65% Romanian · standard | 24.32 | 23.33 | 22.39 | 22.89 |
| 10 | SuperBPE C · 65% Romanian · digits + hyphens | 24.44 | 23.33 | 22.58 | 22.96 |
| 11 | SuperBPE C · 70% Romanian · standard | 24.75 | 24.61 | 22.91 | 24.16 |
| 12 | SuperBPE C · 65% Romanian · standard | 24.87 | 23.76 | 23.00 | 23.37 |
| 13 | Pilot BPE 96k · Wikipedia · digits + hyphens | 29.21 | 31.21 | 28.19 | 30.15 |
| 14 | BPE 96k · 70% Romanian · digits + hyphens | 29.32 | 27.34 | 27.05 | 26.86 |
| 15 | BPE 96k · 65% Romanian · digits + hyphens | 29.38 | 26.92 | 27.04 | 26.51 |
| 16 | BPE 128k · 70% Romanian · standard | 29.39 | 27.17 | 27.26 | 26.75 |
| 17 | Pilot BPE 96k · Wikipedia · digits | 29.46 | 31.17 | 28.43 | 30.11 |
| 18 | Neurograf 80k · Romanian normalization | 29.51 | 33.82 | 27.33 | 32.30 |
| 19 | Neurograf 80k · original | 29.51 | 33.82 | 27.33 | 32.30 |
| 20 | BPE 96k · 70% Romanian · digits | 29.56 | 27.34 | 27.32 | 26.87 |
| 21 | Early BPE 128k · 70% Romanian · standard | 29.58 | 27.85 | 27.39 | 27.34 |
| 22 | BPE 96k · 65% Romanian · digits | 29.62 | 26.93 | 27.31 | 26.52 |
| 23 | Pilot BPE 96k · Wikipedia · hyphens | 29.63 | 31.60 | 28.59 | 30.52 |
| 24 | BPE 128k · 47.5% Romanian · standard | 29.65 | 26.59 | 27.42 | 26.25 |
| 25 | BPE 96k · 70% Romanian · hyphens | 29.73 | 27.76 | 27.46 | 27.27 |
| 26 | BPE 96k · 65% Romanian · hyphens | 29.78 | 27.35 | 27.45 | 26.91 |
| 27 | Early BPE 128k · 47.5% Romanian · standard | 29.86 | 26.79 | 27.63 | 26.42 |
| 28 | Pilot BPE 96k · Wikipedia · standard | 29.88 | 31.58 | 28.84 | 30.50 |
| 29 | BPE 96k (released) · 70% Romanian · standard | 29.98 | 27.77 | 27.72 | 27.28 |
| 30 | BPE 96k · 65% Romanian · standard | 30.04 | 27.35 | 27.71 | 26.92 |
| 31 | Early BPE 96k · 70% Romanian · standard | 30.16 | 28.58 | 27.90 | 28.01 |
| 32 | BPE 96k · 47.5% Romanian · standard | 30.33 | 26.98 | 28.01 | 26.67 |
| 33 | Early BPE 96k · 47.5% Romanian · standard | 30.51 | 27.22 | 28.16 | 26.78 |
| 34 | Lab BPE 64,512 · 5% stripped copies | 30.53 | 33.15 | 29.17 | 31.97 |
| 35 | BPE 64k · 70% Romanian · standard | 31.05 | 28.91 | 28.65 | 28.31 |
| 36 | Early BPE 64k · 70% Romanian · standard | 31.21 | 29.86 | 28.82 | 29.19 |
| 37 | BPE 64k · 47.5% Romanian · standard | 31.54 | 27.76 | 29.00 | 27.36 |
| 38 | Early BPE 64k · 47.5% Romanian · standard | 31.70 | 28.00 | 29.21 | 27.58 |
| 39 | Pilot BPE 32k · Wikipedia · digits + hyphens | 32.66 | 38.04 | 31.42 | 36.67 |
| 40 | Lab BPE 32,768 · full Wikipedia refit | 32.75 | 37.07 | 31.19 | 35.63 |
| 40 | RAI Lab 300M · released BPE 32,768 | 32.75 | 37.07 | 31.19 | 35.63 |
| 42 | Lab BPE 32,768 · no augmentation | 32.78 | 37.14 | 31.52 | 35.82 |
| 43 | Lab BPE 32,768 · 5% stripped copies | 32.83 | 37.14 | 31.34 | 35.80 |
| 44 | Pilot BPE 32k · Wikipedia · digits | 32.87 | 38.00 | 31.63 | 36.64 |
| 45 | Pilot BPE 32k · Wikipedia · hyphens | 33.01 | 38.40 | 31.77 | 37.03 |
| 46 | Pilot BPE 32k · Wikipedia · standard | 33.21 | 38.40 | 31.99 | 37.02 |
| 47 | Lab Unigram 32,768 · 5% stripped copies † | 33.75 | 41.06 | 32.15 | 39.67 |
| 48 | Salamandra 2B | 35.38 | 28.76 | 32.54 | 28.21 |
| 49 | Amazon Ergo | 39.61 | 26.44 | 36.36 | 26.43 |
| 50 | EuroLLM 9B | 40.20 | 28.04 | 37.11 | 27.85 |
| 51 | RoGemma 2 9B · OpenLLM-Ro | 40.80 | 26.31 | 37.30 | 26.32 |
| 52 | Gemma 3 4B | 41.42 | 26.38 | 37.81 | 26.40 |
| 52 | Gemma 4 31B IT | 41.42 | 26.38 | 37.81 | 26.40 |
| 54 | Qwen4 35B A3B · compat | 42.09 | 26.73 | 38.16 | 26.45 |
| 55 | OpenAI o200k_base | 42.48 | 26.09 | 38.37 | 25.85 |
| 56 | Mistral Nemo · Tekken | 43.35 | 27.03 | 39.73 | 26.82 |
| 57 | NemoChonk Nano 95B A7B Preview | 43.97 | 26.77 | 40.00 | 26.57 |
| 58 | Inkling 2 Mini | 44.01 | 28.43 | 40.53 | 28.37 |
| 59 | GLM 5.4 | 45.46 | 26.38 | 41.36 | 26.14 |
| 60 | DeepSeek V4.1 Flash | 48.78 | 26.25 | 44.09 | 26.16 |
| 61 | Llama 3 8B | 49.21 | 26.36 | 44.35 | 26.15 |
| 61 | RoLlama 3.1 8B · OpenLLM-Ro | 49.21 | 26.36 | 44.35 | 26.15 |
| 63 | Qwen 2.5 7B | 49.82 | 26.82 | 44.93 | 26.57 |
| 63 | Qwen 3 8B | 49.82 | 26.82 | 44.93 | 26.57 |
| 65 | Kimi K3.1 Pro | 49.95 | 26.34 | 45.16 | 26.11 |
<!-- /translations -->

† **Lab Unigram** replaced characters with `<unk>` in four sentences, one Romanian and one English sentence from each dataset. The averages include all four.

[Full results and 95% intervals](reports/parallel/README.md) · [Matched vocabulary sizes](reports/parallel/vocabulary.md) · [Reproduction method](docs/parallel.md)

</details>

## Benchmark plots

In the opening example, each block below represents one token. The dots mark spaces. Follow `o carte` and `de la` from the first row to the last to see where SuperBPE combines words.

[![The example sentence splits into 15 tokens with released RAI BPE, 12 with the matching single-stage BPE and 9 with SuperBPE B.](reports/figures/segmentation.svg)](reports/figures/segmentation.svg)

### Romanian documents

[![Romanian token counts on 3,126 documents. SuperBPE A leads with 2,235,267 tokens and SuperBPE B follows closely with 2,241,911.](reports/figures/public.svg)](reports/figures/public.svg)

<details>
<summary><strong>Formatting, Romanian grammar and context windows</strong></summary>

Legal documents account for 98.88% of the repeated whitespace removed in this test. Collapsing those runs reduces SuperBPE B’s token count by 1.77% and Neurograf’s by 18.70%.

[![Token counts on the same documents after collapsing repeated spaces.](reports/figures/layout.svg)](reports/figures/layout.svg)

Across 24 samples of news, administration, forum posts and literature, B uses **789 tokens** and the released tokenizer uses **900**. [Results by writing style](reports/linguistic/g2.md#domains)

[![Tokens per word on 704 Romanian words across four writing styles.](reports/figures/g2.svg)](reports/figures/g2.svg)

On the Romanian RRT treebank, 99% of measured grammatical dependencies span at most **24 tokens** with B and **29** with the released BPE. This measures the distance between related words. Choosing an attention window still requires model tests. [Method](docs/linguistic.md#dependencies-and-sliding-windows)

[![The 99th percentile of Romanian dependency distances for selected tokenizers.](reports/figures/ud.svg)](reports/figures/ud.svg)

</details>

### Translations and input cost

[![Mean Romanian and English tokens per sentence on FLORES-200, with a separate spacing test on Romanian documents.](reports/figures/parallel.svg)](reports/figures/parallel.svg)

[Download the chart as a PNG](reports/parallel/romanian-english.png) · [Compare any two tokenizers](reports/parallel/index.html)

<details>
<summary><strong>Savings by language, vocabulary size and input budget</strong></summary>

Against the ten multilingual references from Amazon Ergo through Kimi in this chart, SuperBPE B saves **39.69–52.19%** on Romanian FLORES text and **12.22–19.46%** on English.

[![SuperBPE B compared with fourteen references on FLORES-200 and WMT16.](reports/figures/paired-savings.svg)](reports/figures/paired-savings.svg)

We also shortened each vocabulary to the same **80,174 content entries**. A retains 16,302 second-stage entries, B retains 302 and C has yet to reach its second stage. With 65% Romanian training text and the digit and hyphen rules, they save **18.06%, 6.70% and 0%** on Romanian news against the matching BPE. [All 379 measurements](reports/parallel/vocabulary.md)

[![Romanian and English token lengths as the vocabulary grows, with the three SuperBPE allocations compared at equal sizes.](reports/figures/vocabulary.svg)](reports/figures/vocabulary.svg)

At USD 1 per million input tokens, a million Romanian sentences like those in FLORES would cost **USD 23.88** with B and **USD 29.39** with RAI BPE 128k. At 8,192 available tokens, that works out to about **343 versus 279 sentences**. Actual cost per correct answer depends on the model, task and output length.

[![Projected cost and sentences per window for Romanian FLORES text.](reports/figures/capacity.svg)](reports/figures/capacity.svg)

</details>

### Speed and model quality

The compression winner and the lowest-loss tokenizer differ. In a small language-model experiment, **SuperBPE C · 65% Romanian · standard** achieved the lowest mean loss at **2.7518 bits per byte**. The default B scored **2.8012** against **2.7605** for its matching BPE. Lower is better. Two seeds per configuration give limited evidence for choosing a production tokenizer.

<details>
<summary><strong>Language-model loss across 44 runs</strong></summary>

All 44 models trained on the same 4,096 Romanian text samples. The two dots on each row show how much results changed when training started from different random weights. Six configurations also tested initializing phrase embeddings from the words that make them up.

[![Held-out loss for four BPE models, twelve SuperBPE variants and six additional embedding experiments, each with two seeds.](reports/figures/quality.svg)](reports/figures/quality.svg)

[All scores](reports/experiments.md#language-model-screen) · [Training setup](docs/benchmarks.md#equal-byte-language-model-proxy) · [Data overlap](docs/training-data.md#what-trained-the-small-language-models)

</details>

<details>
<summary><strong>CPU speed and streaming prompts</strong></summary>

The [CPU comparison](reports/comparison.md#cpu-throughput) measures 56 tokenizers on the same batch of 90 documents. The chart below uses a separate workload to compare implementations of B. The fastest path assumes the input has already been normalized.

[![CPU speed for SuperBPE B with offsets, portable encoding, Cython and pre-normalized input.](reports/figures/runtime.svg)](reports/figures/runtime.svg)

Adding text can change the last tokens of a prompt. Across 14,633 continuations the streaming API reused **99.62%** of existing token IDs. In a separate [timing test](reports/experiments.md#cpu-and-cache-behavior), appending 80 characters to each of 512 prompts was **7.02× faster** than re-encoding each prompt in full. [Streaming example](docs/runtime.md#exact-appends)

</details>

## Quick start

For a direct download, [load SuperBPE B with Transformers](#hugging-face-transformers). For the CLI and offline Python API, use **Python 3.11 or newer**.

```sh
git clone https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git
cd RAI-superBPE-tokenizer
python -m pip install -e .
rai-superbpe compare "Și-a luat o carte de la bibliotecă în 2026."
```

The command prints the token IDs, count and decoded text for the three tokenizers in the opening example. To use the default in Python, encode a batch of strings and decode the first result.

```python
from rai_superbpe import load, raw_batch

tokenizer = load()
text = "Și-a luat o carte de la bibliotecă în 2026."
ids = raw_batch(tokenizer, [text])[0]

print(len(ids))  # 9
assert tokenizer.decode(ids) == text
```

Use `rai-superbpe list` to see all 25 bundled tokenizers. For an existing checkpoint, keep the tokenizer it was trained with. Switching tokenizers changes what the model’s IDs mean.

[Python API and streaming](docs/runtime.md) · [Tokenizer catalog](docs/model-index.md) · [Optional CPU acceleration](docs/runtime.md#acceleration)

### Hugging Face Transformers

#### Use the installed fast adapter

Install the release from GitHub, or run `python -m pip install -e ".[hf]"` in the checkout. The installed adapter reads the trained files from the Hub without executing downloaded Python.

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.1.0"
```

```python
import rai_superbpe
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("XooR/RAI-superBPE-tokenizer")
assert tok.is_fast
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text)
assert len(row.input_ids) == 9
assert text[slice(*row.token_to_chars(3))] == " de la"
print(row.tokens(), row.word_ids())
```

Importing `rai_superbpe` and `AutoTokenizer` works in either order. The `hf` extra registers the local adapter when Transformers loads. For an entirely offline workflow use `rai_superbpe.RAISuperBPETokenizerFast.from_rai()`. For preprocessing that only needs lists of IDs use `tok.encode_batch_fast(texts)`.

The fast interface keeps both trained stages. It returns IDs, masks and requested offsets immediately. Methods like `word_ids(i)` and `token_to_chars(i, j)` build and cache the native alignment for row `i` on first access. Pairs and overflow windows use the original Tokenizers callback. [See the measured costs](reports/native-fast/README.md#what-does-the-fast-interface-cost).

#### Use the public release without installing RAI

Load **SuperBPE B** directly from [Hugging Face](https://huggingface.co/XooR/RAI-superBPE-tokenizer) without cloning this repository. Review the [Python files at the pinned revision](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/2f6b4d8431e8bc5e6c92fb0e86ba233b4b94ba58) before enabling custom code. Use a checkpoint trained with the same vocabulary and ID layout.

```sh
python -m pip install "transformers>=5.27.1,<6" "tokenizers==0.23.3" numpy jinja2
```

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="2f6b4d8431e8bc5e6c92fb0e86ba233b4b94ba58",
    trust_remote_code=True,
)
text = "Și-a luat o carte de la bibliotecă în 2026."
ids = tok.encode(text)
assert tok.is_fast and len(ids) == 9 and tok.decode(ids) == text
```

For the other 11 variants, pass a [subfolder from the catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json), for example `subfolder="variants/ro65-digits-hyphens-a"`. This revision includes the fast adapter. A standard Transformers installation needs either the local RAI integration or permission to run the reviewed Hub code.

#### Export a tokenizer

Both APIs support padding, truncation, attention masks and tensor outputs. Install the local adapter with `python -m pip install -e ".[hf]"`. For PyTorch generation and training, use `".[integration]"` instead.

```python
from rai_superbpe import RAISuperBPETokenizerFast

tok = RAISuperBPETokenizerFast.from_rai()  # SuperBPE B
batch = tok(["Bună ziua!", "Ce mai faci?"], padding=True,
            truncation=True, max_length=512, return_tensors="np")
print(batch.input_ids, batch.attention_mask)
tok.save_pretrained("out/my-tokenizer")
```

You can share that folder with someone who has Transformers installed. The export includes the Python implementation, so review it before enabling custom code.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "out/my-tokenizer", trust_remote_code=True, local_files_only=True
)
assert len(tok.encode("Și-a luat o carte de la bibliotecă în 2026.")) == 9
```

The **two-stage adapter** reproduced the saved IDs for all 12 variants on 3,126 documents each. The [integration guide](docs/transformers.md) covers Hub packages, training, chat templates, streaming, ONNX Runtime and llama.cpp. For a fast tokenizer folder with a model card and attribution, run `rai-superbpe export-hf out/rai-superbpe --fast`. Omit `--fast` for the original Python adapter. Keep the whole directory.

### Native Rust export

The new Rust model preserves the boundary rules of each stage. The first BPE runs within the saved pre-tokenizer splits. The second merges the resulting IDs across those splits in learned rank order, before padding and truncation. It carries the original character spans through each merge. The model uses the same vocabulary and output head as the corresponding trained SuperBPE variant.

After [building the compatible Tokenizers wheel](docs/rust-native.md), export one checkpoint with `python -m rai_superbpe export-rust out/romanian`. The output contains a standalone `tokenizer.json` and a standard Transformers configuration. Applications using that wheel need neither the RAI package nor remote code.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("out/romanian", trust_remote_code=False)
assert tok.is_fast
assert tok.encode(" de la") == [80002]
assert tok("Și-a luat o carte de la bibliotecă în 2026.").input_ids == [
    75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141
]
```

The regular Tokenizers 0.23.3 wheel cannot read this model type. The Rust build preserves all 128 control spellings as literal text by default, including when a program opens the JSON directly. Insert trusted chat delimiters by ID. The [integration guide](docs/rust-native.md#chat-and-streaming) explains chat, tools, streaming and the optional ID permutation.

On 90 Romanian documents, default B encoded IDs **29% faster** and returned Transformers offsets **37% faster** than the portable adapter. Its retained memory increase fell from 141.2 to 55.1 MiB. Decoding was **10% slower** for B. Across all variants, median decoding throughput increased by 2%.

[Full parity, CPU throughput and memory results](reports/rust-native/README.md) · [Rust implementation](native/hf/superbpe.rs) · [Prepare the upstream patch](tools/prepare_rust.py)

### Experimental stock Transformers export

The [fast Transformers adapter](docs/native-fast.md) is the default for models trained with SuperBPE. It runs both stages. A **stock export** folds the two merge lists into a single BPE that Transformers can read without the RAI package or remote code. It preserves all 96,000 vocabulary entries, but some inputs select different embedding rows.

| Inputs with different IDs | Checks | Stock export | Stock with Python verification | Two-stage Rust |
|---|---:|---:|---:|---:|
| SuperBPE B on Romanian Wikipedia, books and law | 3,126 | 0 | 0 | **0** |
| SuperBPE B on code | 299 | 10 | 0 | **0** |
| All 12 variants across 23 groups, including the two rows above | 432,768 | 798 | 0 | **0** |
| All 12 variants on 200,000 generated strings each | 2,400,000 | 11,527 | 0 | **0** |

The verifier matched the trained character offsets on every check. It recomputes the first stage, checks neighboring token pairs and reruns the second stage on rejected rows. That extra work makes it useful for auditing. For the default B variant on 90 Romanian documents, verification ran at **2.05 MB/s** versus **4.03 MB/s** for the exact portable encoder. The exact Transformers adapter reached **4.40 MB/s** and stock Transformers **3.97 MB/s**. [Measurements, failure examples and results by variant](reports/native-json/README.md)

We also tried fitting the boundary rules directly to all historical inputs. That eliminated every error on those same examples, but errors on new strings rose from **11,527 to 14,867**. The packaged rules therefore use the trained vocabulary and synthetic probes only. [Calibration experiment](reports/native-json/README.md#what-happens-if-we-fit-on-the-test-cases)

To try the stock export, run these commands from a checkout of this repository and choose a new output directory.

```sh
python -m pip install -e ".[hf]"
python -m rai_superbpe export-native-json out/stock-b --allow-approximate
```

The resulting folder loads in stock Transformers without the RAI package or remote code.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("out/stock-b", local_files_only=True, trust_remote_code=False)
assert tok.is_fast
assert tok("    def").input_ids == [80023]
assert min(tok("<|im_start|>").input_ids) >= 128  # literal user text
```

**Keep `tokenizer_config.json` alongside `tokenizer.json`.** The configuration tells Transformers to treat all 128 control spellings as literal text. A bare Tokenizers reload needs a [manual flag](reports/native-json/README.md#literal-text-and-chat). For chat, the [local helper](reports/native-json/README.md#literal-text-and-chat) inserts trusted template IDs separately. The research folder deliberately omits a default chat template.

To check a local export against its trained tokenizer, use the installed RAI package. The verifier returns corrected IDs and character offsets for literal text.

```python
from rai_superbpe.verified import VerifiedEncoder

verified = VerifiedEncoder.from_export("out/stock-b")
row = verified.encode_batch(["    def"])[0]
assert row.ids == [80023] and row.offsets == [(0, 7)]
```

### vLLM and SGLang

The [serving guide](docs/serving.md) includes launch commands for **vLLM 0.36.0** and **SGLang 1.0.1**. The local `rai-serve` API supports text and chat completions, streaming, reasoning, function calls and prompt-cache usage. It sends token IDs directly to the engine, so user text like `<|im_end|>` stays literal.

Both engines ran on an **RTX 3090** with a small scripted checkpoint. We checked the prompt IDs, output IDs, tool calls and cache reuse through the OpenAI client. Separately, each engine’s tokenizer loader reproduced all **27,597,293 IDs** across the 12 variants. The scripted checkpoint tests the serving code and has no learned language ability.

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

Both stages of the default tokenizer learned from the same **515,238 documents**. By character count, **65%** came from Romanian FineWeb-2 and HPLT, **20%** from English FineWeb-Edu, **10%** from CodeParrot-clean and **5%** from FineMath. Romanian text is normalized to NFC and legacy `ş` and `ţ` are mapped to `ș` and `ț`. Missing diacritics are left as written.

[![The default training data by source, with the two other training mixtures for comparison.](reports/figures/training-mix.svg)](reports/figures/training-mix.svg)

To train a small tokenizer on your CPU, start with the [20-document example](docs/training.md#train-and-load-a-small-model). The trainer accepts plain text, JSONL and gzip files. The [full training guide](docs/training.md) covers corpus preparation, vocabulary sizes, phrase learning and alignment. The [dataset record](docs/training-data.md) includes exact counts, versions and exclusions.

## Reproduce the results

Run the tests and rebuild the statistics from the included counts without downloading any language models.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.parallel_stats --check
python -m benchmarks.report --check
```

To explore results offline, open the [Romanian document explorer](reports/index.html) or the [bilingual calculator](reports/parallel/index.html) locally. To repeat the measurements from source text, follow the [Romanian evaluation guide](docs/evaluation.md) and [translation benchmark guide](docs/parallel.md). External tokenizer files and translation datasets are downloaded separately.

## Credits and references

This project builds on the Romanian tokenizer work of [RAI](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab).

- Liu et al. (2025), [SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423). The two-stage architecture for learning tokens across word boundaries.
- Sennrich, Haddow and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/). The BPE approach to learning subwords.
- Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). Comparing token counts across translations.

[Full bibliography](docs/references.md) · [Earlier RAI experiments](reports/context/README.md)

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY.md) for attribution and dataset terms.

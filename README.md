# RAI SuperBPE

[![Hugging Face tokenizers](https://img.shields.io/badge/Hugging%20Face-Tokenizers-FFD21E?logo=huggingface&logoColor=FFD21E&style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer) [![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315EA8?style=flat-square)](LICENSE)

RAI SuperBPE is a tokenizer built for the **[Romanian AI initiative (RAI)](https://www.romania-ai.com/)**. The default **SuperBPE B Unicode** uses **15.54% fewer tokens** than the released RAI BPE on 3,126 Romanian documents. Its 96,512 entries include 512 extra merges that keep more UTF-8 characters in one token.

SuperBPE learns its vocabulary in **two stages**. The first starts with UTF-8 bytes and uses byte pair encoding (BPE) to merge frequently occurring pairs into word fragments and whole words. The second learns which neighboring tokens to merge across spaces. For example, it can combine `de` and `la` into a single token for `de la`. Each such merge frees one position in the model’s context window.

This repository includes **12 trained SuperBPE variants** developed at [capablanca.ai](https://capablanca.ai), two [byte coverage options](#byte-fallback-on-the-shared-g2-corpus) for B, the original RAI BPE tokenizer and the code to train and compare them locally with Python and a CPU.

> **Experimental Rust branch.** The [native Rust export](#native-rust-export) runs both stages inside a [custom Tokenizers build](docs/rust-native.md). The [parity run](reports/rust-native/README.md) found zero ID or offset mismatches in **3,304,896 comparisons** across all 12 original fits, B Reuse and the default B Unicode. Each comparison checked both ID layouts. The [standard adapter](#hugging-face-transformers) remains available with the stock wheel.

**[v1.3.0](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0) changes the default.** Python, the CLI and the Hugging Face root now load B Unicode. It retains the meanings of IDs 0–95,999 and adds IDs 96,000–96,511. A model using it needs **96,512 trained input and output rows**. Rebuild tokenized datasets and prompt caches when switching.

> **Using a model trained with the previous default?** Keep `load("quota-both-B")`, `--model quota-both-B` or the [v1.2.0 Hub root](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.2.0). The [v1.3.0 catalog](#hugging-face-transformers) also provides the same 96k B tokenizer in a named folder.

**Why B Unicode?** It had the lowest byte fallback among our 14 SuperBPE configurations on G2, keeps every three-digit string intact and uses one integer per token. The learned variant of [experimental SuperBPE+ X](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) used **9.03% fewer context positions than B Unicode** on 3,126 Romanian documents. X [packs three extra fields into each position](docs/benchmarks.md#experimental-branch), so existing models need additional embeddings, output heads, training and custom serving adapters.

[Quick start](#quick-start) · [Leaderboards](#romanian-leaderboard) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Benchmark plots](#benchmark-plots) · [Model quality](#compression-and-model-quality) · [Transformers](#hugging-face-transformers) · [Serving](#vllm-and-sglang) · [Training](#training) · [Reproduce](#reproduce-the-results)

## What’s new since RAI BPE 96k

- **Shorter Romanian inputs.** B Unicode saved **412,327 tokens** across Wikipedia, books and legislation. It keeps `Și-a` and every three-digit string from `000` to `999` as single tokens. The [model experiments](#compression-and-model-quality) show why shorter inputs alone cannot predict model quality.
- **Fewer split characters.** Compared with 96k B on the shared Romanian G2 corpus, **B Reuse** reduced mean byte fallback by **10.8%** with the existing vocabulary. **B Unicode** reduced it by **64.8%** with 512 extra entries. Neither lengthened a single document. [Results and trade-offs](#byte-fallback-on-the-shared-g2-corpus)
- **CPU speed.** With [optional Cython acceleration](docs/runtime.md#acceleration), B Unicode decoded **2.27× as fast** as the released RAI BPE (38.32 vs 16.85 MB/s). Encoding was slower (4.73 vs 6.11 MB/s) on the [same 90 documents](reports/comparison.md#cpu-throughput).
- **Romanian spelling or exact text.** The current flat and experimental X tokenizers share the same default. They compose Unicode accents and map `ş/ţ` to `ș/ț`, including uppercase. They leave missing diacritics alone. Use `load(normalization="literal")` when source spelling matters, for example in historical transcriptions. [Input modes](docs/runtime.md#encoding-and-decoding)
- **Streaming prompts.** [Batched updates](docs/runtime.md#exact-appends) produce the same tokens as a full pass and identify which cached tokens to replace. The 96k B fit took **32 ms** to extend 512 cached prompts versus **246 ms** to re-encode them in full in the [v1.1.0 run](reports/native-fast/README.md#wider-regression-checks).
- **Training new models.** You can [preserve existing IDs](docs/runtime.md#encoding-and-decoding) for shared tokens and [initialize phrase embeddings](docs/runtime.md#initializing-a-new-model) from their component tokens.
- **Fast tokenizer API.** Access word, character and sequence positions through `PreTrainedTokenizerFast`. Ordinary batches build alignment objects only for the rows you inspect. In our [90-document test](reports/native-fast/README.md#what-does-the-fast-interface-cost), 96k B returned offsets **7.20× faster** than the previous fast adapter and built all native alignments **4.00× faster**. Standalone tokenization leaves PyTorch and Transformers unloaded.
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

**Unicode coverage adds 512 more entries** for byte sequences that the 96k B fit splits. For example, ` Č` goes from two tokens to one. The example sentence above still takes nine tokens. Decoding uses the same standard integer IDs and requires no additional model head.

Each block below represents one token. Dots mark spaces.

[![The example sentence splits into 15 tokens with released RAI BPE, 12 with the matching single-stage BPE and 9 with SuperBPE B Unicode.](reports/figures/segmentation.svg)](reports/figures/segmentation.svg)

The 12 original fits have **96,000 vocabulary entries**. SuperBPE A reserves 32,000 for the second stage, SuperBPE B reserves 16,000 and SuperBPE C reserves 8,000. We trained each with either 65% or 70% Romanian text by character count, using standard splitting or the Romanian digit and hyphen rules. B Reuse and B Unicode build on the 65% B fit with digit and hyphen rules.

## Romanian leaderboard

**SuperBPE takes the first 14 places** on 3,126 Romanian Wikipedia articles, books and legal documents. SuperBPE A leads with **15.73% fewer tokens** than the released RAI BPE 96k.

B Unicode uses 4,922 more tokens than A across the entire collection and keeps all 1,000 three-digit strings intact. The top-ranked A keeps 798.

The table highlights selected tokenizers at their ranks among all 67. **Fertility** counts tokens per whitespace word. **Compression rate** counts Unicode characters per token. Both use the full text, including repeated spaces. A negative percentage means fewer tokens than the released RAI tokenizer. Equal totals share a rank. [Paired comparisons for all 67](reports/efficiency/comparisons.md#romanian-documents)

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
<summary><strong>Full Romanian leaderboard · all 67 configurations</strong></summary>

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

[Romanian documents](#romanian-documents) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Translations](#romanian-and-english-on-the-same-content) · [Model loss](#compression-and-model-quality) · [Prompt savings](#how-much-space-does-superbpe-save-on-long-prompts) · [Generation](#rai-150m-generation) · [CPU speed](#cpu-speed-and-streaming)

### Romanian documents

B Unicode shortened **3,049 of 3,126 documents** compared with RAI BPE 96k. It tied on 37 and needed more tokens on 40. The median document saved **0.250 tokens per word**. [Paired results by tokenizer](reports/efficiency/comparisons.md#romanian-documents)

[![Romanian token counts on 3,126 documents. SuperBPE A leads with 2,235,267 tokens and SuperBPE B Unicode uses 2,240,189.](reports/figures/public.svg)](reports/figures/public.svg)

<details>
<summary><strong>Formatting, Romanian grammar and context windows</strong></summary>

Legal documents account for 98.88% of the repeated whitespace removed in this test. Collapsing those runs reduces SuperBPE B Unicode’s token count by 1.77% and Neurograf’s by 18.70%.

[![Token counts on the same documents after collapsing repeated spaces.](reports/figures/layout.svg)](reports/figures/layout.svg)

Across 24 samples of news, administration, forum posts and literature, B Unicode uses **789 tokens** and the released tokenizer uses **900**. [Results by writing style](reports/linguistic/g2.md#domains)

[![Tokens per word on 704 Romanian words across four writing styles.](reports/figures/g2.svg)](reports/figures/g2.svg)

On the Romanian RRT treebank, 99% of measured grammatical dependencies span at most **24 tokens** with B Unicode and **29** with the released BPE. This measures the distance between related words. Choosing an attention window still requires model tests. [Method](docs/linguistic.md#dependencies-and-sliding-windows)

[![The 99th percentile of Romanian dependency distances for selected tokenizers.](reports/figures/ud.svg)](reports/figures/ud.svg)

</details>

### Byte fallback on the shared G2 corpus

**B Unicode used fewer tokens than RAI BPE 96k on 3,729 of 3,806 documents.** It averaged **5.148 characters per token** and **1.267 tokens per word**, compared with **4.279** and **1.520** for RAI BPE. The [G2 bake-off](reports/g2-bakeoff/README.md) averages five domains equally and uses a shared word-counting rule. Three domains overlap the Romanian leaderboard above.

G2 scored the existing checkpoints. Both stages of B learned from the [65% Romanian mix](docs/training-data.md#65-romanian). The [56-candidate comparison](reports/g2-bakeoff/table.md) covers 54 ready registry entries plus Reuse and Unicode evaluated locally with the same harness.

[![Characters per token and tokens per word with 95% intervals for 11 G2 candidates](reports/figures/g2-rates.svg)](reports/g2-bakeoff/README.md#compression-and-paired-changes)

**Byte fallback** measures a different issue. A tokenizer can split a character like `Č` across tokens. The full sequence decodes correctly, but each fragment alone produces a replacement character. G2 counts the percentage of partial tokens in each domain and averages the five rates.

| Tokenizer | Vocabulary | Mean fallback ↓ | Fallback rank | Fertility rank | Split characters ↓ | Total tokens ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode · local, default | 96,512 | **0.0411%** | 10 | 4 | **685** | **2,568,982** |
| SuperBPE B Reuse · local | 96,000 | 0.1041% | 18 | 5 (tie) | 2,214 | 2,570,711 |
| SuperBPE B (96k) | 96,000 | 0.1168% | 21 | 5 (tie) | 2,414 | 2,570,711 |
| RAI BPE 96k | 96,000 | 0.2052% | 32 | 26 | 4,650 | 3,059,690 |

**B Unicode** cut mean fallback by **64.8%** relative to B. It shortened 204 documents, left 3,602 unchanged and saved **1,729 tokens (0.067%)** overall. **B Reuse** cut fallback by **10.8%** without changing a single document’s token count. All three profiles recovered every normalized document and preserved all 540,020 Romanian diacritics. G2 helped guide these changes, so we also tested other languages and domains.

**What happens without diacritics?** Removing them increased B Unicode’s tokens per word by **0.99%** on average across domains (95% interval **0.80% to 1.14%**). Legacy `ş/ţ` cost **0%** extra because B Unicode maps them to `ș/ț`.

[![Document counts for B Unicode versus RAI BPE, the two coverage profiles and both spelling changes](reports/figures/g2-paired.svg)](reports/efficiency/comparisons.md#shared-g2-corpus)

<details>
<summary><strong>Spelling overhead, paired tests and the full G2 ranking</strong></summary>

[![Token overhead with diacritics removed or replaced by cedillas for 12 tokenizers](reports/g2-bakeoff/spelling.svg)](reports/efficiency/comparisons.md#spelling)

The [paired study](reports/efficiency/README.md#paired-tests) compares tokenizers on each document. Rankings were fairly consistent across documents (Friedman test, Kendall’s W = 0.768 on the public corpus and 0.845 on G2). The tables include rank-biserial effects and Bonferroni-adjusted Wilcoxon tests for [the public corpus](reports/efficiency/comparisons.md#romanian-documents), [G2](reports/efficiency/comparisons.md#shared-g2-corpus) and [spelling changes](reports/efficiency/comparisons.md#spelling).

On G2, every document that changed length with Unicode got shorter (rank-biserial r = −1 for fertility, adjusted p = 9.77 × 10⁻³²). Most documents tied, so the median saving was zero.

B Unicode had the lowest fallback rate among the 14 RAI SuperBPE configurations. Nine candidates had lower rates overall, including three that lost text on decoding.

[![All 56 candidates ranked by byte fallback alongside fertility](reports/g2-bakeoff/leaderboard.svg)](reports/g2-bakeoff/table.md#byte-fallback)

</details>

<details>
<summary><strong>Choosing a coverage profile, spacing controls and multilingual checks</strong></summary>

**Which should I use?** Keep the exact tokenizer for an existing checkpoint. For new training with a fixed 96,000-row vocabulary, **Reuse** moves a byte boundary between two existing tokens. For example, it encodes ` ■` as a space and a whole square. It can change the input sequence even when its length stays the same.

**Unicode** keeps B’s existing ID meanings and adds 512 final merges. For example, it turns the two fragments of ` Č` into one token. The model needs 96,512 usable input and output rows and training on the new IDs. Both options use the standard decoder. The 96k B fit remains available for checkpoint compatibility.

[![G2 byte fallback by domain with paired measurements for the two new profiles, B and RAI BPE](reports/coverage/g2.svg)](reports/coverage/g2.md)

[Replacing nonbreaking spaces](reports/g2-bakeoff/README.md#why-spacing-matters) brought 96k B and RAI BPE close to the same fallback rate. The main ranking keeps those spaces intact.

[![Fallback before and after the nonbreaking space control](reports/g2-bakeoff/fallback.svg)](reports/g2-bakeoff/README.md#why-spacing-matters)

Across **409,836 sentences in 204 FLORES language and script sets**, neither option increased any sentence’s token count. Unicode also saved 649 tokens across 2,250 held-out web, English, code and mathematics documents. The size of the fallback improvement varies by script and domain.

[![Partial UTF-8 tokens in Romanian, English, code, web and mathematics](reports/coverage/domains.svg)](reports/coverage/domains.md)

[How we chose the rules](docs/training.md#rebuild-the-byte-coverage-profiles) · [Speed, compatibility and model quality](reports/coverage/README.md) · [Paired confidence intervals](reports/coverage/g2.md#paired-comparisons)

</details>

### Romanian and English on the same content

On **2,009 FLORES-200 translation pairs**, SuperBPE B Unicode uses **18.74% fewer Romanian tokens** and **15.73% fewer English tokens** than RAI BPE 128k. The extra tokens needed for Romanian compared with English drop from 8.15% to **4.30%**.

Against the 96k single-stage BPE trained on the same data, B Unicode saves **18.71%** on the Romanian side of FLORES and **18.72%** on a second set of **1,999 WMT16 news pairs**.

[![Characters per token and tokens per word on both sides of FLORES-200 and WMT16](reports/figures/translation-rates.svg)](reports/parallel/README.md#flores-200-compression-and-fertility)

On Romanian FLORES text, B Unicode averaged **6.037 characters per token** and **1.033 tokens per word**. On English translations, it averaged **5.591** and **1.073**. A sentence can take more tokens in Romanian even with fewer tokens per word because translations vary in length. [All 67 on FLORES-200](reports/parallel/README.md#flores-200-compression-and-fertility) · [All 67 on WMT16](reports/parallel/README.md#wmt16-news-compression-and-fertility)

<details>
<summary><strong>Translation leaderboard · all 67 configurations on FLORES-200 and WMT16</strong></summary>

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
<summary><strong>Translations and input cost</strong></summary>

[![Mean Romanian and English tokens per sentence on FLORES-200, with a separate spacing test on Romanian documents.](reports/figures/parallel.svg)](reports/figures/parallel.svg)

[Download the chart as a PNG](reports/parallel/romanian-english.png) · [Compare any two tokenizers](reports/parallel/index.html)

Against the ten multilingual references from Amazon Ergo through Kimi in this chart, SuperBPE B Unicode saves **39.70–52.19%** on Romanian FLORES text and **12.23–19.47%** on English.

[![SuperBPE B Unicode compared with sixteen references on FLORES-200 and WMT16.](reports/figures/paired-savings.svg)](reports/figures/paired-savings.svg)

**Tie** means equal token totals. On [WMT16](reports/parallel/README.md#wmt16-news), B, B Reuse and B Unicode each used **43,938 Romanian tokens** and **44,980 English tokens** across 1,999 pairs. On FLORES-200, B Unicode saved **eight tokens in each language** compared with both other variants (about 0.017%).

We also shortened each vocabulary to the same **80,174 content entries**. A retains 16,302 second-stage entries, B retains 302 and C has yet to reach its second stage. On Romanian news, A and B save **18.06%** and **6.70%** against the matching BPE. C ties its parent because they still share the same vocabulary. [All 379 measurements](reports/parallel/vocabulary.md)

[![Romanian and English token lengths as the vocabulary grows, with the three SuperBPE allocations compared at equal sizes.](reports/figures/vocabulary.svg)](reports/figures/vocabulary.svg)

At USD 1 per million input tokens, a million Romanian sentences like those in FLORES would cost **USD 23.88** with B Unicode and **USD 29.39** with RAI BPE 128k. At 8,192 available tokens, that works out to about **343 versus 279 sentences**. Actual cost per correct answer depends on the model, task and output length.

[![Projected cost and sentences per window for Romanian FLORES text.](reports/figures/capacity.svg)](reports/figures/capacity.svg)

</details>

### Compression and model quality

**The shortest sequences and the lowest model loss came from different fits.** SuperBPE A leads the Romanian token count. SuperBPE C with 65% Romanian and standard splitting achieved the lowest mean loss at **2.7518 bits per byte**. The 96k B fit scored **2.8012** against **2.7605** for its matching BPE. Lower loss means better prediction.

Across the original 16 distinct tokenizers with random embeddings, higher compression correlated with **higher early loss** (Spearman ρ = +0.837, permutation p = 0.000344). Each model saw the same text for 256 steps. Shorter sequences meant fewer prediction targets. Two seeds and a short run give limited evidence about a fully trained model. [Matched evaluation windows and statistical tests](reports/efficiency/README.md#compression-and-model-loss)

[![Compression against early loss for four BPE and twelve SuperBPE fits](reports/figures/compression-loss.svg)](reports/efficiency/README.md#compression-and-model-loss)

<details>
<summary><strong>All 52 matched training runs, including the coverage experiment</strong></summary>

All 52 models trained on the same 4,096 Romanian text samples. The two dots on each row show how much results changed when training started from different random weights. Eight configurations also tested initializing phrase embeddings from the words that make them up.

[![Held-out loss for four BPE models, fourteen SuperBPE variants and eight additional embedding experiments, each with two seeds.](reports/figures/quality.svg)](reports/figures/quality.svg)

In the [follow-up with the two byte coverage options](reports/coverage/README.md#what-did-the-models-learn), B averaged **2.8012**, Reuse **2.8005** and Unicode **2.8034** with random embeddings. Each comparison changed direction between seeds. Only 26 of Unicode’s 512 added IDs appeared in training. The lower fallback rate has yet to translate into a consistent improvement in prediction.

[![Loss across two seeds for B, B Reuse and B Unicode with random and composed embeddings.](reports/coverage/quality.svg)](reports/coverage/README.md#what-did-the-models-learn)

[All scores](reports/experiments.md#language-model-screen) · [Training setup](docs/benchmarks.md#equal-byte-language-model-proxy) · [Data overlap](docs/training-data.md#what-trained-the-small-language-models)

</details>

### How much space does SuperBPE save on long prompts?

We took four lengths of text from each of 72 Romanian documents and encoded the same passages with both tokenizers. At the longest setting, **SuperBPE B Unicode used 15.07% fewer tokens** than the released BPE (242,649 versus 285,693). B Unicode shortened 71 of the 72 prompts. [Counts for all 16 tokenizers](reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

[![Prompt savings by document and domain at four prompt lengths](reports/figures/prompt-savings.svg)](reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

### Rai-150M generation

**Rai-150M-Base used its own released RAI BPE 96k for every prediction.** This test asks how much the model benefits from seeing earlier text. Measuring generation with SuperBPE would require a model trained for its vocabulary.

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

The [CPU comparison](reports/comparison.md#cpu-throughput) measures 58 tokenizers on the same batch of 90 documents. The chart below uses a separate workload to compare implementations of B Unicode, B Reuse and 96k B. The fastest path assumes the input has already been normalized.

In the [eight-domain comparison](reports/coverage/README.md#runtime-and-integration), B, Reuse and Unicode encoded **5.11**, **5.02** and **5.13 MB/s** respectively with Cython. All three reused **99.86%** of existing IDs when appending 80 characters to each of 512 prompts.

[![CPU speed for B Unicode, B Reuse and B with offsets, portable encoding, Cython and pre-normalized input.](reports/figures/runtime.svg)](reports/figures/runtime.svg)

Adding text can change the last tokens of a prompt. Across 14,633 continuations the streaming API reused **99.62%** of existing token IDs. In a separate [timing test](reports/experiments.md#cpu-and-cache-behavior), appending 80 characters to each of 512 prompts was **7.02× faster** than re-encoding each prompt in full. [Streaming example](docs/runtime.md#exact-appends)

## Quick start

For a direct download, [load SuperBPE B Unicode with Transformers](#hugging-face-transformers). For the CLI and offline Python API, use **Python 3.11 or newer**.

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

Use `rai-superbpe list` to see all 27 bundled tokenizers. Use `load()` for B Unicode or pass a stable ID to select another fit.

```python
from rai_superbpe import load

reuse = load("quota-both-B-reuse")
unicode_b = load()
legacy_b = load("quota-both-B")
assert legacy_b.encode(" Č").ids == [29120, 362]
assert unicode_b.encode(" Č").ids == [96106]
assert reuse.get_vocab_size() == 96_000
assert unicode_b.get_vocab_size() == 96_512
assert unicode_b.decode(unicode_b.encode(" Čadca").ids) == " Čadca"
```

[Python API and streaming](docs/runtime.md) · [Tokenizer catalog](docs/model-index.md) · [Optional CPU acceleration](docs/runtime.md#acceleration)

### Hugging Face Transformers

Use **`RAISuperBPETokenizerFast`** for training and inference. Both loading methods below use the same two-stage tokenizer. We [verified the token IDs and decoding](reports/coverage/README.md#runtime-and-integration) for the 12 trained fits and both B profiles on 3,126 Romanian documents each.

For exact source text, the [updated Hub runtime](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/b9b8dd5dbeb174230dd4bbed32a8ad6007170095) supports `normalization="literal"`. The v1.3.0 examples below keep the original Romanian default. For local registration with both modes, install the current checkout with `python -m pip install -e ".[hf]"`. [Saving and restoring a mode](docs/transformers.md)

#### Use the installed fast adapter

Install the release with the `[hf]` extra, which lets Transformers load the tokenizer without running Python code from the Hub. From a local checkout, you can use `python -m pip install -e ".[hf]"` instead.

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

**Choose the tokenizer your model was trained with.** The v1.3.0 Hub root loads B Unicode. Its old subfolder still resolves to the same files. The v1.2.0 root continues to load 96k B.

| Profile | Hugging Face `subfolder` | Offline `from_rai()` ID | Vocabulary |
|---|---|---|---:|
| B (96k) | `variants/ro65-digits-hyphens-b` | `quota-both-B` | 96,000 |
| [B Reuse](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0/variants/ro65-digits-hyphens-b-reuse) | `variants/ro65-digits-hyphens-b-reuse` | `quota-both-B-reuse` | 96,000 |
| [B Unicode](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0/variants/ro65-digits-hyphens-b-unicode) | Omit `subfolder` (default) | `quota-both-B-unicode` | 96,512 |

```python
import rai_superbpe
from transformers import AutoTokenizer

unicode_b = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer", revision="v1.3.0",
    trust_remote_code=False,
)
assert unicode_b.vocab_size == 96_512 and len(unicode_b(" Č").input_ids) == 1
unicode_b.save_pretrained("out/b-unicode")
```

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

### Native Rust export

After [building the compatible wheel](docs/rust-native.md), run `python -m rai_superbpe export-rust out/romanian`. This writes B Unicode in learned ID order. Use `--model quota-both-B-reuse` for Reuse or `--model quota-both-B` for the previous 96k B. Put `--aligned` before the command only if the model uses that embedding layout.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("out/romanian", trust_remote_code=False)
assert tok.is_fast and len(tok) == 96_512
assert tok(" Č", return_offsets_mapping=True).offset_mapping == [(0, 2)]
assert tok.encode(" Č") == [96106]
assert tok.encode(" de la") == [80002]
```

The exported JSON works without the RAI package or Python callbacks on hosts with the compatible wheel. Stock Tokenizers 0.23.3 cannot load it. The model merges first-stage IDs across word boundaries before truncation and padding. B Reuse then moves selected UTF-8 boundaries without changing token counts. All 128 literal control spellings stay ordinary text. Insert [trusted chat delimiters](docs/rust-native.md#chat-and-streaming) by ID.

[Parity and CPU measurements](reports/rust-native/README.md) · [Rust implementation](native/hf/superbpe.rs) · [Prepare the upstream patch](tools/prepare_rust.py)

### vLLM and SGLang

The [serving guide](docs/serving.md) includes launch commands for **vLLM 0.36.0** and **SGLang 1.0.1**. The local `rai-serve` API supports text and chat completions, streaming, reasoning, function calls and prompt-cache usage. It sends token IDs directly to the engine, so user text like `<|im_end|>` stays literal.

Both engines ran on an **RTX 3090** with a small scripted checkpoint for 96k B. We checked the prompt IDs, output IDs, tool calls and cache reuse through the OpenAI client. The tokenizer loaders passed for all 14 configurations. For Reuse and Unicode we also tested the gateway with scripted CPU checkpoints. [Serving checks and limitations](docs/serving.md#what-we-verified)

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

To [rebuild Reuse and Unicode](docs/training.md#rebuild-the-byte-coverage-profiles), start from the frozen B fit. Reuse derives 311 rules from B’s existing pieces. Unicode uses a character inventory and counts from the first 8,192 training records to select 512 extra merges.

## Reproduce the results

Run the tests and rebuild the statistics from the included counts without downloading any language models.

```sh
python -m pip install -e ".[test,analysis]"
python -m pytest -q
python -m benchmarks.parallel_stats --check
python -m benchmarks.efficiency_stats --check
python -m benchmarks.report --check
python -m benchmarks.coverage_report --check
```

To explore results offline, open the [Romanian document explorer](reports/index.html) or the [bilingual calculator](reports/parallel/index.html) locally. To repeat the measurements from source text, follow the [Romanian evaluation guide](docs/evaluation.md) and [translation benchmark guide](docs/parallel.md). External tokenizer files and translation datasets are downloaded separately.

**Tokenizer research.** The [single-stage JSON experiment](reports/native-json/README.md) studies portability with standard Tokenizers. The [experimental Rust branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native) runs both stages in a custom Tokenizers build. The default Transformers adapter works independently of both projects.

## Credits and references

This project builds on the Romanian tokenizer work of [RAI](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab).

- Liu et al. (2025), [SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423). The two-stage architecture for learning tokens across word boundaries.
- Sennrich, Haddow and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/). The BPE approach to learning subwords.
- Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). Comparing token counts across translations.
- Alostad and Almutairi (2026), [Evaluating LLM Tokenization Efficiency on Kuwaiti Dialect, MSA and Other Arabic Dialects](https://doi.org/10.3390/bdcc10100356). The metrics and paired tests behind our [Romanian spelling study](reports/efficiency/README.md).

[Full bibliography](docs/references.md) · [Earlier RAI experiments](reports/context/README.md)

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY.md) for attribution and dataset terms.

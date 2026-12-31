# RAI SuperBPE+ X

Built for the **[Romanian AI initiative (RAI)](https://www.romania-ai.com/)**, SuperBPE learns to compress text in two stages. First it merges frequent byte pairs into word fragments and words. Then it learns which pieces can join across spaces, so expressions like `de la` can fit in one token. The default **SuperBPE B** reserves 80,000 entries for the first stage and 16,000 for the second.

This experimental branch adds **SuperBPE+ X**, developed at [capablanca.ai](https://capablanca.ai). X reuses B’s vocabulary and packs spelling information into the same context position as the base token. **X learned used 9.02% fewer positions than B** and **23.10% fewer than released RAI BPE 96k** on 3,126 Romanian documents. It also used fewer positions than B on the English, code and maths samples.

For example, B needs four IDs for `Cărților!`. X learned uses one position, `(7821, 8, 4, 5)`. The base is `" cărți"`, the ending adds `lor`, the shape removes the initial space and capitalizes the word, and the mark adds `!`.

## What X costs in training and inference

**X needs a model trained to predict all four fields.** It runs the Transformer once per position. The additional work happens in the input embeddings and output heads. There is no second Transformer.

| Where | What changes from SuperBPE B |
| --- | --- |
| Data and storage | Each example carries `(base, ending, shape, mark)`. Keep all four fields through batching, labels, padding, streaming and cache updates. A packed value can exceed 95,999. Feeding it to a 96k embedding table is invalid. Four integers can also take more space on disk than the IDs they replace. |
| Training | Add three embedding tables and predict 20 endings, 6 shapes and 8 marks, including neutral values. Training supplies the correct preceding fields and sums the four prediction losses. This adds 17,442 parameters at 27.7M and 43,554 at 117.5M (about 0.037%). A flat checkpoint needs architecture changes and training before it can use X. |
| Generation | Predict the base, then the ending, shape and mark in order. **X parallel** predicts the three modifiers together after the base. On one RTX 3090 prompt, a cached 117.5M step took **25.34 ms for X learned** and **23.09 ms for B**. All four X heads were slower per step in that trial. |
| Tokenization | The [90-document CPU test](reports/comparison.md#cpu-throughput) measured **1.18 MB/s for X learned** and **4.35 MB/s for B**. X still processes the extra fields in Python. Shorter inputs alone do not guarantee lower latency, smaller files or cheaper requests. |
| Deployment | Keep the exact ending list, routing rules and head with each checkpoint. The [Transformers adapter](docs/x-hf.md) and [local vLLM and SGLang adapters](docs/x-serving.md) preserve the fields. The engine experiments support one greedy request at a time with complete UTF-8 output pieces. Standard flat-ID servers cannot carry X positions. |

Use [SuperBPE B](#quick-start) for the ordinary ID interface. [Try X](#try-x-locally) when training a compatible model. The experiments below measure compression and early language-model loss. None of the small mixed-training models solved the copy or addition probes.

**The four X variants.** **X** uses a fixed list of endings. **X learned** discovers 19 endings from training text. **X adaptive** retains B pieces when a spelling change saves too little space. **X parallel** uses adaptive’s exact encoding with a different output head. Their compression and tokenizer timings therefore tie.

[Romanian leaderboard](#romanian-leaderboard) · [Translations](#romanian-and-english-on-the-same-content) · [Plots](#benchmark-plots) · [Model results](#speed-and-model-quality) · [Ecosystem](#ecosystem-support) · [Training](#training) · [Reproduction](#reproduce-the-results)

## What’s new since RAI BPE 96k

- **Shorter Romanian inputs.** The default **SuperBPE B** uses **15.48% fewer tokens** on 3,126 documents at the same vocabulary size. It keeps `Și-a` and every three-digit string from `000` to `999` as single tokens.
- **CPU speed.** With [optional Cython acceleration](docs/runtime.md#acceleration), B decoded **2.08× as fast** as the released BPE (33.55 vs 16.13 MB/s). Encoding was slower (4.35 vs 4.54 MB/s) on the [same batch](reports/comparison.md#cpu-throughput).
- **Streaming prompts.** [Batched updates](docs/runtime.md#exact-appends) produce the same tokens as a full pass and identify which cached tokens to replace. In the [matched append test](reports/experiments.md#cpu-and-cache-behavior), updating 512 cached prompts was **7.15×** faster for B and **11.74×** faster for X learned than re-encoding each in full.
- **Training new models.** You can [preserve existing IDs](docs/runtime.md#encoding-and-decoding) for shared tokens and [initialize phrase embeddings](docs/runtime.md#initializing-a-new-model) from their component tokens.
- **[Full ecosystem support](#ecosystem-support).** Use flat SuperBPE with Hugging Face, PyTorch, NumPy, JAX, TensorFlow, MLX, ONNX Runtime, vLLM and SGLang.

### Ecosystem support

The table covers **flat SuperBPE**. X has separate [training and generation](docs/x-hf.md), [streaming](docs/x-stream.md) and [serving](docs/x-serving.md) adapters. You can use the same two-stage tokenizer from dataset preparation through GPU serving. We checked the tokenizer loaders in [Transformers](docs/transformers.md#verify-the-integration), [vLLM and SGLang](docs/serving.md#what-we-verified) against the standalone Python API.

| Integration | What you can do |
|---|---|
| [Python API and CLI](#quick-start) | Encode and decode offline on CPU. Use the Python API for batches, character offsets and [streaming updates](docs/runtime.md#exact-appends). |
| [Hugging Face Transformers](#hugging-face-transformers) and [Hub](docs/transformers.md#sharing-on-the-hugging-face-hub) | Save both stages with `save_pretrained()`, package them for the Hub and reload a pinned revision with `AutoTokenizer`. |
| [PyTorch, NumPy, JAX, TensorFlow and MLX](docs/transformers.md#start-with-a-batch) | Request padded or truncated batches with attention masks and decode the resulting arrays or tensors. |
| [Datasets and Trainer](docs/transformers.md#datasets-and-trainer) | Tokenize batches with `Dataset.map()`, pad each minibatch with a data collator, train in PyTorch and reload checkpoints. |
| [Generation and streaming](docs/transformers.md#generation-and-streaming) | Run Transformers text and chat pipelines, stream responses and roll back the KV cache when new text changes a previous token. |
| [ChatML, reasoning and tools](docs/transformers.md#chat-reasoning-and-tools) | Use `apply_chat_template()` for reasoning, tool calls, results and assistant masks. Control markers typed by users stay literal. |
| [vLLM and SGLang](#vllm-and-sglang) | Serve text and chat completions through the local OpenAI-compatible `rai-serve` API with streaming, tool calls and prompt prefix caching. |
| [ONNX Runtime](docs/transformers.md#serving-compatibility) | Tokenize outside the graph and pass integer IDs and attention masks to the model. We verified CPU inference against PyTorch. |

## How SuperBPE works

Consider **“Și-a luat o carte de la bibliotecă în 2026.”** The released RAI tokenizer needs **15 tokens** for this sentence. The default SuperBPE tokenizer needs **9**. Each X variant needs **8 positions** because the last digit and full stop share a position.

1. **First stage · 80,000 entries.** The Romanian splitting rules let SuperBPE B keep `Și-a` together and group the digits of `2026` into `202` and `6`. At this point the sentence takes **12 tokens**.
2. **Second stage · 16,000 entries.** Each new merge must appear in at least 100 training documents. In this example, `o carte` becomes one token, `de la` becomes another, and the token for `în` absorbs the space before the year. Those three merges bring the count down to **9**.

Each variant has **96,000 vocabulary entries**. SuperBPE A reserves 32,000 for the second stage, SuperBPE B reserves 16,000 and SuperBPE C reserves 8,000. We trained each with either 65% or 70% Romanian text by character count, using standard splitting or the Romanian digit and hyphen rules.

## Romanian leaderboard

**X learned ranks first** on 3,126 Romanian Wikipedia articles, books and legal documents. It shortened 3,068 documents relative to B, tied on 58 and lengthened none. Among the flat tokenizers, SuperBPE A leads with **15.73% fewer tokens** than released RAI BPE 96k.

B uses just 6,644 more tokens than A across the entire collection and keeps all 1,000 three-digit strings intact. The top-ranked A keeps 798.

The table highlights selected tokenizers at their ranks among all 69. A position holds one ID for flat tokenizers and four fields for X. A negative percentage means fewer positions than released RAI BPE 96k. Equal counts share a rank.

<!-- highlights -->
| Rank | Tokenizer | Positions ↓ | Positions / word | vs RAI 96k |
| --- | --- | ---: | ---: | ---: |
| 1 | **SuperBPE+ X learned** | 2,039,676 | 1.274 | -23.10% |
| 2 | SuperBPE+ X adaptive | 2,048,338 | 1.279 | -22.78% |
| 2 | SuperBPE+ X parallel | 2,048,338 | 1.279 | -22.78% |
| 4 | SuperBPE+ X | 2,058,032 | 1.285 | -22.41% |
| 5 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | -15.73% |
| 6 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | -15.58% |
| 7 | **SuperBPE B · 65% Romanian · digits + hyphens** | 2,241,911 | 1.400 | -15.48% |
| 8 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | -15.46% |
| 9 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | -14.45% |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | -14.37% |
| 17 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | -4.57% |
| 21 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | -2.16% |
| 28 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | Reference |
| 32 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | +3.75% |
| 41 | Neurograf 80k · original | 3,189,656 | 1.992 | +20.25% |
| 46 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | +26.67% |
| 50 | OpenAI o200k_base | 3,371,211 | 2.105 | +27.09% |
| 57 | Gemma 4 31B IT | 3,469,812 | 2.167 | +30.81% |
| 58 | EuroLLM 9B | 3,469,953 | 2.167 | +30.82% |
| 61 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | +32.57% |
| 64 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | +41.28% |
| 65 | Llama 3 8B | 3,817,562 | 2.384 | +43.92% |
| 68 | Qwen 3 8B | 3,931,456 | 2.455 | +48.22% |
<!-- /highlights -->

<details>
<summary><strong>Full Romanian leaderboard · all 69 configurations</strong></summary>

The same 1,601,151 whitespace-separated words go through every tokenizer with the original spacing preserved. Equal token counts share a rank.

<!-- documents -->
| Rank | Tokenizer | Positions ↓ | Positions / word | vs RAI 96k |
| --- | --- | ---: | ---: | ---: |
| 1 | **SuperBPE+ X learned** | 2,039,676 | 1.274 | -23.10% |
| 2 | SuperBPE+ X adaptive | 2,048,338 | 1.279 | -22.78% |
| 2 | SuperBPE+ X parallel | 2,048,338 | 1.279 | -22.78% |
| 4 | SuperBPE+ X | 2,058,032 | 1.285 | -22.41% |
| 5 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | -15.73% |
| 6 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | -15.58% |
| 7 | **SuperBPE B · 65% Romanian · digits + hyphens** | 2,241,911 | 1.400 | -15.48% |
| 8 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | -15.46% |
| 9 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | -14.45% |
| 10 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | -14.37% |
| 11 | SuperBPE A · 65% Romanian · standard | 2,332,905 | 1.457 | -12.05% |
| 12 | SuperBPE A · 70% Romanian · standard | 2,336,254 | 1.459 | -11.92% |
| 13 | SuperBPE B · 70% Romanian · standard | 2,341,885 | 1.463 | -11.71% |
| 14 | SuperBPE B · 65% Romanian · standard | 2,342,521 | 1.463 | -11.69% |
| 15 | SuperBPE C · 65% Romanian · standard | 2,371,093 | 1.481 | -10.61% |
| 16 | SuperBPE C · 70% Romanian · standard | 2,373,149 | 1.482 | -10.53% |
| 17 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | -4.57% |
| 18 | BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 1.586 | -4.29% |
| 19 | BPE 96k · 65% Romanian · digits | 2,547,233 | 1.591 | -3.97% |
| 20 | BPE 96k · 70% Romanian · digits | 2,554,769 | 1.596 | -3.69% |
| 21 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | -2.16% |
| 22 | BPE 128k · 47.5% Romanian · standard | 2,608,362 | 1.629 | -1.66% |
| 23 | Early BPE 128k · 70% Romanian · standard | 2,620,677 | 1.637 | -1.20% |
| 24 | BPE 96k · 65% Romanian · hyphens | 2,629,904 | 1.643 | -0.85% |
| 25 | BPE 96k · 70% Romanian · hyphens | 2,636,909 | 1.647 | -0.59% |
| 26 | Early BPE 128k · 47.5% Romanian · standard | 2,644,439 | 1.652 | -0.30% |
| 27 | BPE 96k · 65% Romanian · standard | 2,645,566 | 1.652 | -0.26% |
| 28 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | Reference |
| 29 | BPE 96k · 47.5% Romanian · standard | 2,670,829 | 1.668 | +0.69% |
| 30 | Early BPE 96k · 70% Romanian · standard | 2,675,336 | 1.671 | +0.86% |
| 31 | Early BPE 96k · 47.5% Romanian · standard | 2,705,268 | 1.690 | +1.99% |
| 32 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | +3.75% |
| 33 | Early BPE 64k · 70% Romanian · standard | 2,770,865 | 1.731 | +4.46% |
| 34 | BPE 64k · 47.5% Romanian · standard | 2,777,941 | 1.735 | +4.73% |
| 35 | Early BPE 64k · 47.5% Romanian · standard | 2,808,976 | 1.754 | +5.90% |
| 36 | Salamandra 2B | 3,032,028 | 1.894 | +14.31% |
| 37 | Pilot BPE 96k · Wikipedia · digits + hyphens | 3,080,807 | 1.924 | +16.15% |
| 38 | Pilot BPE 96k · Wikipedia · digits | 3,096,415 | 1.934 | +16.74% |
| 39 | Lab BPE 64,512 · 5% stripped copies | 3,173,031 | 1.982 | +19.62% |
| 40 | Pilot BPE 96k · Wikipedia · hyphens | 3,179,953 | 1.986 | +19.88% |
| 41 | Neurograf 80k · Romanian normalization | 3,189,656 | 1.992 | +20.25% |
| 41 | Neurograf 80k · original | 3,189,656 | 1.992 | +20.25% |
| 43 | Pilot BPE 96k · Wikipedia · standard | 3,195,479 | 1.996 | +20.47% |
| 44 | Amazon Ergo | 3,304,528 | 2.064 | +24.58% |
| 45 | Lab Unigram 32,768 · 5% stripped copies † | 3,358,385 | 2.097 | +26.61% |
| 46 | Lab BPE 32,768 · full Wikipedia refit | 3,359,883 | 2.098 | +26.67% |
| 46 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | +26.67% |
| 48 | Lab BPE 32,768 · no augmentation | 3,360,855 | 2.099 | +26.70% |
| 49 | Lab BPE 32,768 · 5% stripped copies | 3,363,326 | 2.101 | +26.80% |
| 50 | OpenAI o200k_base | 3,371,211 | 2.105 | +27.09% |
| 51 | Pilot BPE 32k · Wikipedia · digits + hyphens | 3,378,168 | 2.110 | +27.36% |
| 52 | RoGemma 2 9B · OpenLLM-Ro | 3,378,865 | 2.110 | +27.38% |
| 53 | Pilot BPE 32k · Wikipedia · digits | 3,390,441 | 2.118 | +27.82% |
| 54 | NemoChonk Nano 95B A7B Preview | 3,432,677 | 2.144 | +29.41% |
| 55 | Qwen4 35B A3B · compat | 3,468,842 | 2.166 | +30.78% |
| 56 | Gemma 3 4B | 3,469,751 | 2.167 | +30.81% |
| 57 | Gemma 4 31B IT | 3,469,812 | 2.167 | +30.81% |
| 58 | EuroLLM 9B | 3,469,953 | 2.167 | +30.82% |
| 59 | Pilot BPE 32k · Wikipedia · hyphens | 3,470,240 | 2.167 | +30.83% |
| 60 | Pilot BPE 32k · Wikipedia · standard | 3,482,555 | 2.175 | +31.29% |
| 61 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | +32.57% |
| 62 | Inkling 2 Mini | 3,572,631 | 2.231 | +34.69% |
| 63 | GLM 5.4 | 3,587,403 | 2.241 | +35.25% |
| 64 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | +41.28% |
| 65 | Llama 3 8B | 3,817,562 | 2.384 | +43.92% |
| 65 | RoLlama 3.1 8B · OpenLLM-Ro | 3,817,562 | 2.384 | +43.92% |
| 67 | Kimi K3.1 Pro | 3,856,817 | 2.409 | +45.40% |
| 68 | Qwen 2.5 7B | 3,931,456 | 2.455 | +48.22% |
| 68 | Qwen 3 8B | 3,931,456 | 2.455 | +48.22% |
<!-- /documents -->

† **Lab Unigram** replaced some characters, including tabs and nonbreaking spaces, with the unknown token (`<unk>`) in 332 of 3,126 documents. Its total includes those documents. All 12 flat SuperBPE and four X configurations preserved the exact text they received in every document.

[How repeated spaces affect token counts](reports/parallel/README.md#repeated-spaces-in-romanian-documents) · [Romanian spelling and decoding tests for 60 of the 69 configurations](reports/comparison.md) · [Tokenizer sources](THIRD_PARTY.md)

</details>

### Romanian and English on the same content

On **2,009 FLORES-200 translation pairs**, X learned needs **43,215 Romanian positions** and **42,018 English positions**. That is a **2.85%** Romanian overhead. B needs 47,984 and 46,006. This leaderboard uses each encoder’s usual preprocessing. The [mixed-data study](#results-on-mixed-training-data) also measures literal text, which adds two Romanian and four English positions to B.

SuperBPE B uses **18.72% fewer Romanian tokens** and **15.72% fewer English tokens** than RAI BPE 128k. The extra tokens needed for Romanian compared with English drop from 8.15% to **4.30%**.

Comparing B with the single-stage BPE trained on the same data isolates the effect of the second stage. B saves **18.69%** on the Romanian side of FLORES and **18.72%** on a second set of **1,999 WMT16 news pairs**.

<details>
<summary><strong>Translation leaderboard · all 69 configurations on FLORES-200 and WMT16</strong></summary>

Each number is the average positions per sentence. Rank follows the Romanian FLORES total before rounding. The English columns show what each tokenizer spends on the same content in translation.

<!-- translations -->
| Rank | Tokenizer | FLORES RO ↓ | FLORES EN | WMT16 RO | WMT16 EN |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | **SuperBPE+ X learned** | 21.51 | 20.91 | 20.08 | 20.69 |
| 2 | SuperBPE+ X adaptive | 21.56 | 20.96 | 20.12 | 20.74 |
| 2 | SuperBPE+ X parallel | 21.56 | 20.96 | 20.12 | 20.74 |
| 4 | SuperBPE+ X | 21.70 | 21.19 | 20.24 | 20.93 |
| 5 | SuperBPE A · 70% Romanian · digits + hyphens | 23.42 | 23.70 | 21.57 | 23.17 |
| 6 | SuperBPE A · 65% Romanian · digits + hyphens | 23.59 | 22.70 | 21.64 | 22.26 |
| 7 | SuperBPE B · 70% Romanian · digits + hyphens | 23.70 | 23.82 | 21.88 | 23.37 |
| 8 | SuperBPE A · 70% Romanian · standard | 23.84 | 24.13 | 21.97 | 23.57 |
| 9 | **SuperBPE B · 65% Romanian · digits + hyphens** | 23.88 | 22.90 | 21.98 | 22.50 |
| 10 | SuperBPE A · 65% Romanian · standard | 24.01 | 23.12 | 22.05 | 22.65 |
| 11 | SuperBPE B · 70% Romanian · standard | 24.15 | 24.25 | 22.31 | 23.77 |
| 12 | SuperBPE C · 70% Romanian · digits + hyphens | 24.29 | 24.20 | 22.47 | 23.77 |
| 13 | SuperBPE B · 65% Romanian · standard | 24.32 | 23.33 | 22.39 | 22.89 |
| 14 | SuperBPE C · 65% Romanian · digits + hyphens | 24.44 | 23.33 | 22.58 | 22.96 |
| 15 | SuperBPE C · 70% Romanian · standard | 24.75 | 24.61 | 22.91 | 24.16 |
| 16 | SuperBPE C · 65% Romanian · standard | 24.87 | 23.76 | 23.00 | 23.37 |
| 17 | Pilot BPE 96k · Wikipedia · digits + hyphens | 29.21 | 31.21 | 28.19 | 30.15 |
| 18 | BPE 96k · 70% Romanian · digits + hyphens | 29.32 | 27.34 | 27.05 | 26.86 |
| 19 | BPE 96k · 65% Romanian · digits + hyphens | 29.38 | 26.92 | 27.04 | 26.51 |
| 20 | BPE 128k · 70% Romanian · standard | 29.39 | 27.17 | 27.26 | 26.75 |
| 21 | Pilot BPE 96k · Wikipedia · digits | 29.46 | 31.17 | 28.43 | 30.11 |
| 22 | Neurograf 80k · Romanian normalization | 29.51 | 33.82 | 27.33 | 32.30 |
| 23 | Neurograf 80k · original | 29.51 | 33.82 | 27.33 | 32.30 |
| 24 | BPE 96k · 70% Romanian · digits | 29.56 | 27.34 | 27.32 | 26.87 |
| 25 | Early BPE 128k · 70% Romanian · standard | 29.58 | 27.85 | 27.39 | 27.34 |
| 26 | BPE 96k · 65% Romanian · digits | 29.62 | 26.93 | 27.31 | 26.52 |
| 27 | Pilot BPE 96k · Wikipedia · hyphens | 29.63 | 31.60 | 28.59 | 30.52 |
| 28 | BPE 128k · 47.5% Romanian · standard | 29.65 | 26.59 | 27.42 | 26.25 |
| 29 | BPE 96k · 70% Romanian · hyphens | 29.73 | 27.76 | 27.46 | 27.27 |
| 30 | BPE 96k · 65% Romanian · hyphens | 29.78 | 27.35 | 27.45 | 26.91 |
| 31 | Early BPE 128k · 47.5% Romanian · standard | 29.86 | 26.79 | 27.63 | 26.42 |
| 32 | Pilot BPE 96k · Wikipedia · standard | 29.88 | 31.58 | 28.84 | 30.50 |
| 33 | BPE 96k (released) · 70% Romanian · standard | 29.98 | 27.77 | 27.72 | 27.28 |
| 34 | BPE 96k · 65% Romanian · standard | 30.04 | 27.35 | 27.71 | 26.92 |
| 35 | Early BPE 96k · 70% Romanian · standard | 30.16 | 28.58 | 27.90 | 28.01 |
| 36 | BPE 96k · 47.5% Romanian · standard | 30.33 | 26.98 | 28.01 | 26.67 |
| 37 | Early BPE 96k · 47.5% Romanian · standard | 30.51 | 27.22 | 28.16 | 26.78 |
| 38 | Lab BPE 64,512 · 5% stripped copies | 30.53 | 33.15 | 29.17 | 31.97 |
| 39 | BPE 64k · 70% Romanian · standard | 31.05 | 28.91 | 28.65 | 28.31 |
| 40 | Early BPE 64k · 70% Romanian · standard | 31.21 | 29.86 | 28.82 | 29.19 |
| 41 | BPE 64k · 47.5% Romanian · standard | 31.54 | 27.76 | 29.00 | 27.36 |
| 42 | Early BPE 64k · 47.5% Romanian · standard | 31.70 | 28.00 | 29.21 | 27.58 |
| 43 | Pilot BPE 32k · Wikipedia · digits + hyphens | 32.66 | 38.04 | 31.42 | 36.67 |
| 44 | Lab BPE 32,768 · full Wikipedia refit | 32.75 | 37.07 | 31.19 | 35.63 |
| 44 | RAI Lab 300M · released BPE 32,768 | 32.75 | 37.07 | 31.19 | 35.63 |
| 46 | Lab BPE 32,768 · no augmentation | 32.78 | 37.14 | 31.52 | 35.82 |
| 47 | Lab BPE 32,768 · 5% stripped copies | 32.83 | 37.14 | 31.34 | 35.80 |
| 48 | Pilot BPE 32k · Wikipedia · digits | 32.87 | 38.00 | 31.63 | 36.64 |
| 49 | Pilot BPE 32k · Wikipedia · hyphens | 33.01 | 38.40 | 31.77 | 37.03 |
| 50 | Pilot BPE 32k · Wikipedia · standard | 33.21 | 38.40 | 31.99 | 37.02 |
| 51 | Lab Unigram 32,768 · 5% stripped copies † | 33.75 | 41.06 | 32.15 | 39.67 |
| 52 | Salamandra 2B | 35.38 | 28.76 | 32.54 | 28.21 |
| 53 | Amazon Ergo | 39.61 | 26.44 | 36.36 | 26.43 |
| 54 | EuroLLM 9B | 40.20 | 28.04 | 37.11 | 27.85 |
| 55 | RoGemma 2 9B · OpenLLM-Ro | 40.80 | 26.31 | 37.30 | 26.32 |
| 56 | Gemma 3 4B | 41.42 | 26.38 | 37.81 | 26.40 |
| 56 | Gemma 4 31B IT | 41.42 | 26.38 | 37.81 | 26.40 |
| 58 | Qwen4 35B A3B · compat | 42.09 | 26.73 | 38.16 | 26.45 |
| 59 | OpenAI o200k_base | 42.48 | 26.09 | 38.37 | 25.85 |
| 60 | Mistral Nemo · Tekken | 43.35 | 27.03 | 39.73 | 26.82 |
| 61 | NemoChonk Nano 95B A7B Preview | 43.97 | 26.77 | 40.00 | 26.57 |
| 62 | Inkling 2 Mini | 44.01 | 28.43 | 40.53 | 28.37 |
| 63 | GLM 5.4 | 45.46 | 26.38 | 41.36 | 26.14 |
| 64 | DeepSeek V4.1 Flash | 48.78 | 26.25 | 44.09 | 26.16 |
| 65 | Llama 3 8B | 49.21 | 26.36 | 44.35 | 26.15 |
| 65 | RoLlama 3.1 8B · OpenLLM-Ro | 49.21 | 26.36 | 44.35 | 26.15 |
| 67 | Qwen 2.5 7B | 49.82 | 26.82 | 44.93 | 26.57 |
| 67 | Qwen 3 8B | 49.82 | 26.82 | 44.93 | 26.57 |
| 69 | Kimi K3.1 Pro | 49.95 | 26.34 | 45.16 | 26.11 |
<!-- /translations -->

† **Lab Unigram** replaced characters with `<unk>` in four sentences, one Romanian and one English sentence from each dataset. The averages include all four.

[Full results and 95% intervals](reports/parallel/README.md) · [Matched vocabulary sizes](reports/parallel/vocabulary.md) · [Reproduction method](docs/parallel.md)

</details>

## Benchmark plots

In the library example, each block below represents one position. The dots mark spaces. Follow `o carte` and `de la` from the first row to the last to see where SuperBPE combines words.

[![The example sentence splits into 15 tokens with released RAI BPE, 12 with the matching single-stage BPE 9 with SuperBPE B and 8 with each X variant.](reports/figures/segmentation.svg)](reports/figures/segmentation.svg)

### Romanian documents

[![Romanian positions on 3,126 documents. X learned leads with 2,039,676. SuperBPE A uses 2,235,267 and B uses 2,241,911.](reports/figures/public.svg)](reports/figures/public.svg)

<details>
<summary><strong>Formatting, Romanian grammar and context windows</strong></summary>

Legal documents account for 98.88% of the repeated whitespace removed in this test. Collapsing those runs reduces SuperBPE B’s token count by 1.77% and Neurograf’s by 18.70%.

[![Position counts on the same documents after collapsing repeated spaces.](reports/figures/layout.svg)](reports/figures/layout.svg)

Across 24 samples of news, administration, forum posts and literature, X learned uses **735 positions**, B uses **789 tokens** and the released tokenizer uses **900**. [Results by writing style](reports/linguistic/g2.md#domains)

[![Positions per word on 704 Romanian words across four writing styles.](reports/figures/g2.svg)](reports/figures/g2.svg)

On the Romanian RRT treebank, 99% of measured grammatical dependencies span at most **22 positions** with X learned, **24** with B and **29** with the released BPE. This measures the distance between related words. Choosing an attention window still requires model tests. [Method](docs/linguistic.md#dependencies-and-sliding-windows)

[![The 99th percentile of Romanian dependency distances for selected tokenizers.](reports/figures/ud.svg)](reports/figures/ud.svg)

</details>

### Translations and input cost

[![Mean Romanian and English positions per sentence on FLORES-200, with a separate spacing test on Romanian documents.](reports/figures/parallel.svg)](reports/figures/parallel.svg)

[Download the chart as a PNG](reports/parallel/romanian-english.png) · [Compare any two tokenizers](reports/parallel/index.html)

<details>
<summary><strong>Savings by language, vocabulary size and input budget</strong></summary>

Against the ten multilingual references from Amazon Ergo through Kimi in this chart, SuperBPE B saves **39.69–52.19%** on Romanian FLORES text and **12.22–19.46%** on English.

[![SuperBPE B and X compared with other encoders on FLORES-200 and WMT16.](reports/figures/paired-savings.svg)](reports/figures/paired-savings.svg)

We also shortened each vocabulary to the same **80,174 content entries**. A retains 16,302 second-stage entries, B retains 302 and C has yet to reach its second stage. With 65% Romanian training text and the digit and hyphen rules, they save **18.06%, 6.70% and 0%** on Romanian news against the matching BPE. X learned saves **15.19%** at this budget. The count excludes X modifier fields. [All 507 measurements](reports/parallel/vocabulary.md)

[![Romanian and English positions across base vocabulary sizes for BPE, SuperBPE and X.](reports/figures/vocabulary.svg)](reports/figures/vocabulary.svg)

At USD 1 per million input tokens, a million Romanian sentences like those in FLORES would cost **USD 23.88** with B and **USD 29.39** with RAI BPE 128k. At 8,192 available tokens, that works out to about **343 versus 279 sentences**. X learned fits about **381 sentences** at 8,192 positions. X has no assumed price per position. Actual cost per correct answer depends on the model, task and output length.

[![Projected cost and sentences per window for Romanian FLORES text.](reports/figures/capacity.svg)](reports/figures/capacity.svg)

</details>

### Speed and model quality

In the matched Romanian test, **X learned achieved 2.6944 bits per UTF-8 byte**, followed by fixed X at 2.7292. The best flat configuration, **SuperBPE C · 65% Romanian · standard**, scored 2.7518. B scored 2.8012. Lower is better. The X scores include predictions for every field. Two seeds and 256 updates per run give limited evidence about a larger model.

<details>
<summary><strong>Language-model loss across 52 matched Romanian runs</strong></summary>

All 52 models trained on the same 4,096 Romanian text samples. The two dots on each row show how much results changed when training started from different random weights. Six configurations also tested initializing phrase embeddings from the words that make them up.

[![Held-out loss for four BPE models, twelve SuperBPE variants, six additional embedding experiments and four X models, each with two seeds.](reports/figures/quality.svg)](reports/figures/quality.svg)

[All scores](reports/experiments.md#language-model-screen) · [Training setup](docs/benchmarks.md#equal-byte-language-model-proxy) · [Data overlap](docs/training-data.md#what-trained-the-small-language-models)

</details>

<details>
<summary><strong>CPU speed and streaming prompts</strong></summary>

The [CPU comparison](reports/comparison.md#cpu-throughput) measures 60 configurations on the same batch of 90 documents. The chart below uses a separate workload to compare B with all four X variants. Adaptive and parallel share an encoder.

[![CPU speed for B and all X encoders on the same 1.94 MB batch.](reports/figures/runtime.svg)](reports/figures/runtime.svg)

Adding text can change the last tokens of a prompt. Across 14,633 continuations B reused **99.62%** of existing IDs and X learned reused **99.58%** of existing positions. On 512 prompts, appending 80 characters was **7.15×** faster for B and **11.74×** faster for X learned than each encoder’s own full pass. [Timing and cache reuse](reports/experiments.md#cpu-and-cache-behavior) · [Streaming example](docs/runtime.md#exact-appends)

</details>

<!-- mixed-x -->
### Results on mixed training data

**SuperBPE+ X learned used 9.02% fewer positions than SuperBPE B** on 3,126 Romanian documents. It shortened 3,068, tied on 58 and lengthened 0. It also shortened English by 7.62%, code by 5.98% and maths by 6.20% on the separate evaluation sets.

| Model | RO positions | Saved vs B | FLORES RO | FLORES EN | 27.7M BPB ↓ | 117.5M BPB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE+ X learned** | 2,039,676 | 9.02% | 43,215 | 42,018 | 2.8021 | 2.8126 |
| SuperBPE+ X | 2,058,032 | 8.20% | 43,590 | 42,564 | 2.8202 | 2.8308 |
| SuperBPE+ X parallel | 2,048,338 | 8.63% | 43,310 | 42,118 | 2.8784 | 2.8808 |
| SuperBPE+ X adaptive | 2,048,338 | 8.63% | 43,310 | 42,118 | 2.8609 | 2.8897 |
| SuperBPE B | 2,241,911 | — | 47,986 | 46,010 | 2.9459 | 2.9179 |

FLORES counts positions for the same 2,009 Romanian–English sentence pairs, with outer whitespace removed and literal Unicode preserved. The loss columns measure **bits per UTF-8 byte (BPB)** on 448 other windows across seven sources. Lower is better. All three modifier predictions count toward X's loss.

#### Loss by source at 117.5M parameters

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7323 | 2.4208 | 3.1460 | 3.1825 | 2.8126 | 2.8132 | 2.8120 |
| SuperBPE+ X | 2.7459 | 2.4481 | 3.1731 | 3.2004 | 2.8308 | 2.8411 | 2.8204 |
| SuperBPE+ X parallel | 2.7706 | 2.5544 | 3.2450 | 3.2684 | 2.8808 | 2.8730 | 2.8885 |
| SuperBPE+ X adaptive | 2.7714 | 2.5654 | 3.2677 | 3.2929 | 2.8897 | 2.8776 | 2.9018 |
| SuperBPE B | 2.7982 | 2.5704 | 3.3187 | 3.3268 | 2.9179 | 2.9155 | 2.9202 |

**SuperBPE+ X learned reduced pooled loss by 0.1053 BPB** versus B. The two seed columns show pooled scores from independent initializations. The equal-byte runs above each used 1,556,480 bytes over 256 updates, with 65% Romanian, 20% English, 10% Python and 5% maths. X learned also led a separate 27.7M trial with equal target counts. Across all 30 checkpoints, the copy and addition probes returned **0 exact answers in 3,840 attempts**. These models are early experiments.

**Compute overhead.** Each X position adds three modifier predictions. The portable CPU encoder processed 1.05 MB/s for X learned and 3.56 MB/s for B on a shared host. On the RTX 3090, a cached 117.5M generation step took 25.34 ms for X learned and 23.09 ms for B on one prompt. All four X variants took longer per cached step than B in this 117.5M trial. Shorter sequences alone cannot predict end-to-end speed.

[![Position savings on Romanian, English, code and maths](reports/x2/savings.svg)](reports/x2/savings.svg)

[![Pooled held-out loss relative to B with intervals for each X variant](reports/x2/loss.svg)](reports/x2/loss.svg)

[All X results and timings](reports/x2/README.md) · [Data and training](docs/x-training.md) · [FLORES, WMT16, syntax and stability](docs/x-eval.md)
<!-- /mixed-x -->

## Quick start

### Try X locally

Run `python -m pip install -e ".[lm]"` from this checkout. The learned tokenizer is included. Encoding and decoding require no model download.

```python
import json
from pathlib import Path
from experiments.plus.xcodec import XTokenizer

spec = json.loads(Path("reports/x2/learned.json").read_text(encoding="utf-8"))
codec = XTokenizer(spec)
row = codec.encode("Cărților!")
assert row == [(7821, 8, 4, 5)]
assert codec.decode(row) == "Cărților!"
```

Train a tiny CPU example with `python -m experiments.plus.xtrain --smoke`. The [training guide](docs/x-training.md) covers the data, budgets, GPU runs and loading checkpoints. The research modules run from this source checkout.

- [Transformers](docs/x-hf.md) supports local Auto registration, ChatML, batching, Trainer and cached greedy generation with the four fields intact.
- [Streaming and KV cache](docs/x-stream.md) track edits to all four fields. Reusing the cache roughly halved generation time on the two small CPU tests.
- [vLLM and SGLang](docs/x-serving.md) matched PyTorch for both trained checkpoints. The experimental adapters handle one local greedy request at a time. The ordinary text servers below are for flat IDs.

### Use flat SuperBPE

From the repository root, install with **Python 3.11 or newer**. The trained tokenizers work offline after installation.

```sh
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

The optional adapter adds padding, truncation, attention masks and tensor outputs to the same two-stage encoder. Install it from the repository root with `python -m pip install -e ".[hf]"`. For PyTorch generation and training, use `".[integration]"` instead.

```python
from rai_superbpe import RAISuperBPETokenizer

tok = RAISuperBPETokenizer.from_rai()  # SuperBPE B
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

All **12 exported variants** reproduced the saved token IDs on **3,126 documents** each. The [integration guide](docs/transformers.md) covers Hub packages, training, chat templates, streaming, ONNX Runtime and llama.cpp. For a tokenizer folder with a model card and attribution, run `rai-superbpe export-hf out/rai-superbpe`.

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

The [X training guide](docs/x-training.md) covers the ending discovery and routing samples, the mixed-language runs and checkpoint formats. The [Romanian loss test](docs/benchmarks.md#equal-byte-language-model-proxy) uses a separate set of 4,096 FineWeb-2 windows.

Both stages of the default tokenizer learned from the same **515,238 documents**. By character count, **65%** came from Romanian FineWeb-2 and HPLT, **20%** from English FineWeb-Edu, **10%** from CodeParrot-clean and **5%** from FineMath. Romanian text is normalized to NFC and legacy `ş` and `ţ` are mapped to `ș` and `ț`. Missing diacritics are left as written.

[![Shared B and X vocabulary by source, two alternative tokenizer mixtures and the mixed X model trial by bytes.](reports/figures/training-mix.svg)](reports/figures/training-mix.svg)

To train a small tokenizer on your CPU, start with the [20-document example](docs/training.md#train-and-load-a-small-model). The trainer accepts plain text, JSONL and gzip files. The [full training guide](docs/training.md) covers corpus preparation, vocabulary sizes, phrase learning and alignment. The [dataset record](docs/training-data.md) includes exact counts, versions and exclusions.

## Reproduce the results

Run the tests and rebuild the statistics from the included counts without downloading any language models.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.parallel_stats --check
python -m benchmarks.report --check
python -m experiments.plus.xreport --check
```

To explore results offline, open the [Romanian document explorer](reports/index.html) or the [bilingual calculator](reports/parallel/index.html) locally. To repeat the measurements from source text, follow the [Romanian evaluation guide](docs/evaluation.md) and [translation benchmark guide](docs/parallel.md). External tokenizer files and translation datasets are downloaded separately.

## Credits and references

This project builds on the Romanian tokenizer work of [RAI](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab).

- Liu et al. (2025), [SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423). The two-stage architecture for learning tokens across word boundaries.
- Sennrich, Haddow and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/). The BPE approach to learning subwords.
- Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). Comparing token counts across translations.

[Full bibliography](docs/references.md) · [Earlier RAI experiments](reports/context/README.md)

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY.md) for attribution and dataset terms.

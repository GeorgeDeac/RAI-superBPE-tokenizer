# RAI SuperBPE+ X

[![Hugging Face X checkpoints](https://img.shields.io/badge/Hugging%20Face-X%20checkpoints-FFD21E?logo=huggingface&logoColor=FFD21E&style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/README.md) [![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315EA8?style=flat-square)](LICENSE)

**SuperBPE+ X is an experimental tokenizer and model architecture for the [Romanian AI initiative (RAI)](https://www.romania-ai.com/).** It lets a model reuse one vocabulary entry for `cărți`, `Cărților` and `Cărților!` while preserving the spelling of each form.

The starting point is **[SuperBPE B](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/main)**, a two-stage tokenizer developed at [capablanca.ai](https://capablanca.ai) for RAI. It learns a vocabulary of 80,000 byte-level pieces and words, then adds 16,000 entries that can cross spaces, including `de la`. **X** keeps that 96,000-entry vocabulary and adds three small fields to each model position. They record a word ending, a shape (capitalization and leading space) and a punctuation mark.

On [3,126 Romanian documents](#romanian-leaderboard), the **X learned** variant used **9.02% fewer context positions than SuperBPE B** and **23.10% fewer than released RAI BPE 96k**. For `Cărților!`, four pieces fit in a single position.

| Encoder | What the model receives | Context positions |
| --- | --- | ---: |
| SuperBPE B | `C` · `ăr` · `ților` · `!` as four IDs | 4 |
| SuperBPE+ X learned | `(7821, 8, 4, 5)` as one `(base, ending, shape, mark)` tuple | 1 |

The decoder starts with `" cărți"`, appends `lor`, removes the leading space, capitalizes the first letter and adds `!`. Changing only the last field from `5` to `6` gives `Cărților?`. When a spelling cannot be packed exactly, X keeps the underlying B pieces.

## What X costs in training and inference

You can [try X learned directly in Transformers](#load-x-from-hugging-face) without cloning this repository or installing RAI. The [experimental Hugging Face branch](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/README.md) includes all 24 X checkpoints. The [default release](https://huggingface.co/XooR/RAI-superBPE-tokenizer) loads SuperBPE B.

**X needs a compatible checkpoint.** The model runs one Transformer pass per generated position. Three extra embedding tables and small output heads handle the modifiers. There is no second Transformer. Switching the tokenizer alone would leave an existing model unable to read or predict these fields.

| Where | What changes from SuperBPE B |
| --- | --- |
| Data and storage | Preserve all four fields in batches, labels, padding and cache updates. Four integers can take more disk space even when the sequence shrinks. A packed tuple can exceed the 96k embedding range. |
| Training | Score the base plus 20 ending choices, 6 shapes and 8 punctuation choices, including the neutral values. Training supplies the correct earlier fields and sums all four losses. The extra parameters total 17,442 at 27.7M and 43,554 at 117.5M. |
| Generation | Predict the base first. The serial head then predicts ending, shape and mark in order. X parallel predicts the three together. On [one RTX 3090 prompt](reports/x2/README.md#decoding-and-small-task-probes), all X variants took longer per cached step. At 117.5M, X learned took **25.34 ms** and B took **23.09 ms**. |
| CPU encoding | X packs the fields in Python. On the [same 90 documents](reports/comparison.md#cpu-throughput), X learned processed **1.18 MB/s** and B processed **4.35 MB/s**. |
| Deployment | Keep the exact ending list, routing rules and head with each checkpoint. The [vLLM and SGLang adapters](docs/x-serving.md) currently serve one local greedy request at a time and generate complete UTF-8 pieces. Ordinary token-ID endpoints cannot carry X positions. |

**Which should I use?** For ordinary token IDs, start with [SuperBPE B](#use-flat-superbpe). For a new model that can learn the extra fields, [try X learned](#try-x-locally). It led the compression and early loss tests here. The small models still scored zero exact answers on the copy and addition probes. Measure cost and accuracy on your own tasks before choosing a model.

Compared with released RAI BPE 96k, B uses **15.48% fewer Romanian tokens** in this test and adds [streaming updates](docs/runtime.md#exact-appends), [faster CPU decoding](reports/comparison.md#cpu-throughput) and [integrations](#ecosystem-support) for Hugging Face, PyTorch, ONNX Runtime, vLLM and SGLang. X has separate training and serving adapters.

[Results](#romanian-leaderboard) · [Plots](#benchmark-plots) · [Quick start](#quick-start) · [Ecosystem](#ecosystem-support) · [Training](#training) · [Reproduction](#reproduce-the-results) · [References](#credits-and-references)

## How SuperBPE works

Follow **“Și-a luat o carte de la bibliotecă în 2026.”** through the [segmentation figure](reports/figures/segmentation.svg). Released RAI BPE uses 15 positions.

1. **Learn pieces inside words.** Byte pair encoding (BPE) starts with UTF-8 bytes and repeatedly merges frequent adjacent pairs within the initial splits. B’s Romanian rules keep `Și-a` together and split `2026` into `202` and `6`. The 80k first stage uses **12 positions**.
2. **Learn phrases across spaces.** B learns 16k more entries. Each merge must appear in at least 100 training documents. Here `o carte` and `de la` each become one token, and `în` absorbs the following space. That leaves **9 positions**.
3. **Pack spelling with X.** The final `6` and `.` share a position. Every X variant uses **8 positions** for this sentence. The model adds the three modifier embeddings to the base embedding before the Transformer reads it.

The [12 flat SuperBPE fits](docs/model-index.md) vary the split rules, training mix and division of the same 96k entries. A reserves 32k for phrases, B reserves 16k and C reserves 8k. All X variants use B with 65% Romanian training text and the digit and hyphen rules.

### Four X variants

| Variant | What changes | What the comparison tests |
| --- | --- | --- |
| **SuperBPE+ X** | Uses 19 hand-written endings and predicts the fields in sequence. | How much can fixed spelling rules pack? |
| **X learned** | Finds 19 endings across many different word bases in training text. The list includes Romanian `lor` and `ului` alongside English `ing` and `ed`. | Does learning the endings help across languages? |
| **X adaptive** | Requires larger position savings for rare combinations of modifiers. Otherwise it keeps B pieces and can still attach punctuation. | What happens when the encoder is more selective? |
| **X parallel** | Keeps the adaptive encoder and predicts all three modifiers together after choosing the base. | What changes when the output head alone changes? |

Adaptive and parallel share one encoder, so their position counts and CPU tokenizer timings tie. They have separate model weights and loss measurements. The [training recipe](docs/x-training.md#what-changes-in-each-model) gives the suffix scores and thresholds. The [research notes](docs/references.md#structured-positions-in-superbpe-x) connect these choices to earlier work.

## Romanian leaderboard

**X learned ranks first** across 3,126 Romanian Wikipedia articles, books and legal documents. Compared with B, it shortened 3,068 documents, tied on 58 and lengthened none. Its 9.02% saving has a [paired 95% interval of 8.65–9.38%](reports/comparison.md#paired-savings-for-superbpe-x-learned).

Among flat tokenizers, **SuperBPE A** leads with 15.73% fewer tokens than released RAI BPE 96k. The default B uses 6,644 more tokens than A across the collection, but keeps all 1,000 three-digit strings intact. The leading A keeps 798.

These are selected rows from the 69 configurations below. Each position holds one ID or one X tuple. Negative percentages mean fewer positions than released RAI BPE 96k. Equal counts share a rank.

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

The **2,009 FLORES-200 sentence pairs** let us compare the same content in Romanian and English. X learned uses **43,215 Romanian positions** and **42,018 English positions**. The Romanian translation takes **2.85%** more positions than the English text, compared with **4.30%** for B and **8.15%** for RAI BPE 128k.

X learned saves positions on **both** sides relative to B, which uses 47,984 and 46,006. This leaderboard uses each encoder’s usual preprocessing. The [mixed-data study](#results-on-mixed-training-data) also measures literal text, which adds two Romanian and four English positions to B.

On FLORES, B uses **18.72% fewer Romanian tokens** and **15.72% fewer English tokens** than RAI BPE 128k. Against the single-stage BPE trained on the same data, B saves **18.69%** on Romanian FLORES and **18.72%** on a second set of **1,999 WMT16 news pairs**.

<details>
<summary><strong>Translation leaderboard · all 69 configurations on FLORES-200 and WMT16</strong></summary>

Each number gives the mean positions per sentence. Rank follows the Romanian FLORES total before rounding. The English columns show what each tokenizer spends on the same content in translation.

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

[![The example sentence splits into 15 tokens with released RAI BPE, 12 with the matching single-stage BPE, 9 with SuperBPE B and 8 with each X variant.](reports/figures/segmentation.svg)](reports/figures/segmentation.svg)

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

**How well does the model predict the same text?** We count the bits it assigns to the held-out text and divide by its UTF-8 byte length. This lets us compare encodings with different sequence lengths. Every X modifier contributes to the score, including the neutral choices.

In the matched Romanian test, **X learned achieved 2.6944 bits per UTF-8 byte**, followed by fixed X at 2.7292. The best flat configuration, **SuperBPE C · 65% Romanian · standard**, scored 2.7518. B scored 2.8012. Lower is better. These 27.7M models trained for 256 updates per seed. The two-seed results describe early training.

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

Adding text can change the last tokens of a prompt. Across 14,633 continuations B reused **99.62%** of existing IDs and X learned reused **99.58%** of existing positions. On 512 cached prompts, appending 80 characters was **7.15×** faster for B and **11.74×** faster for X learned than each encoder’s own full pass. These ratios measure the benefit of caching within each encoder. [Timing and cache reuse](reports/experiments.md#cpu-and-cache-behavior) · [Streaming example](docs/runtime.md#exact-appends)

</details>

<!-- mixed-x -->
### Results on mixed training data

**Does the saving carry over to other kinds of text?** Relative to B, X learned used **7.62% fewer positions on English**, **5.98% fewer on code** and **6.20% fewer on maths** in the separate evaluation samples.

For this model test we trained on 1,556,480 bytes per run, split between Romanian (65%), English (20%), Python (10%) and maths (5%). The loss columns pool 448 held-out windows from seven sources. Compare BPB **within this table**. The Romanian-only test above uses different training and evaluation windows.

| Model | RO positions | Saved vs B | FLORES RO | FLORES EN | 27.7M BPB ↓ | 117.5M BPB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE+ X learned** | 2,039,676 | 9.02% | 43,215 | 42,018 | 2.8021 | 2.8126 |
| SuperBPE+ X | 2,058,032 | 8.20% | 43,590 | 42,564 | 2.8202 | 2.8308 |
| SuperBPE+ X parallel | 2,048,338 | 8.63% | 43,310 | 42,118 | 2.8784 | 2.8808 |
| SuperBPE+ X adaptive | 2,048,338 | 8.63% | 43,310 | 42,118 | 2.8609 | 2.8897 |
| SuperBPE B | 2,241,911 | — | 47,986 | 46,010 | 2.9459 | 2.9179 |

The FLORES columns count positions across 2,009 pairs with outer whitespace removed and literal Unicode preserved. That explains the small difference in B’s totals from the [translation leaderboard](#romanian-and-english-on-the-same-content).

#### Loss by source at 117.5M parameters

| Model | Romanian | English | Code | Maths | Pooled ↓ | Seed 42 | Seed 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2.7323 | 2.4208 | 3.1460 | 3.1825 | 2.8126 | 2.8132 | 2.8120 |
| SuperBPE+ X | 2.7459 | 2.4481 | 3.1731 | 3.2004 | 2.8308 | 2.8411 | 2.8204 |
| SuperBPE+ X parallel | 2.7706 | 2.5544 | 3.2450 | 3.2684 | 2.8808 | 2.8730 | 2.8885 |
| SuperBPE+ X adaptive | 2.7714 | 2.5654 | 3.2677 | 3.2929 | 2.8897 | 2.8776 | 2.9018 |
| SuperBPE B | 2.7982 | 2.5704 | 3.3187 | 3.3268 | 2.9179 | 2.9155 | 2.9202 |

**X learned reduced pooled loss by 0.1053 BPB** relative to B. The last two columns show independent training seeds. X learned also led a [separate 27.7M trial](reports/x2/proxy-fixed.json) that held the number of target positions constant. Across all 30 checkpoints, the copy and addition probes returned **0 exact answers in 3,840 attempts**.

The first figure measures context positions saved. The second shows changes in model loss under three training budgets. See [CPU and GPU timings](reports/x2/README.md#cpu-encoding-and-decoding) for the cost of the extra predictions.

[![Position savings on Romanian, English, code and maths](reports/x2/savings.svg)](reports/x2/savings.svg)

[![Pooled held-out loss relative to B with intervals for each X variant](reports/x2/loss.svg)](reports/x2/loss.svg)

[All X results and timings](reports/x2/README.md) · [Data and training](docs/x-training.md) · [FLORES, WMT16, syntax and stability](docs/x-eval.md)
<!-- /mixed-x -->

## Quick start

Use **Python 3.11 or newer**. For a trained model, load the tokenizer and decoder together from the Hub. To compare encoders without downloading model weights, use the [local example](#try-x-locally).

### Load X from Hugging Face

The example loads **X learned, 117.5M parameters, seed 42**. This research checkpoint was trained for 256 steps. Use it to test encoding and greedy generation. Review the [pinned Python code](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/d3fbb2fe15183b05231f3afc59a583d1e2752498) before enabling `trust_remote_code=True`, which lets Transformers run the X implementation downloaded from the Hub.

```sh
python -m pip install "torch>=2.6" "transformers==5.27.1" "tokenizers==0.23.3" "huggingface-hub>=2.4,<3" numpy jinja2 safetensors
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
options = dict(revision="d3fbb2fe15183b05231f3afc59a583d1e2752498", trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(repo, **options)
assert tok.unpack(tok.encode("Cărților!")[0]) == (7821, 8, 4, 5)

model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32, **options).eval()
batch = tok("Cărților! În fiecare dimineață,", return_tensors="pt")
with torch.inference_mode():
    output = model.generate(**batch, max_new_tokens=5)
print(tok.decode(output[0]))
```

For tokenization alone, stop after the assertion. Keep the revision pinned to select X. See [offline use and other checkpoints](docs/x-hf.md#load-from-the-hub) for the other model sizes, heads and seeds.

### Try X locally

From the root of the `experimental/superbpe-plus` checkout, run `python -m pip install -e ".[bench]"` to compare encoders on CPU. This example uses the bundled ending list and needs no model download.

```python
from benchmarks.xvariants import load_x
from rai_superbpe import load

text = "Cărților!"
b = load()
x = load_x("x-learned")

ids = b.encode(text).ids
positions = x.encode(text)
assert ids == [162, 730, 2586, 128]
assert positions == [(7821, 8, 4, 5)]
assert b.decode(ids) == x.decode(positions) == text
print(len(ids), len(positions))  # 4 1
```

The other choices are `x-fixed`, `x-adaptive` and `x-parallel`. A field index belongs to its own specification. For example, `lor` is ending 4 in [fixed X](docs/plus-x.md#how-a-position-works) and ending 8 in [X learned](reports/x2/learned.json).

To train a tiny CPU model, install `python -m pip install -e ".[lm]"` and run `python -m experiments.plus.xtrain --smoke`. See the [training guide](docs/x-training.md) for GPU runs and loading checkpoints.

### Use flat SuperBPE

The default package exposes ordinary integer IDs and works offline after installation.

```sh
python -m pip install -e .
rai-superbpe compare "Și-a luat o carte de la bibliotecă în 2026."
```

The command prints the token IDs, count and decoded text for the three flat tokenizers in the library example. To use the default in Python, encode a batch of strings and decode the first result.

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

### Ecosystem support

The ordinary SuperBPE API supports [Cython acceleration](docs/runtime.md#acceleration), [exact streaming updates](docs/runtime.md#exact-appends), [ID alignment](docs/runtime.md#encoding-and-decoding) and [initializing phrase embeddings](docs/runtime.md#initializing-a-new-model). On the [90-document CPU batch](reports/comparison.md#cpu-throughput), B decoded at **33.55 MB/s** versus **16.13 MB/s** for released RAI BPE. Encoding took longer for B at **4.35 MB/s** versus **4.54 MB/s**.

| Workflow | SuperBPE B and the other flat fits | SuperBPE+ X |
| --- | --- | --- |
| Encode text | [Python and CLI](docs/runtime.md) with batch encoding and offsets | [Python codec](experiments/plus/xcodec.py) with literal UTF-8 round trips |
| Hugging Face | [Transformers and Hub](docs/transformers.md) with AutoTokenizer, Datasets, Trainer, chat and pipelines | [Direct Hub loading or local registration](docs/x-hf.md), ChatML, batching, Trainer and cached greedy generation |
| Streaming | [Incremental appends](docs/runtime.md#exact-appends) report which IDs changed | [XStream](docs/x-stream.md) compares all four fields before reusing cached states |
| Tensor and graph support | [PyTorch, NumPy, JAX, TensorFlow, MLX](docs/transformers.md#start-with-a-batch) and [ONNX Runtime](docs/transformers.md#serving-compatibility) | [PyTorch model](experiments/plus/xmodel.py) with structured inputs and prediction heads |
| vLLM and SGLang | [OpenAI-compatible local API](docs/serving.md) with streaming, tool calls and cache reuse | [Local research adapters](docs/x-serving.md) tested against PyTorch on learned and parallel checkpoints |

The examples below use **flat SuperBPE**. For a trained X model, [load it from the Hub](#load-x-from-hugging-face), [export a local checkpoint](docs/x-hf.md#export-and-load-locally) or [run the local engine](docs/x-serving.md#run).

### Hugging Face Transformers

Load **SuperBPE B** directly from [Hugging Face](https://huggingface.co/XooR/RAI-superBPE-tokenizer) without cloning this repository. Review the [Python files at the pinned revision](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/2f0b9fc94a13d943b96dd1ea63af677462414e28) before enabling custom code. Use a checkpoint trained with the same vocabulary and ID layout.

```sh
python -m pip install "transformers>=5.27.1,<6" "tokenizers==0.23.3" numpy jinja2
```

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="2f0b9fc94a13d943b96dd1ea63af677462414e28",
    trust_remote_code=True,
)
text = "Și-a luat o carte de la bibliotecă în 2026."
ids = tok.encode(text)
assert len(ids) == 9 and tok.decode(ids) == text
```

For the other 11 variants, pass a [subfolder from the catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json), for example `subfolder="variants/ro65-digits-hyphens-a"`. To run the installed implementation instead, use the local adapter below.

Both APIs support padding, truncation, attention masks and tensor outputs. Install the local adapter with `python -m pip install -e ".[hf]"`. For PyTorch generation and training, use `".[integration]"` instead.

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

Both engines ran on an **RTX 3090** with a small scripted checkpoint. We checked the prompt IDs, output IDs, tool calls and cache reuse through the OpenAI client. The scripted checkpoint tests the serving code and has no learned language ability.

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

**Shared vocabulary.** Both stages of B learned from **515,238 documents**. By character count, 65% came from Romanian FineWeb-2 and HPLT, 20% from English FineWeb-Edu, 10% from CodeParrot-clean and 5% from FineMath. Training text uses NFC and maps legacy `ş` and `ţ` to `ș` and `ț`. Missing diacritics stay as written.

**X extensions.** The learned ending list and the adaptive rules each use a separate sample of 2,000 documents. The mixed model experiment uses 4,096 windows with the same 65/20/10/5 mix measured in UTF-8 bytes. The [Romanian loss test](docs/benchmarks.md#equal-byte-language-model-proxy) uses a separate selection of 4,096 windows from FineWeb-2. See [exact source counts and sampling](docs/x-training.md#data-and-boundaries).

[![Shared B and X vocabulary by source, two alternative tokenizer mixtures and the mixed X model trial by bytes.](reports/figures/training-mix.svg)](reports/figures/training-mix.svg)

To train a small tokenizer on your CPU, start with the [20-document example](docs/training.md#train-and-load-a-small-model). The trainer accepts plain text, JSONL and gzip files. The [full training guide](docs/training.md) covers corpus preparation, vocabulary sizes, phrase learning and alignment. The [dataset record](docs/training-data.md) includes exact counts, versions and exclusions.

## Reproduce the results

Check the bundled evidence and generated tables without downloading model weights. Optional model and serving tests require their [additional dependencies](docs/x-training.md#reproduce).

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.parallel_stats --check
python -m benchmarks.report --check
python -m experiments.plus.xreport --check
```

To re-encode all 3,126 documents and verify B and the four X configurations against the saved counts and ordered encodings, run the following command.

```sh
python -m benchmarks.public --models quota-both-B x-fixed x-learned x-adaptive x-parallel --check
```

To explore results offline, open the [Romanian document explorer](reports/index.html) or the [bilingual calculator](reports/parallel/index.html) locally. To repeat the measurements from source text, follow the [Romanian evaluation guide](docs/evaluation.md) and [translation benchmark guide](docs/parallel.md). External tokenizer files and translation datasets are downloaded separately.

## Credits and references

This project builds on the Romanian tokenizer work of [RAI](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab). The choices of four fields, 19 endings, packing thresholds and prediction order belong to [this X experiment](docs/x-training.md). The papers below explain the related ideas.

### Representing and predicting word forms

- **Factored inputs.** Bilmes and Kirchhoff (2003), [Factored Language Models and Generalized Parallel Backoff](https://aclanthology.org/N03-2002/), and Alexandrescu and Kirchhoff (2006), [Factored Neural Language Models](https://aclanthology.org/N06-2001/). Both represent a word through several features. X gives each field an embedding and sums them at one position.
- **Learning endings.** Goldsmith (2001), [Unsupervised Learning of the Morphology of a Natural Language](https://aclanthology.org/J01-2001/). Recurring stem and suffix patterns motivate looking across word families. The [X learner](experiments/plus/xcodec.py) scores endings that occur with at least eight distinct B bases.
- **Multiple outputs.** García-Martínez, Barrault and Bougares (2016), [Factored Neural Machine Translation Architectures](https://aclanthology.org/2016.iwslt-1.3/), and Burlot et al. (2017), [Word Representations in Factored Neural Machine Translation](https://aclanthology.org/W17-4703/). Their work on predicting several attributes and keeping them compatible gives context for [serial and parallel X heads](experiments/plus/xmodel.py).
- **Factorized subwords.** Samuel and Øvrelid (2023), [Tokenization with Factorized Subword Encoding](https://aclanthology.org/2023.findings-acl.890/). Their Factorizer learns discrete triplets with a VQ-VAE. X uses explicit spelling fields that the codec can reverse without a neural model.
- **Adaptive packing.** Jurafsky and Martin, [Speech and Language Processing, chapter 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf). X adaptive uses add-one smoothing to estimate how surprising a modifier combination is. The [routing rule](docs/references.md#adaptive-packing) translates that estimate into a minimum saving in positions.

### Tokenization and evaluation

- Sennrich, Haddow and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), and Liu et al. (2025), [SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423). These cover the subword merges and cross-word learning behind B.
- Berglund and van der Merwe (2023), [Formalizing BPE Tokenization](https://arxiv.org/abs/2309.08715). Incremental tokenization helps explain why [X streaming](docs/x-stream.md) must revisit the end of a prompt after an edit.
- Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425), and Schmidt et al. (2024), [Tokenization Is More Than Compression](https://aclanthology.org/2024.emnlp-main.40/). These motivate comparing translations and testing language models alongside sequence lengths.

[Annotated bibliography and implementation notes](docs/references.md) · [Earlier RAI experiments](reports/context/README.md)

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY.md) for attribution and dataset terms.

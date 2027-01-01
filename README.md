# RAI SuperBPE+ X

[![Hugging Face X checkpoints](https://img.shields.io/badge/Hugging%20Face-X%20checkpoints-FFD21E?logo=huggingface&style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus) · [Stable SuperBPE](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/main) · [Experimental results](reports/structured/mixed/README.md)

**SuperBPE+ X** is an experimental tokenizer and language model for the [Romanian AI initiative (RAI)](https://www.romania-ai.com/), developed at [capablanca.ai](https://capablanca.ai). It starts with the same **SuperBPE B Unicode** tokenizer as the main release. X learned used **9.03% fewer context positions** than B Unicode and **23.17% fewer** than released RAI BPE 96k on 3,126 Romanian documents.

SuperBPE first learns frequent byte sequences inside words and then learns merges across spaces. B Unicode adds 512 entries for UTF-8 sequences. X can also represent a base, ending, spelling pattern and punctuation in a single position. For example, `Cărților!` takes four B Unicode IDs. X learned uses one tuple `(7821, 8, 4, 5)`. The model predicts all four fields so the decoder can restore the word exactly.

## What X costs in training and inference

- **Model changes.** X needs modifier embeddings, prediction heads and a joint loss. The transformer processes one position at a time during generation. The X wrapper predicts and decodes the extra fields. An ordinary flat model cannot interpret packed IDs.
- **Speed.** On the same [1.94 MB CPU batch](reports/experiments.md#cpu-and-cache-behavior), X learned encoded 1.02 MB/s and B Unicode encoded 3.81 MB/s. These timings include other work on the same machine. Shorter sequences alone do not guarantee lower latency. [Decoder measurements](reports/structured/mixed/README.md#decoding-and-small-task-probes)
- **Compatibility.** New checkpoints use 96,512 base rows. The [older 96k checkpoints](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/bee8fbe9ea669d5565f4d86867dffacbac5e0d9c) keep their own packing rules. Always pair the model and tokenizer from the same revision. Rebuild cached prompts and training IDs when switching. X and B Unicode now apply the same Romanian spelling rules automatically.
- **Integration.** Use the [X Transformers adapter](docs/x-hf.md), [streaming API](docs/x-stream.md) or [specialized serving adapters](docs/x-serving.md). [Live vLLM and SGLang checks](docs/x-serving.md#b-unicode-with-both-input-modes) compare both spelling modes with PyTorch. For an existing flat model, choose its trained tokenizer. The [standard package](#quick-start) still returns one ID per token and defaults to B Unicode.

**Input spelling.** By default, `Ştiinţă` and `Știință` encode identically. The tokenizer composes Unicode accents and converts legacy Romanian cedillas to commas below. It leaves missing diacritics and historical spellings such as `sînt` alone. Use `normalization="literal"` to recover the exact source text, including decomposed characters. Keep the same setting during training and inference. [Offsets, streaming and saved tokenizers](docs/x-hf.md#input-spelling) · [Checkpoint replay](docs/x-training.md#checking-existing-checkpoints)

## Load X from Hugging Face

The experimental branch root provides **X learned, 117.9M parameters, seed 42**. These short training runs are for research. The example uses Transformers 5.27.1, PyTorch and the Python implementation hosted with the checkpoint. Review the [pinned code](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/3561ea8fd3823ce16a24743becc7a10cea77b093) before enabling remote code. The example pins the tested release on `experimental/superbpe-plus`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
options = dict(revision="3561ea8fd3823ce16a24743becc7a10cea77b093", trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(repo, **options)
model = AutoModelForCausalLM.from_pretrained(repo, **options).eval()
assert len(tok) == model.config.vocab_size == 96_512
assert tok.unpack(tok.encode("Cărților!")[0]) == (7821, 8, 4, 5)
assert tok.encode("Ştiinţă") == tok.encode("Știință")
batch = tok("În fiecare dimineață,", return_tensors="pt")
print(tok.decode(model.generate(**batch, max_new_tokens=5)[0]))
```

[Training recipe](docs/x-training.md) · [All four variants](reports/structured/mixed/README.md) · [Checkpoints and offline use](docs/x-hf.md) · [Evaluation protocol](docs/x-eval.md)

<!-- mixed-x -->
## Results on mixed training data

X learned shortened English by **7.62%**, code by **5.98%** and maths by **6.21%** relative to B Unicode. On the larger decoder, pooled loss fell from **2.9133** to **2.8120** bits per byte. These two-seed trials measure early prediction after 256 steps. They cannot establish final model quality.

| Model | RO positions | Saved vs B | FLORES RO | FLORES EN | Small BPB ↓ | Large BPB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE+ X learned** | 2,037,968 | 9.03% | 43,205 | 42,006 | 2.8025 | 2.8120 |
| SuperBPE+ X | 2,056,297 | 8.21% | 43,580 | 42,552 | 2.8340 | 2.8318 |
| SuperBPE+ X adaptive | 2,046,606 | 8.64% | 43,300 | 42,106 | 2.9159 | 2.8803 |
| SuperBPE+ X parallel | 2,046,606 | 8.64% | 43,300 | 42,106 | 2.9109 | 2.8806 |
| SuperBPE B Unicode | 2,240,189 | — | 47,976 | 45,998 | 2.9522 | 2.9133 |

Small and large refer to roughly 28M and 118M parameters. Lower BPB means lower prediction loss. FLORES columns count positions across 2,009 normalized sentence pairs.

![X positions saved relative to B Unicode](reports/structured/mixed/savings.svg)

![X loss versus B Unicode across three training budgets](reports/structured/mixed/loss.svg)

[Scores by source, timings and uncertainty](reports/structured/mixed/README.md) · [Historical 96k comparison](reports/x2/README.md)
<!-- /mixed-x -->

## The shared SuperBPE tokenizer

This repository includes **12 trained SuperBPE variants** developed at [capablanca.ai](https://capablanca.ai), two [byte coverage options](#byte-fallback-on-the-shared-g2-corpus) for B, the original RAI BPE tokenizer and the code to train and compare them locally with Python and a CPU.

**[v1.3.0](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0) changes the default.** Python, the CLI and the Hugging Face root now load B Unicode. It retains the meanings of IDs 0–95,999 and adds IDs 96,000–96,511. A model using it needs **96,512 trained input and output rows**. Rebuild tokenized datasets and prompt caches when switching.

> **Using a model trained with the previous default?** Keep `load("quota-both-B")`, `--model quota-both-B` or the [v1.2.0 Hub root](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.2.0). The [v1.3.0 catalog](#hugging-face-transformers) also provides the same 96k B tokenizer in a named folder.

[Quick start](#quick-start) · [Leaderboards](#romanian-leaderboard) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Benchmark plots](#benchmark-plots) · [Model quality](#compression-and-model-quality) · [Transformers](#hugging-face-transformers) · [Serving](#vllm-and-sglang) · [Training](#training) · [Reproduce](#reproduce-the-results)

## What’s new since RAI BPE 96k

- **Shorter Romanian inputs.** B Unicode saved **412,327 tokens** across Wikipedia, books and legislation. It keeps `Și-a` and every three-digit string from `000` to `999` as single tokens. The [model experiments](#compression-and-model-quality) show why shorter inputs alone cannot predict model quality.
- **Fewer split characters.** Compared with 96k B on the shared Romanian G2 corpus, **B Reuse** reduced mean byte fallback by **10.8%** with the existing vocabulary. **B Unicode** reduced it by **64.8%** with 512 extra entries. Neither lengthened a single document. [Results and trade-offs](#byte-fallback-on-the-shared-g2-corpus)
- **CPU speed.** With [optional Cython acceleration](docs/runtime.md#acceleration), B Unicode decoded 19.91 MB/s and encoded 3.20 MB/s on [90 documents](reports/comparison.md#cpu-throughput). The same run measured 12.87 and 3.54 MB/s for released RAI BPE. Timings vary with machine load.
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

**X learned leads the 71 configurations** on Romanian Wikipedia, books and legal documents. It shortened 3,068 documents relative to B Unicode and tied on 58. SuperBPE A leads the flat tokenizers with 15.73% fewer IDs than released RAI BPE 96k.

B Unicode uses 4,922 more tokens than A across the entire collection and keeps all 1,000 three-digit strings intact. The top-ranked A keeps 798.

The table highlights selected tokenizers at their ranks among all 71. Each position holds one flat ID or one X tuple. Fertility counts positions per whitespace word. Compression rate counts Unicode characters per position. Both use the full text, including repeated spaces. A negative percentage means fewer tokens than the released RAI tokenizer. Equal totals share a rank. [Paired tests for the 67 flat tokenizers](reports/efficiency/comparisons.md#romanian-documents)

<!-- highlights -->
| Rank | Tokenizer | Positions ↓ | Positions / word ↓ | Chars / position ↑ | vs RAI 96k |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | **SuperBPE+ X learned** | 2,037,968 | 1.273 | 5.450 | -23.17% |
| 2 | SuperBPE+ X adaptive | 2,046,606 | 1.278 | 5.427 | -22.84% |
| 2 | SuperBPE+ X parallel | 2,046,606 | 1.278 | 5.427 | -22.84% |
| 4 | SuperBPE+ X | 2,056,297 | 1.284 | 5.402 | -22.48% |
| 5 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | 4.969 | -15.73% |
| 6 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | 4.960 | -15.58% |
| 7 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,240,189 | 1.399 | 4.958 | -15.54% |
| 8 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 8 | SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 10 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | 4.953 | -15.46% |
| 11 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | 4.895 | -14.45% |
| 12 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | 4.890 | -14.37% |
| 19 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | 4.388 | -4.57% |
| 23 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | 4.280 | -2.16% |
| 30 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | 4.187 | Reference |
| 34 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | 4.036 | +3.75% |
| 43 | Neurograf 80k · original | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 48 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 52 | OpenAI o200k_base | 3,371,211 | 2.105 | 3.295 | +27.09% |
| 59 | Gemma 4 31B IT | 3,469,812 | 2.167 | 3.201 | +30.81% |
| 60 | EuroLLM 9B | 3,469,953 | 2.167 | 3.201 | +30.82% |
| 63 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | 3.159 | +32.57% |
| 66 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | 2.964 | +41.28% |
| 67 | Llama 3 8B | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 70 | Qwen 3 8B | 3,931,456 | 2.455 | 2.825 | +48.22% |
<!-- /highlights -->

<details>
<summary><strong>Full Romanian leaderboard · all 71 configurations</strong></summary>

The same 1,601,151 whitespace-separated words go through every tokenizer with the original spacing preserved. Equal token counts share a rank.

<!-- documents -->
| Rank | Tokenizer | Positions ↓ | Positions / word ↓ | Chars / position ↑ | vs RAI 96k |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | **SuperBPE+ X learned** | 2,037,968 | 1.273 | 5.450 | -23.17% |
| 2 | SuperBPE+ X adaptive | 2,046,606 | 1.278 | 5.427 | -22.84% |
| 2 | SuperBPE+ X parallel | 2,046,606 | 1.278 | 5.427 | -22.84% |
| 4 | SuperBPE+ X | 2,056,297 | 1.284 | 5.402 | -22.48% |
| 5 | SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 1.396 | 4.969 | -15.73% |
| 6 | SuperBPE A · 70% Romanian · digits + hyphens | 2,239,366 | 1.399 | 4.960 | -15.58% |
| 7 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 2,240,189 | 1.399 | 4.958 | -15.54% |
| 8 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 8 | SuperBPE B · 65% Romanian · digits + hyphens | 2,241,911 | 1.400 | 4.954 | -15.48% |
| 10 | SuperBPE B · 70% Romanian · digits + hyphens | 2,242,420 | 1.401 | 4.953 | -15.46% |
| 11 | SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 1.417 | 4.895 | -14.45% |
| 12 | SuperBPE C · 70% Romanian · digits + hyphens | 2,271,295 | 1.419 | 4.890 | -14.37% |
| 13 | SuperBPE A · 65% Romanian · standard | 2,332,905 | 1.457 | 4.761 | -12.05% |
| 14 | SuperBPE A · 70% Romanian · standard | 2,336,254 | 1.459 | 4.754 | -11.92% |
| 15 | SuperBPE B · 70% Romanian · standard | 2,341,885 | 1.463 | 4.743 | -11.71% |
| 16 | SuperBPE B · 65% Romanian · standard | 2,342,521 | 1.463 | 4.742 | -11.69% |
| 17 | SuperBPE C · 65% Romanian · standard | 2,371,093 | 1.481 | 4.684 | -10.61% |
| 18 | SuperBPE C · 70% Romanian · standard | 2,373,149 | 1.482 | 4.680 | -10.53% |
| 19 | BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 1.581 | 4.388 | -4.57% |
| 20 | BPE 96k · 70% Romanian · digits + hyphens | 2,538,805 | 1.586 | 4.375 | -4.29% |
| 21 | BPE 96k · 65% Romanian · digits | 2,547,233 | 1.591 | 4.360 | -3.97% |
| 22 | BPE 96k · 70% Romanian · digits | 2,554,769 | 1.596 | 4.348 | -3.69% |
| 23 | BPE 128k · 70% Romanian · standard | 2,595,127 | 1.621 | 4.280 | -2.16% |
| 24 | BPE 128k · 47.5% Romanian · standard | 2,608,362 | 1.629 | 4.258 | -1.66% |
| 25 | Early BPE 128k · 70% Romanian · standard | 2,620,677 | 1.637 | 4.238 | -1.20% |
| 26 | BPE 96k · 65% Romanian · hyphens | 2,629,904 | 1.643 | 4.223 | -0.85% |
| 27 | BPE 96k · 70% Romanian · hyphens | 2,636,909 | 1.647 | 4.212 | -0.59% |
| 28 | Early BPE 128k · 47.5% Romanian · standard | 2,644,439 | 1.652 | 4.200 | -0.30% |
| 29 | BPE 96k · 65% Romanian · standard | 2,645,566 | 1.652 | 4.198 | -0.26% |
| 30 | BPE 96k (released) · 70% Romanian · standard | 2,652,516 | 1.657 | 4.187 | Reference |
| 31 | BPE 96k · 47.5% Romanian · standard | 2,670,829 | 1.668 | 4.159 | +0.69% |
| 32 | Early BPE 96k · 70% Romanian · standard | 2,675,336 | 1.671 | 4.152 | +0.86% |
| 33 | Early BPE 96k · 47.5% Romanian · standard | 2,705,268 | 1.690 | 4.106 | +1.99% |
| 34 | BPE 64k · 70% Romanian · standard | 2,751,987 | 1.719 | 4.036 | +3.75% |
| 35 | Early BPE 64k · 70% Romanian · standard | 2,770,865 | 1.731 | 4.009 | +4.46% |
| 36 | BPE 64k · 47.5% Romanian · standard | 2,777,941 | 1.735 | 3.998 | +4.73% |
| 37 | Early BPE 64k · 47.5% Romanian · standard | 2,808,976 | 1.754 | 3.954 | +5.90% |
| 38 | Salamandra 2B | 3,032,028 | 1.894 | 3.663 | +14.31% |
| 39 | Pilot BPE 96k · Wikipedia · digits + hyphens | 3,080,807 | 1.924 | 3.605 | +16.15% |
| 40 | Pilot BPE 96k · Wikipedia · digits | 3,096,415 | 1.934 | 3.587 | +16.74% |
| 41 | Lab BPE 64,512 · 5% stripped copies | 3,173,031 | 1.982 | 3.500 | +19.62% |
| 42 | Pilot BPE 96k · Wikipedia · hyphens | 3,179,953 | 1.986 | 3.493 | +19.88% |
| 43 | Neurograf 80k · Romanian normalization | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 43 | Neurograf 80k · original | 3,189,656 | 1.992 | 3.482 | +20.25% |
| 45 | Pilot BPE 96k · Wikipedia · standard | 3,195,479 | 1.996 | 3.476 | +20.47% |
| 46 | Amazon Ergo | 3,304,528 | 2.064 | 3.361 | +24.58% |
| 47 | Lab Unigram 32,768 · 5% stripped copies † | 3,358,385 | 2.097 | 3.307 | +26.61% |
| 48 | Lab BPE 32,768 · full Wikipedia refit | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 48 | RAI Lab 300M · released BPE 32,768 | 3,359,883 | 2.098 | 3.306 | +26.67% |
| 50 | Lab BPE 32,768 · no augmentation | 3,360,855 | 2.099 | 3.305 | +26.70% |
| 51 | Lab BPE 32,768 · 5% stripped copies | 3,363,326 | 2.101 | 3.302 | +26.80% |
| 52 | OpenAI o200k_base | 3,371,211 | 2.105 | 3.295 | +27.09% |
| 53 | Pilot BPE 32k · Wikipedia · digits + hyphens | 3,378,168 | 2.110 | 3.288 | +27.36% |
| 54 | RoGemma 2 9B · OpenLLM-Ro | 3,378,865 | 2.110 | 3.287 | +27.38% |
| 55 | Pilot BPE 32k · Wikipedia · digits | 3,390,441 | 2.118 | 3.276 | +27.82% |
| 56 | NemoChonk Nano 95B A7B Preview | 3,432,677 | 2.144 | 3.236 | +29.41% |
| 57 | Qwen4 35B A3B · compat | 3,468,842 | 2.166 | 3.202 | +30.78% |
| 58 | Gemma 3 4B | 3,469,751 | 2.167 | 3.201 | +30.81% |
| 59 | Gemma 4 31B IT | 3,469,812 | 2.167 | 3.201 | +30.81% |
| 60 | EuroLLM 9B | 3,469,953 | 2.167 | 3.201 | +30.82% |
| 61 | Pilot BPE 32k · Wikipedia · hyphens | 3,470,240 | 2.167 | 3.201 | +30.83% |
| 62 | Pilot BPE 32k · Wikipedia · standard | 3,482,555 | 2.175 | 3.189 | +31.29% |
| 63 | Mistral Nemo · Tekken | 3,516,480 | 2.196 | 3.159 | +32.57% |
| 64 | Inkling 2 Mini | 3,572,631 | 2.231 | 3.109 | +34.69% |
| 65 | GLM 5.4 | 3,587,403 | 2.241 | 3.096 | +35.25% |
| 66 | DeepSeek V4.1 Flash | 3,747,499 | 2.341 | 2.964 | +41.28% |
| 67 | Llama 3 8B | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 67 | RoLlama 3.1 8B · OpenLLM-Ro | 3,817,562 | 2.384 | 2.909 | +43.92% |
| 69 | Kimi K3.1 Pro | 3,856,817 | 2.409 | 2.880 | +45.40% |
| 70 | Qwen 2.5 7B | 3,931,456 | 2.455 | 2.825 | +48.22% |
| 70 | Qwen 3 8B | 3,931,456 | 2.455 | 2.825 | +48.22% |
<!-- /documents -->

† **Lab Unigram** replaced some characters, including tabs and nonbreaking spaces, with the unknown token (`<unk>`) in 332 of 3,126 documents. Its total includes those documents. All 14 SuperBPE configurations preserved the exact text they received in every document.

[How repeated spaces affect token counts](reports/parallel/README.md#repeated-spaces-in-romanian-documents) · [Romanian spelling and decoding tests for 62 of the 71 configurations](reports/comparison.md) · [Tokenizer sources](THIRD_PARTY.md)

</details>

## Benchmark plots

[Romanian documents](#romanian-documents) · [G2 bake-off](#byte-fallback-on-the-shared-g2-corpus) · [Translations](#romanian-and-english-on-the-same-content) · [Model loss](#compression-and-model-quality) · [Prompt savings](#how-much-space-does-superbpe-save-on-long-prompts) · [Generation](#rai-150m-generation) · [CPU speed](#cpu-speed-and-streaming)

### Romanian documents

B Unicode shortened **3,049 of 3,126 documents** compared with RAI BPE 96k. It tied on 37 and needed more tokens on 40. The median document saved **0.250 tokens per word**. [Paired results by tokenizer](reports/efficiency/comparisons.md#romanian-documents)

[![Romanian token counts on 3,126 documents. X learned leads with 2,037,968 positions and SuperBPE B Unicode uses 2,240,189.](reports/figures/public.svg)](reports/figures/public.svg)

<details>
<summary><strong>Formatting, Romanian grammar and context windows</strong></summary>

Legal documents account for 98.88% of the repeated whitespace removed in this test. Collapsing those runs reduces SuperBPE B Unicode’s token count by 1.77% and Neurograf’s by 18.70%.

[![Token counts on the same documents after collapsing repeated spaces.](reports/figures/layout.svg)](reports/figures/layout.svg)

Across 24 samples of news, administration, forum posts and literature, X learned uses **735 positions**, B Unicode uses **789 tokens** and the released tokenizer uses **900**. [Results by writing style](reports/linguistic/g2.md#domains)

[![Tokens per word on 704 Romanian words across four writing styles.](reports/figures/g2.svg)](reports/figures/g2.svg)

On the Romanian RRT treebank, 99% of measured grammatical dependencies span at most **24 tokens** with B Unicode and **29** with the released BPE. This measures the distance between related words. Choosing an attention window still requires model tests. [Method](docs/linguistic.md#dependencies-and-sliding-windows)

[![The 99th percentile of Romanian dependency distances for selected tokenizers.](reports/figures/ud.svg)](reports/figures/ud.svg)

</details>

### Byte fallback on the shared G2 corpus

**B Unicode used fewer tokens than RAI BPE 96k on 3,729 of 3,806 documents.** It averaged **5.148 characters per token** and **1.267 tokens per word**, compared with **4.279** and **1.520** for RAI BPE. The [G2 bake-off](reports/g2-bakeoff/README.md) averages five domains equally and uses a shared word-counting rule. Three domains overlap the Romanian leaderboard above.

This separate G2 bake-off scores flat tokenizers only. The fallback rates below describe B Unicode before X packs its additional fields. Both stages of B learned from the [65% Romanian mix](docs/training-data.md#65-romanian). The [56-candidate comparison](reports/g2-bakeoff/table.md) covers 54 ready registry entries plus Reuse and Unicode evaluated locally with the same harness.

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

X learned used **43,205 Romanian positions and 42,006 English positions** on FLORES-200. B Unicode used 47,976 and 45,998. X learned saved **9.94%** and **8.68%**, respectively. Normalization changed one sentence per language. The [literal comparison](docs/x-eval.md) uses 43,207 and 42,010 X positions.

On **2,009 FLORES-200 translation pairs**, SuperBPE B Unicode uses **18.74% fewer Romanian tokens** and **15.73% fewer English tokens** than RAI BPE 128k. The extra tokens needed for Romanian compared with English drop from 8.15% to **4.30%**.

Against the 96k single-stage BPE trained on the same data, B Unicode saves **18.71%** on the Romanian side of FLORES and **18.72%** on a second set of **1,999 WMT16 news pairs**.

[![Characters per token and tokens per word on both sides of FLORES-200 and WMT16](reports/figures/translation-rates.svg)](reports/parallel/README.md#flores-200-compression-and-fertility)

On Romanian FLORES text, B Unicode averaged **6.037 characters per token** and **1.033 tokens per word**. On English translations, it averaged **5.591** and **1.073**. A sentence can take more tokens in Romanian even with fewer tokens per word because translations vary in length. [All 71 on FLORES-200](reports/parallel/README.md#flores-200-compression-and-fertility) · [All 71 on WMT16](reports/parallel/README.md#wmt16-news-compression-and-fertility)

<details>
<summary><strong>Translation leaderboard · all 71 configurations on FLORES-200 and WMT16</strong></summary>

Each number is the average tokens per sentence. Rank follows the Romanian FLORES total before rounding. The English columns show what each tokenizer spends on the same content in translation.

<!-- translations -->
| Rank | Tokenizer | FLORES RO ↓ | FLORES EN | WMT16 RO | WMT16 EN |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | **SuperBPE+ X learned** | 21.506 | 20.909 | 20.076 | 20.687 |
| 2 | SuperBPE+ X adaptive | 21.553 | 20.959 | 20.123 | 20.735 |
| 2 | SuperBPE+ X parallel | 21.553 | 20.959 | 20.123 | 20.735 |
| 4 | SuperBPE+ X | 21.692 | 21.181 | 20.244 | 20.925 |
| 5 | SuperBPE A · 70% Romanian · digits + hyphens | 23.422 | 23.703 | 21.573 | 23.170 |
| 6 | SuperBPE A · 65% Romanian · digits + hyphens | 23.592 | 22.703 | 21.643 | 22.259 |
| 7 | SuperBPE B · 70% Romanian · digits + hyphens | 23.702 | 23.824 | 21.876 | 23.368 |
| 8 | SuperBPE A · 70% Romanian · standard | 23.844 | 24.125 | 21.970 | 23.574 |
| 9 | **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 23.881 | 22.896 | 21.980 | 22.501 |
| 10 | SuperBPE B Reuse · 65% Romanian · digits + hyphens | 23.885 | 22.900 | 21.980 | 22.501 |
| 10 | SuperBPE B · 65% Romanian · digits + hyphens | 23.885 | 22.900 | 21.980 | 22.501 |
| 12 | SuperBPE A · 65% Romanian · standard | 24.008 | 23.123 | 22.050 | 22.648 |
| 13 | SuperBPE B · 70% Romanian · standard | 24.146 | 24.246 | 22.312 | 23.769 |
| 14 | SuperBPE C · 70% Romanian · digits + hyphens | 24.291 | 24.199 | 22.475 | 23.771 |
| 15 | SuperBPE B · 65% Romanian · standard | 24.318 | 23.328 | 22.385 | 22.894 |
| 16 | SuperBPE C · 65% Romanian · digits + hyphens | 24.437 | 23.333 | 22.579 | 22.957 |
| 17 | SuperBPE C · 70% Romanian · standard | 24.748 | 24.606 | 22.906 | 24.163 |
| 18 | SuperBPE C · 65% Romanian · standard | 24.874 | 23.761 | 23.001 | 23.366 |
| 19 | Pilot BPE 96k · Wikipedia · digits + hyphens | 29.213 | 31.212 | 28.190 | 30.145 |
| 20 | BPE 96k · 70% Romanian · digits + hyphens | 29.320 | 27.337 | 27.049 | 26.862 |
| 21 | BPE 96k · 65% Romanian · digits + hyphens | 29.376 | 26.915 | 27.041 | 26.507 |
| 22 | BPE 128k · 70% Romanian · standard | 29.386 | 27.171 | 27.259 | 26.746 |
| 23 | Pilot BPE 96k · Wikipedia · digits | 29.455 | 31.166 | 28.429 | 30.110 |
| 24 | Neurograf 80k · Romanian normalization | 29.508 | 33.816 | 27.326 | 32.301 |
| 25 | Neurograf 80k · original | 29.509 | 33.818 | 27.326 | 32.301 |
| 26 | BPE 96k · 70% Romanian · digits | 29.559 | 27.344 | 27.315 | 26.870 |
| 27 | Early BPE 128k · 70% Romanian · standard | 29.581 | 27.851 | 27.395 | 27.339 |
| 28 | BPE 96k · 65% Romanian · digits | 29.621 | 26.927 | 27.307 | 26.516 |
| 29 | Pilot BPE 96k · Wikipedia · hyphens | 29.627 | 31.601 | 28.588 | 30.515 |
| 30 | BPE 128k · 47.5% Romanian · standard | 29.653 | 26.585 | 27.415 | 26.254 |
| 31 | BPE 96k · 70% Romanian · hyphens | 29.726 | 27.762 | 27.459 | 27.269 |
| 32 | BPE 96k · 65% Romanian · hyphens | 29.783 | 27.346 | 27.448 | 26.907 |
| 33 | Early BPE 128k · 47.5% Romanian · standard | 29.864 | 26.793 | 27.626 | 26.419 |
| 34 | Pilot BPE 96k · Wikipedia · standard | 29.879 | 31.577 | 28.842 | 30.502 |
| 35 | BPE 96k (released) · 70% Romanian · standard | 29.977 | 27.767 | 27.724 | 27.278 |
| 36 | BPE 96k · 65% Romanian · standard | 30.035 | 27.352 | 27.714 | 26.921 |
| 37 | Early BPE 96k · 70% Romanian · standard | 30.162 | 28.578 | 27.899 | 28.008 |
| 38 | BPE 96k · 47.5% Romanian · standard | 30.332 | 26.976 | 28.008 | 26.665 |
| 39 | Early BPE 96k · 47.5% Romanian · standard | 30.506 | 27.217 | 28.160 | 26.780 |
| 40 | Lab BPE 64,512 · 5% stripped copies | 30.532 | 33.145 | 29.168 | 31.973 |
| 41 | BPE 64k · 70% Romanian · standard | 31.052 | 28.909 | 28.646 | 28.305 |
| 42 | Early BPE 64k · 70% Romanian · standard | 31.215 | 29.860 | 28.824 | 29.188 |
| 43 | BPE 64k · 47.5% Romanian · standard | 31.535 | 27.763 | 29.000 | 27.355 |
| 44 | Early BPE 64k · 47.5% Romanian · standard | 31.699 | 28.003 | 29.210 | 27.575 |
| 45 | Pilot BPE 32k · Wikipedia · digits + hyphens | 32.663 | 38.043 | 31.425 | 36.672 |
| 46 | Lab BPE 32,768 · full Wikipedia refit | 32.755 | 37.075 | 31.185 | 35.629 |
| 46 | RAI Lab 300M · released BPE 32,768 | 32.755 | 37.075 | 31.185 | 35.629 |
| 48 | Lab BPE 32,768 · no augmentation | 32.777 | 37.143 | 31.520 | 35.825 |
| 49 | Lab BPE 32,768 · 5% stripped copies | 32.828 | 37.142 | 31.339 | 35.800 |
| 50 | Pilot BPE 32k · Wikipedia · digits | 32.869 | 37.997 | 31.630 | 36.641 |
| 51 | Pilot BPE 32k · Wikipedia · hyphens | 33.008 | 38.402 | 31.774 | 37.025 |
| 52 | Pilot BPE 32k · Wikipedia · standard | 33.212 | 38.397 | 31.987 | 37.020 |
| 53 | Lab Unigram 32,768 · 5% stripped copies † | 33.746 | 41.062 | 32.148 | 39.672 |
| 54 | Salamandra 2B | 35.376 | 28.759 | 32.536 | 28.207 |
| 55 | Amazon Ergo | 39.606 | 26.442 | 36.357 | 26.428 |
| 56 | EuroLLM 9B | 40.199 | 28.045 | 37.106 | 27.848 |
| 57 | RoGemma 2 9B · OpenLLM-Ro | 40.803 | 26.310 | 37.299 | 26.321 |
| 58 | Gemma 3 4B | 41.419 | 26.379 | 37.811 | 26.402 |
| 58 | Gemma 4 31B IT | 41.419 | 26.379 | 37.811 | 26.402 |
| 60 | Qwen4 35B A3B · compat | 42.091 | 26.729 | 38.156 | 26.455 |
| 61 | OpenAI o200k_base | 42.482 | 26.087 | 38.366 | 25.853 |
| 62 | Mistral Nemo · Tekken | 43.352 | 27.031 | 39.726 | 26.821 |
| 63 | NemoChonk Nano 95B A7B Preview | 43.971 | 26.769 | 39.999 | 26.566 |
| 64 | Inkling 2 Mini | 44.007 | 28.432 | 40.531 | 28.367 |
| 65 | GLM 5.4 | 45.461 | 26.383 | 41.356 | 26.145 |
| 66 | DeepSeek V4.1 Flash | 48.781 | 26.250 | 44.090 | 26.163 |
| 67 | Llama 3 8B | 49.210 | 26.363 | 44.354 | 26.147 |
| 67 | RoLlama 3.1 8B · OpenLLM-Ro | 49.210 | 26.363 | 44.354 | 26.147 |
| 69 | Qwen 2.5 7B | 49.822 | 26.817 | 44.930 | 26.574 |
| 69 | Qwen 3 8B | 49.822 | 26.817 | 44.930 | 26.574 |
| 71 | Kimi K3.1 Pro | 49.952 | 26.342 | 45.159 | 26.113 |
<!-- /translations -->

† **Lab Unigram** replaced characters with `<unk>` in four sentences, one Romanian and one English sentence from each dataset. The averages include all four.

[Full results and 95% intervals](reports/parallel/README.md) · [Matched vocabulary sizes](reports/parallel/vocabulary.md) · [Reproduction method](docs/parallel.md)

</details>

<details>
<summary><strong>Translations and input cost</strong></summary>

[![Mean Romanian and English tokens per sentence on FLORES-200, with a separate spacing test on Romanian documents.](reports/figures/parallel.svg)](reports/figures/parallel.svg)

[Download the chart as a PNG](reports/parallel/romanian-english.png) · [Compare any two tokenizers](reports/parallel/index.html)

Against the ten multilingual references from Amazon Ergo through Kimi in this chart, SuperBPE B Unicode saves **39.70–52.19%** on Romanian FLORES text and **12.23–19.47%** on English.

[![SuperBPE B Unicode compared with the reference and X configurations on FLORES-200 and WMT16.](reports/figures/paired-savings.svg)](reports/figures/paired-savings.svg)

**Tie** means equal token totals. On [WMT16](reports/parallel/README.md#wmt16-news), B, B Reuse and B Unicode each used **43,938 Romanian tokens** and **44,980 English tokens** across 1,999 pairs. On FLORES-200, B Unicode saved **eight tokens in each language** compared with both other variants (about 0.017%).

We also shortened each vocabulary to the same **80,174 content entries**. A retains 16,302 second-stage entries, B retains 302 and C has yet to reach its second stage. On Romanian news, A and B save **18.06%** and **6.70%** against the matching BPE. C ties its parent because they still share the same vocabulary. [All 507 measurements](reports/parallel/vocabulary.md)

[![Romanian and English token lengths as the vocabulary grows, with the three SuperBPE allocations compared at equal sizes.](reports/figures/vocabulary.svg)](reports/figures/vocabulary.svg)

At USD 1 per million input tokens, a million Romanian sentences like those in FLORES would cost **USD 23.88** with B Unicode and **USD 29.39** with RAI BPE 128k. At 8,192 available tokens, that works out to about **343 versus 279 sentences**. Actual cost per correct answer depends on the model, task and output length.

[![Projected cost and sentences per window for Romanian FLORES text.](reports/figures/capacity.svg)](reports/figures/capacity.svg)

</details>

### Compression and model quality

**X learned scored 2.6992 bits per byte** on the Romanian-only training run, versus 2.8034 for B Unicode. Lower loss means better prediction. These runs score every X field, use the same text and vary in sequence length and parameter count. Among the original 96k flat fits, SuperBPE A used the fewest tokens and SuperBPE C with 65% Romanian and standard splitting reached 2.7518 bits per byte.

Across the original 16 distinct tokenizers with random embeddings, higher compression correlated with **higher early loss** (Spearman ρ = +0.837, permutation p = 0.000344). Each model saw the same text for 256 steps. Shorter sequences meant fewer prediction targets. Two seeds and a short run give limited evidence about a fully trained model. [Matched evaluation windows and statistical tests](reports/efficiency/README.md#compression-and-model-loss)

[![Compression against early loss for four BPE and twelve SuperBPE fits](reports/figures/compression-loss.svg)](reports/efficiency/README.md#compression-and-model-loss)

<details>
<summary><strong>All 60 matched runs, including coverage and X</strong></summary>

All 60 models trained on the same 4,096 Romanian text samples. The two dots on each row show how much results changed when training started from different random weights. Eight flat configurations also tested initializing phrase embeddings from the words that make them up.

[![Held-out loss for four BPE models, fourteen SuperBPE variants, eight additional embedding experiments and four X models, each with two seeds.](reports/figures/quality.svg)](reports/figures/quality.svg)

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

The [CPU comparison](reports/comparison.md#cpu-throughput) measures 62 configurations on the same batch of 90 documents. The chart below compares B Unicode and X on a separate eight-domain batch.

In the [eight-domain comparison](reports/coverage/README.md#runtime-and-integration), B, Reuse and Unicode encoded **5.11**, **5.02** and **5.13 MB/s** respectively with Cython. All three reused **99.86%** of existing IDs when appending 80 characters to each of 512 prompts.

[![CPU speed of B Unicode and the four X configurations on two backends.](reports/figures/runtime.svg)](reports/figures/runtime.svg)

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
python -m experiments.plus.xreport --check
python -m benchmarks.coverage_report --check
```

To explore results offline, open the [Romanian document explorer](reports/index.html) or the [bilingual calculator](reports/parallel/index.html) locally. To repeat the measurements from source text, follow the [Romanian evaluation guide](docs/evaluation.md) and [translation benchmark guide](docs/parallel.md). External tokenizer files and translation datasets are downloaded separately.

**Tokenizer research.** The [single-stage JSON experiment](reports/native-json/README.md) studies portability with standard Tokenizers. The [experimental Rust branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native) runs both stages in a custom Tokenizers build. The default Transformers adapter works independently of both projects.

## Credits and references

### Representing and predicting word forms

- **Factored inputs.** Bilmes and Kirchhoff (2003), [Factored Language Models and Generalized Parallel Backoff](https://aclanthology.org/N03-2002/), and Alexandrescu and Kirchhoff (2006), [Factored Neural Language Models](https://aclanthology.org/N06-2001/). Both represent a word through several features. X gives each field an embedding and sums them at one position.
- **Learning endings.** Goldsmith (2001), [Unsupervised Learning of the Morphology of a Natural Language](https://aclanthology.org/J01-2001/). Recurring stem and suffix patterns motivate looking across word families. The [X learner](experiments/plus/xcodec.py) scores endings that occur with at least eight distinct B bases.
- **Multiple outputs.** García-Martínez, Barrault and Bougares (2016), [Factored Neural Machine Translation Architectures](https://aclanthology.org/2016.iwslt-1.3/), and Burlot et al. (2017), [Word Representations in Factored Neural Machine Translation](https://aclanthology.org/W17-4703/). Their work on predicting several attributes and keeping them compatible gives context for [serial and parallel X heads](experiments/plus/xmodel.py).
- **Factorized subwords.** Samuel and Øvrelid (2023), [Tokenization with Factorized Subword Encoding](https://aclanthology.org/2023.findings-acl.890/). Their Factorizer learns discrete triplets with a VQ-VAE. X uses explicit spelling fields that the codec can reverse without a neural model.
- **Adaptive packing.** Jurafsky and Martin, [Speech and Language Processing, chapter 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf). X adaptive uses add-one smoothing to estimate how surprising a modifier combination is. The [routing rule](docs/references.md#adaptive-packing) translates that estimate into a minimum saving in positions.

### Tokenization and evaluation

This project builds on the Romanian tokenizer work of [RAI](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab).

- Liu et al. (2025), [SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423). The two-stage architecture for learning tokens across word boundaries.
- Sennrich, Haddow and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/). The BPE approach to learning subwords.
- Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). Comparing token counts across translations.
- Alostad and Almutairi (2026), [Evaluating LLM Tokenization Efficiency on Kuwaiti Dialect, MSA and Other Arabic Dialects](https://doi.org/10.3390/bdcc10100356). The metrics and paired tests behind our [Romanian spelling study](reports/efficiency/README.md).

[Full bibliography](docs/references.md) · [Earlier RAI experiments](reports/context/README.md)

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY.md) for attribution and dataset terms.

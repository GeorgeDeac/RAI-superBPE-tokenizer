---
library_name: transformers
license: apache-2.0
language:
- ro
- en
tags:
- tokenizer
- superbpe
- byte-pair-encoding
- romanian
- custom_code
datasets:
- HuggingFaceFW/fineweb-2
- HPLT/HPLT2.0_cleaned
- HuggingFaceFW/fineweb-edu
- codeparrot/codeparrot-clean
- HuggingFaceTB/finemath
---

# RAI SuperBPE tokenizer

[![GitHub source and benchmarks](https://img.shields.io/badge/GitHub-Source%20%26%20benchmarks-20262e?logo=github&style=flat-square)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer) [![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315EA8?style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/LICENSE)

**RAI SuperBPE** is a two-stage tokenizer for the [Romanian AI initiative (RAI)](https://www.romania-ai.com/), developed at [capablanca.ai](https://capablanca.ai). The default tokenizer, **SuperBPE B**, uses **15.48% fewer tokens** than the released RAI BPE on 3,126 Romanian documents. Both vocabularies have 96,000 entries.

The first stage learns 80,000 entries from UTF-8 bytes, including common words and word fragments. The second learns 16,000 more entries by merging neighboring pieces across spaces. In the example below, `o carte` and `de la` each fit in one token. Each of B’s 16,000 learned phrase merges appeared in at least 100 training documents.

![How the same Romanian sentence uses 15 tokens with released RAI BPE, 12 with the split-rule BPE and nine with SuperBPE B](./assets/segmentation.png)

**Use this repository to tokenize text or train a new model.** It contains the learned vocabularies, merge rules and Python runtime for **12 trained tokenizers and two byte coverage profiles**. Language-model weights are separate. A model trained with another 96k tokenizer will interpret these IDs differently.

## Try SuperBPE B

Version **1.2.0** adds [B Reuse and B Unicode](#fewer-split-characters) for new training runs. The default B and all 12 earlier fits retain their original token IDs. Keep the matching tokenizer for an existing checkpoint. Choose either loading method below. Both work on CPU with Python 3.11 or newer and require no PyTorch installation.

### With the RAI package

Install the [GitHub release](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/v1.2.0) if you prefer local code or need the training and streaming tools. Importing the core package leaves Transformers and PyTorch unloaded. The `hf` extra registers both tokenizer class names when you import `AutoTokenizer`.

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.2.0"
```

```python
import rai_superbpe
from transformers import AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.2.0"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
assert tok.is_fast
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text, return_offsets_mapping=True)
print([text[start:end] for start, end in row.offset_mapping])
# ['Și-a', ' luat', ' o carte', ' de la', ' bibliotecă', ' în ', '202', '6', '.']
```

For offline use the wheel includes all 14 configurations. Open the default directly with `rai_superbpe.RAISuperBPETokenizerFast.from_rai()`.

### With Transformers alone

You can also load the fast adapter directly from this repository.

```sh
python -m pip install "transformers>=5.27.1,<6" "tokenizers==0.23.3" numpy jinja2
```

Review the [Python files at this revision](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.2.0) before enabling custom code. The pinned revision keeps the implementation and both learned stages together.

```python
from transformers import AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.2.0"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)

text = "Și-a luat o carte de la bibliotecă în 2026."
assert tok.is_fast
row = tok(text, return_offsets_mapping=True)
assert text[slice(*row.token_to_chars(3))] == " de la"
ids = row.input_ids
assert ids == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
assert tok.decode(ids) == text

batch = tok(["Bună ziua!", text], padding=True, return_tensors="np")
assert batch.attention_mask.sum(axis=1).tolist() == [3, 9]
```

## Fewer split characters

A token can contain just part of a UTF-8 character. The full sequence decodes correctly, but an isolated fragment produces a replacement character. On 3,806 Romanian G2 documents, **B Reuse** reduced the mean rate of partial tokens by **10.85%** and **B Unicode** by **64.82%** relative to the default B. Each of five domains has equal weight in the mean.

| Tokenizer | Vocabulary | Mean byte fallback ↓ | Split characters ↓ | Total tokens ↓ |
| --- | ---: | ---: | ---: | ---: |
| B Unicode | 96,512 | **0.0411%** | **685** | **2,568,982** |
| B Reuse | 96,000 | 0.1041% | 2,214 | 2,570,711 |
| B (default) | 96,000 | 0.1168% | 2,414 | 2,570,711 |
| Released RAI BPE | 96,000 | 0.2052% | 4,650 | 3,059,690 |

![Byte fallback on normalized Romanian text with intervals and domain breakdown](./assets/byte-coverage.png)

- **B Reuse** moves a byte boundary so two existing tokens each represent complete text. The sequence length stays fixed, but some token IDs change.
- **B Unicode** appends 512 merges for selected UTF-8 fragments. This saved 1,729 tokens on G2, or **0.067%** of B’s total. The model needs 96,512 usable input and output rows and training on the new IDs.

Both use the standard decoder. Rebuild tokenized datasets and caches when switching. The two profiles are local additions to the G2 comparison. Neither lengthened any of 421,334 multilingual inputs and stress cases. The small two-seed language-model experiment showed no consistent prediction improvement. Only 26 of Unicode’s new IDs appeared in that training sample.

[Full results and model tests](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/v1.2.0/reports/coverage) · [Rule selection and training data](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/v1.2.0/docs/training.md#rebuild-the-byte-coverage-profiles)

To try Unicode with Transformers alone, use the reviewed adapter at the release tag. With the v1.2.0 RAI package installed, import `rai_superbpe` and set `trust_remote_code=False`.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="v1.2.0",
    subfolder="variants/ro65-digits-hyphens-b-unicode",
    trust_remote_code=True,
)
assert tok.is_fast and tok.vocab_size == 96_512
assert len(tok(" Č").input_ids) == 1
```

For Reuse, select `subfolder="variants/ro65-digits-hyphens-b-reuse"` and expect 96,000 entries.

## Alignment and performance

Use `tok.encode_batch_fast(texts)` for IDs alone, or `tok(texts, return_offsets_mapping=True)` for offsets. Word and character lookups build a native alignment object on first access to each row. SuperBPE can group several words together when it learns a phrase. Use character spans for annotations based on external word boundaries.

On the same 90 Romanian documents, the portable fast adapter encoded IDs at **4.75 MB/s** for B, **4.84 MB/s** for Reuse and **4.96 MB/s** for Unicode. CPU timings depend on workload and hardware. [Methods, timings and limitations](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/v1.2.0/reports/coverage/README.md#runtime-and-integration)

Keep the entire `save_pretrained()` directory. The two stages still use a Python bridge. Transformers needs either the local RAI package or the reviewed code in this repository. A single stock `tokenizer.json` changes the trained IDs.

## Which tokenizer should I use?

Start with **B** for general Romanian text. It preserves all 1,000 three-digit strings from `000` to `999` as single tokens. **A** gives the shortest sequences on this benchmark and keeps 798 of those strings intact. **C** reserves more entries for the first stage.

| Tokenizer | First stage + additional entries | Romanian tokens ↓ | Tokens per word | Fewer tokens vs RAI |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A | 64k + 32k | 2,235,267 | 1.396 | 15.73% |
| SuperBPE B Unicode | 80k + 16,512 | 2,240,189 | 1.399 | 15.54% |
| SuperBPE B Reuse | 80k + 16k | 2,241,911 | 1.400 | 15.48% |
| **SuperBPE B · default** | **80k + 16k** | **2,241,911** | **1.400** | **15.48%** |
| SuperBPE C | 88k + 8k | 2,269,227 | 1.417 | 14.45% |
| Released RAI BPE | 96k + 0 | 2,652,516 | 1.657 | Reference |

These five SuperBPE configurations use the 65% Romanian mix and the same digit and hyphen rules. The released RAI BPE uses the 70% Romanian mix and standard splitting.

## How does SuperBPE compare with other tokenizers?

The 14 SuperBPE configurations took the first 14 places by token count on **3,126 Romanian documents**. On the same 1,601,151 whitespace-delimited words, the default B used **29.71% fewer tokens than Neurograf 80k**, **33.50% fewer than OpenAI o200k_base** and **41.27% fewer than Llama 3 8B**.

![Romanian input sizes among 67 configurations. A ranks first, B Unicode third and B and B Reuse share fourth place.](./assets/romanian-leaderboard.png)

**How much comes from learning across spaces?** The single-stage comparison holds the training documents, digit and hyphen rules and 96k vocabulary budget fixed. Using 16,000 entries for cross-word merges brought the count from **2,531,339 to 2,241,911**, an **11.43% reduction** compared with that single-stage BPE.

### Where does B save tokens?

Compared with the released RAI BPE 96k, B saved **410,605 tokens** across the three sources. Wikipedia showed the largest percentage drop.

| Romanian source | Documents | RAI BPE 96k | SuperBPE B | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Wikipedia | 2,759 | 1,305,092 | 1,090,105 | 16.47% |
| Books | 235 | 499,049 | 426,974 | 14.44% |
| Legislation | 132 | 848,375 | 724,832 | 14.56% |

The benchmark preserves the original spacing. Repeated spaces in legal documents affect some tokenizers more than others. The [spacing comparison](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#repeated-spaces-in-romanian-documents) shows what changes when those runs collapse to one space.

[All 67 configurations](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#romanian-leaderboard) · [Tokenizer sources](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/THIRD_PARTY.md) · [Evaluation method](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/evaluation.md)

## Romanian and English on the same content

On **2,009 FLORES-200 sentence pairs**, SuperBPE B averaged **23.88 tokens in Romanian** and **22.90 in English**. Each row below compares the same translations. A positive percentage means Romanian used more tokens than English for that tokenizer.

![Mean tokens per sentence on FLORES-200. Romanian used 4.3% more tokens than English with SuperBPE B, 8.0% more with RAI BPE 96k and 86.7% more with Llama 3 8B.](./assets/flores-ro-en.png)

**Why show both counts?** Neurograf uses 12.7% fewer tokens for Romanian than for English. Its Romanian translations still take 29.51 tokens per sentence on average, compared with 23.88 for B. The gap tells you which language takes more space within a tokenizer. The counts tell you how much text fits in a context window.

Across all pairs, B used **47,984 Romanian tokens** and **46,006 English tokens**. Compared with the released RAI BPE 96k, that saves **20.32% in Romanian** and **17.53% in English**. The language gap varies with the text. On [1,999 WMT16 news pairs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#wmt16-news), B used 2.32% fewer tokens in Romanian than in English.

Reuse matched B’s token totals. Unicode used 47,976 tokens in Romanian and 45,998 in English, saving eight on each side.

These comparisons measure text compression. Model accuracy, latency and cost per completed task require separate measurements.

[Paired results and confidence intervals](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#flores-200) · [CPU timing](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#cpu-throughput)

## Load another variant

All three allocations are available with two Romanian training shares and two splitting rules. The [catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json) lists all 14 folder paths and SHA-256 checksums. The default B lives at the root. The [other 13 folders](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/main/variants) are self-contained.

```python
# For the installed RAI package, set trust_remote_code=False.
tok_a = AutoTokenizer.from_pretrained(
    repo, revision=revision, subfolder="variants/ro65-digits-hyphens-a",
    trust_remote_code=True,
)
assert tok_a.engine.cutoff == 64_000
```

| Romanian share by character | Splitting | Folder under `variants/` |
| --- | --- | --- |
| 65% | Digits and hyphens | `ro65-digits-hyphens-a` or `ro65-digits-hyphens-c`. Omit `subfolder` for B. |
| 65% | B byte coverage | `ro65-digits-hyphens-b-reuse`, `ro65-digits-hyphens-b-unicode` |
| 65% | Standard | `ro65-standard-a`, `ro65-standard-b`, `ro65-standard-c` |
| 70% | Digits and hyphens | `ro70-digits-hyphens-a`, `ro70-digits-hyphens-b`, `ro70-digits-hyphens-c` |
| 70% | Standard | `ro70-standard-a`, `ro70-standard-b`, `ro70-standard-c` |

### What each folder contains

- **Learned tokenizer data.** `stage1.json` holds byte-level BPE. `rules.tsv` adds the cross-word merges. Loading the first file alone gives 12 tokens for the example above and skips the three merges that bring the count to nine.
- **Vocabulary identity.** `manifest.json` records the fit and the optional coverage rules. `tokenizer_config.json` records file hashes and the adapter. IDs follow the learned merge order by default. `alignment.json` and `fit_to_aligned.json` support [explicit ID alignment](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/runtime.md#encoding-and-decoding) when training a new model.
- **Runtime.** `tokenization_rai_fast.py` provides lazy alignment, `tokenization_rai.py` implements the shared Transformers API, and `runtime.py` runs the two trained stages. `stream.py` supports incremental prompts. `rai_chat.py` and `chat_template.jinja` handle ChatML, reasoning and tool calls.

### Integration notes

The tokenizer normalizes text to Unicode NFC and maps Romanian `ş/ţ` to `ș/ț`, including uppercase forms. Decoding returns the normalized text. It leaves missing diacritics unresolved. Plain text receives no automatic BOS or EOS. Set document boundaries explicitly for training. BOS, EOS and PAD use IDs 0, 1 and 2. Use `apply_chat_template()` to insert trusted chat controls.

The [Transformers guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/transformers.md) covers padding, offsets, tensors, Datasets, Trainer and generation. See the [serving guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/serving.md) for vLLM and SGLang.

**Experimental SuperBPE+ X** uses the default B vocabulary plus separate fields for endings, capitalization and spacing, and punctuation. [X learned](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) used 9.02% fewer context positions than B on the Romanian documents. It needs extra embeddings, prediction heads and serving support. The [experimental Hub branch](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) holds the X checkpoints. X parallel shares the adaptive specification. Use the root tokenizer for standard integer IDs.

## Training data and attribution

SuperBPE B learned from **515,238 documents** containing **1,998,021,121 characters**. Romanian web text contributed 65%, English 20%, Python 10% and mathematics 5%. Reuse derives its rules from the frozen vocabulary. Unicode combines a character inventory with counts from the first 8,192 records in B’s training sample. The other SuperBPE training mix uses 70% Romanian. The graphic also includes the 47.5% Romanian mix used by historical comparison tokenizers on GitHub.

![Training datasets for the default tokenizer and character shares for the comparison mixes](./assets/training-mix.png)

[Dataset versions and filtering](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training-data.md) · [Training recipe](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training.md) · [Reproduce the results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#reproduce-the-results)

This work builds on [RAI](https://github.com/pax-k/rai), [RAI Lab](https://github.com/ursuciprian/rai-lab) and [SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423). The implementation and primary tokenizer artifacts are licensed under [Apache 2.0](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/LICENSE). See [NOTICE](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/NOTICE) and [source attribution and data terms](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/THIRD_PARTY.md).

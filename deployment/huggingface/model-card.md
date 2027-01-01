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

**RAI SuperBPE** is a two-stage tokenizer for the language models of the **[Romanian AI initiative (RAI)](https://www.romania-ai.com/)**. We built it at [capablanca.ai](https://capablanca.ai) to fit more Romanian text into each model’s context window.

The first stage uses byte pair encoding (BPE) to learn word fragments and whole words from UTF-8 bytes. The second stage learns which tokens to merge across spaces, so a common phrase like `de la` can take a single token.

On **3,126 Romanian documents**, the default **SuperBPE B Unicode** used **15.54% fewer tokens** than the released RAI BPE 96k. Each token carried **4.96 characters** on average, up from 4.19. The same text took **1.40 tokens per word**, down from 1.66.

<!-- romanian-summary -->
| Romanian input | RAI BPE 96k tokens | SuperBPE B Unicode tokens | Tokens saved | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| [3,126 Romanian documents](#romanian-documents) | 2,652,516 | 2,240,189 | **15.54%** | 14.47–16.62% |
| [2,009 FLORES-200 sentences](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#flores-200) | 60,224 | 47,976 | **20.34%** | 19.92–20.75% |
| [1,999 WMT16 news sentences](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#wmt16-news) | 55,420 | 43,938 | **20.72%** | 20.19–21.28% |
<!-- /romanian-summary -->

Both tokenizers received the same Romanian text in each row. The 95% intervals reflect variation across [whole documents](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#paired-savings-for-the-default-superbpe-b-unicode) or [articles](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/parallel.md#reading-the-estimates).

[Quick start](#try-superbpe-b-unicode) · [Architecture](#how-superbpe-works) · [Choose a tokenizer](#choosing-a-tokenizer-for-your-model) · [Romanian benchmarks](#romanian-documents) · [G2 bake-off](#fewer-split-characters) · [Translations](#romanian-and-english-on-the-same-content) · [Short answers](#rai-150m-after-vocabulary-transfer) · [Training](#training-data-and-attribution) · [References](#credits-and-references)

**Why SuperBPE B Unicode?** It ranked third for Romanian compression among 67 tokenizers and keeps every three-digit string from `000` through `999` intact. Its 512 extra merges keep more UTF-8 characters in one token.

- **Byte fallback** on the [G2 bake-off](#fewer-split-characters) averaged **0.0411%** with SuperBPE B Unicode, down from **0.2052%** with released RAI BPE and **0.1168%** with SuperBPE B. All 540,020 Romanian diacritics stayed intact.
- **Romanian normalization** composes accents and maps legacy `ş/ţ` to `ș/ț`. [Literal mode](#preserve-original-spelling) preserves the original bytes.
- **CPU encoding** with the optional [source build](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/encoding-optimization.md) ranked fourth of 58 in the new 90-document replay. This optimization requires a local native build.
- **Streaming updates** reused **99.86%** of existing IDs. Extending 512 prompts was **6.63× as fast** as encoding the full inputs again. [CPU measurements](#alignment-and-performance)
- **Ecosystem support** includes the Transformers fast API, Datasets, Trainer, PyTorch, NumPy, JAX, TensorFlow, MLX, ONNX Runtime, vLLM and SGLang. [Integration guide](#integration-notes)

This repository provides vocabularies, merge rules and Python code for **12 trained tokenizers and two byte coverage profiles**. Language-model weights are separate.

The [next vocabulary experiments](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/selection/README.md) compare 12 research candidates. One extension reduced G2 fallback to **0.02128%** while preserving existing ID meanings. It needs 1,792 additional trained rows. These experiments are separate from the Hub catalog.

## Try SuperBPE B Unicode

Choose either method below. Both run on CPU with Python 3.11 or newer and work without PyTorch. For an existing model, [match its training tokenizer](#choosing-a-tokenizer-for-your-model) before loading it.

### With the RAI package

Install the `[hf]` extra to register the tokenizer with Transformers. This lets you load the Hub files with `trust_remote_code=False`. If you already cloned the [current source](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer), you can run `python -m pip install -e ".[hf]"` there. For the pinned release, use the following command.

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.3.0"
```

```python
import rai_superbpe
from transformers import AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.3.0"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
assert tok.is_fast and tok.vocab_size == 96_512
assert tok.encode(" Č") == [96106]
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text, return_offsets_mapping=True)
print([text[start:end] for start, end in row.offset_mapping])
# ['Și-a', ' luat', ' o carte', ' de la', ' bibliotecă', ' în ', '202', '6', '.']
```

The installed package includes all 14 configurations. To load the default offline, use `rai_superbpe.RAISuperBPETokenizerFast.from_rai()`.

### With Transformers alone

You can also load the fast adapter directly from this repository.

```sh
python -m pip install "transformers>=5.27.1,<6" "tokenizers==0.23.3" numpy jinja2
```

Review the [Python files at this revision](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0) before enabling custom code. The pinned revision keeps the implementation and both learned stages together.

```python
from transformers import AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.3.0"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)

text = "Și-a luat o carte de la bibliotecă în 2026."
assert tok.is_fast and tok.vocab_size == 96_512
assert tok.encode(" Č") == [96106]
row = tok(text, return_offsets_mapping=True)
assert text[slice(*row.token_to_chars(3))] == " de la"
ids = row.input_ids
assert ids == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
assert tok.decode(ids) == text

batch = tok(["Bună ziua!", text], padding=True, return_tensors="np")
assert batch.attention_mask.sum(axis=1).tolist() == [3, 9]
```

## How SuperBPE works

In **“Și-a luat o carte de la bibliotecă în 2026.”**, released RAI BPE uses **15 tokens**. SuperBPE B Unicode uses **9**.

1. The first stage keeps `Și-a` together and splits `2026` into `202` and `6`. The sentence takes **12 tokens** at this stage.
2. The second stage merges `o carte` and `de la` into one token each. Another merge joins the space after `în` to the preceding token, bringing the count to **9**. Each of SuperBPE B’s 16,000 learned merges required support from at least 100 training documents.

The 512 extra merges in SuperBPE B Unicode keep more multibyte characters intact. They leave this particular sentence unchanged. All three SuperBPE B profiles use one integer per token and a standard output head.

![The same Romanian sentence uses 15 tokens with released RAI BPE, 12 with the matching single-stage BPE and nine with SuperBPE B Unicode.](./assets/segmentation.png)

## Choosing a tokenizer for your model

**For a new model**, start with **SuperBPE B Unicode**. Its 96,512 entries include 80,000 first-stage entries, 16,000 cross-word merges and 512 additional merges for UTF-8 fragments. If the vocabulary must stay at 96,000, **SuperBPE B Reuse** reduces byte fallback within that limit.

**For an existing model**, use its original tokenizer and ID layout. If you trained with the [v1.2.0 Hub default](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.2.0), pin `revision="v1.2.0"` or select SuperBPE B by name from v1.3.0.

| Profile | Vocabulary | Hugging Face `subfolder` | Offline `from_rai()` ID |
|---|---:|---|---|
| **SuperBPE B Unicode** | 96,512 | Omit `subfolder` | `quota-both-B-unicode` |
| SuperBPE B Reuse | 96,000 | `variants/ro65-digits-hyphens-b-reuse` | `quota-both-B-reuse` |
| SuperBPE B | 96,000 | `variants/ro65-digits-hyphens-b` | `quota-both-B` |

[All 14 variants](#load-another-variant) · [Named SuperBPE B Unicode folder](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.3.0/variants/ro65-digits-hyphens-b-unicode)

### Keep the previous 96k SuperBPE B tokenizer

With the RAI package installed, load 96k SuperBPE B as follows. For Transformers alone, omit `import rai_superbpe` and enable `trust_remote_code=True` after reviewing the pinned code.

```python
import rai_superbpe
from transformers import AutoTokenizer

legacy_b = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="v1.3.0",
    subfolder="variants/ro65-digits-hyphens-b",
    trust_remote_code=False,
)
assert legacy_b.vocab_size == 96_000
assert legacy_b.encode(" Č") == [29120, 362]
```

<details>
<summary>🛠️ &nbsp;<strong>Migrate from SuperBPE B to SuperBPE B Unicode</strong> &nbsp;<kbd>96,000 → 96,512 IDs</kbd></summary>

SuperBPE B Unicode keeps the meanings of IDs 0–95,999 and adds IDs 96,000–96,511. The same text can now produce different IDs. For example, ` Č` becomes `[96106]` instead of `[29120, 362]`.

Your model needs **96,512 trained rows** for both input embeddings and output predictions. Tied weights share one table. Retokenize the training data, train the additional rows and rebuild prompt caches. SuperBPE B Reuse can also change the IDs even when the sequence length stays fixed.

</details>

### Load another variant

SuperBPE A, SuperBPE B and SuperBPE C reserve 32,000, 16,000 and 8,000 entries respectively for the second stage. We trained each on two data mixtures, with either standard splitting or Romanian digit and hyphen rules. The [catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json) lists all 14 folder paths and SHA-256 checksums. SuperBPE B Unicode lives at the root. The [variant folders](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/main/variants) are self-contained.

```python
import rai_superbpe
from transformers import AutoTokenizer

tok_a = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="v1.3.0",
    subfolder="variants/ro65-digits-hyphens-a",
    trust_remote_code=False,
)
assert tok_a.engine.cutoff == 64_000
```

| Romanian share by character | Splitting | Folder under `variants/` |
| --- | --- | --- |
| 65% | Digits and hyphens | `ro65-digits-hyphens-a`, `ro65-digits-hyphens-b`, `ro65-digits-hyphens-c` |
| 65% | SuperBPE B byte coverage | `ro65-digits-hyphens-b-reuse`, `ro65-digits-hyphens-b-unicode` (also at the root) |
| 65% | Standard | `ro65-standard-a`, `ro65-standard-b`, `ro65-standard-c` |
| 70% | Digits and hyphens | `ro70-digits-hyphens-a`, `ro70-digits-hyphens-b`, `ro70-digits-hyphens-c` |
| 70% | Standard | `ro70-standard-a`, `ro70-standard-b`, `ro70-standard-c` |

### What each folder contains

- **Learned tokenizer data.** `stage1.json` holds byte-level BPE. `rules.tsv` adds the cross-word merges. Loading the first file alone gives 12 tokens for the example above and skips the three merges that bring the count to nine.
- **Vocabulary identity.** `manifest.json` records the fit and the optional coverage rules. `tokenizer_config.json` records file hashes and the adapter. IDs follow the learned merge order by default. `alignment.json` and `fit_to_aligned.json` support [explicit ID alignment](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/runtime.md#encoding-and-decoding) when training a new model.
- **Runtime.** `tokenization_rai_fast.py` provides lazy alignment, `tokenization_rai.py` implements the shared Transformers API, and `runtime.py` runs the two trained stages. `stream.py` supports incremental prompts. `rai_chat.py` and `chat_template.jinja` handle ChatML, reasoning and tool calls.

### Integration notes

By default, the tokenizer normalizes text to Unicode NFC and maps Romanian `ş/ţ` to `ș/ț`, including uppercase forms. Decoding returns the normalized text. It leaves missing diacritics unresolved. Plain text receives no automatic BOS or EOS. Set document boundaries explicitly for training. BOS, EOS and PAD use IDs 0, 1 and 2. Use `apply_chat_template()` to insert trusted chat controls.

We verified the fast and portable adapters against standalone token IDs and normalized text on 3,126 documents for each of the 14 configurations. The [Transformers guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/transformers.md) covers padding, offsets, tensors, Datasets, Trainer and generation. See the [serving guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/serving.md) for vLLM and SGLang.

### Preserve original spelling

Use `normalization="literal"` for historical spelling or decomposed Unicode. Both modes keep typed control markers in user content as plain text. The following example uses the [updated tokenizer code](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/b9b8dd5dbeb174230dd4bbed32a8ad6007170095). Review it before enabling remote code. The v1.3.0 runtime predates this option.

```python
from transformers import AutoTokenizer

raw = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="b9b8dd5dbeb174230dd4bbed32a8ad6007170095",
    trust_remote_code=True,
    normalization="literal",
)
source = "Şi Ţara"
assert raw.decode(raw.encode(source)) == source
```

`save_pretrained()` records the selected mode. Keep it consistent across training, evaluation and serving. Rebuild cached IDs when changing modes.

## Romanian documents

See the [benchmark and test index](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/benchmark-index.md) for all studies, or [compare a local checkpoint](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/experiments.md) with the published results.

<!-- benchmark-candidates -->
<!-- /benchmark-candidates -->

On Wikipedia, books and legislation, SuperBPE B Unicode shortened **3,049 of 3,126 documents** compared with RAI BPE 96k. It tied on 37 and needed more tokens on 40. With this mix of text, 256 tokens hold about **183 words** with SuperBPE B Unicode and **155** with RAI BPE. That gives the same window room for roughly **18.4% more text**. [Capacity calculation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#matched-romanian-evaluation)

### Which tokenizer should I use?

**SuperBPE A** produced the shortest sequences and kept 798 of the 1,000 three-digit strings intact. **SuperBPE B Unicode** kept all 1,000 intact while using **0.22% more tokens**. **SuperBPE C** reserves more entries for the first stage.

| Tokenizer | First stage + additional entries | Romanian tokens ↓ | Tokens per word | Fewer tokens vs RAI |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE A | 64k + 32k | 2,235,267 | 1.396 | 15.73% |
| **SuperBPE B Unicode · default** | **80k + 16,512** | **2,240,189** | **1.399** | **15.54%** |
| SuperBPE B Reuse | 80k + 16k | 2,241,911 | 1.400 | 15.48% |
| SuperBPE B | 80k + 16k | 2,241,911 | 1.400 | 15.48% |
| SuperBPE C | 88k + 8k | 2,269,227 | 1.417 | 14.45% |
| Released RAI BPE | 96k + 0 | 2,652,516 | 1.657 | Reference |

These five SuperBPE configurations use the 65% Romanian mix and the same digit and hyphen rules. The released RAI BPE uses the 70% Romanian mix and standard splitting.

### How does SuperBPE compare with other tokenizers?

The 14 SuperBPE configurations took the first 14 places by token count on **3,126 Romanian documents**. Across the same 1,601,151 whitespace-delimited words, SuperBPE B Unicode used **29.77% fewer tokens than Neurograf 80k**, **33.55% fewer than OpenAI o200k_base** and **41.32% fewer than Llama 3 8B**.

![Romanian input sizes among 67 configurations. SuperBPE A ranks first, SuperBPE B Unicode third and SuperBPE B and SuperBPE B Reuse share fourth place.](./assets/romanian-leaderboard.png)

**How much comes from learning across spaces?** The single-stage comparison holds the training documents, digit and hyphen rules and 96k vocabulary budget fixed. Using 16,000 entries for cross-word merges brought the count from **2,531,339 to 2,241,911**, an **11.43% reduction** compared with that single-stage BPE. With its additional 512 entries, SuperBPE B Unicode saved **11.50%** against the same BPE.

### Where does SuperBPE B Unicode save tokens?

Compared with the released RAI BPE 96k, SuperBPE B Unicode saved **412,327 tokens** across the three sources. Wikipedia showed the largest percentage drop.

| Romanian source | Documents | RAI BPE 96k | SuperBPE B Unicode | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Wikipedia | 2,759 | 1,305,092 | 1,088,770 | 16.58% |
| Books | 235 | 499,049 | 426,878 | 14.46% |
| Legislation | 132 | 848,375 | 724,541 | 14.60% |

The benchmark preserves the original spacing. Repeated spaces in legal documents affect some tokenizers more than others. The [spacing comparison](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#repeated-spaces-in-romanian-documents) shows what changes when those runs collapse to one space.

[All 67 configurations](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#romanian-leaderboard) · [Tokenizer sources](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/THIRD_PARTY.md) · [Evaluation method](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/evaluation.md)

## Fewer split characters

On the [shared G2 bake-off](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g2-bakeoff/README.md), SuperBPE B Unicode used **16.04% fewer tokens** overall than released RAI BPE 96k and shortened **3,729 of 3,806 documents**. It averaged **5.148 characters per token** and **1.267 tokens per word**, compared with **4.279** and **1.520** for RAI BPE. G2 uses its own word-counting rule and weights five domains equally. Three domains overlap the document study above.

![Character and word rates across G2 candidates](./assets/g2-rates.png)

A tokenizer can split a UTF-8 character across several tokens. The full sequence decodes correctly, but each fragment alone produces a replacement character. G2 measures **byte fallback** by counting the share of these partial tokens in each domain, then averaging the five rates.

| Tokenizer | Vocabulary | Mean byte fallback ↓ | Split characters ↓ | Total tokens ↓ |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode (default) | 96,512 | **0.0411%** | **685** | **2,568,982** |
| SuperBPE B Reuse | 96,000 | 0.1041% | 2,214 | 2,570,711 |
| SuperBPE B | 96,000 | 0.1168% | 2,414 | 2,570,711 |
| Released RAI BPE | 96,000 | 0.2052% | 4,650 | 3,059,690 |

SuperBPE B Unicode ranked **10th for byte fallback** and **4th for tokens per word** among [56 candidates](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g2-bakeoff/table.md). All three SuperBPE B profiles recovered every normalized document and preserved all **540,020 Romanian diacritics**.

![Byte fallback on normalized Romanian text with intervals and domain breakdown](./assets/byte-coverage.png)

Compared with the 96k SuperBPE B, **SuperBPE B Reuse** moved boundaries between existing tokens. It reduced mean fallback by **10.85%** and kept each document’s token count unchanged. **SuperBPE B Unicode** reduced mean fallback by **64.82%** and saved 1,729 tokens overall (**0.067%**). It shortened 204 documents and lengthened none.

**What if the text has no diacritics?** Removing them increased SuperBPE B Unicode’s tokens per word by **0.99%** on average (95% interval **0.80% to 1.14%**). Legacy `ş/ţ` added no tokens because the default mode maps them to `ș/ț`.

![G2 paired document lengths and spelling changes](./assets/g2-paired.png)

G2 helped guide the coverage rules. We verified the same [56 results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g2-bakeoff/README.md#registered-replay) with the adapters proposed in [bake-off PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6). We also [tested 409,836 sentences in 204 FLORES language and script sets](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/domains.md). Relative to SuperBPE B, SuperBPE B Unicode shortened **101,410 sentences** and lengthened **none**. On the Romanian side, partial tokens fell from 16 to zero. Many non-Latin scripts still have high fallback.

[Rule selection](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training.md#rebuild-the-byte-coverage-profiles) · [Paired intervals](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/g2.md#paired-comparisons) · [Spelling tests](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/comparisons.md#spelling)

<details>
<summary>🌍 &nbsp;<strong>Compare compression and fallback across domains and scripts</strong> &nbsp;<kbd>28 tokenizers · 204 FLORES subsets</kbd></summary>

On 2,250 held-out documents, SuperBPE B Unicode used the second fewest tokens across Romanian web text, English, code and math. Llama 3 8B used the fewest tokens on code. Romanian web text supplied 63.1% of the input bytes.

![Compression and fallback across four domains](./assets/compare-domains.png)

Across tokenizers we flag IDs that decode in isolation to a replacement character. For SuperBPE B Unicode this counts 184 intact replacement characters in math, giving 0.380% compared with 0.3684% using exact byte boundaries.

Of the 15 tokenizers evaluated across 204 FLORES-200 language and script subsets, SuperBPE B Unicode used the fewest tokens on Romanian and English. Gemma 4 31B IT used the fewest across all subsets combined.

![Token counts and partial UTF-8 rates by script group](./assets/compare-domains-languages.png)

[Full tables, reconstruction checks and per-subset counts](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/domains.md)

</details>

## Informal Romanian and spelling

The [Romanian pairs study](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/romanian-pairs/README.md) includes 26 published pairs and 631 synthetic pairs awaiting independent review. On 450 synthetic rewrites intended to preserve the answer, SuperBPE B Unicode saved **12.33%** against RAI BPE 96k on standard wording and **10.82%** on variants. Across both, it used **11.57% fewer tokens** (95% interval 10.12–13.02%).

| Tokenizer | Standard → variant tokens | Change in tokens | Change in tokens per word |
|---|---:|---:|---:|
| SuperBPE B Unicode | 5,740 → 5,893 | +2.67% | +6.41% |
| RAI BPE 96k | 6,547 → 6,608 | +0.93% | +4.61% |

The average net increase was 0.34 tokens for SuperBPE B Unicode and 0.14 for RAI BPE 96k. Counting both increases and decreases as positive, the averages were **0.77 and 0.82** tokens. The interval for that difference includes zero.

![How often prompts shrink or grow, with paired 95% intervals for the difference between tokenizers](./assets/rewrite-sensitivity.png)

The intervals resample 90 template families. Neither difference passed the adjusted 5% threshold across 40 signed-rank tests. [Statistical analysis](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/README.md) · [Overhead by topic](./assets/romanian-pairs.png) · [Which merges survive](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/merges.md)

Romanian normalization gave identical token IDs for all 45 pairs with modern and legacy diacritics. Literal mode kept the source spelling and used 699 tokens for modern forms and 1,048 for legacy forms. [Compare all tokenizers](./assets/romanian-savings.png) · [Data and review](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/data/romanian_pairs/README.md)

**How does the default compare across 67 tokenizers?** SuperBPE B Unicode tied for the smallest mean absolute change at 0.771 tokens per pair. Dividing the sum of absolute changes by its shorter starting prompts gives 6.05%, placing it 29th by that measure.

<details>
<summary>🏆 &nbsp;<strong>Compare sensitivity to Romanian rewrites</strong> &nbsp;<kbd>67 tokenizers</kbd></summary>

| Absolute rank | Tokenizer | Both versions, tokens | Absolute change per pair | Relative change |
|---:|---|---:|---:|---:|
| 1 | SuperBPE B Unicode | 11,633 | 0.771 | 6.05% |
| 18 | SuperBPE A · 70% Romanian · digits + hyphens | 11,241 | 0.824 | 6.71% |
| 18 | RAI BPE 96k | 13,155 | 0.824 | 5.67% |
| 43 | OpenAI o200k_base | 17,159 | 1.087 | 5.61% |
| 62 | Neurograf 80k | 12,901 | 1.700 | 12.29% |

![Absolute and relative token changes with a second view excluding legacy spelling](./assets/compare-rewrites.png)

The 45 legacy-spelling controls account for 397 of Neurograf’s 765 tokens of movement and zero for SuperBPE B Unicode. After removing them, the two averages are 0.909 and 0.857. The frontier below compares compression with stability. Lab Unigram failed normalized decoding on 60 variants and is excluded from the frontier.

![Compression versus absolute change on all 450 pairs](./assets/compare-rewrites-frontier.png)

[Full rankings, paired intervals and 405-pair analysis](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rewrites.md)

</details>

<details>
<summary>🧪 &nbsp;<strong>Compare five controlled edits at five intensities</strong> &nbsp;<kbd>28 tokenizers</kbd></summary>

Across 7,200 edited passages, SuperBPE B Unicode used the fewest tokens (1,426,312). DeepSeek V4.1 Flash had the smallest percentage increase from clean text (10.27%) and used 2,116,769 tokens. The starting lengths explain how these rankings can differ.

![Net growth as more sites are edited](./assets/compare-noise-curves.png)

![Area under each increase curve alongside total edited token counts](./assets/compare-noise.png)

![Partial UTF-8 tokens at each level of Latin letter and emoji substitution](./assets/compare-noise-fallback.png)

[Methods and paired estimates](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/noise.md)

</details>

<details>
<summary>🔢 &nbsp;<strong>Compare prompts without diacritics and three-digit numbers</strong> &nbsp;<kbd>67 tokenizers</kbd></summary>

After stripping diacritics from 108 Romanian prompts, SuperBPE B Unicode tied for fourth by token count. Its length rose from 3,340 to 3,398 tokens. Separately, it was one of 15 tokenizers to encode every isolated string from `000` through `999` in a single token.

![RAI108 length with and without diacritics](./assets/compare-rai108.png)

![Coverage of isolated triples and total IDs](./assets/compare-numbers.png)

[RAI108 results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rai108.md) · [Digit grouping results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/numbers.md)

</details>

## Romanian and English on the same content

On **2,009 FLORES-200 sentence pairs**, SuperBPE B Unicode averaged **23.88 tokens in Romanian** and **22.90 in English**. Each row below compares the same translations. A positive percentage means Romanian used more tokens than English for that tokenizer.

![Mean tokens per sentence on FLORES-200. Romanian used 4.3% more tokens than English with SuperBPE B Unicode, 8.0% more with RAI BPE 96k and 86.7% more with Llama 3 8B.](./assets/flores-ro-en.png)

**Why show both counts?** Neurograf uses 12.7% fewer tokens for Romanian than for English. Its Romanian translations still take 29.51 tokens per sentence on average, compared with 23.88 for SuperBPE B Unicode. The gap tells you which language takes more space within a tokenizer. The counts tell you how much text fits in a context window.

Across all pairs, SuperBPE B Unicode used **47,976 Romanian tokens** and **45,998 English tokens**. Compared with the released RAI BPE 96k, that saves **20.34% in Romanian** and **17.54% in English**. The language gap varies with the text. On [1,999 WMT16 news pairs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#wmt16-news), SuperBPE B Unicode used 2.32% fewer tokens in Romanian than in English.

**Tie** means equal token totals. On WMT16, SuperBPE B, SuperBPE B Reuse and SuperBPE B Unicode each used **43,938 Romanian tokens** and **44,980 English tokens**. The default saved **18.72%** in Romanian and **15.11%** in English against the single-stage BPE trained on the same mix. On FLORES-200, the default saved eight tokens per language compared with each of the other two profiles (about 0.017%).

![SuperBPE B Unicode token savings by language on FLORES-200 and WMT16. All three SuperBPE B profiles tie on WMT16.](./assets/paired-savings.png)

On Romanian FLORES text, SuperBPE B Unicode averaged **6.037 characters per token** and **1.033 tokens per word**. On English translations, it averaged **5.591** and **1.073**. The [matched vocabulary chart](./assets/vocabulary.png) compares each variant with its single-stage parent on WMT16. They tie until the first cross-word rule enters the vocabulary.

![Pooled character and word rates on FLORES-200 and WMT16](./assets/translation-rates.png)

### FLORES+ bake-off

We reproduced [all 55 published results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/flores-plus/frozen.md) on the **1,012 devtest pairs** included in the 2,009 above. After adding SuperBPE B Reuse and SuperBPE B Unicode, the default ranked **5th of 57** on total tokens, 8th in Romanian and 7th in English.

![Combined rank and token counts on 1,012 Romanian and English translation pairs](./assets/flores-plus.png)

SuperBPE B Unicode used **24,575 Romanian tokens** and **23,567 English tokens**. That saved **20.18%** and **17.56%** against RAI BPE 96k. The Romanian translations had 7.27% more words, so they needed **4.28% more tokens overall** and **2.79% fewer tokens per word**. The default saved just six tokens per language compared with 96k SuperBPE B. The paired tests could not distinguish the two profiles here.

[Raw gap and per-word overhead](./assets/flores-overhead.png) · [Friedman and adjusted Wilcoxon tests on 281 articles](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/flores-plus/README.md) · [All 57 tokenizers](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/flores-plus/extended.md)

## Compression and model quality

SuperBPE A compressed Romanian the most. In [short training runs across 16 tokenizers](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#compression-and-model-loss), SuperBPE C with 65% Romanian and standard splitting had the lowest mean loss at **2.7518 bits per byte**. Each model saw the same text for 256 updates. Lower loss means better prediction.

A separate [coverage experiment](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/v1.3.0/reports/coverage/README.md#what-did-the-models-learn) measured 2.8034 bits per byte for SuperBPE B Unicode versus 2.8012 for SuperBPE B, with the direction changing between the two seeds. Only 26 of the 512 added IDs appeared in training. The lower fallback rate did not yield a consistent prediction gain.

![Romanian compression and language-model loss for the 96k fits](./assets/compression-loss.png)

On the longest prompts from 72 documents, SuperBPE B Unicode took **15.07% fewer tokens** than released RAI BPE and shortened 71 of the 72 prompts. The following generation test used Rai-150M with its own training tokenizer. It measures the model at different prompt lengths and cannot establish a quality gain for SuperBPE B Unicode.

![Prompt lengths with SuperBPE B Unicode and released RAI BPE](./assets/prompt-savings.png)

<details>
<summary>📏 &nbsp;<strong>Compare all four prompt lengths</strong> &nbsp;<kbd>28 tokenizers</kbd></summary>

At the longest setting, all 72 prompts fit in 4,096 tokens with SuperBPE B Unicode, compared with 53 for Neurograf 80k. The budget reserves no space for an answer.

![Mean prompt length and paired savings at the longest setting](./assets/compare-context.png)

[All lengths, intervals and decoding checks](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/context.md)

</details>

![Rai-150M generation at four prompt lengths using its own tokenizer](./assets/rai-context.png)

The [Rai-150M study](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#rai-150m-at-four-prompt-lengths) scored the same continuations at four prompt lengths. Prediction improved with more context. The next experiment measures answer accuracy after adapting the vocabulary.

[Paired results and confidence intervals](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#flores-200) · [CPU timing](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#cpu-throughput)

## Rai-150M after vocabulary transfer

On 1,152 short questions, SuperBPE B Unicode used **7.66% fewer input tokens**. After transferring the pretrained embeddings and continuing for 240 updates, the model also gave fewer correct answers than the version that kept RAI BPE. The two versions saw the same text within each seed.

![Prompt lengths and accuracy of the released and adapted Rai-150M models](./assets/g4-answers.png)

With seeds 12 and 42, SuperBPE B Unicode needed **290 and 291 input tokens per accepted answer**, versus **195 and 213** with RAI BPE. All seven checkpoints missed even the shortest retrieval control. These results describe short adaptation runs. They cannot establish effective context length or predict the outcome of full pretraining.

**Keep the tokenizer your model trained with** unless you can train and evaluate the replacement. The [G4 and short-answer report](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g4/README.md) includes grammar scores with and without diacritics, paired accuracy intervals and the retrieval controls.

### Technical vocabulary

Seven extra terms shortened technical examples but increased prediction loss in both seeds. The [SuperBPE B Domain experiment](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/domain.md) stays separate from the published tokenizers. We tested larger vocabularies up to 4,096 extra entries for compression only.

![Technical and general bits per byte after adding seven maintenance terms](./assets/domain-bpb.png)

<details>
<summary>🛠️ &nbsp;<strong>Compare technical Romanian</strong> &nbsp;<kbd>67 tokenizers</kbd></summary>

The same 40 sentences took 474 tokens with SuperBPE B Unicode, 490 with Neurograf 80k and 506 with released RAI BPE 96k. The [full table](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/technical.md) separates fitted vocabulary extensions from unmodified tokenizers.

![Token counts for three groups of technical sentences](./assets/compare-technical.png)

</details>

## Alignment and performance

Use `tok.encode_batch_fast(texts)` for IDs alone or `tok(texts, return_offsets_mapping=True)` for offsets. Word and character lookups build an alignment object on first access to each row. A token can span several words, so use character spans for annotations based on external word boundaries.

The [optional Cython implementation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/encoding-optimization.md) processes both stages for supported batches. In a separate interleaved comparison on 90 Romanian documents, it returned the same 58,514 IDs in 12.05 ms versus 103.52 ms for the previous Cython build. Hub-only loading uses the portable path. The table shows the new 58-tokenizer replay under concurrent CPU load.

| CPU throughput | RAI BPE 96k | SuperBPE B Unicode with Cython |
|---|---:|---:|
| Encode | 3.20 MB/s | 24.78 MB/s |
| Decode | 9.34 MB/s | 19.71 MB/s |

<details>
<summary>⚡ &nbsp;<strong>Compare batch encoding and decoding speeds</strong> &nbsp;<kbd>58 tokenizers</kbd></summary>

SuperBPE B Unicode ranked sixth for decoding and fourth for encoding in the new replay. The chart below and [historical timing table](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/throughput.md) preserve the earlier implementation for comparison.

![CPU throughput on the same 90 Romanian documents](./assets/compare-throughput.png)

</details>

The [portable Transformers fast adapter](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/README.md#runtime-and-integration) encoded IDs at **4.75 MB/s** for SuperBPE B, **4.84 MB/s** for SuperBPE B Reuse and **4.96 MB/s** for SuperBPE B Unicode. Timings depend on the backend, hardware and input.

**Streaming** can reuse an existing prompt even when the last tokens change. With Cython, appending 80 characters to each of 512 prompts of 4,096 characters took **33 ms** per batch versus **222 ms** for a full pass. SuperBPE B Unicode reused **99.86%** of existing IDs and every result matched a fresh encoding. [Streaming API](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/runtime.md#exact-appends) · [Measured times](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/streaming.json)

<details>
<summary>↪️ &nbsp;<strong>Compare prefix reuse across tokenizers</strong> &nbsp;<kbd>28 tokenizers</kbd></summary>

On a different set of 2,500 shorter appends, 21.84% required replacing earlier IDs with SuperBPE B Unicode, compared with 19.16% for RAI BPE 96k. The average new tokens needed after prefix reuse were 9.41 and 10.86 respectively. These are counts only.

![Rollback and prompt processing after appends and rewrites](./assets/compare-context-cache.png)

[Method and full tables](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/context.md#prefix-reuse-on-public-text) · [All comparisons](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/README.md)

</details>

Keep the entire `save_pretrained()` directory. The two stages use a Python bridge. Transformers needs either the local RAI package or the reviewed code in this repository. A single stock `tokenizer.json` changes the trained IDs.

## Experimental branches

**SuperBPE+ X** uses the same Romanian normalization and 96,512-entry SuperBPE B Unicode vocabulary. Each position carries three more fields for the ending, the capitalization and spacing pattern, and punctuation. [SuperBPE+ X learned](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) used **9.03% fewer positions** than SuperBPE B Unicode on 3,126 Romanian documents. SuperBPE+ X needs extra embeddings, prediction heads and serving support. The [experimental branch](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus) has 24 checkpoints based on SuperBPE B Unicode. Keep the [96k runtime and weights](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/bee8fbe9ea669d5565f4d86867dffacbac5e0d9c) together for older models.

The [native Rust branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native) supports SuperBPE B Unicode, SuperBPE B Reuse and all 12 original SuperBPE fits through a custom Tokenizers build. The standard Hub tokenizer above works with the stock wheel.

## Training data and attribution

SuperBPE B learned from **515,238 documents** containing **1,998,021,121 characters**. By character count, **65%** came from Romanian FineWeb-2 and HPLT, **20%** from English FineWeb-Edu, **10%** from CodeParrot-clean and **5%** from FineMath. SuperBPE B Reuse derives its rules from the frozen vocabulary. SuperBPE B Unicode combines a character inventory with counts from the first 8,192 records in the same training sample. The other SuperBPE training mix uses 70% Romanian. The graphic also includes the 47.5% Romanian mix used by historical comparison tokenizers on GitHub.

![Training datasets for the default tokenizer and character shares for the comparison mixes](./assets/training-mix.png)

[Dataset versions and filtering](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training-data.md) · [Training recipe](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training.md) · [Reproduce the results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#reproduce-the-results)

## Credits and references

RAI SuperBPE builds on the [RAI training pipeline](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab). The [shared evaluation references](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/references.md#shared-romanian-evaluations) cover FLORES+, informal Romanian, the technical vocabulary pilot and G4. We used [Raul Nastasie’s G2 bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff) for the shared Romanian corpus, word counts and byte fallback test.

| Topic | Reading | Related results |
|---|---|---|
| Vocabulary learning | [BPE · Sennrich et al. (2016)](https://aclanthology.org/P16-1162/) and [SuperBPE · Liu et al. (2025)](https://arxiv.org/abs/2503.13423) | [How phrase vocabulary size affects compression](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/vocabulary.md) |
| Streaming | [Formalizing BPE Tokenization · Berglund and van der Merwe (2023)](https://arxiv.org/abs/2309.08715) | [How much of a prompt can be reused](#alignment-and-performance) |
| Romanian text | [Neurograf v1 · Rotaru (2026)](https://arxiv.org/abs/2610.13134) and [Unicode normalization](https://www.unicode.org/reports/tr15/) | [Compression and UTF-8 character splits](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/g2.md) |
| Spelling | [Tokenization efficiency across Arabic dialects · Alostad and Almutairi (2026)](https://doi.org/10.3390/bdcc10100356) | [Overhead from missing diacritics and legacy cedillas](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/comparisons.md#spelling) |
| Translations | [Tokenization across languages · Petrov et al. (2023)](https://arxiv.org/abs/2305.15425), [FLORES-200](https://arxiv.org/abs/2207.04672) and [WMT16](https://aclanthology.org/W16-2301/) | [Romanian and English token counts on matched sentences](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md) |
| Paired comparisons | [Koehn (2004)](https://aclanthology.org/W04-3250/) and [Demšar (2006)](https://www.jmlr.org/papers/v7/demsar06a.html) | [Bootstrap intervals, signed ranks and effect sizes](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#paired-tests) |
| Model quality | [Tokenization Is More Than Compression · Schmidt et al. (2024)](https://aclanthology.org/2024.emnlp-main.40/) | [Compression and prediction loss](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#compression-and-model-loss) and [Rai-150M at four prompt lengths](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#rai-150m-at-four-prompt-lengths) |

[Full bibliography and methods](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/references.md) · [Earlier RAI experiments](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/context/README.md) · [Tokenizer and dataset licenses](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/THIRD_PARTY.md)

The implementation and primary tokenizer artifacts are licensed under [Apache 2.0](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/LICENSE). See [NOTICE](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/NOTICE) for attribution.

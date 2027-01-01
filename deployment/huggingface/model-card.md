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
- wikimedia/wikipedia
---

# RAI SuperBPE tokenizer

[![GitHub source and benchmarks](https://img.shields.io/badge/GitHub-Source%20%26%20benchmarks-20262e?logo=github&style=flat-square)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer) [![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315EA8?style=flat-square)](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/LICENSE)

**RAI SuperBPE** is a two-stage tokenizer developed at [capablanca.ai](https://capablanca.ai/) for the **[Romanian AI initiative (RAI)](https://www.romania-ai.com/)**.

The first stage uses byte pair encoding (BPE) to learn word fragments and whole words from UTF-8 bytes. The second learns to merge tokens across spaces. A common phrase like `de la` can then take a single token, leaving room for more Romanian text in the same context window.

On **3,126 Romanian documents**, the default **SuperBPE B Unicode + regional** used **15.68% fewer tokens** than released RAI BPE 96k. It averaged **4.97 characters per token** and **1.40 tokens per word**, compared with 4.19 and 1.66 for RAI BPE.

<!-- romanian-summary -->
| Romanian input | RAI BPE 96k tokens | SuperBPE B Unicode + regional tokens | Tokens saved | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| [3,126 Romanian documents](#romanian-documents) | 2,652,516 | 2,236,619 | **15.68%** | 14.61–16.75% |
| [2,009 FLORES-200 sentences](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#flores-200) | 60,224 | 47,965 | **20.36%** | 19.94–20.77% |
| [1,999 WMT16 news sentences](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#wmt16-news) | 55,420 | 43,934 | **20.73%** | 20.20–21.28% |
<!-- /romanian-summary -->

Each row compares identical Romanian inputs. We estimate the 95% intervals by resampling [whole documents](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#paired-savings-for-the-default-tokenizer) or [articles](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/parallel.md#reading-the-estimates) and comparing both tokenizers on each sample.

[Quick start](#quick-start) · [Compatibility](#choosing-a-tokenizer-for-your-model) · [Features](#whats-new-since-rai-bpe-96k) · [Changelog](#changelog) · [Architecture](#how-superbpe-works) · [Benchmarks](#romanian-documents) · [Training](#training-data-and-attribution) · [Research](#tokenizer-research) · [References](#credits-and-references)

**SuperBPE B Unicode + regional** is the 98,304-entry root tokenizer in v1.5.0. It ranked second of 68 on Romanian text. Compared with SuperBPE B Unicode it shortened 807 documents, lengthened none and cut mean G2 byte fallback by **46.50%**. Existing models should keep the tokenizer and ID layout they learned.

## Quick start

Choose either method below. Both run on CPU with Python 3.11 or newer and work without PyTorch. For an existing model, [match its training tokenizer](#choosing-a-tokenizer-for-your-model) before loading it.

### With the RAI package

Install the `[hf]` extra to register the tokenizer with Transformers. This lets you load the Hub files with `trust_remote_code=False`. If you already cloned the [current source](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer), you can run `python -m pip install -e ".[hf]"` there. For the pinned release, use the following command.

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.5.0"
```

```python
import rai_superbpe
from transformers import AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.5.0"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
assert tok.is_fast and tok.vocab_size == 98_304
assert tok.encode(" Č") == [96106]
assert tok.encode("🙂") == [96516]
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text, return_offsets_mapping=True)
print([text[start:end] for start, end in row.offset_mapping])
# ['Și-a', ' luat', ' o carte', ' de la', ' bibliotecă', ' în ', '202', '6', '.']
```

The installed package includes all 15 SuperBPE configurations. To load the default offline, use `rai_superbpe.RAISuperBPETokenizerFast.from_rai()`.

### With Transformers alone

You can also load the fast adapter directly from this repository.

```sh
python -m pip install "transformers>=5.27.1,<6" "tokenizers==0.23.3" numpy jinja2
```

Review the [Python files at this revision](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0) before enabling custom code. The pinned revision keeps the implementation and both learned stages together.

```python
from transformers import AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.5.0"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)

text = "Și-a luat o carte de la bibliotecă în 2026."
assert tok.is_fast and tok.vocab_size == 98_304
assert tok.encode(" Č") == [96106]
assert tok.encode("🙂") == [96516]
row = tok(text, return_offsets_mapping=True)
assert text[slice(*row.token_to_chars(3))] == " de la"
ids = row.input_ids
assert ids == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
assert tok.decode(ids) == text

batch = tok(["Bună ziua!", text], padding=True, return_tensors="np")
assert batch.attention_mask.sum(axis=1).tolist() == [3, 9]
```

## Choosing a tokenizer for your model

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

Train the **1,792 new rows** in both the input embeddings and output head, or once in a tied table. Retokenize datasets and rebuild prompt caches. SuperBPE B Reuse can also change the IDs even when the sequence length stays fixed. [Compatibility and coverage](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/README.md)

</details>

The [named copy of the root](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0/variants/ro65-digits-hyphens-b-unicode-regional) uses `variants/ro65-digits-hyphens-b-unicode-regional`. The catalog ID for offline loading is `quota-both-B-unicode-regional`.

### Load another variant

SuperBPE A, SuperBPE B and SuperBPE C reserve 32,000, 16,000 and 8,000 entries respectively for the second stage. We trained each on two data mixtures, with either standard splitting or Romanian digit and hyphen rules. The [catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json) lists all 15 tokenizers and SHA-256 checksums. SuperBPE B Unicode + regional lives at the root. The [variant folders](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/main/variants) are self-contained.

```python
import rai_superbpe
from transformers import AutoTokenizer

tok_a = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="v1.5.0",
    subfolder="variants/ro65-digits-hyphens-a",
    trust_remote_code=False,
)
assert tok_a.engine.cutoff == 64_000
```

The folder names `ro65` and `ro70` describe the [base training mix](#training-data-and-attribution). The regional profile also uses a separate six-language Wikipedia sample.

| Romanian share of base characters | Splitting or profile | Folder under `variants/` |
| --- | --- | --- |
| 65% | Digits and hyphens | `ro65-digits-hyphens-a`, `ro65-digits-hyphens-b`, `ro65-digits-hyphens-c` |
| 65% | SuperBPE B byte coverage | `ro65-digits-hyphens-b-reuse`, `ro65-digits-hyphens-b-unicode` |
| 65% | SuperBPE B Unicode + regional | `ro65-digits-hyphens-b-unicode-regional` (also at the root) |
| 65% | Standard | `ro65-standard-a`, `ro65-standard-b`, `ro65-standard-c` |
| 70% | Digits and hyphens | `ro70-digits-hyphens-a`, `ro70-digits-hyphens-b`, `ro70-digits-hyphens-c` |
| 70% | Standard | `ro70-standard-a`, `ro70-standard-b`, `ro70-standard-c` |

### What each folder contains

- **Learned tokenizer data.** `stage1.json` holds byte-level BPE. `rules.tsv` adds the cross-word merges. Loading the first file alone gives 12 tokens for the example above and skips the three merges that bring the count to nine.
- **Vocabulary identity.** `manifest.json` records the fit and the optional coverage rules. `tokenizer_config.json` records file hashes and the adapter. IDs follow the learned merge order by default. `alignment.json` and `fit_to_aligned.json` support [explicit ID alignment](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/runtime.md#encoding-and-decoding) when training a new model.
- **Runtime.** `tokenization_rai_fast.py` provides lazy alignment, `tokenization_rai.py` implements the shared Transformers API, and `runtime.py` runs the two trained stages. `stream.py` supports incremental prompts. `rai_chat.py` and `chat_template.jinja` handle ChatML, reasoning and tool calls.

### Integration notes

By default, the tokenizer normalizes text to Unicode NFC and maps Romanian `ş/ţ` to `ș/ț`, including uppercase forms. Decoding returns the normalized text. It leaves missing diacritics unresolved. Plain text receives no automatic BOS or EOS. Set document boundaries explicitly for training. BOS, EOS and PAD use IDs 0, 1 and 2. Use `apply_chat_template()` to insert trusted chat controls.

We verified the fast and portable adapters against standalone token IDs and normalized text on 3,126 documents for each of the 15 configurations. The [Transformers guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/transformers.md) covers padding, offsets, tensors, Datasets, Trainer and generation. See the [serving guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/serving.md) for vLLM and SGLang.

### Preserve original spelling

Use `normalization="literal"` for historical spelling or decomposed Unicode. Both modes keep typed control markers in user content as plain text. Review the [pinned code](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0) before enabling it.

```python
from transformers import AutoTokenizer

raw = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer",
    revision="v1.5.0",
    trust_remote_code=True,
    normalization="literal",
)
source = "Şi Ţara"
assert raw.decode(raw.encode(source)) == source
```

`save_pretrained()` records the selected mode. Keep it consistent across training, evaluation and serving. Rebuild cached IDs when changing modes.

## What’s new since RAI BPE 96k

- **Romanian words and phrases.** [SuperBPE B Unicode + regional](#how-superbpe-works) can encode `Și-a` and `de la` in one token each. It also keeps [every three-digit string](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/numbers.md) from `000` to `999` intact. RAI BPE 96k uses three tokens for each of those numbers.
- **Fewer split characters.** On the [G2 corpus](#byte-fallback-on-the-shared-g2-corpus), the default split 344 characters across tokens, compared with 4,650 for RAI BPE 96k. Mean byte fallback fell from **0.2052% to 0.0220%**.
- **Control over spelling.** By default, the tokenizer composes accents and maps legacy `ş/ţ` to `ș/ț`, including uppercase forms. It leaves missing diacritics alone. [Literal mode](#preserve-original-spelling) preserves the original bytes.
- **CPU speed.** On the [same 90 documents](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/throughput.md), the optional Cython backend encoded at **13.12 MB/s** and decoded at **33.72 MB/s**. RAI BPE 96k reached 5.34 and 16.04 MB/s respectively.
- **Streaming prompts.** When we extended 512 cached prompts, [incremental updates](#cpu-speed-and-streaming) reused **99.86%** of existing IDs and ran **4.20× as fast** as encoding each prompt from scratch. Both methods returned identical IDs.
- **Training tools.** Train BPE and SuperBPE on the same text, [keep shared token IDs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/runtime.md#encoding-and-decoding) and [initialize phrase embeddings](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/runtime.md#initializing-a-new-model) from their component tokens.
- **[Ecosystem support](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#ecosystem-support).** The package supports Hugging Face Hub, Transformers, Datasets, PyTorch, NumPy, JAX, TensorFlow, MLX and ONNX Runtime. The [serving guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/serving.md#what-we-verified) covers vLLM and SGLang.

## Changelog

### What changed in v1.5.0

**SuperBPE B Unicode + regional keeps the same 98,304 IDs and default encoding as v1.4.0.** Existing models can upgrade without retokenizing their data.

- [Optional UTF-8 boundary repair](#recovering-characters-with-existing-ids) avoids some split characters without adding tokens. It is off by default. Enabling it can change ID sequences, so keep the setting consistent across training, inference and cached prompts.
- [New comparisons](#what-the-extra-vocabulary-buys) measure translation cost, vocabulary use, Unicode and regional coverage, and Romanian word boundaries. The [decoder study](#learning-merges-from-predictable-bytes) compares 19 settings across two seeds each. The alternative fits remain research checkpoints.
- The [Unicode explorer](#explore-the-bytes) shows how the tokenizer builds each piece from bytes. The [research suite](#tokenizer-research) lets you rerun measurements or regenerate figures from saved results.

### What changed in v1.4.0

**SuperBPE B Unicode + regional** became the [default tokenizer](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.4.0). It preserved the meanings of IDs 0–96,511 and added [1,280 Unicode and 512 regional merges](#how-the-98304-entries-were-built), bringing the vocabulary to **98,304 entries**.

- Compared with SuperBPE B Unicode, it saved **3,570 tokens** across 807 Romanian documents. The other 2,319 kept the same length. On [five regional languages](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/selection/README.md#translation-held-out-text-and-proxy-training) it saved **15.88%** overall.
- Mean [G2 byte fallback](#byte-fallback-on-the-shared-g2-corpus) fell from **0.0411% to 0.0220%**. The new rules encode `🙂` in one token instead of three.
- The release added [literal mode](#preserve-original-spelling) and a faster [CPU encoder](#cpu-speed-and-streaming). The optional Cython encoder ranked sixth of 59 on the 90-document test.

**Using an existing model?** Keep the tokenizer and ID layout it learned. [Choose a compatible version or migrate](#choosing-a-tokenizer-for-your-model).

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

**The default adds 2,304 rules to the second stage.** Two Unicode extensions help keep characters intact. We learned the final 512 merges separately from six Wikipedia editions. For example, `нд` now takes one token. The sentence above still takes nine. [How the 98,304 entries were built](#training-data-and-attribution)

Each block below represents one token. Dots mark spaces.

[![The example sentence splits into 15 tokens with released RAI BPE, 12 with the matching single-stage BPE and 9 with SuperBPE B Unicode + regional.](./assets/segmentation.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/figures/segmentation.svg)

<details>
<summary>📊 &nbsp;<strong>Why choose this vocabulary?</strong> &nbsp;<kbd>12 candidates tested</kbd></summary>

The [selection study](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/selection/README.md) compares 12 candidates with the previous default, released RAI BPE 96k and Neurograf 80k. The combined Unicode and regional extensions preserve existing ID meanings and reduce both token count and byte fallback.

| Tokenizer | Active IDs | Romanian tokens ↓ | G2 fallback ↓ | Overhead without diacritics ↓ |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode · v1.3.0 | 96,512 | 2,240,189 | 0.04108% | +0.986% |
| SuperBPE B balanced refit | 96,512 | 2,238,571 | 0.04107% | **+0.869%** |
| SuperBPE B Unicode +1,792 | 98,304 | 2,239,829 | **0.02128%** | +0.986% |
| **SuperBPE B Unicode + regional** · default | 98,304 | 2,236,619 | 0.02198% | +1.006% |
| SuperBPE B balanced + extensions | 98,304 | **2,235,001** | 0.02197% | +0.889% |

The [Unicode-only extension](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/unicode-upgrade.md) had slightly lower byte fallback. The balanced refit with both extensions saved another 1,618 Romanian tokens over the new default, but changed existing ID meanings and lengthened some documents. G2 informed these choices. See the [recipe and limitations](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/selection.md).

[![Public savings, G2 fallback and the emoji substitution test](./assets/selection-coverage.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/selection/README.md)

On [Romanian FLORES-200 and WMT16](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/selection/README.md#translation-held-out-text-and-proxy-training), SuperBPE B Unicode + regional saved 11 and 4 tokens respectively compared with SuperBPE B Unicode. SuperBPE B balanced + extensions used 96 and 21 more. The [broader emoji check](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/unicode-upgrade.md) also exposed gaps that the synthetic substitutions missed.

</details>

## Romanian documents

<!-- benchmark-candidates -->
<!-- /benchmark-candidates -->

**SuperBPE takes the first 15 places** on 3,126 Romanian Wikipedia articles, books and legal documents. SuperBPE A leads with **15.73% fewer tokens** than the released RAI BPE 96k.

SuperBPE B Unicode + regional came second, just **1,352 tokens** behind SuperBPE A (0.06%). The [paired interval](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#paired-savings-for-the-default-tokenizer) includes a tie. The default kept all 1,000 three-digit strings intact, compared with 798 for SuperBPE A.

SuperBPE B Unicode + regional saved **415,897 tokens** across Wikipedia, books and legislation. With this mix, 256 tokens hold about **183 words** with the default and **155** with released RAI BPE. That gives the same window room for roughly **18.6% more text**. [How we estimate capacity](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#matched-romanian-evaluation)

Compared with RAI BPE, the default shortened **3,056 of 3,126 documents**, tied on 36 and lengthened 34. Against a single-stage BPE with the same base training mix and digit and hyphen rules, it saved **11.64%** overall. That comparison includes the larger vocabulary and the separate Wikipedia fit. [Paired results by tokenizer](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/comparison.md#paired-savings-for-the-default-tokenizer)

[![Romanian token counts on 3,126 documents. SuperBPE A leads with 2,235,267 tokens and SuperBPE B Unicode + regional uses 2,236,619.](./assets/romanian-leaderboard.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/figures/public.svg)

[Full leaderboard](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#romanian-leaderboard) · [Benchmark and test index](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/benchmark-index.md)

## Byte fallback on the shared G2 corpus

**SuperBPE B Unicode + regional used 16.15% fewer tokens** than released RAI BPE 96k and shortened **3,736 of 3,806 documents**. It averaged **5.152 characters per token** and **1.266 tokens per word**. The [G2 bake-off](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g2-bakeoff/README.md) weights five domains equally for these rates. Three overlap the Romanian leaderboard.

We scored [57 candidates](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g2-bakeoff/table.md). The three marked **local** were measured alongside the 54 ready entries in the original registry. [PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) now includes all three. The [archived replay](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g2-bakeoff/README.md#registered-replay) verified 56 entries before SuperBPE B Unicode + regional joined the registry proposed in that PR.

[![Characters per token and tokens per word with 95% intervals for selected G2 candidates](./assets/g2-rates.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g2-bakeoff/README.md#compression-and-paired-changes)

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

[![Paired G2 document counts against the new default and changes in spelling](./assets/g2-paired.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/comparisons.md#shared-g2-corpus)

[![G2 byte fallback by domain with paired measurements for the three extensions, SuperBPE B and RAI BPE](./assets/byte-coverage.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/g2.md)

The new default cut the pooled count by **15.88%** on German, Hungarian, Ukrainian, Serbian and Bulgarian relative to SuperBPE B Unicode. The [full FLORES comparison](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/domains.md) covers 409,836 sentences in 204 language and script subsets.

On 2,250 held-out web, English, code and mathematics documents, the share of partial tokens fell from **0.3684% to 0.1752%**. On Romanian FLORES-200, the default had no partial tokens.

<details>
<summary>🌍 &nbsp;<strong>Compare web text, English, code and math across tokenizers</strong> &nbsp;<kbd>29 tokenizers · 204 FLORES subsets</kbd></summary>

Across those 2,250 documents, SuperBPE B Unicode + regional used **1,571,683 tokens**. SuperBPE A trained on 65% Romanian with digit and hyphen splitting led at 1,561,423. Romanian web text accounts for 63.1% of the input bytes.

[![Compression and fallback across 29 tokenizers on four held-out domains](./assets/compare-domains.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/domains.md)

**Why 0.187% here and 0.1752% above?** The RAI study checks actual UTF-8 boundaries. Across tokenizers we flag IDs that decode to a replacement character (`�`) in isolation. That also counts intact replacement characters in the input.

Among 16 tokenizers, SuperBPE B Unicode + regional used the fewest tokens for Romanian and English. Across all 204 subsets it used **42,164,138**, down from 44,464,927 with SuperBPE B Unicode. Gemma 4 31B IT led at 20,639,725. The default still split many characters outside Latin scripts.

[![Compression and fallback for 16 tokenizers grouped by writing system](./assets/compare-domains-languages.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/domains.md#flores-200-across-204-language-and-script-subsets)

[Full tables and decoding checks](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/domains.md) · [Per-subset results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/domains.csv)

</details>

## Informal Romanian and spelling

**Does shorter wording cost fewer tokens?** In a question about a ticket for Mara, replacing `pentru` with `pt` left the prompt at 11 tokens. In a legal question, shortening `articolul 3 alineatul (2) litera b)` to `art. 3 alin. (2) lit. b)` took the prompt from 17 to 21 tokens with SuperBPE B Unicode + regional.

Across **450 synthetic rewrites intended to preserve the answer**, the default saved **12.33%** against RAI BPE 96k on standard wording and **11.12%** on variants. Across both, it used **11.72% fewer tokens** (95% interval 10.27–13.16%).

| Tokenizer | Standard wording | Variant wording | Change in tokens | Change in tokens per word |
|---|---:|---:|---:|---:|
| **SuperBPE B Unicode + regional** | 5,740 | 5,873 | +2.32% | +6.04% |
| SuperBPE B Unicode | 5,740 | 5,893 | +2.67% | +6.41% |
| RAI BPE 96k | 6,547 | 6,608 | +0.93% | +4.61% |

**How much did individual prompts change?** After shorter prompts offset longer ones, the average increase was 0.296 tokens for SuperBPE B Unicode + regional and 0.136 for RAI BPE 96k. Counting changes in either direction, the averages were **0.749 and 0.824**. The paired 95% interval for the difference in absolute change includes zero.

[![Paired estimates of net and absolute change for 450 rewrites](./assets/rewrite-sensitivity.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/README.md)

The chart shows paired 95% intervals from resampling 90 template families. Across 42 comparisons, neither difference with RAI BPE 96k passed the adjusted 5% threshold. [Sensitivity analysis](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/README.md) · [24-tokenizer panel](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/tables.md) · [Answer accuracy](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/downstream.md)

**Across 68 tokenizers**, SuperBPE B Unicode + regional had the smallest observed absolute change. Relative to its shorter starting prompts, the same movement was **5.87%**, ranking 23rd. It also ranked first by absolute change when we excluded the 45 legacy spelling controls.

<details>
<summary>🏆 &nbsp;<strong>Compare rewrite sensitivity and compression</strong> &nbsp;<kbd>68 tokenizers · 450 pairs</kbd></summary>

[![Selected tokenizers ranked by absolute change on all 450 pairs and compared on the remaining 405](./assets/compare-rewrites.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rewrites.md)

[All 68 rows and paired intervals](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rewrites.md) · [Without legacy spelling](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rewrites.md#405-pairs-without-legacy-spelling)

</details>

<details>
<summary>💬 &nbsp;<strong>Explore wording, merge survival and byte fallback</strong> &nbsp;<kbd>14 topics</kbd></summary>

The [657 pairs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/data/romanian_pairs/README.md) include [26 published examples](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4) and 631 synthetic pairs awaiting independent review. The examples cover chat, regional forms, punctuation, prices, dates, mixed Romanian and code, and simulated OCR errors. We scored the 100 contrasts where the answer changes separately and excluded 81 ambiguous or collapsed pairs from answer scoring.

All **45 cedilla pairs** produced identical IDs under Romanian normalization. Literal mode preserved the source spelling and used 1,048 tokens for the legacy forms versus 699 for the modern forms.

[![Token overhead by topic for SuperBPE B Unicode + regional on 450 Romanian rewrites](./assets/romanian-pairs.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/romanian-pairs/README.md)

The first stage added 17 tokens across the rewrites. The second stage made 136 fewer learned merges. The new Unicode rules saved 20 tokens on 15 variants containing emoji, leaving a net increase of 133. None of the 512 regional merges fired on these pairs. **96.4% of merges on unchanged text survived.** [Merge survival and cache reuse](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/merges.md) · [Controlled edits](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/noise.md)

[![Total tokens versus mean absolute change across the 68-tokenizer panel](./assets/compare-rewrites-frontier.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rewrites.md)

[![SuperBPE B Unicode + regional savings against Romanian and international tokenizers](./assets/romanian-savings.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/romanian-pairs/tables.md)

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

[![Net change in token count as the share of edited positions increases](./assets/compare-noise-curves.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/noise.md)

Net growth compares all edited passages with 25 copies of the clean set. The area measure counts only increases, weighting them by the distance between edit levels. The edits are controlled stress tests. Their frequency in everyday writing is unknown.

[![Mean increase by edit type and total tokens across all 25 edited versions](./assets/compare-noise.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/noise.md#degradation-across-the-dose-range)

[![How often Latin substitutions and emoji split into partial UTF-8 tokens](./assets/compare-noise-fallback.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/noise.md)

[All 29 tokenizers and paired intervals](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/noise.md) · [RAI study](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/noise.md)

</details>

<details>
<summary>🔢 &nbsp;<strong>Compare stripped Romanian prompts and three-digit numbers</strong> &nbsp;<kbd>68 tokenizers</kbd></summary>

Removing diacritics from the 108 RAI prompts raised the SuperBPE B Unicode + regional total from 3,340 to 3,398 tokens. It tied for fourth by stripped length and ranked 27th by mean absolute change. Removing a diacritic can change a word’s meaning.

[![Token totals before and after stripping Romanian diacritics from RAI108](./assets/compare-rai108.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rai108.md)

**16 of 68 tokenizers** kept every string from `000` through `999` in one token, including SuperBPE B Unicode + regional. Released RAI BPE 96k split each into three. This test measures grouping. Arithmetic accuracy requires a model evaluation.

[![One-token coverage and total token count across 1,000 three-digit strings](./assets/compare-numbers.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/numbers.md)

[All RAI108 results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/rai108.md) · [All three-digit results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/numbers.md)

</details>

## Romanian and English on the same content

On **2,009 FLORES-200 translation pairs**, SuperBPE B Unicode + regional used **47,965 Romanian tokens** and **45,994 English tokens**. On **1,999 WMT16 news pairs** it used **43,934 and 44,976** respectively. Romanian took 4.29% more tokens on FLORES and 2.32% fewer on WMT16.

Compared with the single-stage 96k BPE trained on the same base mix, the default saved **18.73%** on Romanian FLORES text and **18.72%** on WMT16 news.

[![Characters per token and tokens per word on both sides of FLORES-200 and WMT16](./assets/translation-rates.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#flores-200-compression-and-fertility)

On Romanian FLORES text, SuperBPE B Unicode + regional averaged **6.038 characters per token** and **1.033 tokens per word**. On English translations, it averaged **5.591** and **1.073**. A sentence can take more tokens in Romanian even with fewer tokens per word because translations vary in length. [All 68 on FLORES-200](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#flores-200-compression-and-fertility) · [All 68 on WMT16](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#wmt16-news-compression-and-fertility)

[![Mean Romanian and English tokens per sentence on FLORES-200, with a separate spacing test on Romanian documents.](./assets/flores-ro-en.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/figures/parallel.svg)

[![SuperBPE B Unicode + regional compared with other tokenizers on FLORES-200 and WMT16.](./assets/paired-savings.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/figures/paired-savings.svg)

**Tie** means equal token totals. On [WMT16](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md#wmt16-news), SuperBPE B, SuperBPE B Reuse and SuperBPE B Unicode each used **43,938 Romanian tokens** and **44,980 English tokens**. The new default saved four tokens in each language. On FLORES-200 it saved 11 Romanian and four English tokens over SuperBPE B Unicode.

[![Romanian and English token lengths as the vocabulary grows, with the three SuperBPE allocations compared at equal sizes.](./assets/vocabulary.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/figures/vocabulary.svg)

## FLORES+ bake-off

The [shared bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/5) uses **1,012 devtest pairs** included in the 2,009 above. We reproduced all **55 published results**, then added three local profiles. The new default ranked **5th of 58** by combined token count, eighth in Romanian and seventh in English.

[![Romanian and English token totals and combined ranks on FLORES+](./assets/flores-plus.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/flores-plus/extended.md)

SuperBPE B Unicode + regional used **24,568 Romanian tokens** and **23,565 English tokens**. The Romanian translations had 7.27% more words. They took **4.26% more tokens overall** yet **2.81% fewer tokens per word**. Compared with SuperBPE B Unicode, the default saved nine tokens across both languages.

<details>
<summary>🔎 &nbsp;<strong>See how word counts affect the Romanian–English gap</strong> &nbsp;<kbd>281 articles</kbd></summary>

[![Total token gap and overhead per word for the original 55-tokenizer study](./assets/flores-overhead.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/flores-plus/frozen.md)

Across 281 articles the 55 tokenizers differed in overhead per word (Friedman χ²(54) = 12,748.58, Kendall’s W = 0.840). Of 1,485 pairwise Wilcoxon comparisons for this measure, 1,336 remained significant after Bonferroni correction across six measures. The extended analysis has its own correction. EuroLLM-9B used a local tokenizer whose counts match the published row. [Statistical results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/flores-plus/README.md) · [Methods and reproducibility](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/flores-plus.md)

</details>

## Compression and model quality

SuperBPE A led the [compression leaderboard](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#romanian-leaderboard). **SuperBPE C achieved the lowest prediction loss** in our short training runs. With 65% Romanian and standard splitting, it averaged **2.7518 bits per byte** across two seeds. Lower loss means better prediction.

In the [new two-seed runs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/default/proxy.json), SuperBPE B Unicode + regional averaged **2.7916 bits per byte** with random embeddings and **2.7731** when initialized from component tokens. The matching RAI BPE 96k control scored **2.7562**. A lower score means better prediction. These short runs test early learning.

Across the original 16 distinct tokenizers with random embeddings, higher compression correlated with **higher early loss** (Spearman ρ = +0.837, permutation p = 0.000344). Each model saw the same text for 256 steps. Shorter sequences meant fewer prediction targets. Two seeds and a short run give limited evidence about a fully trained model. [Matched evaluation windows and statistical tests](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#compression-and-model-loss)

[![Compression against early loss for four BPE and twelve SuperBPE fits](./assets/compression-loss.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#compression-and-model-loss)

<details>
<summary>📈 &nbsp;<strong>Compare model loss across two seeds</strong> &nbsp;<kbd>28 configurations</kbd></summary>

Each row uses the same 4,096 training windows. The dots show the two seeds. Nine SuperBPE tokenizers also ran with embeddings composed from their component tokens. The [full table](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/experiments.md#language-model-screen) reports differences against the RAI BPE control from each study.

[![Held-out loss across four BPE and 15 SuperBPE tokenizers with nine extra embedding experiments](./assets/quality.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/experiments.md#language-model-screen)

[All scores](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/experiments.md#language-model-screen) · [Repeat runs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/benchmarks.md#repeating-the-training-runs) · [Training setup](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/benchmarks.md#equal-byte-language-model-proxy) · [Data overlap](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training-data.md#what-trained-the-small-language-models)

</details>

## Rai-150M architecture trained from scratch

We trained [eight decoders](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/scratch.md) from identical starting weights within each seed, all with room for 98,304 entries. After 256 updates, RAI BPE 96k had the lowest mean loss at **2.68678 bits per byte**. SuperBPE B Unicode + regional led the SuperBPE group at **2.77508**, ahead of the balanced refit (2.78412) and SuperBPE B Unicode (2.78437). Only **38 of the 1,792 new IDs** appeared in training. All eight scored **0/1,152** on short answers, so this test cannot distinguish answer quality.

[![Early loss on original and stripped text across four tokenizers](./assets/selection-scratch.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/scratch.md)

## Rai-150M after vocabulary transfer

**This transfer study used the previous 96,512-entry SuperBPE B Unicode tokenizer.** We started with the same pretrained Rai-150M, kept its RAI BPE tokenizer for one run and transferred its embeddings to SuperBPE B Unicode for another. Both saw the same text for 240 updates per seed. On 1,152 short questions, SuperBPE B Unicode used **7.66% fewer input tokens**. The transferred model answered fewer questions correctly in both runs.

[![Prompt length and answer accuracy for released and adapted Rai-150M models](./assets/g4-answers.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g4/README.md)

On the [450 rewrites](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/downstream.md), the SuperBPE B Unicode models started with lower accuracy. Their accuracy drops were 1.56 and 1.11 percentage points smaller than those of the matched RAI BPE 96k models. Both intervals include zero, so the results leave open which model handles rewrites better.

| Training vocabulary | Accepted · seed 12 | Accepted · seed 42 | Input tokens per accepted answer · 12 / 42 |
|---|---:|---:|---:|
| RAI BPE 96k | 516 / 1,152 | 473 / 1,152 | 194.9 / 212.6 |
| SuperBPE B Unicode | 320 / 1,152 | 319 / 1,152 | 290.2 / 291.1 |
| SuperBPE B Domain +7 | 305 / 1,152 | 309 / 1,152 | 304.5 / 300.6 |

The checkpoint had already learned RAI BPE. A short transfer cannot tell us how a model pretrained from scratch with SuperBPE B Unicode would perform. **Keep the tokenizer your model trained with** unless you can train and evaluate the replacement.

On the ten reviewed [G4 grammar pairs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/g4/README.md#g4-minimal-pairs), the SuperBPE B Unicode models preferred the correct sentence 10 times with diacritics and 8 or 7 times without them, by summed log probability. All models failed even the shortest room-number retrieval control. We cannot infer an effective context length from that task. [Scoring and limitations](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/g4.md)

### Should we add technical terms?

Seven maintenance terms shortened technical examples but raised prediction loss on the 12 target sentences in both seeds. Mean bits per byte rose from **1.2092 to 1.4059** with RAI BPE and **1.4376 to 1.6983** with SuperBPE B Unicode. Lower is better. **SuperBPE B Domain remains experimental** and is separate from the 15 published configurations.

[![Technical and general loss with seven additional terms](./assets/domain-bpb.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/domain.md)

We also measured compression with 256 to 4,096 extra entries. At 4,096, savings reached **21.33%** on the targeted sentences, **0.65%** on other technical sentences and **under 0.4%** on Romanian web text, English, code and math. These larger vocabularies have no model-quality scores. [Savings by vocabulary size](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/domain/savings.svg) · [Training and all results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/domain.md)

<details>
<summary>🛠️ &nbsp;<strong>Compare technical Romanian across tokenizers</strong> &nbsp;<kbd>68 tokenizers · 40 sentences</kbd></summary>

The 12 original sentences, 14 new contexts for the same terms and 14 sentences about other technical topics took **474 tokens with SuperBPE B Unicode + regional and SuperBPE B Unicode**, **490 with Neurograf 80k** and **506 with released RAI BPE 96k**. SuperBPE B trained on 70% Romanian with digit and hyphen splitting led at 465. The targeted vocabulary extensions are shown separately.

[![Token counts in three groups of Romanian technical sentences](./assets/compare-technical.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/technical.md)

[Full ranking and vocabulary controls](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/technical.md)

</details>

## How much space does SuperBPE save on long prompts?

We took four lengths of text from each of 72 Romanian documents. At the longest setting, **SuperBPE B Unicode + regional used 15.13% fewer tokens** than released RAI BPE (242,465 versus 285,693). [Measurements at each length](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

[![Prompt savings by document and domain at four prompt lengths](./assets/prompt-savings.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#how-much-space-would-the-same-prompts-need)

<details>
<summary>📏 &nbsp;<strong>Compare the same prompts across tokenizers</strong> &nbsp;<kbd>29 tokenizers · 4 lengths</kbd></summary>

At the longest setting, all 72 prompts fit within 4,096 tokens with SuperBPE B Unicode + regional. With Neurograf 80k, 53 fit. These counts leave no space reserved for an answer. One tokenizer, Salamandra 2B, dropped a leading space on some prompts. The full report also gives means on the subset everyone reproduced exactly.

[![Mean lengths at four prompt sizes and SuperBPE B Unicode + regional savings relative to each tokenizer](./assets/compare-context.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/context.md)

[All four lengths and paired intervals](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/context.md#four-views-of-each-document)

</details>

## Rai-150M generation

How much does seeing earlier text help the released model predict the next passage? For this test we kept **Rai-150M-Base and its RAI BPE 96k tokenizer** fixed and varied the amount of visible context. The [vocabulary transfer experiment](#rai-150m-after-vocabulary-transfer) above tests different tokenizers on short questions.

We scored the same 64-token continuation at each prompt length and generated 288 greedy continuations. More context improved next-token prediction. Repetition fell on average, but the interval for that change includes zero.

| Prompt tokens | BPB ↓ | Top-1 ↑ | Overlap ↑ | Repetition ↓ |
| --- | ---: | ---: | ---: | ---: |
| 256 | 1.1263 | 39.47% | 3.63% | 50.91% |
| 1,024 | 1.0255 | 43.58% | 5.81% | 47.67% |
| 2,048 | 1.0090 | 44.16% | 5.56% | 49.57% |
| 3,968 | 0.9944 | 45.23% | 6.43% | 46.92% |

BPB means bits per UTF-8 byte. Top-1 measures correct next-token predictions given the true prefix. Overlap and repetition measure four-token sequences in the model’s own output. Overlap compares against one reference continuation.

[![Paired prediction and generation results for three longer prompts compared with 256 tokens](./assets/rai-context.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#rai-150m-at-four-prompt-lengths)

The only exact match at the longer settings was a legal passage already visible in the prompt. After removing it at every length, the loss improvement from 256 to 3,968 tokens was **0.113 bits per byte** (95% interval **0.069 to 0.171**). [Per-domain scores, uncertainty and methods](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#rai-150m-at-four-prompt-lengths)

## CPU speed and streaming

On the same 90 Romanian documents, SuperBPE B Unicode + regional encoded at **13.12 MB/s** and decoded at **33.72 MB/s** using the optional Cython extension. SuperBPE B Unicode reached 11.55 and 27.73 MB/s. These six-worker measurements reflect concurrent CPU load. [Reproduction method](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/evaluation.md)

[![Four SuperBPE B profiles on the same eight-domain batch, with and without normalization and offsets](./assets/runtime.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/default/runtime.json)

<details>
<summary>⚡ &nbsp;<strong>Compare CPU encoding and decoding speeds</strong> &nbsp;<kbd>59 tokenizers · 90 documents</kbd></summary>

The default ranked sixth for encoding and eighth for decoding. A [separate comparison with the previous Cython and Rust builds](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/encoding-optimization.md) measured the 96,512-entry SuperBPE B Unicode tokenizer.

[![Matched CPU throughput in MB per second for encoding and decoding](./assets/compare-throughput.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/throughput.md)

[Timing table and reconstruction checks](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/throughput.md)

</details>

Adding text can change the last tokens of a prompt. The [streaming API](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/runtime.md#exact-appends) tells you how many old IDs to keep and which IDs to append. Adding 80 characters to each of 512 prompts of 4,096 characters reused **99.86%** of existing IDs with SuperBPE B Unicode + regional. Median time fell from **80.3 ms to 19.1 ms** per batch, a **4.20× speedup**. Every result matched a fresh encoding. [Timings for all four profiles](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/default/streaming.json)

<details>
<summary>↪️ &nbsp;<strong>Compare prefix reuse after appends and rewrites</strong> &nbsp;<kbd>29 tokenizers</kbd></summary>

Appending text can force a tokenizer to replace earlier IDs. On **2,500 shorter appends**, SuperBPE B Unicode + regional replaced at least one ID more often than RAI BPE 96k (21.84% versus 19.16%). Yet the model would have to process fewer new IDs after reuse, **9.37 versus 10.86 per append**. These measurements count tokens. Only the RAI streaming experiment above measured elapsed time.

For unfinished prompts, [deferring the final ID](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/selection.md#deferred-prefill) reduced cache rollbacks from **546 to 128**. Total processed IDs fell from 68,887 to 68,341, while the work left at the final update rose from 23,430 to 25,384 IDs. Tokenization stayed identical.

![Deferred prefill at word boundaries and inside words](./assets/selection-prefill.png)

[![Rollback frequency and IDs to process after reusing the matching prefix](./assets/compare-context-cache.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/context.md#prefix-reuse-on-public-text)

[Append results and word boundaries on 450 rewrites](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/leaderboards/context.md#replacing-completed-prompts)

</details>

## Experimental branches

**SuperBPE+ X** uses Romanian normalization and the previous 96,512-entry SuperBPE B Unicode vocabulary. Each position carries three more fields for the ending, the capitalization and spacing pattern, and punctuation. [SuperBPE+ X learned](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) used **9.03% fewer positions** than SuperBPE B Unicode on 3,126 Romanian documents. SuperBPE+ X needs extra embeddings, prediction heads and serving support. The [experimental branch](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus) has 24 checkpoints based on SuperBPE B Unicode. Keep the [96k runtime and weights](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/bee8fbe9ea669d5565f4d86867dffacbac5e0d9c) together for older models.

The [native Rust branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native) supports SuperBPE B Unicode, SuperBPE B Reuse and all 12 original SuperBPE fits through a custom Tokenizers build. The standard Hub tokenizer above works with the stock wheel.

## Training data and attribution

We trained both stages of the original 96,000-entry SuperBPE B tokenizer on **515,238 documents** (1,998,021,121 characters). The **65% Romanian base** label refers to the share of characters from Romanian FineWeb-2 and HPLT. English FineWeb-Edu supplied **20%**, CodeParrot-clean **10%** and FineMath **5%**.

![Base training mixes by character count, excluding the separate Wikipedia sample](./assets/training-mix.png)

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

**The final 512 merges account for 0.52% of the vocabulary.** Only these merges used a separate training sample. We fitted them on excerpts from [325 Wikipedia articles](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training-data.md#regional-pair-training) in Romanian, German, Hungarian, Ukrainian, Bulgarian and Serbian. We sampled about 500,000 UTF-8 bytes per language and required each pair to appear in at least three articles in one language.

We ranked pairs within each language by the number of articles containing them, then by frequency. Each language took a turn contributing a new pair. [ByteSpan](https://arxiv.org/pdf/2506.18639#page=7) describes a similar rotation across languages. Our [regional fit](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/regional.md#how-the-six-languages-share-the-vocabulary) used pairs of existing SuperBPE B Unicode tokens.

The tokenizer still encodes text in **two stages**. After BPE produces the initial tokens, one ranked table applies all 18,304 second-stage rules, including the Unicode and regional additions. IDs 0–96,511 keep their earlier meanings, although a new merge can shorten the sequence.

The excerpts come from [Wikimedia’s November 2023 snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa). See the [source terms and overlap checks](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/regional.md#data-licensing-and-exclusions).

[Rebuild the default](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training.md#rebuild-the-default-tokenizer) · [Dataset versions and filtering](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training-data.md) · [Training recipe](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training.md) · [Reproduce the results](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer#reproduce-the-results)

## Tokenizer research

**SuperBPE B Unicode + regional remains the default.** We tested whether ideas from [TOFU](https://arxiv.org/abs/2612.35311) and [ByteSpan](https://arxiv.org/abs/2506.18639) could improve Unicode coverage, spelling robustness and decoder loss. The [research guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/research.md) separates changes to the encoder from changes that require training new vocabulary rows.

### Recovering characters with existing IDs

A space before `⁄` can leave a fraction slash split across two tokens. With the optional repair pass, the same two positions hold a space and a complete slash. **550 rules** do this without adding IDs. On the shared G2 corpus, partial tokens fell from 779 to 675. The rate averaged across five domains fell from **0.02198% to 0.01883%**. All 438,286 inputs in the [repair study](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/repair/README.md) kept their lengths and decoded bytes.

[![Partial tokens before and after repair across six 98,304-ID checkpoints](./assets/research-repair.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/interactions/README.md)

With v1.5.0 or later, pass `repair_boundaries=True` to `rai_superbpe.load()` or `RAISuperBPETokenizerFast.from_rai()`. The Hub root uses ordinary encoding. Saving a repaired tokenizer preserves the setting. Use the same mode for training, inference and prefix caches. See [runtime and Transformers support](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/repair.md) and the [frozen decoder check](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/interactions/README.md#turning-on-repair-after-training).

### What the extra vocabulary buys

| Experiment | Observation | Implication |
|---|---|---|
| [Translation cost](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/premiums/README.md) | Romanian used 18.82% more UTF-8 bytes and 4.29% more tokens than English on 2,009 aligned sentences. | Romanian used 12.23% fewer tokens per byte. Hungarian used 2.17 times the English rate. |
| [Vocabulary exposure](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/utilization/summary.md) | On public Romanian, SuperBPE B Unicode + regional used 62,586 distinct IDs and released RAI BPE 96k used 58,743. | In a short decoder run, 44.61% versus 33.51% of evaluation targets had fewer than ten training lookups. |
| [Unicode allocation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/optimized-unicode/README.md) | Ranking 1,280 slots by training evidence raised active new IDs from 476 to 664. | Held-out partial tokens rose from 2,753 to 3,918, mostly in maths. [Targeting 80 emoji](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/repair-probe/README.md) helped only on that alphabet. |
| [Regional allocation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/adaptive-regional/README.md) | A minimum per language plus a shared pool saved 3.53% across five regional FLORES translations. | Adding a cross-language reward saved 3.47% there and performed best across all 204 subsets, but German and Hungarian got longer. |
| [Romanian word boundaries](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/morphology/README.md) | On 256 synthetic forms, SuperBPE B Unicode + regional scored 26.62% F1 and RAI BPE 96k scored 26.01%. | The order reversed on the [separate clitic sample](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/morphology.md). The synthetic panel awaits human review. |

### Learning merges from predictable bytes

A four-gram byte model scored training text for [five matched fits](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/bytespan/README.md). Each kept 80,000 initial IDs and learned 16,000 merges. **SuperBPE B Frequency** used the fewest tokens on clean Romanian. **SuperBPE B Combined** cost 0.112% more there but saved 0.317% on web text after a letter swap and diacritic removal. The byte model runs only during fitting.

[![Token cost on clean Romanian and edited web text](./assets/research-comparison.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/bytespan/README.md)

The [joint study](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/interactions/README.md) compares **19 tokenizer settings and 38 decoder runs**. It uses separate controls for the 98,304-ID extensions and the 96,000-ID fits.

**At 98,304 IDs**, the training-ranked Unicode fit with the published regional ranking lowered mean loss from 2.78582 to 2.77982 bits per byte. Adding repair to that fit changed two training IDs in one window and raised mean loss to 2.79279. On the released vocabulary, repair changed no IDs in these training or evaluation windows.

**At 96,000 IDs**, SuperBPE B Surprisal had the lowest mean loss among the five refits (2.78848), but beat SuperBPE B Frequency on only one seed. SuperBPE B Entropy and SuperBPE B Seeded beat frequency on both. RAI BPE 96k still had the lowest mean loss in the group (2.75373). Two seeds give limited evidence about repeatability.

[![Paired differences in decoder bits per byte at each vocabulary size](./assets/research-loss.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/interactions/README.md#equal-byte-decoder-training)

### Explore the bytes

Download [the offline Unicode explorer](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/unicode-explorer/index.html) and open it locally. Inspect 951 characters, compare six RAI configurations, and step through a merge tree. Neurograf 80k and Qwen 3 8B have saved character comparisons. The [explorer guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/unicode-explorer.md) explains the difference between a complete character and a single token.

[![Unicode coverage by script and tokenizer](./assets/research-coverage.png)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/unicode-explorer.md)

[All experiments and inputs](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/benchmark-index.md) · [Run the research suite](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/research.md#reproduce-the-studies) · [All 68 morphology comparisons](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/morphology/README.md)

## Credits and references

RAI SuperBPE builds on the [RAI training pipeline](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab). We used [Raul Nastasie’s G2 bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff) for the shared Romanian corpus, word counts and byte fallback test.

The [base training mix](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training-data.md#source-datasets) draws on [FineWeb-2](https://arxiv.org/abs/2506.20920), [HPLT 2.0](https://arxiv.org/abs/2503.10267), [FineWeb-Edu](https://arxiv.org/abs/2406.17557), [CodeParrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) and [FineMath](https://arxiv.org/abs/2502.02737). [Wikimedia contributors](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) supplied the articles for the separate [regional fit](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/training-data.md#regional-pair-training).

| Topic | Reading | Related results |
|---|---|---|
| Vocabulary learning | [BPE · Gage (1994)](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm), [subword units · Sennrich et al. (2016)](https://aclanthology.org/P16-1162/) and [SuperBPE · Liu et al. (2025)](https://arxiv.org/abs/2503.13423) | [How phrase vocabulary size affects compression](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/vocabulary.md) |
| Regional vocabulary | [ByteSpan · Goriely et al. (2025)](https://arxiv.org/abs/2506.18639), [VoCap · Zheng et al. (2021)](https://aclanthology.org/2021.emnlp-main.257/) and [vocabulary overlap · Limisiewicz et al. (2023)](https://aclanthology.org/2023.findings-acl.350/) | [Six languages versus Romanian alone at the same budget](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/regional.md#what-changed) |
| Vocabulary extension | [Continued BPE · Purason et al. (2026)](https://aclanthology.org/2026.findings-eacl.341/) | [How RAI selects new pairs on a frozen vocabulary](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/regional.md#how-the-six-languages-share-the-vocabulary) |
| Streaming | [Formalizing BPE Tokenization · Berglund and van der Merwe (2023)](https://arxiv.org/abs/2309.08715) | [How much of a prompt can be reused](#cpu-speed-and-streaming) |
| Romanian text | [Neurograf v1 · Rotaru (2026)](https://arxiv.org/abs/2610.13134), [Unicode normalization](https://www.unicode.org/reports/tr15/) and [Romanian cedillas · Unicode §7.1](https://unicode.org/versions/Unicode17.0.0/core-spec/chapter-7/#G25377) | [Compression and UTF-8 character splits](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/coverage/g2.md) |
| Byte coverage | [TOFU · Liang et al. (2026, preprint)](https://arxiv.org/abs/2612.35311) and [Unicode Emoji 16.0](https://unicode.org/Public/emoji/16.0/emoji-test.txt) | [Partial tokens across domains and emoji tests](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/unicode-upgrade.md#what-changed) |
| Spelling | [Tokenization efficiency across Arabic dialects · Alostad and Almutairi (2026)](https://doi.org/10.3390/bdcc10100356) | [Overhead from missing diacritics and legacy cedillas](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/comparisons.md#spelling) |
| Translations | [Tokenization across languages · Petrov et al. (2023)](https://arxiv.org/abs/2305.15425), [FLORES-200](https://arxiv.org/abs/2207.04672) and [WMT16](https://aclanthology.org/W16-2301/) | [Romanian and English token counts on matched sentences](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/parallel/README.md) |
| Paired comparisons | [Koehn (2004)](https://aclanthology.org/W04-3250/) and [Demšar (2006)](https://www.jmlr.org/papers/v7/demsar06a.html) | [Bootstrap intervals, signed ranks and effect sizes](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#paired-tests) |
| Wording sensitivity | [Language variation · Wegmann et al. (2025)](https://aclanthology.org/2025.findings-acl.572/), [Holm (1979)](https://www.jstor.org/stable/4615733) and [Lakens (2017)](https://doi.org/10.1177/1948550617697177) | [Multiple comparisons, equivalence and variation across templates](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/sensitivity/README.md#statistical-methods) |
| Vocabulary transfer | [Fast Vocabulary Transfer · Gee et al. (2022)](https://aclanthology.org/2022.emnlp-industry.41/) | [Reusing Rai-150M embeddings](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/domain.md#paired-design) and [testing grammar after transfer](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/g4.md) |
| Model quality | [Tokenization Is More Than Compression · Schmidt et al. (2024)](https://aclanthology.org/2024.emnlp-main.40/) | [Compression and prediction loss](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#compression-and-model-loss) and [Rai-150M at four prompt lengths](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/efficiency/README.md#rai-150m-at-four-prompt-lengths) |

The [FLORES+ and informal Romanian studies](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/references.md#shared-romanian-evaluations) extend the RAI bake-off. The [G4 grammar pilot](https://github.com/Romanian-AI-Initiative/evaluation/pull/9) and [technical vocabulary study](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/domain.md) provide the model checks.

[Full bibliography and methods](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/docs/references.md) · [Earlier RAI experiments](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/context/README.md) · [Tokenizer and dataset licenses](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/THIRD_PARTY.md)

The implementation and primary tokenizer artifacts are licensed under [Apache 2.0](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/LICENSE). See [NOTICE](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/NOTICE) for attribution.

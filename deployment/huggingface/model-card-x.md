---
license: apache-2.0
library_name: transformers
language:
- ro
- en
tags:
- superbpe
- experimental
- causal-lm
- romanian
- research
datasets:
- HuggingFaceFW/fineweb-2
- HPLT/HPLT2.0_cleaned
- HuggingFaceFW/fineweb-edu
- codeparrot/codeparrot-clean
- HuggingFaceTB/finemath
---

# RAI SuperBPE+ X · experimental checkpoints

[![GitHub source and benchmarks](https://img.shields.io/badge/GitHub-Source%20%26%20benchmarks-20262e?logo=github&style=flat-square)](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) · [Stable SuperBPE tokenizers](https://huggingface.co/XooR/RAI-superBPE-tokenizer) · [All 24 checkpoints](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus/checkpoints/unicode) · [Checksums and individual results](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/checkpoints.json)

**SuperBPE+ X** is a research tokenizer and decoder for the [Romanian AI initiative](https://www.romania-ai.com/), developed at [capablanca.ai](https://capablanca.ai). This branch publishes **24 models trained on B Unicode** across four variants, three training setups and two seeds. The branch root also contains a Transformers export of **X learned, 117.9M parameters, seed 42**. For standard tokenization, use the [14 SuperBPE variants on main](https://huggingface.co/XooR/RAI-superBPE-tokenizer).

The question behind X is whether a model can carry more text in each context position. The word `Cărților!` takes four ordinary SuperBPE B Unicode IDs. X learned encodes it in one position, `(7821, 8, 4, 5)`. The decoder takes the base ` cărți`, adds `lor`, removes the leading space, capitalizes the first letter and appends `!`. When X cannot reproduce a spelling exactly, it keeps the original pieces.

**Use matching revisions.** These checkpoints have 96,512 base rows. The [original 24 checkpoints and matching runtime](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/bee8fbe9ea669d5565f4d86867dffacbac5e0d9c) retain the 96,000-row layout. Packed IDs depend on both the base size and modifier vocabulary. Do not mix their cached IDs or runtimes. X now shares the Romanian input policy of B Unicode. Existing model weights, IDs on normalized text and the spelling of generated output are unchanged.

**The tradeoff.** X learned used **9.03% fewer positions** than B Unicode on 3,126 Romanian documents. Each position needs a base ID and three extra fields. The model learns embeddings and output heads for those fields, so you need the X decoder during training and generation. On a single RTX 3090 prompt, a cached step at 117.9M took 26.73 ms with X learned and 24.51 ms with B Unicode in our rerun. These are medians on a shared machine and exclude input tokenization. [Timing protocol and limitations](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/reports/structured/mixed/README.md#decoding-and-small-task-probes)

These small models ran for just **256 optimizer steps** each. Use them for loss comparisons, tokenizer experiments and integration tests. They have no instruction tuning and their continuations can be repetitive or incoherent.

## Load X directly with Transformers

**No Git checkout or RAI package is required.** Install standard dependencies in a Python 3.11+ environment. The tokenizer and the model download their implementation from this experimental branch. Review the [pinned Python files and configuration](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/3561ea8fd3823ce16a24743becc7a10cea77b093) before enabling `trust_remote_code=True`. The examples below use the same tested revision throughout.

```sh
python -m pip install "torch>=2.6" "transformers==5.27.1" "tokenizers==0.23.3" "huggingface-hub>=2.4,<3" numpy jinja2 safetensors
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "3561ea8fd3823ce16a24743becc7a10cea77b093"
options = dict(revision=revision, trust_remote_code=True)

tok = AutoTokenizer.from_pretrained(repo, **options)
model = AutoModelForCausalLM.from_pretrained(
    repo, dtype=torch.float32, **options
).eval()
assert len(tok) == model.config.vocab_size == 96_512
assert tok.spec == model.config.tokenizer_spec
assert tok.unpack(tok.encode("Cărților!")[0]) == (7821, 8, 4, 5)

batch = tok("Cărților! În fiecare dimineață,", return_tensors="pt")
with torch.inference_mode():
    output = model.generate(**batch, max_new_tokens=5)
print(tok.decode(output[0]))
```

The branch root packages the [117.9M X learned checkpoint, seed 42](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus/checkpoints/unicode/large/learned-42) for Transformers. The pinned revision includes the frozen SuperBPE B Unicode vocabulary, both merge stages and X's modifier predictions. Omitting `revision` selects the standard tokenizer on `main`. Keep `revision` pinned when running Hub code.

### Choose how to handle spelling

By default, X applies NFC and maps Romanian `şŞţŢ` to `șȘțȚ` before packing positions. This makes `Ştiinţă` and `Știință` encode identically. Missing accents and historical spellings such as `sînt` stay as written. Use the same mode for training, evaluation and serving. Rebuild cached IDs when changing modes.

```python
# Reuse the pinned repo and options above.
assert tok.encode("Ştiinţă") == tok.encode("Știință")
raw = AutoTokenizer.from_pretrained(repo, normalization="literal", **options)
assert raw.decode(raw.encode("Ştiinţă")) == "Ştiinţă"
```

Select `normalization="literal"` to reproduce the [previous Unicode runtime](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/62a3d00a20fc2699df5c9becd6ef1292800db21c) or preserve exact input bytes. This setting also works with `load_native` below. Both modes keep control markers in user content as plain text. Offsets refer to the original input. `save_pretrained()` records the selected mode.

For offline use, save both objects to the same folder with `model.save_pretrained("local_x")` and `tok.save_pretrained("local_x")`. Reload each from `"local_x"` with `trust_remote_code=True, local_files_only=True`. If your environment disallows Hub code, [install the reviewed local implementation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/x-hf.md) and import `experiments.plus.xhf` to register the classes instead.

## Choose a native checkpoint

Each folder contains the **original** `model.safetensors` and `config.json`. The configuration records the architecture, exact tokenizer specification and output head. The [catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/checkpoints.json) lists SHA-256 digests, parameter counts and per-seed losses. These are model weights for evaluation or further training. Optimizer state and raw training text are excluded.

| Training setup | Parameters | Budget per run | Checkpoints |
| --- | ---: | --- | ---: |
| [`proxy`](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus/checkpoints/unicode/proxy) | 27.9M | 1,556,480 UTF-8 bytes | 8 |
| [`large`](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus/checkpoints/unicode/large) | 117.9M | 1,556,480 UTF-8 bytes | 8 |
| [`proxy-fixed`](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/experimental%2Fsuperbpe-plus/checkpoints/unicode/proxy-fixed) | 27.9M | 259,164 target positions | 8 |

Each setup contains both seeds, `42` and `73`. The four folder prefixes select the encoder and prediction heads.

| Prefix | Encoding and prediction |
| --- | --- |
| `X-` | Fixed ending list with serial predictions |
| `learned-` | 19 learned nonempty endings with serial predictions |
| `adaptive-` | Learned endings with a separate policy that decides when to keep the original pieces |
| `parallel-` | The adaptive encoder with a head that predicts all three modifiers together after the base |

### Run any of the 24 checkpoints without a Git checkout

The original two-file checkpoints retain the exact training format. Download the small shared runtime and vocabulary with **one** checkpoint of your choice. The example uses X parallel at 27.9M, seed 73. Replace `folder` with another path from the catalog to select a different run.

Use a fresh working directory and run the code from that directory. Importing `rai_x_bundle` executes the [downloaded Python code](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/3561ea8fd3823ce16a24743becc7a10cea77b093). Review it just as you would for the Transformers example. The example includes BOS to match the native greedy decoder.

```python
from pathlib import Path
import torch
from huggingface_hub import snapshot_download

folder = "checkpoints/unicode/proxy/parallel-73"
root = snapshot_download(
    "XooR/RAI-superBPE-tokenizer",
    revision="3561ea8fd3823ce16a24743becc7a10cea77b093",
    local_dir="rai_x_bundle",
    allow_patterns=[
        "*.py", "manifest.json", "stage1.json", "rules.tsv",
        "chat_template.jinja", folder + "/*",
    ],
)

from rai_x_bundle.modeling_rai_x import load_native

model, tok = load_native(Path(root) / folder)
ids = [tok.bos_token_id, *tok.encode("Cărților! În fiecare dimineață,")]
with torch.inference_mode():
    output = model.generate(input_ids=torch.tensor([ids]), max_new_tokens=3)
print(tok.decode(output[0, len(ids):]))
```

The loader returns a Transformers model and tokenizer. Use `model.save_pretrained` and `tok.save_pretrained` on the same destination to make a local Transformers export. The original weights and configuration remain unchanged. [Training guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/x-training.md) · [Streaming](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/x-stream.md) · [vLLM and SGLang](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/x-serving.md)

## Results

The Romanian position counts use Wikipedia, books and legal documents. Loss is **bits per UTF-8 byte (BPB)** pooled across 448 separate evaluation windows and averaged over seeds 42 and 73. Lower is better. Each X score includes the base prediction and all three modifiers. SuperBPE B Unicode is the comparison model.

| Model | Romanian positions | 27.9M BPB · equal bytes | 117.9M BPB · equal bytes | 27.9M BPB · equal targets |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE+ X learned | 2,037,968 | 2.8025 | 2.8120 | 2.8061 |
| SuperBPE+ X | 2,056,297 | 2.8340 | 2.8318 | 2.8465 |
| SuperBPE+ X adaptive | 2,046,606 | 2.9159 | 2.8803 | 2.9100 |
| SuperBPE+ X parallel | 2,046,606 | 2.9109 | 2.8806 | 2.9178 |
| SuperBPE B Unicode | 2,240,189 | 2.9522 | 2.9133 | 2.9516 |

![Positions saved versus B Unicode on Romanian documents, Romanian web, English, code and maths](https://huggingface.co/XooR/RAI-superBPE-tokenizer/resolve/3561ea8fd3823ce16a24743becc7a10cea77b093/assets/savings.png)

X learned had the lowest mean loss in all three trials. The 117.9M seed 42 model at the root scored **2.8137 BPB**. The table shows the two-seed mean. Equal-byte runs hold the input text constant. Equal-target runs hold the number of predictions constant and expose the models to different amounts of text.

![BPB differences from B Unicode with paired 95% intervals across 448 windows](https://huggingface.co/XooR/RAI-superBPE-tokenizer/resolve/3561ea8fd3823ce16a24743becc7a10cea77b093/assets/loss.png)

These experiments measure compression and short-run prediction. The X models and B controls together returned 0 exact answers in 3,840 copy and addition probes. Two seeds and short runs give limited evidence about performance at larger training budgets. [Full results, individual seeds and uncertainty](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/reports/structured/mixed/README.md)

### How many positions carry the same content?

Across 2,009 Romanian–English FLORES-200 pairs, X learned saved **9.94%** of Romanian positions and **8.68%** of English positions relative to B Unicode. Normalization affected one sentence per side. For each tokenizer, default and literal mode gave the same WMT16 counts.

| Tokenizer | Default RO | Default EN | Literal RO | Literal EN |
| --- | ---: | ---: | ---: | ---: |
| X learned | 43,205 | 42,006 | 43,207 | 42,010 |
| X adaptive and X parallel | 43,300 | 42,106 | 43,302 | 42,110 |
| X fixed | 43,580 | 42,552 | 43,582 | 42,556 |
| B Unicode | 47,976 | 45,998 | 47,978 | 46,002 |

![Matched FLORES positions per sentence and spacing controls](https://huggingface.co/XooR/RAI-superBPE-tokenizer/resolve/b15b80ec10cc62b0bcef92f70d2c44aa84375d83/assets/romanian-english.png)

On **1,999 WMT16 news pairs**, X learned used **40,132 Romanian positions** and **41,354 English positions**. That saves **8.66%** and **8.06%** respectively against B Unicode.

![X compared with B Unicode, then B Unicode compared with flat tokenizers on FLORES-200 and WMT16](https://huggingface.co/XooR/RAI-superBPE-tokenizer/resolve/9be27231555b8d95a414289e28d15c34734f5f19/assets/paired-savings.png)

**Tie** means equal totals in that language. B, B Reuse and B Unicode each used **43,938 Romanian tokens** and **44,980 English tokens** on WMT16. On FLORES-200, B Unicode saved eight tokens per language compared with both other variants (about 0.017%).

[Matched vocabulary chart](https://huggingface.co/XooR/RAI-superBPE-tokenizer/resolve/9be27231555b8d95a414289e28d15c34734f5f19/assets/vocabulary.png) · [Full comparison of 71 configurations](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/70935fb2ae6593d532cb17d194cbcd54fa10d0af/reports/parallel/README.md) · [Checkpoint replay](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/x-training.md#checking-existing-checkpoints)

## Training and compatibility

- **Architecture.** Causal grouped-query attention, rotary positions, QK normalization, tied input and output weights, and a 384-position limit. The small model has four layers of width 256. The larger one has 12 layers of width 640.
- **Data.** The equal-byte runs use 4,096 windows with 65% Romanian web text, 20% English, 10% Python and 5% mathematics by byte count. The suffix learner and adaptive policy each used a separate 2,000-document fold. We held both policies fixed across the move to Unicode. [Sources and filtering](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/x-training.md#data-and-boundaries)
- **IDs.** The Transformers adapter packs four fields into one integer. Packed IDs can exceed 96,511. Use the matching adapter for embeddings and loss. A standard 96k output layer cannot predict the full position.
- **Generation.** The adapter supports greedy generation of complete UTF-8 pieces. Its forward logits describe the base field, while its training loss includes all four fields. [Generation behavior](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/x-hf.md#chatml-generation-and-streaming)

The X experiments build on [RAI](https://github.com/pax-k/rai), [RAI Lab](https://github.com/ursuciprian/rai-lab) and [SuperBPE](https://arxiv.org/abs/2503.13423). See the [project license](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/LICENSE), [notice](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/NOTICE), [data terms](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/THIRD_PARTY.md) and [research references](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/0293d0a6428ae9afe8756298004ab17838df5873/docs/references.md).

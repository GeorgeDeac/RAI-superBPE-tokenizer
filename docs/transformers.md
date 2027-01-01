# Using RAI SuperBPE with Transformers

The examples use the published encoding. To test [boundary repair](repair.md#runtime-details)
with v1.5.0 or newer, use `RAISuperBPETokenizerFast.from_rai(repair_boundaries=True)`.
The Python adapter accepts the same argument. Both save the setting in
`tokenizer_config.json`. Use matching adapter code and keep caches separate for each setting.

The [fast adapter](native-fast.md) adds character, word and sequence lookup. After installing `.[hf]`, import `rai_superbpe` to register it. The public Hub files can then load without executing code from the repository.

```python
import rai_superbpe
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "XooR/RAI-superBPE-tokenizer", revision="v1.5.0", trust_remote_code=False
)
assert tok.is_fast and tok.vocab_size == 98_304
assert tok(" de la").word_ids() == [0]
```

Use `RAISuperBPETokenizerFast` for native alignment or `RAISuperBPETokenizer` for the lighter Python batch API. Both run [the same two stages](../README.md#how-superbpe-works) as the [standalone API](runtime.md). They work with all 15 bundled SuperBPE variants and new fits from `rai-train superbpe`.

The [v1.5.0 release](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0) defaults to **SuperBPE B Unicode + regional**. Load it offline from the wheel and verify that both the additional Unicode rules and the regional pairs survive a local export.

```python
from rai_superbpe import RAISuperBPETokenizerFast
from transformers import AutoTokenizer

tok = RAISuperBPETokenizerFast.from_rai()
tok.save_pretrained("out/regional-hf")
restored = AutoTokenizer.from_pretrained("out/regional-hf", trust_remote_code=False)
probes = ["🙂", "нд"]
assert restored(probes).input_ids == tok(probes).input_ids == [[96516], [98303]]
assert restored.vocab_size == 98_304
```

Keep the complete export together. The [experimental single-file JSON compiler](../reports/native-json/README.md) targets historical 96,000-ID fits. It rejects SuperBPE B Unicode + regional and the two earlier [coverage profiles](../reports/coverage/README.md).

**Match the model to the tokenizer.** SuperBPE B Unicode + regional preserves the 96,512 ID meanings of SuperBPE B Unicode and appends 1,792 entries. Enable and train the new input and output rows even if the previous model already reserved the space. The original RAI BPE and the earlier SuperBPE B each have 96,000 entries with different ID layouts. A checkpoint trained with the original BPE still needs that BPE. The [alignment option](runtime.md#encoding-and-decoding) preserves some IDs for migration, but the changed rows still need training.

## Start with a batch

From a checkout, install `python -m pip install -e ".[hf]"` for tokenizer use or `python -m pip install -e ".[integration]"` for PyTorch, Datasets and Trainer. The core package remains usable without Transformers. These examples use Transformers 5.27.1.

```python
from rai_superbpe import RAISuperBPETokenizer

tok = RAISuperBPETokenizer.from_rai()
texts = ["Bună ziua!", "Și-a luat o carte de la bibliotecă în 2026."]
batch = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
assert batch.input_ids.shape == (2, 9)
assert batch.attention_mask.sum(dim=1).tolist() == [3, 9]
assert tok.batch_decode(batch.input_ids, skip_special_tokens=True) == texts
```

- **Vocabulary.** The default is SuperBPE B Unicode + regional (98,304 IDs) with Romanian digit and hyphen splitting. Pass an [ID from the catalog](model-index.md) to `from_rai(name)` for another fit. The shared controls include BOS 0, EOS 1, PAD 2, message start 3 and message end 4. The vocabulary is fixed. Plain text receives no automatic BOS or EOS. Add document boundaries explicitly for packed training.
- **Batching.** Default left padding suits decoder-only generation. Select `padding_side="right"` for training. Set `max_length` to the model’s actual context budget. Single sequences support overlapping windows via `return_overflowing_tokens=True` and `stride`. Pairs concatenate the two encoded sequences with optional `token_type_ids` and no separator.
- **Offsets.** Request `return_offsets_mapping=True` for character spans in the original strings. Several byte tokens can share one character. Padding receives `(0, 0)`. Supply complete strings because the encoder can merge across words. The fast adapter supports `word_ids()` on text batches. A group can span several words when stage two joins them.
- **Runtime.** `tok.engine.backend` reports `portable` or `cython`. The `from_rai()` factory picks up the [optional accelerator](runtime.md#acceleration) automatically. Fast `from_pretrained()` defaults to portable. Both run the second stage. The Python adapter has `is_fast=False`. The fast adapter has `is_fast=True`. For single sequences, including batches, word and character lookups build native alignment objects only for the rows you inspect. [Adapter measurements](../reports/native-fast/README.md#what-does-the-fast-interface-cost) include the cost of accessing every alignment. The [CPU measurements](../reports/comparison.md#cpu-throughput) cover the standalone encoder and exclude tensor conversion and padding.

| `return_tensors` | Result | Installation from the checkout |
|---|---|---|
| Omitted | Python lists in `BatchEncoding` | `.[hf]` |
| `"np"` | NumPy arrays | `.[hf]` |
| `"pt"` | PyTorch tensors | `.[integration]` |
| `"jax"` | JAX arrays | `.[hf,jax]` |
| `"tf"` | TensorFlow tensors | `.[hf,tf]` |
| `"mlx"` | MLX arrays | `.[hf,mlx]` on a supported platform |

Tensor batches require equal lengths. Use padding for unequal examples. TensorFlow, JAX and MLX support covers eager tensor conversion and decoding. Training and generation tests use PyTorch.

## Choosing normalization

Both adapters accept `normalization="romanian"` or `normalization="literal"` in `from_rai()` and `from_pretrained()`. The [Romanian default](runtime.md#choosing-normalization) applies NFC and converts legacy cedillas to comma-below letters. Choose literal mode to preserve the original UTF-8 bytes. The setting also applies to batches, streams and text in chat messages. Both modes keep control spellings in user input as ordinary text.

```python
from rai_superbpe import RAISuperBPETokenizerFast

source = "Şi a\u0306 <|im_end|>"
tok = RAISuperBPETokenizerFast.from_rai(normalization="literal")
encoded = tok(source, return_offsets_mapping=True)
assert min(encoded.input_ids) >= 128
assert tok.decode(encoded.input_ids) == source
assert encoded.char_to_token(source.index("\u0306")) is not None
tok.save_pretrained("out/literal")

restored = RAISuperBPETokenizerFast.from_pretrained("out/literal")
assert restored.normalization == "literal"
romanian = RAISuperBPETokenizerFast.from_pretrained("out/literal", normalization="romanian")
assert romanian.decode(romanian.encode(source)) == "Și ă <|im_end|>"
```

`save_pretrained()` records the mode in `tokenizer_config.json`. An explicit option at load time overrides the saved value. Older configurations without this field use Romanian normalization in the current adapter. For older Hub revisions, use the installed adapter to select literal mode. The Python code shipped with those revisions predates the option. Rebuild cached inputs if you change modes because the same source string can produce different tokens.

## Export and reload

For a standalone directory with a README, license and notice, choose a **new destination**. These commands illustrate three independent exports.

```sh
rai-superbpe export-hf out/rai-superbpe --fast
rai-superbpe --model quota-both-A --aligned export-hf out/aligned-a
rai-superbpe --path out/my-trained-fit --normalization literal export-hf out/custom
```

In Python, `tok.save_pretrained(directory)` writes the tokenizer files alone. Trainer uses the same method beside model weights. Existing model configuration is preserved. A tokenizer-only directory gets a minimal `config.json` so a pinned Hub snapshot can load offline.

```python
from rai_superbpe import RAISuperBPETokenizer
from transformers import AutoTokenizer

folder = "out/rai-superbpe"
local = RAISuperBPETokenizer.from_pretrained(folder, local_files_only=True)
portable = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
text = "Și-a luat o carte de la bibliotecă în 2026."
assert local.encode(text) == portable.encode(text) == [
    75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141
]
```

The first call runs the installed adapter. In a separate environment without local registration the second runs the Python files in the exported folder. Review those files before using `trust_remote_code=True`. A standalone consumer needs `transformers>=5.27.1,<6`, `tokenizers==0.23.3`, NumPy and Jinja2.

Keep the directory intact. The bundle includes `stage1.json`, `rules.tsv`, `manifest.json`, any alignment files, the chat template, configuration and portable source modules. The configuration records digests of the trained files. This detects accidental changes. It does not authenticate a publisher. Using only `stage1.json` yields 12 tokens for the example above and silently loses three phrase merges.

### Sharing on the Hugging Face Hub

The [v1.5.0 catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/v1.5.0/catalog.json) lists 15 SuperBPE variants with SHA-256 digests. All use learned merge-order IDs. The root and the named folder for SuperBPE B Unicode + regional contain the same tokenizer. To reproduce a previous root, pin its revision or use its `subfolder` on v1.5.0. Rebuild tokenized data and caches when changing tokenizers.

| Tokenizer | Root revision | Local `from_rai` ID | v1.5.0 `subfolder` |
|---|---|---|---|
| SuperBPE B Unicode + regional | `v1.4.0` and `v1.5.0` | `quota-both-B-unicode-regional` | `variants/ro65-digits-hyphens-b-unicode-regional` |
| SuperBPE B Unicode | `v1.3.0` | `quota-both-B-unicode` | `variants/ro65-digits-hyphens-b-unicode` |
| SuperBPE B | `v1.2.0` | `quota-both-B` | `variants/ro65-digits-hyphens-b` |

This example uses the installed package and disables Hub code. For a Transformers-only environment, follow the [standalone instructions](../README.md#use-the-public-release-without-installing-rai).

```python
from transformers import AutoTokenizer
from rai_superbpe import RAISuperBPETokenizer

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.5.0"
default = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
assert default.is_fast and default.vocab_size == 98_304
local = RAISuperBPETokenizer.from_pretrained(repo, revision=revision)
previous = AutoTokenizer.from_pretrained(
    repo, revision=revision, subfolder="variants/ro65-digits-hyphens-b-unicode",
    trust_remote_code=False,
)
text = "Și-a luat o carte de la bibliotecă în 2026."
assert default.encode(text) == local.encode(text)
assert previous.vocab_size == 96_512
assert previous.encode("нд") == [7549, 8544]
assert default.encode("нд") == [98303]
```

Add `local_files_only=True` after caching a revision. The [experimental SuperBPE+ X specifications](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/main/experimental/x) require the [SuperBPE+ X implementation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/superbpe-plus) and a model that supports four fields per position. They are separate from the 15 `AutoTokenizer` variants.

To share your own fit, use `rai-superbpe export-hf` as above and review the training-data terms, license and model card. The CLI makes no network requests. Upload the complete directory with the [Hub folder upload workflow](https://huggingface.co/docs/huggingface_hub/guides/upload). The adapter also supports `push_to_hub` and `save_pretrained(..., push_to_hub=True)`.

## Generation and streaming

The next example creates **random weights** for a CPU integration check. Replace the model with a checkpoint trained for the same fit and ID layout for meaningful output.

```python
from transformers import LlamaConfig, LlamaForCausalLM, pipeline

model = LlamaForCausalLM(LlamaConfig(
    vocab_size=len(tok), hidden_size=32, intermediate_size=64,
    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
    max_position_embeddings=256, bos_token_id=tok.bos_token_id,
    eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
)).eval()
inputs = tok(texts, padding=True, return_tensors="pt")
result = model.generate(**inputs, max_new_tokens=2, do_sample=False)
print(tok.batch_decode(result[:, inputs.input_ids.shape[1]:], skip_special_tokens=True))

generate = pipeline("text-generation", model=model, tokenizer=tok, device=-1)
print(generate(texts, batch_size=2, max_new_tokens=2, do_sample=False))
```

**Streaming the response.** Pass a Transformers `TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)` to `model.generate` for a single request. Decode accumulated sequences because a token may cover only part of a UTF-8 character.

**Extending the prompt.** Appending text can replace an earlier token with a phrase. The adapter reuses the [native rollback logic](runtime.md#exact-appends) to crop a full-history `DynamicCache` before computing the new suffix.

```python
import torch
from transformers import DynamicCache

stream = tok.stream()
cache = DynamicCache(config=model.config)
with torch.inference_mode():
    for chunk in ["O carte de", " la", " bibliotecă."]:
        delta = stream.append(chunk)
        inputs = tok.stream_inputs(stream, delta, cache, device=model.device)
        if inputs.input_ids.shape[1]:
            output = model(**inputs, cache=cache, use_cache=True)
assert stream.ids == tok.encode("O carte de la bibliotecă.")
```

Keep one unpadded stream and one cache per request. Apply each delta once, immediately after appending. The attention mask covers the retained prefix plus the new suffix. The position IDs cover the suffix alone. This helper requires exact prefix cropping. Rebuild the prompt if a serving engine has already discarded history or cannot crop. For multiple independent prompts, use `TokenStream.append_batch` and update each cache separately.

## Chat, reasoning and tools

Plain text always treats control spellings literally. Pass structured messages directly to `apply_chat_template` so only the [template](../src/rai_superbpe/chat_template.jinja) can insert trusted controls. This includes strings nested in tool arguments.

```python
messages = [
    {"role": "system", "content": "Răspunde concis."},
    {"role": "user", "content": "Cum este vremea la Iași?"},
    {"role": "assistant", "content": "", "reasoning_content": "Verific prognoza.",
     "tool_calls": [{"function": {"name": "meteo", "arguments": {"oraș": "Iași"}}}]},
    {"role": "tool", "content": "12 °C"},
]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
reply = model.generate(**inputs, max_new_tokens=2, eos_token_id=[tok.eos_token_id, 4])
print(tok.decode(reply[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

Pass `tools=` for function schemas. The tokenizer formats calls and responses. The application handles tool execution. Use `continue_final_message=True` to continue an existing answer or `add_generation_prompt=True` to begin a new one. Use `tokenize=False` for display only. Re-encoding that string as plain text loses the distinction between trusted markers and user data. Custom templates must prefix each trusted marker with `{{ rai_marker | default("") }}`, as the bundled template does.

`return_assistant_tokens_mask=True` adds `assistant_masks` for training on assistant content, including reasoning and tool calls. The mask excludes role headers, message delimiters and padding. Choose explicitly whether to train on reasoning, calls or turn terminators. Remove training-only fields before generation. Set `return_dict=False` to receive just the IDs.

## Datasets and Trainer

Map unpadded batches so the data collator can pad each minibatch independently. Here each document gets an explicit EOS. Reserve one position for it when truncating.

```python
from datasets import Dataset
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

train_tok = RAISuperBPETokenizer.from_rai(padding_side="right")
dataset = Dataset.from_dict({"text": texts})

def prepare(rows):
    encoded = train_tok(rows["text"], truncation=True, max_length=255, return_attention_mask=False)
    return {"input_ids": [ids + [train_tok.eos_token_id] for ids in encoded.input_ids]}

dataset = dataset.map(prepare, batched=True, remove_columns=["text"])
trainer = Trainer(
    model=model, processing_class=train_tok, train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(train_tok, mlm=False),
    args=TrainingArguments(output_dir="out/trainer", max_steps=1, use_cpu=True,
                           per_device_train_batch_size=2, report_to="none", save_strategy="no"),
)
trainer.train()
trainer.save_model("out/checkpoint")
```

The causal LM collator ignores padding in the loss. `DataCollatorWithPadding` is available for tasks that supply their own labels. Worker processes must have access to the same bundle directory. The adapter stores paths and digests in worker state so each process can reopen the engine.

## Serving compatibility

| Runtime | Verified scope | Integration boundary |
|---|---|---|
| Transformers | CPU generation, text and chat pipelines, streamers, cache rollback, Datasets, collators, Trainer and checkpoint reload | Use the installed adapter or a reviewed `AutoTokenizer` export. |
| ONNX Runtime | Integer IDs and attention masks on CPU, plus a small exported [RAI decoder](../benchmarks/model.py) with PyTorch logit comparison at two sequence lengths | Tokenize outside the graph. Use `tok(text, return_tensors="np")` and supply the graph’s requested fields and dtypes. |
| vLLM and SGLang | Native tokenizer loaders. The original 96k SuperBPE B fixture tested GPU prompt and output IDs, streaming, tools and prefix reuse. | [Run the local OpenAI-compatible API](serving.md) with a checkpoint trained for the chosen fit. |
| llama.cpp | Source review only | Pass integer IDs to a compatible converted model. Native GGUF tokenizer equivalence is unverified. |

### vLLM and SGLang

The [serving guide](serving.md) covers separate engine environments, a shared client and a reproducible GPU check. The adapter sends one unpadded sequence of IDs per request. This preserves chat controls and the learned phrase merges. For direct use, both engines’ Hugging Face loaders also passed the [ID replay](../benchmarks/hf_parity.py). A serving stack that renders ChatML to a string and tokenizes it again loses control-token information. Use the ID path for chat.

### llama.cpp

The [vocabulary implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp) includes a preset called `superbpe`. Its numeric rule groups digits from the right. SuperBPE B Unicode + regional groups digits from the left. With the default RAI vocabulary, `2026` becomes `202` + `6`, IDs `[1841, 149]`. Splitting it as `2` + `026` instead gives `[145, 43622]`. Both ways yield two tokens, so comparing counts alone would miss this difference.

Keep the full external tokenizer until a GGUF conversion reproduces the same ID sequences. For compatible weights, the [C API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) accepts integer tokens via `llama_batch_ext_add_token` and `llama_process`. Check the vocabulary size, ID order, special tokens, embedding rows and generation stops. Decode sampled IDs outside llama.cpp. No GGUF model or built-in tokenizer conversion is included here.

## Verify the integration

```sh
python -m pip install -e ".[test,integration,onnx]"
python -m pytest -q tests/test_transformers.py tests/test_ecosystem.py tests/test_native_fast.py
python -m benchmarks.hf_parity --engine fast --all
RAI_SUPERBPE_AUTO_REGISTER=0 python -m benchmarks.hf_parity --all
RAI_SUPERBPE_AUTO_REGISTER=0 python -m benchmarks.hf_parity --fast-export --all
```

The last two commands disable local registration so the tests run the exported code. In PowerShell, set `$env:RAI_SUPERBPE_AUTO_REGISTER = "0"` before those two Python commands and run `Remove-Item Env:RAI_SUPERBPE_AUTO_REGISTER` afterward.

The [parity replay](../benchmarks/hf_parity.py) exports each variant, reloads it via `AutoTokenizer`, decodes all 3,126 normalized documents and compares the ordered IDs against the [saved digests](../reports/public.json). It checks **34,316,012 IDs** across 15 variants. Omit `--all` to check the 2,236,619 IDs for SuperBPE B Unicode + regional alone. The [original fast-adapter study](../reports/native-fast/README.md) covered the first 12 fits. The [adapter tests](../tests/test_transformers.py) also compare both ID layouts, chat controls and offsets. Build the [optional extension](runtime.md#acceleration) first to compare Cython against the portable engine.

The [framework tests](../tests/test_ecosystem.py) use randomly initialized CPU models. They check interoperability and numerical agreement. They give no estimate of language quality. The ONNX decoder check requires PyTorch 2.8 or newer. Tests for optional frameworks skip when their libraries are absent.

# Using RAI SuperBPE with Transformers

Use `RAISuperBPETokenizer` when your application expects a Hugging Face tokenizer. The adapter runs [the same two stages](../README.md#how-superbpe-works) as the [standalone API](runtime.md). It works with all 12 SuperBPE variants and new fits from `rai-train superbpe`.

**Match the model to the tokenizer.** Both the original RAI BPE and SuperBPE B have 96,000 entries. Their IDs have different meanings. A checkpoint trained with the original BPE still needs that BPE. The [alignment option](runtime.md#encoding-and-decoding) preserves some IDs for migration, but the changed rows still need training.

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

- **Vocabulary.** The default is SuperBPE B with Romanian digit and hyphen splitting. Pass an [ID from the catalog](model-index.md) to `from_rai(name)` for another fit. The shared controls include BOS 0, EOS 1, PAD 2, message start 3 and message end 4. The vocabulary is fixed. Plain text receives no automatic BOS or EOS. Add document boundaries explicitly for packed training.
- **Batching.** Default left padding suits decoder-only generation. Select `padding_side="right"` for training. Set `max_length` to the model’s actual context budget. Single sequences support overlapping windows via `return_overflowing_tokens=True` and `stride`. Pairs concatenate the two encoded sequences with optional `token_type_ids` and no separator.
- **Offsets.** Request `return_offsets_mapping=True` for character spans in the original strings. Several byte tokens can share one character. Padding receives `(0, 0)`. Supply complete strings because the encoder can merge across words. Pretokenized word lists and fast-tokenizer methods such as `word_ids()` are unavailable.
- **Runtime.** `tok.engine.backend` reports `portable` or `cython`. The installed adapter picks up the [optional accelerator](runtime.md#acceleration) automatically. Use `runtime_backend="portable"` to force the portable implementation. Both run the second stage. The Transformers adapter is a Python tokenizer with `is_fast=False`. The [CPU measurements](../reports/comparison.md#cpu-throughput) cover the standalone encoder and exclude tensor conversion and padding.

| `return_tensors` | Result | Installation from the checkout |
|---|---|---|
| Omitted | Python lists in `BatchEncoding` | `.[hf]` |
| `"np"` | NumPy arrays | `.[hf]` |
| `"pt"` | PyTorch tensors | `.[integration]` |
| `"jax"` | JAX arrays | `.[hf,jax]` |
| `"tf"` | TensorFlow tensors | `.[hf,tf]` |
| `"mlx"` | MLX arrays | `.[hf,mlx]` on a supported platform |

Tensor batches require equal lengths. Use padding for unequal examples. TensorFlow, JAX and MLX support covers eager tensor conversion and decoding. Training and generation tests use PyTorch.

## Export and reload

For a standalone directory with a README, license and notice, choose a **new destination**. These commands illustrate three independent exports.

```sh
rai-superbpe export-hf out/rai-superbpe
rai-superbpe --model quota-both-A --aligned export-hf out/aligned-a
rai-superbpe --path out/my-trained-fit export-hf out/custom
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

The first call runs the installed adapter. The second runs the Python files in the exported folder and works without installing `rai_superbpe`. Review those files before using `trust_remote_code=True`. A standalone consumer needs `transformers>=5.27.1,<6`, `tokenizers==0.23.3`, NumPy and Jinja2.

Keep the directory intact. The bundle includes `stage1.json`, `rules.tsv`, `manifest.json`, any alignment files, the chat template, configuration and portable source modules. The configuration records digests of the trained files. This detects accidental changes. It does not authenticate a publisher. Using only `stage1.json` yields 12 tokens for the example above and silently loses three phrase merges.

### Sharing on the Hugging Face Hub

The CLI builds a local package and makes no network request. Review the files and training-data terms before distribution. Upload the complete export directory to a tokenizer repository using [the Hub folder upload workflow](https://huggingface.co/docs/huggingface_hub/guides/upload). The standard `push_to_hub` and `save_pretrained(..., push_to_hub=True)` APIs also exist. The CLI export includes a more complete model card and attribution.

For a **published** repository, pass its actual ID and a reviewed full commit hash. The following helper leaves the choice of repository and revision to the caller.

```python
from transformers import AutoTokenizer

def load_reviewed_tokenizer(repo_id, commit):
    return AutoTokenizer.from_pretrained(repo_id, revision=commit, trust_remote_code=True)
```

With the package installed, `RAISuperBPETokenizer.from_pretrained(repo_id, revision=commit)` can use the installed implementation. For a cached revision add `local_files_only=True`. Tests exercise pinned Hub cache resolution and inspect the upload file set with network calls replaced locally. No public repository is required.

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
| vLLM | API review only | Provide integer prompt IDs externally. A compatible checkpoint and a serving test are still required. |
| llama.cpp | Source review only | Pass integer IDs to a compatible converted model. Native GGUF tokenizer equivalence is unverified. |

### vLLM

The [LLM interface](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/llm.py) accepts `skip_tokenizer_init=True`. Supply an unpadded [TokensPrompt](https://github.com/vllm-project/vllm/blob/main/vllm/inputs/llm.py) with `prompt_token_ids`. Set [sampling parameters](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py) to `detokenize=False` and choose token-ID stops. Decode each completion externally. For example, with a matching checkpoint and vLLM installed,

```python
from vllm import LLM, SamplingParams

def serve(checkpoint, messages):
    llm = LLM(model=checkpoint, skip_tokenizer_init=True)
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
    params = SamplingParams(max_tokens=64, detokenize=False, stop_token_ids=[tok.eos_token_id, 4])
    result = llm.generate([{"prompt_token_ids": ids}], params)[0]
    return tok.decode(list(result.outputs[0].token_ids), skip_special_tokens=True)
```

A text-only endpoint that automatically tokenizes prompts needs a separate integration. Check that the engine preserves the IDs and does not add another BOS.

### llama.cpp

The [vocabulary implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp) includes a preset called `superbpe`. Its numeric rule groups digits from the right. RAI SuperBPE B groups digits from the left. With the default RAI vocabulary, `2026` becomes `202` + `6`, IDs `[1841, 149]`. Splitting it as `2` + `026` instead gives `[145, 43622]`. Both ways yield two tokens, so comparing counts alone would miss this difference.

Keep the full external tokenizer until a GGUF conversion reproduces the same ID sequences. For compatible weights, the [C API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) accepts integer tokens via `llama_batch_ext_add_token` and `llama_process`. Check the vocabulary size, ID order, special tokens, embedding rows and generation stops. Decode sampled IDs outside llama.cpp. No GGUF model or built-in tokenizer conversion is included here.

## Verify the integration

```sh
python -m pip install -e ".[test,integration,onnx]"
python -m pytest -q tests/test_transformers.py tests/test_ecosystem.py
python -m benchmarks.hf_parity --all
```

The [parity replay](../benchmarks/hf_parity.py) exports each variant, reloads it via `AutoTokenizer`, decodes all 3,126 normalized documents and compares the ordered IDs against the [saved digests](../reports/public.json). It checks **27,597,293 IDs** across the 12 fits. Omit `--all` for just the default. The [adapter tests](../tests/test_transformers.py) also compare both ID layouts, chat controls and offsets. Build the [optional extension](runtime.md#acceleration) first to compare Cython against the portable engine.

The [framework tests](../tests/test_ecosystem.py) use randomly initialized CPU models. They check interoperability and numerical agreement. They give no estimate of language quality. The ONNX decoder check requires PyTorch 2.8 or newer. Tests for optional frameworks skip when their libraries are absent.

# Structured SuperBPE+ X with Transformers

Use this adapter with the [SuperBPE+ X decoder](../experiments/plus/xmodel.py) and its matching [codec](../experiments/plus/xcodec.py). It supports the original, learned and adaptive specs, with serial or parallel modifier heads. The [standard SuperBPE adapter](transformers.md) remains the entry point for flat B checkpoints.

## Load from the Hub

The [Transformers quick start](../README.md#load-x-from-hugging-face) downloads **X learned, 117.9M, seed 42** with its tokenizer, vocabulary and model code. The only installation is the standard Python dependencies in that example. The revision is important. Leaving it out selects the flat SuperBPE B Unicode tokenizer on `main`.

The Auto classes use `trust_remote_code=True` to execute [the pinned implementation](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/3561ea8fd3823ce16a24743becc7a10cea77b093). Review it before running. For environments that disallow Hub code, use [local registration](#export-and-load-locally).

**Choose another checkpoint.** The [catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/checkpoints.json) lists all 24 Unicode two-file checkpoints under `checkpoints/unicode/`. For the [older 96k files](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/bee8fbe9ea669d5565f4d86867dffacbac5e0d9c), load the bundle from that revision as well. Use the [selective download example](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/experimental%2Fsuperbpe-plus/README.md#run-any-of-the-24-checkpoints-without-a-git-checkout) to fetch the shared Python code, vocabulary and one checkpoint with `snapshot_download`. Importing the downloaded `load_native` function runs that code and returns the same Transformers interface. Only the branch root is packaged for direct `from_pretrained` loading.

**Save for offline use.** After either download, keep the model and tokenizer together. Each one saves part of the implementation. To load this copy in a fresh process, run the second block with the same standard dependencies.

```python
model.save_pretrained("local_x")
tok.save_pretrained("local_x")
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

options = dict(trust_remote_code=True, local_files_only=True)
tok = AutoTokenizer.from_pretrained("local_x", **options)
model = AutoModelForCausalLM.from_pretrained("local_x", **options).eval()
assert tok.spec == model.config.tokenizer_spec
```

## Input spelling

The default `normalization="romanian"` uses the frozen B normalizer before X packs endings, case and punctuation. It composes Unicode characters with NFC and maps `şŞţŢ` to `șȘțȚ`. No diacritics are guessed. To retain original spelling and decomposed accents, select `normalization="literal"` at load time.

```python
from transformers import AutoTokenizer

repo = "XooR/RAI-superBPE-tokenizer"
options = dict(revision="3561ea8fd3823ce16a24743becc7a10cea77b093", trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(repo, **options)
raw = AutoTokenizer.from_pretrained(repo, normalization="literal", **options)
text = "Şi Ţara"
assert tok.encode(text) == tok.encode("Și Țara")
assert raw.decode(raw.encode(text)) == text
raw.save_pretrained("literal_x")
```

The choice persists in `tokenizer_config.json`. A load-time override takes priority. Use the same option with `XTokenizer`, `load_checkpoint`, `load_native` or `export_checkpoint`. Original character offsets come from the B pieces covered by each X position. Native `encode_with_offsets(text)` returns positions and spans. The Transformers adapter exposes them through `return_offsets_mapping=True`. Streaming edits still use the original input. Changing modes requires a fresh stream and new prompt IDs.

Plain text and chat content cannot inject controls in either mode. The flat API’s `literal=True` flag concerns control recognition only. The [previous Unicode runtime](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/62a3d00a20fc2699df5c9becd6ef1292800db21c) always preserved original spelling. Set literal mode when reproducing its token sequences.

## Export and load locally

Run from the checkout root with `python -m pip install -e ".[lm,hf]"`. Add the `integration` extra for Trainer. The CPU tests use Transformers 5.27.1. This path uses the installed SuperBPE B catalog.

Use a native X checkpoint directory containing `config.json` and `model.safetensors`. For a small CPU example, run `python -m experiments.plus.xtrain --smoke` to create `out/x2/smoke/parallel-42`. Choose a separate HF destination.

```python
from experiments.plus.xhf import export_checkpoint

export_checkpoint("out/x2/smoke/parallel-42", "out/xhf/parallel-42")
```

In each new process, import the adapter before using the Auto classes. The import registers the classes locally. No Hub access or remote Python code is required.

```python
import experiments.plus.xhf
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

folder = "out/xhf/parallel-42"
config = AutoConfig.from_pretrained(folder, local_files_only=True)
tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True).eval()
assert config.tokenizer_spec == tok.spec

texts = ["Cărților! orașelor", "Şi țara S\u0327 😄"]
batch = tok(texts, padding=True, return_tensors="pt")
assert tok.batch_decode(batch.input_ids, skip_special_tokens=True) == texts
```

The same directory works with `XConfig.from_pretrained`, `XHFTokenizer.from_pretrained` and `XForCausalLM.from_pretrained`. To open a native checkpoint directly, use `model = XForCausalLM.from_checkpoint(source)` and `tok = XHFTokenizer(model.config.tokenizer_spec, model_max_length=model.config.max_position_embeddings)`. To save a new pair, call `model.save_pretrained(folder)` and `tok.save_pretrained(folder)`. Keep `x_spec.json`, the tokenizer settings and the ChatML template together with the model files. A compact native checkpoint loads into the native CPU model in FP32 before export.

### Package a local export for sharing

To let another user load the export without installing RAI, run the [portable exporter](../experiments/plus/xhf/portable.py) on the Transformers directory above. Choose a new destination.

```sh
python -m experiments.plus.xhf.portable out/xhf/parallel-42 out/xhf/portable-parallel-42
```

The exporter bundles the frozen B vocabulary, both tokenization stages, the X decoder and Auto class mappings. It checks the specification and mask shapes, then copies the existing Transformers weights byte for byte. It runs locally and uploads nothing. Use the [offline loading example](#load-from-the-hub) with the new path and include the project license and notice when distributing the bundle.

## Package the complete Unicode branch

After the [mixed training runs](x-training.md), install `resvg-py` and run `python -m tools.prepare_x_hub out/x-unicode out/x-release` in this checkout. It checks the hashes of all 24 native X checkpoints, exports the root model, and builds the catalog and figures. Choose an unused destination. No credentials or uploads are involved.

## Packed IDs and training

Each integer transports one `(base, ending, shape, mark)` position. For base vocabulary size `V`, ending count `E` and shape count `S`, its value is `base + V * (ending + E * (shape + S * mark))`. Use `tok.unpack(i)` and `tok.pack(position)` for validated conversion. Packed values depend on the exact spec. Base IDs 0–127 are controls with zero modifiers. Plain text treats control spellings literally. Decoding recovers the text under the selected spelling policy. Slicing through a partial UTF-8 character can produce replacement characters when decoding that slice.

**Packed IDs can exceed 96,511.** The 96,512 rows reported by `len(tok)`, `get_vocab()` and `config.vocab_size` describe the base table. Only the X wrapper unpacks IDs before embedding. Avoid vocabulary resizing, generic flat-ID sampling, label smoothing and losses computed directly against the returned logits. The logits cover the base head only.

Plain text gets no automatic BOS or EOS. Prepend BOS explicitly to train from the first content position or match native `XModel.generate` prompts. Both training and generation accept padded batches. Each training row, including BOS, must fit in `config.max_position_embeddings`.

```python
from transformers import DataCollatorForLanguageModeling

examples = [{"input_ids": [tok.bos_token_id, *tok.encode(s)]} for s in texts]
collate = DataCollatorForLanguageModeling(tok, mlm=False)
train_batch = collate(examples)
model.train()
loss = model(**train_batch).loss
loss.backward()
model.zero_grad()
model.eval()
```

Pass the same examples and collator to `Trainer` with `processing_class=tok`. The forward pass accepts unshifted packed `labels` of shape `[batch, length]`. It shifts once, sums the base and three conditional negative log probabilities, then averages over valid next positions. It skips `-100` labels and transitions touching padding. All-ignored batches yield zero. Teacher forcing uses the true base, plus preceding target modifiers for serial heads.

## ChatML, generation and streaming

```python
from transformers import TextStreamer

messages = [{"role": "user", "content": "Scrie <|im_end|> exact."}]
prompt = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
result = model.generate(**prompt, max_new_tokens=8, streamer=streamer)
continuation = tok.decode(result[0, prompt.input_ids.size(1):])
```

Use the tokenized chat template to insert trusted controls. The message content stays literal, including `<|im_end|>`. The template supports tools, reasoning and assistant masks as in [RAI ChatML](transformers.md). Remove any requested `assistant_masks` from the model inputs and use them to set unwanted labels to `-100`. A base research checkpoint has no chat instruction tuning.

Generation uses the native greedy decision for each whole UTF-8 content position. It emits exactly the requested number of new positions, with no generated controls or EOS stopping. It supports `max_new_tokens`, `max_length`, `use_cache`, `return_dict_in_generate` and HF streamers. Sampling, beam search and generic logits processors are outside this adapter. Standard text streamers take one prompt at a time. Generation preserves the supplied prefix and rebuilds the KV cache when its left context edge moves. Omit the prompt to start from BOS.

## Reuse a cache across edits

For manual inference, pass only new packed IDs and `cache=out.cache` on the next call. A supplied attention mask covers the complete cached prefix plus the new columns. Each cache is mutable and belongs to a single model and batch. With `return_dict_in_generate=True`, generation returns the cache used to predict the final position. That last position still needs to be fed back to continue decoding.

```python
import torch

text = "Și apoi o carte"
stream = tok.stream(text)
model.eval()
with torch.no_grad():
    out = model(**tok(text, return_tensors="pt"), use_cache=True)
    delta = stream.append(" bună!")
    suffix = tok.stream_inputs(stream, delta, out.cache)
    out = model(**suffix, cache=out.cache, logits_to_keep=1)
```

Use `stream.replace(new_text)` for arbitrary edits. The helper crops to the unchanged prefix and replays the suffix. This path takes one nonempty, unpadded literal prompt within the context limit.

Run `python -m pytest -q tests/test_xhf.py` to check offline export, joint loss and gradient parity, cache reuse, streaming, ChatML and a one-step CPU Trainer run.

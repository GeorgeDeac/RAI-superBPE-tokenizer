# Structured SuperBPE+ X with Transformers

Use this adapter with the [SuperBPE+ X decoder](../experiments/plus/xmodel.py) and its matching [codec](../experiments/plus/xcodec.py). It supports the original, learned and adaptive specs, with serial or parallel modifier heads. The [standard SuperBPE adapter](transformers.md) remains the entry point for flat B checkpoints.

Run from the checkout root with `python -m pip install -e ".[lm,hf]"`. Add the `integration` extra for Trainer. The CPU tests use Transformers 5.27.1. The X modules and the installed SuperBPE B catalog are required at load time.

## Export and load locally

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

## Packed IDs and training

Each integer transports one `(base, ending, shape, mark)` position. For base vocabulary size `V`, ending count `E` and shape count `S`, its value is `base + V * (ending + E * (shape + S * mark))`. Use `tok.unpack(i)` and `tok.pack(position)` for validated conversion. Packed values depend on the exact spec. Base IDs 0–127 are controls with zero modifiers. Plain text preserves original UTF-8 bytes and treats control spellings literally. Slicing through a partial UTF-8 character can produce replacement characters when decoding that slice.

**Packed IDs can exceed 95,999.** The 96,000 rows reported by `len(tok)`, `get_vocab()` and `config.vocab_size` describe the base table. Only the X wrapper unpacks IDs before embedding. Avoid vocabulary resizing, generic flat-ID sampling, label smoothing and losses computed directly against the returned logits. The logits cover the base head only.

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

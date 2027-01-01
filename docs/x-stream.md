# Streaming SuperBPE+ X

[XStream](../experiments/plus/xstream.py) tracks literal Unicode text as
four-field [X positions](plus-x.md). An edit can change a suffix, a word
boundary or just a punctuation field. Compare all four fields before reusing
model state.

## Editing a prompt

```python
from experiments.plus.xcodec import XTokenizer
from experiments.plus.xstream import XStream

tok = XTokenizer()
prompt = XStream(tok, "La Iași. Ana")
positions = prompt.positions
delta = prompt.append("!")
assert delta.removed == 1
delta.apply(positions)
assert positions == tok.encode("La Iași. Ana!")

prompt.replace("La Iași. Ana?").apply(positions)
assert tok.decode(positions) == "La Iași. Ana?"
```

Each delta retains the longest identical prefix (`keep`), discards
`removed` positions and appends `added`. Apply it once to the previous
sequence. `encoded_chars` counts Unicode characters passed to the tokenizer
for this update. `XStream.append_batch(streams, chunks)` returns one delta per
stream in order. The streams must be distinct and share a tokenizer.

**What bounds the work?** An append only re-encodes the unfinished segment
plus the new chunk. X uses the [B streaming checks](../src/rai_superbpe/stream.py)
for the split rule and merge vocabulary. Safe cuts follow a sentence mark
(`.`, `!`, `?`, `:` or `;`) before a space and a recognized letter, or a newline
before a recognized letter. The letter must be ASCII or in the Romanian
letter set used by B's streaming rule. The mark stays with the preceding word
and no lexical X span can cross the cut. `committed` counts positions safe
against future appends. Matching positions beyond that count can still be
reused until a delta rolls them back.

There is **no fixed rollback bound** for arbitrary text. Without a verified cut,
the open segment can grow to the whole prompt. `replace(text)` always encodes
the entire replacement, then finds the common prefix. It can revise committed
positions. The stream retains all positions plus the open text.

Literal input bypasses normalization. Even a split `<|im_end|>` stays content.
Use `tok.decode(positions)` for the whole prompt because an individual input
piece can contain only part of a UTF-8 character. Model controls use explicit
positions with a base below 128 and all modifiers zero.

## Incremental decoding

```python
from benchmarks.model import ModelConfig
from experiments.plus.xmodel import XModel
from experiments.plus.xstream import XSession, greedy_batch

net = XModel(ModelConfig(), tok).eval()  # Random weights for this API example
session = XSession(net, tok, "La Iași. Ana")
session.append("!")
for position in session.generate(8):
    print(tok.piece(position).decode(), end="", flush=True)

rows = tok.encode_batch(["Ana", "Cărților!", ""])
for step in greedy_batch(net, rows, 8):
    assert len(step) == len(rows)
```

`XSession` preloads a literal prompt. Call `session.append` or `session.replace`
to edit it. Each edit discards the generated continuation and reuses the
longest matching prefix of the current model window. Pure truncation replays
the last retained position to recover its final hidden state. Successive
`generate` calls continue the same output. The last sampled position enters
the cache when the next step requests it. Generated positions are fed back
directly since decoding and encoding the bytes again can change their tuples.

Both helpers prepend BOS and yield only new positions. The greedy model
selects whole UTF-8 content pieces and their modifiers. The batch helper
accepts encoded prompts without BOS, left-pads shorter rows and yields one
list in prompt order per step. Once a window exceeds `net.cfg.seq_len`, the
helpers rebuild from the last context-length positions, matching full
recomputation. Dropping only the oldest K/V would leave later hidden states
conditioned on the evicted history. The longest row determines when the
batch rebuilds.

## Low-level cache

```python
import torch
from experiments.plus.compositional import Position
from experiments.plus.xstream import cached_hidden

x = torch.tensor([[Position(0), *positions]])
first, cache = cached_hidden(net, x[:, :2])
rest, cache = cached_hidden(net, x[:, 2:], cache)
torch.testing.assert_close(torch.cat([first, rest], dim=1), net.hidden(x))
cache.crop(2)
assert cache.get_seq_length() == 2
```

Pass **only new inputs** as a nonempty `torch.long` tensor of shape
`[batch, new, 4]` on the model device. This entry point adds no controls.
It returns detached hidden states after final normalization, shaped
`[batch, new, width]`, and the updated `XCache`. Use the ordinary model
forward pass for training. Keep weights, precision and device fixed for the
life of a cache. Each cache belongs to one request or batch.

An optional `attention_mask` has shape `[batch, past + new]`, with one for
visible inputs. Keep its cached prefix unchanged. Padding takes physical
columns but contributes neither keys nor rotary position increments. Masked
outputs are zero. Omitting the mask on later calls adds visible columns.
`get_seq_length()` includes padding. `crop(n)` retains that many columns,
`crop(-n)` removes the last n, and `reorder_cache(beam_idx)` selects or
duplicates batch rows. Crop before changing previously cached inputs.

K/V storage is allocated on first use and bounded by
`2 × layers × batch × context × KV heads × head width` elements. The cache
stores rotated keys and values at the original grouped-query head count.
Single-step decoding shares these buffers across the query heads in each
group. Cropping changes the write position without reallocating. The
low-level API raises on context overflow.

## CPU measurement

The timings below are for the historical 96k B checkpoints. For B Unicode, use the [current cached decoder measurements](../reports/structured/mixed/README.md#decoding-and-small-task-probes).

The two seed-42 mixed-domain proxy checkpoints produced **identical greedy
tuples on all 32 steps** with and without caching, checked separately for
each checkpoint. The prompt was the complete [toy text](../data/toy.txt).
Times include BOS, prompt prefill and all four output decisions, excluding
tokenization and model loading.

| Model | Prompt positions before BOS | Full median | Cached median | Speedup |
| --- | ---: | ---: | ---: | ---: |
| [SuperBPE+ X](../reports/x2/cache-serial.json) | 180 | 2.147 s | 1.090 s | 1.97× |
| [SuperBPE+ X parallel](../reports/x2/cache-parallel.json) | 181 | 1.965 s | 0.926 s | 2.12× |

These are five timed runs per path after warmup, alternating execution order,
on one AMD Ryzen 9 3900X CPU thread with PyTorch 2.8.0 and FP32 execution.
Both models used four layers, width 256 and context 384. This is a shared
machine and a single prompt, entirely within context. The timing measures
cache reuse for each model and does not isolate a difference between heads.

From the repository root with the `lm` extra installed and `src` on
`PYTHONPATH`, run the following against local training outputs.

```sh
python -m experiments.plus.xstream --checkpoint out/x2/proxy/X-42
python -m experiments.plus.xstream --checkpoint out/x2/proxy/parallel-42
python -m pytest -q tests/test_xstream.py
```

The benchmark prints the weight digest, individual timings and medians. Omit
`--checkpoint` for a seed-42 random-weight check without training artifacts.

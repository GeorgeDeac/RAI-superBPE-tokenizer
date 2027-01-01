# Streaming SuperBPE+ X

[XStream](../experiments/plus/xstream.py) tracks Unicode text as four-field
[X positions](plus-x.md). By default, `XTokenizer()` uses the Romanian
normalization of SuperBPE B Unicode. It composes decomposed characters with
NFC and maps legacy `ŞşŢţ` to `ȘșȚț`. Use `XTokenizer(normalization="literal")`
to preserve the original UTF-8 bytes. Choose one policy per stream.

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

# A combining mark can arrive in a later chunk.
source = "Ştiri. S"
news = XStream(tok, source)
news.append("\u0327i")
assert news.positions == tok.encode(source + "\u0327i")
assert tok.decode(news.positions) == "Știri. Și"

literal = XTokenizer(normalization="literal")
raw = XStream(literal, source)
raw.append("\u0327i")
assert literal.decode(raw.positions) == source + "\u0327i"
```

Each delta retains the longest identical prefix (`keep`), discards
`removed` positions and appends `added`. Apply it once to the previous
sequence. Compare all four fields before reusing model state. A punctuation
edit alone can change a position. `XStream.append_batch(streams, chunks)`
returns one delta per stream in order. The streams must be distinct and share
a tokenizer.

Cuts and `encoded_chars` use **original Unicode character counts**. The
stream keeps the unfinished source text and encodes it together with the next
chunk. This lets a combining mark revise the preceding letter. Replacing
`Ș` with `S\u0327` in Romanian mode keeps the same positions while updating
the source for the next append. For source offsets of individual positions,
call `tok.encode_with_offsets(source_text)` on the full edited text.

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

Both policies treat marker spellings such as `<|im_end|>` as ordinary
content, even across chunks. Model controls require explicit positions with a
base below 128 and all modifiers zero. Decode the whole prompt because an
input piece can contain only part of a UTF-8 character. The result equals
`tok.normalize(source_text)`, which returns the original string in literal mode.

## Incremental decoding

```python
from benchmarks.model import ModelConfig
from experiments.plus.xmodel import XModel
from experiments.plus.xstream import XSession, greedy_batch

cfg = ModelConfig(vocab_size=len(tok.pieces))
net = XModel(cfg, tok).eval()  # Random weights for this API example
session = XSession(net, tok, "La Iași. Ana")
session.append("!")
for position in session.generate(8):
    print(tok.piece(position).decode(), end="", flush=True)

rows = tok.encode_batch(["Ana", "Cărților!", ""])
for step in greedy_batch(net, rows, 8):
    assert len(step) == len(rows)
```

`XSession` preloads text using the supplied tokenizer. For a trained model,
`load_checkpoint(directory, normalization="literal")` returns the model and
a byte-preserving tokenizer. Omit the keyword for Romanian normalization.
Call `session.append` or `session.replace` to edit the prompt. Each edit
discards the generated continuation and reuses the longest matching prefix
of the current model window. Pure truncation replays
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

For each seed-42 [B Unicode proxy checkpoint](../reports/structured/mixed/proxy.json)
with 96,512 base IDs, cached and full decoding produced **identical greedy
tuples on all 32 steps**. The benchmark used the default Romanian policy on
the complete [toy text](../data/toy.txt), which was already normalized.
Times include BOS, prompt prefill and all four output decisions, excluding
tokenization and model loading.

| Model | Prompt positions before BOS | Full median | Cached median | Speedup |
| --- | ---: | ---: | ---: | ---: |
| [SuperBPE+ X](../reports/structured/mixed/cache-serial.json) | 180 | 1.163 s | 0.501 s | 2.32× |
| [SuperBPE+ X parallel](../reports/structured/mixed/cache-parallel.json) | 181 | 1.264 s | 0.565 s | 2.24× |

These are five timed runs per path after warmup, alternating execution order,
on one AMD Ryzen 9 3900X CPU thread with PyTorch 2.8.0 and FP32 execution.
Both models used four layers, width 256 and context 384. This is a shared
machine and a single prompt, entirely within context. Compare cached and
full times within each row. See also the [GPU timings](../reports/structured/mixed/README.md#decoding-and-small-task-probes)
and the archived 96k [serial](../reports/x2/cache-serial.json) and
[parallel](../reports/x2/cache-parallel.json) runs.

From the repository root with the `lm` extra installed and `src` on
`PYTHONPATH`, run the following against [local training outputs](x-training.md).

```sh
python -m experiments.plus.xstream --checkpoint out/x-unicode/proxy/X-42
python -m experiments.plus.xstream --checkpoint out/x-unicode/proxy/parallel-42
python -m pytest -q tests/test_xstream.py
```

The benchmark prints the checkpoint and prompt digests, tokenizer settings,
individual timings and medians. Add `--out path.json` to save a copy or
`--normalization literal` to bypass normalization. Omit `--checkpoint` for
a seed-42 random-weight check without training artifacts.

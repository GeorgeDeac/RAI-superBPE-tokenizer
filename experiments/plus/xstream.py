"""Exact edits of X prompts and inference-only, request-local X model caches."""
from __future__ import annotations

from dataclasses import dataclass

from rai_superbpe.stream import _ANCHOR, _can_cut

from .compositional import Position


@dataclass(frozen=True)
class PositionDelta:
    """Keep a prefix of the previous encoding and replace everything after it."""

    keep: int
    removed: int
    added: tuple[Position, ...]
    encoded_chars: int

    def apply(self, positions):
        if len(positions) != self.keep + self.removed:
            raise ValueError("Expected the previous position sequence")
        positions[self.keep:] = self.added


def _common(old, new, start=0):
    n = 0
    while n < len(new) and start + n < len(old) and old[start + n] == new[n]:
        n += 1
    return n


class XStream:
    """Editable content under one normalization policy. Text never inserts controls."""

    def __init__(self, tokenizer, text=""):
        self.tokenizer = tokenizer
        self._normalization = tokenizer.normalization
        b = tokenizer.b
        if not hasattr(b, "_stream_anchors"):
            b._stream_anchors = _can_cut(b)
        self._positions = []
        self._sealed = 0
        self._open = ""
        self.append(text)

    @property
    def positions(self):
        return self._positions.copy()

    @property
    def committed(self):
        return self._sealed

    def append(self, text):
        return self.append_batch([self], [text])[0]

    def replace(self, text):
        """Edit arbitrarily, retaining the longest equal prefix of complete tuples."""
        return self._update([self], [text], replace=True)[0]

    @staticmethod
    def append_batch(streams, chunks):
        """Use one batch encode for independent streams sharing a tokenizer."""
        return XStream._update(streams, chunks, replace=False)

    @staticmethod
    def _update(streams, chunks, *, replace):
        if len(streams) != len(chunks) or len(set(streams)) != len(streams):
            raise ValueError("Expected one chunk per distinct stream")
        if not streams:
            return []
        tok = streams[0].tokenizer
        plans, texts = [], []
        for state, chunk in zip(streams, chunks, strict=True):
            if state.tokenizer is not tok:
                raise ValueError("Mixed X tokenizers")
            if state._normalization != tok.normalization:
                raise ValueError("Cannot change normalization within an X stream")
            if not isinstance(chunk, str):
                raise TypeError("Expected Unicode text")
            if not chunk and not replace:
                plans.append(None)
                continue
            # Keep source coordinates throughout. A later combining mark can
            # revise a previous starter, even when the last edit changed no IDs.
            text = chunk if replace else state._open + chunk
            cut = 0
            # The B boundary ends both an X span and a normalization segment.
            # Split the source here, then let encode_batch normalize each part.
            if tok.b._stream_anchors:
                for match in _ANCHOR.finditer(text):
                    cut = match.end()
            if cut:
                texts.append(text[:cut])
            texts.append(text[cut:])
            plans.append((text, cut))

        rows = iter(tok.encode_batch(texts)) if texts else iter(())
        changes = []
        for state, plan in zip(streams, plans, strict=True):
            old = state._positions
            if plan is None:
                changes.append(PositionDelta(len(old), 0, (), 0))
                continue
            text, cut = plan
            left = next(rows) if cut else []
            new = left + next(rows)
            start = 0 if replace else state._sealed
            same = _common(old, new, start)
            keep = start + same
            delta = PositionDelta(keep, len(old) - keep, tuple(new[same:]), len(text))
            delta.apply(old)
            state._sealed = start + len(left)
            state._open = text[cut:]
            changes.append(delta)
        return changes


class XCache:
    """Full-context, unexpanded per-layer K/V buffers allocated on first use."""

    def __init__(self):
        self._length = 0
        self._net = None
        self._kv = []
        self._valid = None

    def get_seq_length(self, layer_idx=0):
        return self._length

    def crop(self, n):
        """Retain n physical columns, or discard the last -n for negative n."""
        if n < 0:
            n += self._length
        if not 0 <= n <= self._length:
            raise ValueError("Invalid cache prefix length")
        self._length = n

    def reorder_cache(self, beam_idx):
        """Select or duplicate rows for beam search, including their padding."""
        self._kv = [(k.index_select(0, beam_idx), v.index_select(0, beam_idx))
                    for k, v in self._kv]
        if self._valid is not None:
            self._valid = self._valid.index_select(0, beam_idx)
        self._batch = beam_idx.numel()

    def _write(self, layer, k, v, end):
        if layer == len(self._kv):
            shape = (self._batch, k.size(1), self._net.cfg.seq_len, k.size(-1))
            self._kv.append((k.new_empty(shape), v.new_empty(shape)))
        keys, values = self._kv[layer]
        if (keys.dtype, values.dtype) != (k.dtype, v.dtype):
            raise ValueError("Precision changed within a cache")
        keys[:, :, self._length:end].copy_(k)
        values[:, :, self._length:end].copy_(v)
        return keys[:, :, :end], values[:, :, :end]

    def _prepare(self, net, x, attention_mask):
        import torch
        from benchmarks.model import build_rope

        cfg = net.cfg
        batch, size, _ = x.shape
        past, end = self._length, self._length + size
        if end > cfg.seq_len:
            raise ValueError("Context exceeded")
        if attention_mask is not None and attention_mask.shape != (batch, end):
            raise ValueError("Expected attention_mask with shape [batch, past + new]")
        if self._net is None:
            self._rope = build_rope(cfg.seq_len, cfg.n_embd // cfg.n_head, cfg.rope_theta, x.device)
            self._net, self._batch = net, batch
        if self._net is not net or batch != self._batch or x.device != self._rope[0].device:
            raise ValueError("Cache belongs to a different model, batch or device")
        if attention_mask is not None and self._valid is None:
            self._valid = torch.ones((batch, cfg.seq_len), dtype=torch.bool, device=x.device)

        if self._valid is None:
            cos, sin = (table[:, :, past:end] for table in self._rope)
            mask = None
        else:
            # A cropped cache retains its prefix mask. Omitting the mask on
            # later decode steps appends visible columns, preserving padding.
            valid = self._valid[:, :end]
            valid[:, past:] = True if attention_mask is None else attention_mask[:, past:]
            pos = valid.long().cumsum(-1)[:, past:].sub(1).clamp_min_(0)
            cos, sin = (table[0, 0][pos][:, None] for table in self._rope)
            mask = valid[:, None, None, :]
        # SDPA's built-in causal triangle is top-left aligned. A cached chunk
        # instead has "past" visible columns before its own causal triangle.
        causal = size > 1 and not past and mask is None
        if size > 1 and not causal:
            triangle = torch.ones((size, end), device=x.device, dtype=torch.bool).tril_(past)
            mask = triangle if mask is None else mask & triangle
        return cos, sin, mask, causal


def cached_hidden(net, x, cache=None, attention_mask=None):
    """Append LongTensor [B,T,4] to an XCache. Return normalized [B,T,D] and cache.

    Only pass new positions. The optional [B,past+T] mask uses 1 for valid
    positions. Cached columns are immutable until cropped. Use net.hidden for
    training or any computation that requires gradients.
    """
    import torch
    from torch.nn import functional as F
    from benchmarks.model import apply_rope

    if x.ndim != 3 or x.size(-1) != 4 or x.dtype != torch.long or not x.numel():
        raise ValueError("Expected nonempty LongTensor [batch, new, 4]")
    if net.training and net.cfg.dropout:
        raise ValueError("Call eval() before caching a model with dropout")
    if cache is None:
        cache = XCache()
    b, t, _ = x.shape
    end = cache.get_seq_length() + t
    # A caller may prefill in inference_mode() and later resume outside it.
    # Updates to buffers allocated there must also run in inference mode.
    with torch.inference_mode():
        cos, sin, mask, causal = cache._prepare(net, x, attention_mask)
        h = net.embed(x)
        for i, block in enumerate(net.blocks):
            a = block.attn
            z = block.norm1(h)
            q = a.wq(z).view(b, t, a.n_head, a.head_dim).transpose(1, 2)
            k = a.wk(z).view(b, t, a.n_kv_head, a.head_dim).transpose(1, 2)
            v = a.wv(z).view(b, t, a.n_kv_head, a.head_dim).transpose(1, 2)
            q = apply_rope(a.q_norm(q), cos, sin)
            k = apply_rope(a.k_norm(k), cos, sin)
            k, v = cache._write(i, k, v, end)
            if t == 1:
                # All queries in a KV group see the same keys and mask. Fold
                # them into the query length to avoid expanding the KV history.
                q = q.reshape(b, a.n_kv_head, a.n_rep, a.head_dim)
            elif a.n_rep > 1:
                k = k.repeat_interleave(a.n_rep, dim=1)
                v = v.repeat_interleave(a.n_rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            y = y.reshape(b, a.n_head, t, a.head_dim).transpose(1, 2).reshape(b, t, -1)
            h = h + a.wo(y)
            h = h + block.mlp(block.norm2(h))
    # Return ordinary detached tensors for callers running the output heads
    # outside inference_mode(). Padded outputs match the compact HF path.
    with torch.no_grad():
        h = net.norm_f(h)
        if attention_mask is not None:
            h.masked_fill_(~cache._valid[:, end-t:end, None], 0)
    cache._length = end
    return h, cache


_BOS, _PAD = Position(0), Position(2)


def _prompt(row, limit):
    return list(row[-limit:]) if len(row) >= limit else [_BOS, *row]


class XSession:
    """One editable text prompt and its current greedy continuation."""

    def __init__(self, net, tokenizer, text=""):
        if net.base_name != tokenizer.base_name or net.spec != tokenizer.spec:
            raise ValueError("X session requires the model's tokenizer")
        self.net = net
        self.prompt = XStream(tokenizer, text)
        self.cache = XCache()
        self._window = []
        self._refresh()

    def _prefill(self, window, keep):
        import torch

        self.cache.crop(keep)
        x = torch.tensor([window[keep:]], device=self.net.tok_emb.weight.device)
        h, self.cache = cached_hidden(self.net, x, self.cache)
        self._last = h[:, -1]
        self._window = window

    def _refresh(self):
        self._pending = None
        window = _prompt(self.prompt._positions, self.net.cfg.seq_len)
        keep = _common(self._window, window)
        if keep == len(window) == len(self._window):
            return
        # A pure truncation needs one position replayed for its final hidden
        # state. K/V alone cannot reconstruct that vector.
        self._prefill(window, min(keep, len(window) - 1))

    def append(self, text):
        """Append source text, discarding the generated continuation."""
        delta = self.prompt.append(text)
        self._refresh()
        return delta

    def replace(self, text):
        """Replace the source text, discarding the generated continuation."""
        delta = self.prompt.replace(text)
        self._refresh()
        return delta

    def generate(self, steps):
        """Yield one new Position at a time. Repeated calls continue decoding."""
        import torch

        if steps < 0:
            raise ValueError("Expected a nonnegative number of positions")
        for _ in range(steps):
            if self._pending is not None:
                # Shifting the left edge changes every retained layer state.
                if len(self._window) == self.net.cfg.seq_len:
                    self._prefill(self._window[1:] + [self._pending], 0)
                else:
                    self._prefill(self._window + [self._pending], len(self._window))
            with torch.no_grad():
                self._pending = Position(*self.net.next_position(self._last)[0].tolist())
            yield self._pending


def greedy_batch(net, prompts, steps):
    """Yield one list of new Positions per step, in encoded prompt order."""
    import torch

    if steps < 0:
        raise ValueError("Expected a nonnegative number of positions")
    limit = net.cfg.seq_len
    windows = [_prompt(row, limit) for row in prompts]
    if not windows:
        return
    device = net.tok_emb.weight.device
    width = max(map(len, windows))
    cache = XCache()
    for _ in range(steps):
        if cache.get_seq_length() == limit:
            # Rebuild even the shorter padded rows at the same physical width.
            cache.crop(0)
        mask = None
        if not cache.get_seq_length():
            pads = [width - len(row) for row in windows]
            x = torch.tensor([[_PAD] * pad + row for pad, row in zip(pads, windows, strict=True)],
                             device=device)
            if any(pads):
                mask = torch.arange(width, device=device) >= torch.tensor(pads, device=device)[:, None]
        else:
            x = chosen[:, None]
        with torch.no_grad():
            h, cache = cached_hidden(net, x, cache, mask)
            chosen = net.next_position(h[:, -1])
        positions = [Position(*values) for values in chosen.tolist()]
        for row, pos in zip(windows, positions, strict=True):
            row.append(pos)
            if len(row) > limit:
                del row[0]
        width = min(width + 1, limit)
        yield positions


def main(argv=None):
    """CPU comparison including prompt prefill and every greedy head."""
    import argparse
    import json
    from pathlib import Path
    from statistics import median
    from time import perf_counter

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_model
    from benchmarks.common import ROOT, sha, write
    from benchmarks.model import ModelConfig
    from .compositional import resolve_base
    from .xcodec import XTokenizer
    from .xmodel import XModel, load_checkpoint

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        help="X checkpoint directory or original small serial X .safetensors file")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--normalization", choices=("romanian", "literal"), default="romanian")
    parser.add_argument("--out", type=Path, help="Also write the JSON measurements to this file")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.repeats < 1:
        parser.error("Use positive steps and repeats")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    path = args.checkpoint
    if path and path.is_dir():
        net, tok = load_checkpoint(path, normalization=args.normalization)
        if not isinstance(net, XModel):
            parser.error("Expected an X checkpoint")
        path = path / "model.safetensors"
    else:
        vocab = None
        if path:
            # Original serial snapshots predate config.json. Tied weights
            # can be saved under either name, depending on the writer.
            with safe_open(path, framework="pt", device="cpu") as weights:
                key = "tok_emb.weight" if "tok_emb.weight" in weights.keys() else "lm_head.weight"
                vocab = weights.get_slice(key).get_shape()[0]
        tok = XTokenizer(base_name=resolve_base(vocab_size=vocab), normalization=args.normalization)
        net = XModel(ModelConfig(vocab_size=len(tok.pieces)), tok, parallel=path is None).eval()
        if path:
            load_model(net, str(path))
    source = ROOT / "data/toy.txt"
    prompt = tok.encode(source.read_bytes().decode())

    def full():
        row = [_BOS, *prompt]
        for _ in range(args.steps):
            x = torch.tensor([row[-net.cfg.seq_len:]])
            row.append(Position(*net.next_position(net.hidden(x)[:, -1])[0].tolist()))
        return row[-args.steps:]

    def cached():
        return [batch[0] for batch in greedy_batch(net, [prompt], args.steps)]

    timings = {"full": [], "cached": []}
    with torch.inference_mode():
        expected = full()
        for i in range(args.repeats + 1):
            for run in ((cached, full) if i % 2 == 0 else (full, cached)):
                start = perf_counter()
                positions = run()
                seconds = perf_counter() - start
                if positions != expected:
                    raise ValueError(f"{run.__name__} changed greedy positions")
                if i:
                    timings[run.__name__].append(seconds)
    medians = {k: median(v) for k, v in timings.items()}
    result = dict(torch=torch.__version__, device="cpu", threads=1, dtype=str(net.tok_emb.weight.dtype),
                  checkpoint_sha256=sha(path) if path else None, parallel=net.parallel,
                  base_name=tok.base_name, vocab_size=len(tok.pieces), tokenizer=tok.mode,
                  normalization=tok.normalization, prompt="data/toy.txt", prompt_sha256=sha(source),
                  prompt_positions=len(prompt), steps=args.steps, identical=True,
                  seconds=timings, median_s=medians, speedup=medians["full"] / medians["cached"])
    if args.out:
        write(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

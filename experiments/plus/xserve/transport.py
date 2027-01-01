"""One private CPU mapping per local engine, with one active sequence."""
from __future__ import annotations

import torch

from ..compositional import Position


def slots(path, vocab_size):
    # Profiling can feed synthetic indices from anywhere in the transport vocabulary.
    return torch.from_file(str(path), shared=True, size=4 * vocab_size, dtype=torch.long,
                           device="cpu").view(vocab_size, 4)


def embed(model, input_ids):
    ids = input_ids.to(device="cpu", dtype=torch.long)
    positions = model.slots.index_select(0, ids).to(input_ids.device)
    model.next_slot = int(ids[-1]) + 1
    return model.x.embed(positions)


def logits(model, hidden):
    """Publish the complete greedy prediction before the engine sees its handle."""
    x = model.x
    values = x.next_position(hidden)
    # A dummy run during engine initialization can have synthetic inputs.
    handle = getattr(model, "next_slot", 0) % x.cfg.vocab_size
    model.slots[handle].copy_(values[-1])
    out = torch.full((len(hidden), x.cfg.vocab_size), -torch.inf,
                     device=hidden.device, dtype=torch.float32)
    out[:, handle] = 0
    return out


def put_prompt(table, tok, prompt, steps, context):
    """Normalize text through its codec. Already-encoded tuples pass through unchanged."""
    if steps < 0:
        raise ValueError("Negative step count")
    if isinstance(prompt, str):
        row = tok.encode(prompt)
    else:
        row = list(prompt)
        for pos in row:
            if not isinstance(pos, Position) or not all(type(v) is int for v in pos):
                raise ValueError("Expected X positions")
            if 0 <= pos.base < 128:
                if any(pos[1:]):
                    raise ValueError("A control position cannot have modifiers")
            else:
                tok.piece(pos)
    count = 1 + len(row)
    if count + steps > context:
        raise ValueError("Prompt, BOS and continuation exceed the engine context")
    table[:count] = torch.tensor([Position(0), *row], device="cpu")
    table[count:count + steps].zero_()
    restored = [Position(*p) for p in table[1:count].tolist()]
    if restored != row or (isinstance(prompt, str) and tok.decode(restored) != tok.normalize(prompt)):
        raise ValueError("Prompt did not round-trip through X slots")
    return list(range(count))


def unpack(table, tok, start, steps, handles):
    """Validate both the native engine stream and the worker's writes."""
    expected = start
    for handle in handles:
        if handle != expected or expected >= start + steps:
            raise RuntimeError("Unexpected X position handle")
        pos = Position(*table[handle].tolist())
        if not 128 <= pos.base < len(tok.complete) or not tok.complete[pos.base]:
            raise RuntimeError("Missing or incomplete X prediction")
        tok.piece(pos)  # Reject disallowed or out-of-range modifiers.
        yield pos
        expected += 1
    if expected != start + steps:
        raise RuntimeError("Truncated X generation")

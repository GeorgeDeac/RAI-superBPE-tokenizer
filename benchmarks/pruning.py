"""Match non-special vocabulary sizes on WMT16 without fitting on the test set."""
from __future__ import annotations

from bisect import bisect_right
from copy import copy
import json

import numpy as np
from tokenizers import Tokenizer

from rai_superbpe import B96, SuperBPE, raw_batch
from rai_superbpe.names import RELEASE
from rai_superbpe.train_bpe import MIN_VOCAB, N_SPECIAL, prefix
from .parallel import PARENT, RAI128, identify
from .parallel_inputs import reference
from .public import candidate
from .xvariants import X_KEYS, load_x

GRID = sorted(set(np.rint(np.linspace(32000, 80174, 25)).astype(int).tolist())
              | {63872, 79872, 87872, 90000, 92000, 94000, 95872})
RAI = (RAI128, RELEASE, PARENT, *(PARENT + "-" + c for c in "ABC"),
       "ro70-both", *("ro70-both-" + c for c in "ABC"))


def rai_rules(tok):
    """Check that the fit IDs form a topologically sorted list of pair merges."""
    base = tok.base if isinstance(tok, SuperBPE) else tok
    prefix(base, base.get_vocab_size())
    model = json.loads(base.to_str())["model"]
    vocab = model["vocab"]
    rules = [(vocab[a], vocab[b]) for a, b in model["merges"]]
    if isinstance(tok, SuperBPE):
        if any(i != v for i, v in enumerate(tok.perm)):
            raise ValueError("Pruning needs fit IDs")
        rules.extend(tok.rules)
    if len(rules) + MIN_VOCAB != tok.get_vocab_size():
        raise ValueError("Merge count mismatch")
    return rules


def prefix_lengths(ids, rules, grid):
    """Each undone merge adds one position to every prefix ending before its ID."""
    if (not grid or grid[0] < MIN_VOCAB - N_SPECIAL or grid[-1] > len(rules) + MIN_VOCAB - N_SPECIAL
            or any(a >= b for a, b in zip(grid, grid[1:]))):
        raise ValueError("Expected strictly increasing content sizes within the vocabulary")
    changes = [0] * (len(grid) + 1)
    changes[0] = len(ids)
    stack = list(ids)
    while stack:
        token = stack.pop()
        if token < N_SPECIAL or token >= len(rules) + MIN_VOCAB:
            raise ValueError("Unexpected control or out-of-range token")
        if token >= grid[0] + N_SPECIAL:
            changes[0] += 1
            changes[bisect_right(grid, token - N_SPECIAL)] -= 1
            stack.extend(rules[token - MIN_VOCAB])
    return np.cumsum(changes[:-1])


def rai_curve(tok, texts, grid):
    rules = rai_rules(tok)
    rows = raw_batch(tok, texts)
    if any(tok.decode(ids, skip_special_tokens=False) != s for s, ids in zip(texts, rows, strict=True)):
        raise ValueError("WMT text did not round-trip")
    lens = np.stack([prefix_lengths(seq, rules, grid) for seq in rows], axis=1)
    # Check the expansion against an independent, directly encoded 32k vocabulary.
    base = tok.base if isinstance(tok, SuperBPE) else tok
    small, _ = prefix(base, grid[0] + N_SPECIAL)
    if not np.array_equal(lens[0], list(map(len, raw_batch(small, texts)))):
        raise ValueError("Pruned IDs disagree with the direct first-stage fit")
    return lens


def prefix_ids(ids, rules, cutoff):
    """Undo merges in order, preserving the actual operands needed by X."""
    stack = ids[::-1]
    while stack:
        token = stack.pop()
        if token < cutoff:
            yield token
        else:
            left, right = rules[token - MIN_VOCAB]
            stack.extend((right, left))


def x_curve(tok, texts, grid):
    """Apply frozen X modifiers to each pruned 96k B encoding and stem inventory."""
    if tok.base_name != B96:
        raise ValueError("The matched sweep requires the 96k B merge prefix")
    rules = rai_rules(tok.b)
    texts = [tok.normalize(text) for text in texts]
    rows = tok.b.raw_batch(texts, normalized=True)
    expected = [prefix_lengths(ids, rules, grid) for ids in rows]
    view = copy(tok)
    for i, size in enumerate(grid):
        cutoff = size + N_SPECIAL
        view.lexicon = {word: idx for word, idx in tok.lexicon.items() if idx < cutoff}
        counts = []
        for text, ids, lengths in zip(texts, rows, expected, strict=True):
            base = list(prefix_ids(ids, rules, cutoff))
            if len(base) != lengths[i]:
                raise ValueError(f"Incorrect B prefix at {size}")
            positions = [pos for pos, _ in view.spans(base)]
            if any(pos.base >= cutoff for pos in positions) or view.decode(positions) != text:
                raise ValueError(f"Invalid pruned X encoding at {size}")
            counts.append(len(positions))
        yield counts


def x_sweep(pairs):
    data = dict(inputs=identify(pairs), grid=GRID, models={})
    texts = pairs.ro + pairs.en
    split = len(pairs.ro)
    for name in X_KEYS:
        print("WMT16 vocabulary sweep", name, flush=True)
        counts = x_curve(load_x(name, base_name=B96), texts, GRID)
        data["models"][name] = {str(size): dict(ro=row[:split], en=row[split:])
                                for size, row in zip(GRID, counts, strict=True)}
    return data


def external_curve(tok, texts, grid):
    """Protect the alphabet, then retain learned output spellings in vocabulary order.

    Several input pairs may yield one ID. Dropping rows of the merge table by
    index would leave a different vocabulary, especially with ignore_merges.
    """
    spec = json.loads(tok.to_str())
    model = spec["model"]
    if model["type"] != "BPE" or model.get("dropout"):
        raise ValueError("Expected a deterministic BPE")
    vocab = model["vocab"]
    merges = [(*p, p[0] + p[1]) for p in model["merges"]]
    special = {x["content"] for x in spec["added_tokens"] if x["special"]}
    roots = set(vocab) - {z for _, _, z in merges}
    required = roots | (special & vocab.keys())
    ordered = sorted(vocab.keys() - required, key=vocab.get)
    for count in grid:
        if count > len(vocab.keys() - special):
            break
        take = count - len(required - special)
        if take < 0:
            raise ValueError("Not enough slots for the alphabet")
        kept = required | set(ordered[:take])
        pairs = [(a, b) for a, b, z in merges if a in kept and b in kept and z in kept]
        if kept - roots != {a+b for a, b in pairs}:
            raise ValueError("A retained learned symbol has no derivation")
        model["vocab"] = {s: idx for s, idx in vocab.items() if s in kept}
        model["merges"] = pairs
        pruned = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
        if pruned.get_vocab_size() - len(special) != count:
            raise ValueError("Incorrect content vocabulary size")
        rows = raw_batch(pruned, texts)
        if any(pruned.decode(ids, skip_special_tokens=False) != s for s, ids in zip(texts, rows, strict=True)):
            raise ValueError(f"WMT round trip failed at {count}")
        yield list(map(len, rows))


def sweep(pairs, folder, external_dir=None, extended=False, download=False):
    data = dict(inputs=identify(pairs), grid=GRID, models={})
    names = [*RAI, *(["neurograf-80k"] if external_dir else []), *(["ergo"] if extended else [])]
    texts = pairs.ro + pairs.en
    for name in names:
        print("WMT16 vocabulary sweep", name, flush=True)
        if name in RAI:
            tok = candidate(name)
            counts = rai_curve(tok, texts, GRID)
        else:
            tok = reference(name, folder, download) if name == "ergo" else candidate(name, external_dir)
            counts = list(external_curve(tok, texts, GRID))
        data["models"][name] = {
            str(k): {"ro": list(map(int, row[:len(pairs.ro)])), "en": list(map(int, row[len(pairs.ro):]))}
            for k, row in zip(GRID[:len(counts)], counts, strict=True)}
    return data

"""Verify proposed literal IDs against both trained stages before using them."""

from __future__ import annotations

import json
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

from .runtime import Encoding, SuperBPE


class VerifiedEncoder:
    """Check stock BPE proposals, rerunning the trained second pass only for rejected rows.

    The first pass is always authoritative, including its normalization and offsets.
    This is an audit path. Use the standard two-stage implementation for serving.
    """

    @classmethod
    def from_export(cls, folder, *, backend="auto", program=None):
        """Open an experimental export with its matching installed checkpoint."""
        from tokenizers import Tokenizer

        from . import load
        from .native_json import DEFAULT_PROGRAM, check_export

        folder = Path(folder)
        metadata = json.loads((folder / "compiler.json").read_bytes())
        engine = load(metadata["model"], aligned=metadata["aligned"], backend=backend,
                      normalization=metadata.get("normalization", "romanian"))
        check_export(folder, engine, program=program or DEFAULT_PROGRAM)
        candidate = Tokenizer.from_file(str(folder / "tokenizer.json"))
        candidate.encode_special_tokens = True
        return cls(engine, candidate)

    def __init__(self, engine: SuperBPE, candidate):
        if not isinstance(engine, SuperBPE) or candidate.get_vocab() != engine.get_vocab():
            raise ValueError("Expected the same SuperBPE vocabulary and ID layout")
        self.engine = engine
        self.candidate = candidate
        self._parts = parts = engine._expansion
        # A proposed token must itself be the canonical result on its atoms.
        # Check once, including nonstandard bundles with unused merge rules.
        self._invalid = set(range(128))
        for start in range(engine.cutoff, len(engine.perm), 2048):
            ids = engine.perm[start : start + 2048]
            rows = engine._second([SimpleNamespace(ids=list(self._parts[i])) for i in ids])
            self._invalid.update(i for i, row in zip(ids, rows, strict=True) if row != [i])

        # Crossing candidates must join a suffix and a prefix of the two tokens.
        # This cheap test rejects impossible *interactions*, never valid tokens.
        edges = {(engine.parts[a][-1], engine.parts[b][0]) for a, b in engine.rules}

        @lru_cache(maxsize=65536)
        def stable(a, b):
            atoms = list(parts[a] + parts[b])
            return engine._second([SimpleNamespace(ids=atoms)])[0] == [a, b]

        self._edges = edges
        self._stable = stable

    def accepts(self, first_ids, ids):
        """Check the exact stage-one expansion and exclude a first crossing merge.

        Until the first merge across a proposed cut, each token develops just as
        it does in isolation. A crossing merge would therefore also happen on
        that isolated neighboring pair (same rank and leftmost tie break).
        Conversely, a pair that merges across a cut cannot be two final tokens.
        """
        if self._invalid.intersection(ids) or any(i < 0 or i >= len(self._parts) for i in ids):
            return False
        if self.engine._repairs:
            # A two-to-two rewrite can change the boundary between two intact
            # tokens. The binary-merge crossing proof below does not cover it.
            return self.engine._second([SimpleNamespace(ids=first_ids)])[0] == ids
        if self.engine.expand(ids) != first_ids:
            return False
        parts = self._parts
        for a, b in pairwise(ids):
            if (parts[a][-1], parts[b][0]) in self._edges and not self._stable(a, b):
                return False
        return True

    def verify_batch(self, texts, proposals, *, offsets=True):
        """Return (verified encodings or ID lists, indices requiring the second pass)."""
        engine = self.engine
        encode = engine._raw.encode_batch if offsets else engine._raw.encode_batch_fast
        first = encode(texts, add_special_tokens=False)
        rows = list(proposals)
        if engine.repair_boundaries:
            # Only the actual merge path records the pre-repair widths needed
            # for offsets. Verify every proposal against that path exactly once.
            canonical = engine._encodings(first) if offsets else engine._second(first)
            ids = [e.ids for e in canonical] if offsets else canonical
            rejected = [i for i, (a, b) in enumerate(zip(ids, rows, strict=True)) if a != b]
            return canonical, rejected
        rejected = [
            i
            for i, (base, row) in enumerate(zip(first, rows, strict=True))
            if not self.accepts(base.ids, row)
        ]
        if rejected:
            repaired = engine._second([first[i] for i in rejected])
            for i, ids in zip(rejected, repaired, strict=True):
                rows[i] = ids
        if offsets:
            rows = [Encoding(base, row, engine._widths, engine._shifts)
                    for base, row in zip(first, rows, strict=True)]
        return rows, rejected

    def _batch(self, texts, offsets):
        proposals = self.candidate.encode_batch_fast(texts, add_special_tokens=False)
        return self.verify_batch(texts, [row.ids for row in proposals], offsets=offsets)[0]

    def encode_batch(self, texts):
        """Return literal-text encodings with original character offsets."""
        return self._batch(texts, True)

    def raw_batch(self, texts):
        """Return literal-text IDs without offsets."""
        return self._batch(texts, False)

"""Experimental, literal-only vocabulary overlay. No model or runtime registration."""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import load
from .names import COVERAGE
from .runtime import _byte_map

BASE = COVERAGE[1]
PILOT_TERMS = ("convertizorul", "traductorul", "termocuplul", "electroventilul",
               "debitmetrul", "accelerometrul", "excentricitatea")
WORD = re.compile(r"\w+")


def _continuation(char):
    return char in ("\u200c", "\u200d") or unicodedata.category(char) in {"Mn", "Mc", "Me", "Pc"}


def words(text):
    """Emit maximal identifiers, rejecting cuts at combining marks and join controls."""
    for match in WORD.finditer(text):
        start, end = match.span()
        if start and _continuation(text[start - 1]):
            continue
        if end < len(text) and _continuation(text[end]):
            continue
        yield start, end, match.group()


@dataclass
class DomainEncoding:
    ids: list[int]


class DomainTokenizer:
    """Append whole words to B Unicode. An explicit leading space is part of a piece."""

    normalization = "literal"

    def __init__(self, base, terms, *, aligned_only=False):
        if base.normalization != "literal" or base.coverage != "unicode":
            raise ValueError("Expected literal B Unicode")
        self.base = base
        self.aligned_only = aligned_only
        self.cutoff = base.get_vocab_size()
        self.terms = tuple(terms)
        self.additions = {word: self.cutoff + i for i, word in enumerate(self.terms)}
        if not self.terms or len(self.terms) != len(self.additions):
            raise ValueError("Expected distinct terms")
        for term in self.terms:
            if not WORD.fullmatch(term.removeprefix(" ")):
                raise ValueError(f"Expected whole word: {term!r}")
        self.components = base.raw_batch(self.terms)
        existing = set(base._pieces.values())
        if any(len(ids) <= 1 or w.encode() in existing for w, ids in zip(self.terms, self.components)):
            raise ValueError("A term already has its own token")
        self._pieces = {**base._pieces, **{i: w.encode() for w, i in self.additions.items()}}
        alphabet = {byte: char for char, byte in _byte_map().items()}
        self._surface = ["".join(map(alphabet.__getitem__, term.encode())) for term in self.terms]
        self._new_vocab = dict(zip(self._surface, self.additions.values(), strict=True))

    def get_vocab_size(self):
        return self.cutoff + len(self.terms)

    def get_vocab(self):
        return {**self.base.get_vocab(), **self._new_vocab}

    def token_to_id(self, token):
        return self._new_vocab.get(token) or self.base.token_to_id(token)

    def id_to_token(self, idx):
        if self.cutoff <= idx < self.get_vocab_size():
            return self._surface[idx - self.cutoff]
        return self.base.id_to_token(idx)

    def _aligned(self, text, ids):
        # A SuperBPE piece can span words or end inside a code point. Match UTF-8
        # offsets only. A complete multi-piece interval always saves at least one ID.
        boundaries, offset = {0: 0}, 0
        for i, token in enumerate(ids, 1):
            offset += len(self._pieces[token])
            boundaries[offset] = i
        out, cursor, char, byte = [], 0, 0, 0
        for start, end, word in words(text):
            spaced = start and text[start - 1] == " " and self.additions.get(" " + word)
            bare = self.additions.get(word)
            if not (spaced or bare):
                continue
            byte += len(text[char:end].encode())
            char = end
            if byte not in boundaries:
                continue
            for idx in (spaced, bare):
                if not idx:
                    continue
                first = boundaries.get(byte - len(self._pieces[idx]))
                if first is not None and boundaries[byte] - first >= 2:
                    out.extend(ids[cursor:first])
                    out.append(idx)
                    cursor = boundaries[byte]
                    break
        out.extend(ids[cursor:])
        return out

    def raw_batch(self, texts):
        if self.aligned_only:
            texts = list(texts)
            return [self._aligned(t, ids) for t, ids in zip(texts, self.base.raw_batch(texts), strict=True)]
        # Encode untouched segments together. Never substitute in decoded/normalized text.
        fragments, plans = [], []
        for text in texts:
            cursor = 0
            plan = []
            for start, end, word in words(text):
                spaced = start and text[start - 1] == " " and self.additions.get(" " + word)
                idx = spaced or self.additions.get(word)
                if idx is None:
                    continue
                if spaced:
                    start -= 1
                if cursor < start:
                    fragments.append(text[cursor:start])
                    plan.append(None)
                plan.append(idx)
                cursor = end
            if cursor < len(text):
                fragments.append(text[cursor:])
                plan.append(None)
            plans.append(plan)
        chunks = iter(self.base.raw_batch(fragments)) if fragments else iter(())
        return [[i for unit in plan for i in (next(chunks) if unit is None else [unit])]
                for plan in plans]

    def encode_batch(self, texts, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("Domain encoding is content-only")
        return [DomainEncoding(row) for row in self.raw_batch(texts)]

    def encode(self, text, add_special_tokens=False):
        return self.encode_batch([text], add_special_tokens)[0]

    def decode(self, ids, skip_special_tokens=True):
        try:
            pieces = (self._pieces[i] for i in ids if not (skip_special_tokens and 0 <= i < 128))
            return b"".join(pieces).decode("utf-8", "replace")
        except KeyError as exc:
            raise ValueError(f"Invalid ID {exc.args[0]}") from None

    def initialize_embeddings(self, weights):
        """Fill only added rows of a pre-sized B Unicode matrix, including a tied head."""
        import torch

        if weights.ndim != 2 or weights.shape[0] != self.get_vocab_size():
            raise ValueError("Expected the expanded embedding matrix")
        with torch.no_grad():
            for i, ids in enumerate(self.components, self.cutoff):
                weights[i].copy_(weights[ids].float().mean(0))


def load_domain(path=None, *, budget=None):
    """Load the seven-term pilot, or a prefix of a fitted training-only vocabulary."""
    base = load(BASE, normalization="literal")
    if path is None:
        if budget is not None:
            raise ValueError("Pass a fitted vocabulary for a configurable budget")
        return DomainTokenizer(base, PILOT_TERMS)
    spec = json.loads(Path(path).read_bytes())
    if spec["base"] != BASE or spec["base_size"] != base.get_vocab_size():
        raise ValueError("Incompatible domain vocabulary")
    terms = spec["terms"]
    if budget is None:
        budget = len(terms)
    if not 256 <= budget <= min(4096, len(terms)):
        raise ValueError("Expected an available budget of 256 to 4096")
    return DomainTokenizer(base, terms[:budget], aligned_only=True)

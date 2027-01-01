"""Lossless X positions with a learned suffix lexicon and optional empirical fallback."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from copy import deepcopy
from math import log2

from rai_superbpe import DEFAULT
from .compositional import CompositionalTokenizer, Position, ENDINGS, SHAPES, MARKS

SUFFIX = re.compile(r"[a-zăâîșț]{1,6}")
WORDS = re.compile(r"(?<!\w)[a-zăâîșț]{4,}(?!\w)")


class XTokenizer(CompositionalTokenizer):
    """Use a versioned JSON spec, with the original X as the no-argument control."""

    def __init__(self, spec=None, backend="portable", *, base_name=DEFAULT, normalization="romanian"):
        super().__init__(base_name=base_name, backend=backend, normalization=normalization)
        self.spec = deepcopy(spec if spec is not None else
                             dict(version=1, mode="X", endings=list(ENDINGS)))
        spec = self.spec
        if spec.get("base_name", self.base_name) != self.base_name:
            raise ValueError("Conflicting X tokenizer base")
        self.mode = spec["mode"]
        self.endings = tuple(spec["endings"])
        if (spec.get("version") != 1 or self.mode not in {"X", "learned", "adaptive"}
                or not 1 < len(self.endings) <= 64 or self.endings[0] != ""
                or len(set(self.endings)) != len(self.endings)
                or any(not SUFFIX.fullmatch(e) for e in self.endings[1:])
                or (self.mode == "X" and self.endings != ENDINGS)):
            raise ValueError("Invalid X tokenizer specification")
        self.sizes = (len(self.endings), len(SHAPES), len(MARKS))
        self._by_last = defaultdict(list)
        for i, suffix in enumerate(self.endings[1:], 1):
            self._by_last[suffix[-1]].append((i, suffix))
        self.policy = {}
        if self.mode == "adaptive":
            for e, s, m, threshold in spec["policy"]:
                if not (0 <= e < self.sizes[0] and 0 <= s < self.sizes[1] and 0 <= m < self.sizes[2]
                        and 0 <= threshold <= 4 and (e, s, m) not in self.policy):
                    raise ValueError("Invalid routing policy")
                self.policy[e, s, m] = threshold
            if not self.policy:
                raise ValueError("Empty routing policy")

    def _factor(self, surface):
        if self.mode == "X":
            return super()._factor(surface)
        word = surface.removeprefix(" ")
        lower = word.lower()
        case = (0 if word == lower else 1 if word == lower.capitalize()
                else 2 if word == lower.upper() else None)
        if case is None:
            return None
        shape = case + 3 * (word == surface)
        full = self.lexicon.get(lower)
        for index, suffix in self._by_last[lower[-1]]:
            if len(lower) < len(suffix) + 3 or not lower.endswith(suffix):
                continue
            stem = self.lexicon.get(lower[:-len(suffix)])
            if stem is not None and (full is None or stem < full):
                return Position(stem, index, shape)
        return None if full is None else Position(full, 0, shape)

    def spans(self, ids):
        if self.mode != "adaptive":
            yield from super().spans(ids)
            return
        start = 0
        for pos, end in super().spans(ids):
            # Cost of emitting this tuple relative to retaining ordinary B positions.
            # Unseen modifier combinations require at least two saved positions.
            threshold = self.policy.get(pos[1:], 2)
            if end - start - 1 >= threshold:
                yield pos, end
            else:
                # A literal piece and a standalone mark can still be packed even
                # when the spelling transform lacks support.
                stop = end - int(bool(pos.mark))
                for i in range(start, stop):
                    if i == stop - 1 and pos.mark and self.allowed[ids[i]][2]:
                        yield Position(ids[i], mark=pos.mark), end
                    else:
                        yield Position(ids[i]), i+1
                        if i == stop - 1 and pos.mark:
                            yield Position(ids[stop]), end
            start = end

    def piece(self, pos):
        base, ending, shape, mark = pos
        if not 128 <= base < len(self.pieces):
            raise ValueError("Invalid content base")
        if not (ending or shape or mark):
            return self.pieces[base]
        if any(not 0 <= value < size or (value and not enabled)
               for value, size, enabled in zip(pos[1:], self.sizes, self.allowed[base], strict=True)):
            raise ValueError("Invalid modifier")
        raw = self.pieces[base]
        if ending or shape:
            word = raw[1:].decode() + self.endings[ending]
            if shape % 3 == 1:
                word = word.capitalize()
            elif shape % 3 == 2:
                word = word.upper()
            raw = ("" if shape >= 3 else " ").encode() + word.encode()
        return raw + MARKS[mark].encode()


def discover(tok, documents, count=19):
    """Fit productive endings on training text where an earlier B base exists."""
    if not 1 <= count <= 63:
        raise ValueError("Use 1 to 63 learned endings")
    types = Counter(w for doc in documents for w in WORDS.findall(tok.normalize(doc).lower()))
    evidence = defaultdict(Counter)
    for word, frequency in types.items():
        full = tok.lexicon.get(word)
        for length in range(1, min(6, len(word)-3)+1):
            stem, suffix = word[:-length], word[-length:]
            idx = tok.lexicon.get(stem)
            if idx is not None and (full is None or idx < full):
                evidence[suffix][idx] += frequency
    ranked = []
    for suffix, stems in evidence.items():
        if len(stems) < 8:
            continue
        # Diminishing returns per stem. Favor productive families over one
        # repeated spelling, heavily discounting already known whole words.
        score = sum(log2(1+n) for n in stems.values()) * (1 + .15*len(suffix))
        ranked.append(dict(suffix=suffix, stems=len(stems), occurrences=sum(stems.values()), score=score))
    ranked.sort(key=lambda x: (-x["score"], x["suffix"]))
    if len(ranked) < count:
        raise ValueError("Insufficient productive endings")
    return dict(version=1, mode="learned", endings=[""]+[r["suffix"] for r in ranked[:count]]), ranked[:count]


def fit_policy(tok, documents):
    """Use a disjoint training fold to learn per-modifier backoff costs in positions."""
    totals, bases = Counter(), defaultdict(set)
    for start in range(0, len(documents), 64):
        for row in tok.b.raw_batch(documents[start:start+64]):
            for pos, _ in tok.spans(row):
                totals[pos[1:]] += 1
                bases[pos[1:]].add(pos.base)
    policy, counts = [], []
    for fields, n in sorted(totals.items()):
        support = len(bases[fields])
        # Estimate code length of an observed feature bundle; express that cost
        # in units of one saved B position. No isolated spelling rewrites.
        cost = -log2((n+1)/(totals.total()+len(totals)))
        minimum = 1 if support >= 8 and cost <= 11 else 2
        if not any(fields):
            minimum = 0
        policy.append([*fields, minimum])
        counts.append([*fields, n, support])
    return dict(tok.spec, mode="adaptive", policy=policy), counts

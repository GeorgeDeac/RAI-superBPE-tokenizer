"""Deterministic second-stage training, with an optional large-corpus executable."""

from __future__ import annotations

import subprocess
import sys
from array import array
from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import islice, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from .train_bpe import N_SPECIAL

BLOCK = frozenset(".!?;:…。\u061f！？\r\n\v\f\x85\u2028\u2029")
EOS = 1
Rule = tuple[int, int, int, int, int]


def allowed(i: int, decoded: str) -> bool:
    """Block controls, invalid or partial UTF-8, numeric text and sentence boundaries."""
    return (i >= N_SPECIAL and "\ufffd" not in decoded
            and not any(c in BLOCK or c.isnumeric() for c in decoded))


def encode_corpus(parent: Tokenizer, texts: Iterable[str], path: Path) -> int:
    """Write little-endian uint32 parent IDs with one EOS per document."""
    tok = Tokenizer.from_str(parent.to_str())
    tok.encode_special_tokens = True  # Treat strings such as <think> as ordinary text.
    size = tok.get_vocab_size()
    documents = iter(texts)
    tokens = 0
    with path.open("wb") as stream:
        while batch := list(islice(documents, 128)):
            ids = array("I")
            for encoded in tok.encode_batch_fast(batch, add_special_tokens=False):
                row = encoded.ids
                if row and (min(row) < N_SPECIAL or max(row) >= size):
                    raise ValueError("Unexpected control or unknown ID in raw text")
                tokens += len(row)
                ids.extend(row)
                ids.append(EOS)
            if ids.itemsize != 4:
                raise RuntimeError("Training requires 32-bit unsigned int")
            if sys.byteorder == "big":
                ids.byteswap()
            ids.tofile(stream)
    return tokens


def _documents(path: Path, parts: list[tuple[int, ...]]) -> Iterator[list[int]]:
    """Expand the cached parent stream back into stage-one documents."""
    row = []
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            ids = array("I", block)
            if sys.byteorder == "big":
                ids.byteswap()
            for i in ids:
                if i == EOS:
                    yield row
                    row = []
                elif N_SPECIAL <= i < len(parts):
                    row.extend(parts[i])
                else:
                    raise ValueError(f"Invalid cached token ID {i}")
    if row:
        raise ValueError("Missing final EOS")


def _replace(ids: list[int], a: int, b: int, new: int) -> list[int]:
    dst = []
    i = 0
    while i < len(ids):
        if ids[i] == a and i + 1 < len(ids) and ids[i + 1] == b:
            dst.append(new)
            i += 2
        else:
            dst.append(ids[i])
            i += 1
    return dst


def learn_rules(documents: Iterable[list[int]], pieces: list[str], eligible: list[bool],
                vocab_size: int, min_documents: int) -> Iterator[Rule]:
    """Reference learner. Recount every pair after each rule, for small inputs only."""
    docs = list(documents)
    pieces, eligible = pieces.copy(), eligible.copy()
    unique = set(pieces)
    for new_id in range(len(pieces), vocab_size):
        counts, support = Counter(), Counter()
        for doc in docs:
            local = Counter((a, b) for a, b in pairwise(doc) if eligible[a] and eligible[b])
            counts.update(local)
            support.update(local.keys())
        # All occurrences count, including overlaps. Resolve ties by the lowest ID pair.
        candidates = ((-count, a, b) for (a, b), count in counts.items()
                      if support[a, b] >= min_documents and pieces[a] + pieces[b] not in unique)
        best = min(candidates, default=None)
        if best is None:
            raise ValueError(f"Only {new_id} of {vocab_size} tokens supported. Add documents, "
                             "reduce min_documents or request fewer stage-two rules.")
        neg_count, a, b = best
        pieces.append(pieces[a] + pieces[b])
        unique.add(pieces[-1])
        eligible.append(True)
        before = sum(map(len, docs))
        docs = [_replace(doc, a, b, new_id) for doc in docs]
        yield a, b, -neg_count, support[a, b], before - sum(map(len, docs))


def fit_tail(base: Tokenizer, parts: list[tuple[int, ...]], corpus: Path, rules: Path,
             vocab_size: int, min_documents: int, trainer: Path | None = None) -> dict:
    """Train one tail and validate its complete rule table before publication."""
    cutoff = base.get_vocab_size()
    if not cutoff < vocab_size <= 2**18 or min_documents < 1:
        raise ValueError("Need cutoff < vocab_size <= 262144 and min_documents >= 1")
    pieces = [base.id_to_token(i) for i in range(cutoff)]
    eligible = [allowed(i, base.decode([i], skip_special_tokens=False)) for i in range(cutoff)]
    if trainer is None:
        rows = learn_rules(_documents(corpus, parts), pieces, eligible, vocab_size, min_documents)
        with rules.open("w", encoding="ascii", newline="\n") as out:
            for row in rows:
                out.write("\t".join(map(str, row)) + "\n")
    else:
        with TemporaryDirectory(dir=rules.parent) as tmp:
            spec = Path(tmp) / "pieces.tsv"
            with spec.open("w", encoding="utf-8", newline="\n") as out:
                for piece, ok in zip(pieces, eligible, strict=True):
                    out.write(f"{int(ok)}\t{piece}\n")
                for expansion in parts[cutoff:]:
                    out.write("-\t" + ",".join(map(str, expansion)) + "\n")
            subprocess.run([trainer.resolve(), corpus, spec, rules, str(vocab_size), str(min_documents)],
                           check=True)

    unique = set(pieces)
    replacements = 0
    min_observed = None
    for line in rules.read_text(encoding="ascii").splitlines():
        a, b, count, docs, applied = map(int, line.split())
        i = len(pieces)
        if not (N_SPECIAL <= a < i and N_SPECIAL <= b < i and eligible[a] and eligible[b]
                and min_documents <= docs <= applied <= count):
            raise ValueError(f"Invalid stage-two rule at ID {i}")
        piece = pieces[a] + pieces[b]
        if piece in unique:
            raise ValueError(f"Duplicate token at ID {i}")
        pieces.append(piece)
        unique.add(piece)
        eligible.append(True)
        min_observed = docs if min_observed is None else min(min_observed, docs)
        replacements += applied
    if len(pieces) != vocab_size:
        raise ValueError("Incomplete stage-two vocabulary")
    return dict(rules=vocab_size - cutoff, min_observed_docs=min_observed, replacements=replacements)

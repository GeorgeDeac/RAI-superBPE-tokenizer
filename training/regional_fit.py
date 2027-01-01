"""Fit language-balanced pairs on disjoint Wikipedia text, without loading FLORES."""

import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path

from benchmarks.common import sha
from rai_superbpe import DEFAULT, load
from training.regional import BASE, VOCAB, _json, _sha
from training.regional_prepare import CORPUS, REPORT, samples

RANKS = 1152  # 1,024 additions plus a reserve for composition with other upgrades


def ranked(tok, rows):
    support, counts = Counter(), Counter()
    for start in range(0, len(rows), 32):
        batch = [t for _, t in rows[start:start + 32]]
        for text, ids in zip(batch, tok.raw_batch(batch), strict=True):
            if not ids or min(ids) < 128 or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("Invalid training encoding")
            pairs = Counter(pairwise(ids))
            counts.update(pairs)
            support.update(pairs.keys())
    eligible = [pair for pair, n in support.items() if n >= 3]
    for pair in sorted(eligible, key=lambda p: (-support[p], -counts[p], p)):
        a, b = pair
        surface = tok._pieces[a] + tok._pieces[b]
        # A complete letter sequence may have one leading space. Do not spend
        # ranks across words, on partial UTF-8 output or on punctuation anchors.
        try:
            if surface.decode().removeprefix(" ").isalpha():
                yield surface, a, b, support[pair], counts[pair]
        except UnicodeDecodeError:
            continue


def interleave(existing, queues, limit):
    """Resolve collisions within a language's turn, keeping the quotas balanced."""
    seen = set(existing)
    selected = []
    while queues:
        remaining = {}
        for lang, queue in queues.items():
            for surface, a, b, docs, count in queue:
                if surface not in seen:
                    seen.add(surface)
                    selected.append([a, b, lang, docs, count])
                    if len(selected) == limit:
                        return selected
                    remaining[lang] = queue
                    break
        queues = remaining
    raise ValueError("Insufficient supported pairs")


def fit(data):
    tok = load(DEFAULT, normalization="literal")
    spec = {
        "base": DEFAULT, "manifest_sha256": sha(BASE / "manifest.json"),
        "stage1_sha256": tok.manifest["stage1_sha256"], "sources_sha256": sha(REPORT / "sources.json"),
        "columns": ["left", "right", "language", "supporting_articles", "occurrences"], "training": {},
    }
    for arm, groups in data.items():
        spec["training"][arm] = {
            lang: {"articles": len(rows), "characters": sum(len(t) for _, t in rows),
                   "bytes": sum(len(t.encode()) for _, t in rows), "sha256": _sha(_json(rows))}
            for lang, rows in groups.items()
        }
        queues = {lang: ranked(tok, rows) for lang, rows in groups.items()}
        spec[arm] = interleave(tok._pieces.values(), queues, RANKS)
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS, help="tokenizer-bakeoff corpus directory")
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned Wikipedia ranges")
    parser.add_argument("--check", action="store_true", help="Compare the fit without writing vocab.json")
    args = parser.parse_args()
    spec = fit(samples(args.corpus, args.download))
    blob = _json(spec)
    if args.check:
        if blob != VOCAB.read_bytes():
            raise ValueError("Fitted vocabulary differs")
    else:
        VOCAB.write_bytes(blob)
    print(spec["training"], _sha(blob))


if __name__ == "__main__":
    main()

"""Romanian-RRT dependency distances. Adapted from RAI Lab (Apache-2.0).

Use the checked-in CoNLL-U splits, validate alignment and count hyphen
crossings, zero-distance arcs and exact uncovered counts for each window.
"""
import gzip
import hashlib
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

UD = Path(__file__).resolve().parents[1] / "data/ud"
SHA256 = {
    "ro_rrt-ud-train.conllu": "15c7a90a45f8a7ae809c09f6ec9cf2250bf4cf323cf0cbfcda7cfc4dbac4ea19",
    "ro_rrt-ud-dev.conllu": "b81e3848e9e9fb06afd32867a8795208edc3305df981aedc361c8273dc84a3bf",
    "ro_rrt-ud-test.conllu": "32a2f7b9fc82c1e82d9959ce8c5ec7b7840f725177aa06b497b51f6834801989",
}
WINDOWS = (16, 32, 64, 128, 256, 512)
FAMILIES = {
    "clitics_aux": ("expl", "aux", "cop"),
    "nominal_modifiers": ("nmod", "amod", "det", "nummod", "case", "flat", "fixed", "compound"),
    "core_verbal_args": ("nsubj", "obj", "iobj", "obl", "csubj"),
    "long_range_clauses": ("acl", "advcl", "ccomp", "xcomp", "conj", "parataxis", "appos"),
}
RELATIONS = {rel: family for family, relations in FAMILIES.items() for rel in relations}


@dataclass(frozen=True)
class Sentence:
    text: str
    words: dict[int, tuple[int, int]]
    arcs: list[tuple[int, int, str]]
    hyphens: list[tuple[int, str]]


def parse_conllu(source):
    """Reconstruct original spacing from integer word rows and SpaceAfter."""
    for block in source.strip().split("\n\n"):
        words, arcs, parts = {}, [], []
        cursor = 0
        for line in block.splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if not cols[0].isdigit():  # multiword ranges and empty nodes
                continue
            index, form, head = int(cols[0]), cols[1], int(cols[6])
            words[index] = (cursor, cursor + len(form))
            if head:
                relation = cols[7].partition(":")[0]
                arcs.append((index, head, RELATIONS.get(relation, "other")))
            parts.append(form + ("" if "SpaceAfter=No" in cols[9] else " "))
            cursor += len(parts[-1])
        if not words:
            continue
        text = "".join(parts).removesuffix(" ")
        starts = {a for a, _ in words.values()}
        hyphens = [
            (i, "between_words" if i in starts or i + 1 in starts else "within_word")
            for i, c in enumerate(text) if c == "-" and 0 < i < len(text) - 1
            and text[i - 1].isalpha() and text[i + 1].isalpha()
        ]
        yield Sentence(text, words, arcs, hyphens)


def load_sentences(directory=UD):
    sentences = []
    for name, digest in SHA256.items():
        data = gzip.decompress((directory / (name + ".gz")).read_bytes())
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"UD checksum mismatch for {name}")
        sentences.extend(parse_conllu(data.decode("utf-8")))
    counts = len(sentences), sum(len(s.words) for s in sentences), sum(len(s.arcs) for s in sentences)
    if counts != (9524, 218464, 208940):
        raise ValueError(f"Unexpected UD sentence, word and arc counts {counts}")
    return sentences


def align(words, offsets):
    """Map words to inclusive token spans. A single token may cover several words."""
    spans = {}
    first = 0
    for index, (start, end) in words.items():
        while first < len(offsets) and offsets[first][1] <= start:
            first += 1
        stop = first
        while stop < len(offsets) and offsets[stop][0] < end:
            stop += 1
        if stop == first:
            raise ValueError(f"No overlapping token for UD word {index}, span [{start}, {end})")
        spans[index] = (first, stop - 1)
    return spans


def percentile(ordered, p):
    return ordered[round((p / 100) * (len(ordered) - 1))]


def summarize(values):
    ordered = sorted(values)
    n = len(ordered)
    missed = {str(w): n - bisect_left(ordered, w) for w in WINDOWS}
    return {
        "count": n, "mean": round(sum(ordered) / n, 2),
        **{f"p{q}": percentile(ordered, q) for q in (50, 90, 95, 99)},
        "p99_9": percentile(ordered, 99.9), "max": ordered[-1],
        "coverage_pct": {w: round(100 * (n - m) / n, 3) for w, m in missed.items()},
        "missed": missed,
    }


def evaluate(tok, sentences):
    distances, lengths = [], []
    families = defaultdict(list)
    hyphens, crossed = Counter(), Counter()
    for start in range(0, len(sentences), 128):
        batch = sentences[start:start + 128]
        encodings = tok.encode_batch([s.text for s in batch], add_special_tokens=False)
        for sentence, encoding in zip(batch, encodings, strict=True):
            offsets = encoding.offsets
            lengths.append(len(offsets))
            spans = align(sentence.words, offsets)
            for dep, head, family in sentence.arcs:
                ds, de = spans[dep]
                hs, he = spans[head]
                distance = max(de, he) - min(ds, hs)
                distances.append(distance)
                families[family].append(distance)
            for i, group in sentence.hyphens:
                hyphens[group] += 1
                crossed[group] += any(a <= i - 1 and b >= i + 2 for a, b in offsets)

    mean = sum(lengths) / len(lengths)
    return {
        "vocab_size": tok.get_vocab_size(), "tokens": sum(lengths),
        "mean_sentence_tokens": round(mean, 2),
        "p95_sentence_tokens": percentile(sorted(lengths), 95),
        "full_sentences_per_w256": round(256 / mean, 2),
        "overall": summarize(distances), "same_token_arcs": distances.count(0),
        "by_family": {k: summarize(v) for k, v in families.items()},
        "hyphens": dict(hyphens), "crossed": dict(crossed),
    }

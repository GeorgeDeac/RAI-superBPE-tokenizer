"""Recreate a 32k or 96k split-rule pilot sample from a local Romanian wiki dump."""

import argparse
import gzip
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

from rai_superbpe import normalize
from rai_superbpe.text import CEDILLA_TO_COMMA, RO_DIACRITICS
from rai_superbpe.train import read_texts, sha256

DATA = Path(__file__).resolve().parents[1] / "data"
DUMP_SHA256 = "276e29613fef909983931f00ae586aa7bb0ade6cfb1a00f4699d500fdfb648bd"
CLEAN_SHA256 = "d240da6b9a0405b9d5aa0073271e04e6571b3a8884cdda7af1353dfdad919919"
PILOTS = {
    32000: (12_000_000, "625c2b36aaa411f965af35673be29b1cc7f8c517d2b278a0f8e44c02a9bcccbc"),
    96000: (60_000_000, "6d3153dc60cfd351c713cc64759f9e948548f32444543abe0250860967c4aae3"),
}


def articles(source):
    """Adapted from RAI Lab's prepare_rowiki cleaner (Apache-2.0)."""
    seen = set()
    table = str.maketrans(CEDILLA_TO_COMMA)
    with gzip.open(source, "rt", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if '"index"' in line[:20]:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row.get("text"), str):
                continue
            title = unicodedata.normalize("NFC", str(row.get("title") or "").translate(table)).strip()
            body = unicodedata.normalize("NFC", row["text"].translate(table))
            body = re.sub(r"[ \t]+", " ", body.replace("\u00a0", " "))
            body = re.sub(r"\n{3,}", "\n\n", body).strip()
            doc = f"{title}\n\n{body}" if title else body
            if len(doc) < 400 or sum(doc.count(c) for c in RO_DIACRITICS) / len(doc) < 0.015:
                continue
            key = hashlib.blake2b(doc.casefold().encode(), digest_size=16).digest()
            if key not in seen:
                seen.add(key)
                yield doc


def phrases(text):
    words = re.findall(r"\w+", normalize(text).casefold())
    return (tuple(words[i:i + 13]) for i in range(len(words) - 12))


def sample(source, size):
    budget, expected = PILOTS[size]
    digest = sha256(source)
    if digest == DUMP_SHA256:
        docs = list(articles(source))
    elif digest == CLEAN_SHA256:
        docs = list(read_texts(source))
    else:
        raise ValueError("Expected the pinned 2025-12-29 CirrusSearch dump or its clean.jsonl")
    random.Random(42).shuffle(docs)
    heldout = set(map(normalize, docs[:1000]))
    for domain in ("wiki", "books", "legal"):
        heldout.update(map(normalize, read_texts(DATA / "public" / f"{domain}.jsonl")))
    probes = json.loads((DATA / "g2" / "probes.json").read_bytes())
    heldout.update("\n".join(group) for group in probes["domain_corpus"].values())
    blocked = {gram for text in heldout for gram in phrases(text)}
    seen = heldout.copy()
    train, used = [], 0
    for doc in docs[7568:]:
        text = normalize(doc)
        if text in seen or used + len(text) > budget or any(g in blocked for g in phrases(text)):
            continue
        train.append(text)
        seen.add(text)
        used += len(text)
        if used >= 0.999 * budget:
            break
    if hashlib.sha256("\0".join(train).encode()).hexdigest() != expected:
        raise ValueError("Selected documents differ from the original pilot")
    return train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CirrusSearch .json.gz or original clean.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl file")
    parser.add_argument("--vocab-size", type=int, choices=PILOTS, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".jsonl":
        parser.error("Choose a new .jsonl output path")
    texts = sample(args.input, args.vocab_size)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        for text in texts:
            out.write(json.dumps(text, ensure_ascii=False) + "\n")
    print(f"{len(texts):,} documents, {sum(map(len, texts)):,} characters, {PILOTS[args.vocab_size][1]}")

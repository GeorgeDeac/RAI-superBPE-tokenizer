"""Audit registered IDs against G2 and local profiles against portable single-text encoding."""
import argparse
import hashlib
import json
import struct
import unicodedata
from collections import Counter
from pathlib import Path

from rai_superbpe import MODELS, load, raw_batch
from rai_superbpe.names import REGIONAL as REGIONAL_ID
from rai_superbpe.runtime import _byte_map

from . import coverage_g2
from .common import ROOT, sha, write
from .coverage_g2 import MANIFEST, REGISTRY

DEFAULT_B = coverage_g2.REGISTERED[coverage_g2.B]
RELEASE = coverage_g2.REGISTERED[coverage_g2.RELEASE]
REUSE = f"local-{DEFAULT_B}-reuse"
UNICODE = f"local-{DEFAULT_B}-unicode"
REGIONAL = UNICODE + "-regional"
PROFILES = {REUSE: coverage_g2.REUSE, UNICODE: coverage_g2.UNICODE, REGIONAL: REGIONAL_ID}
ROMANIAN = frozenset("ăâîșțĂÂÎȘȚ")


def local_name(name):
    if name in PROFILES:
        return PROFILES[name]
    if name == RELEASE:
        return coverage_g2.RELEASE
    mix, rules, stage = name.removeprefix("rai-superbpe-").split("-")
    return "-".join(({"ro65": "quota", "ro70": "ro70"}[mix],
                     {"dh": "both", "std": "baseline"}[rules], stage.upper()))


def reference(entry, folder):
    """Use Raul's actual adapter on the locally bundled, byte-identical files."""
    from bakeoff.adapters import TokenizersJSONAdapter
    from bakeoff.custom.rai_superbpe import SuperBPE

    plain = entry["name"] == RELEASE
    digests = {"tokenizer.json": entry["sha256"]} if plain else entry["options"]["sha256"]
    for filename, digest in digests.items():
        if sha(folder / filename) != digest:
            raise ValueError(f"{folder.name}/{filename} differs from the G2 registry")
    if plain:
        return TokenizersJSONAdapter(RELEASE, folder / "tokenizer.json")
    return SuperBPE(folder / "stage1.json", folder / "rules.tsv",
                    json.loads((folder / "manifest.json").read_bytes()), {})


def inspect_bytes(text, chunks):
    """Count each split code point once, even if three or four tokens cover it."""
    data = b"".join(chunks)
    if data != text.encode("utf-8"):
        raise ValueError("Encoded bytes do not reconstruct the normalised document")
    pos = 0
    starts = set()
    for chunk in chunks:
        if data[pos] & 0xC0 == 0x80:
            first = pos
            while data[first] & 0xC0 == 0x80:
                first -= 1
            starts.add(first)
        pos += len(chunk)
    return Counter(data[i:i + 4].decode("utf-8", errors="ignore")[0] for i in starts)


def audit(name, texts, entry=None):
    key = local_name(name)
    tok = load(key)
    if name in PROFILES:
        portable = load(key, backend="portable")
        portable.encode_special_tokens = True

        def encode(text):
            return portable.encode(text).ids

        def decode(ids):
            return portable.decode(ids, skip_special_tokens=False)
    else:
        adapter = reference(entry, MODELS / key)
        encode, decode = adapter.encode, adapter.decode
    alphabet = _byte_map()
    pieces, flags = {}, {}
    splits = Counter()
    totals = Counter()
    digest = hashlib.sha256()
    for start in range(0, len(texts), 32):
        batch = texts[start:start + 32]
        for i, (text, ids) in enumerate(zip(batch, raw_batch(tok, batch), strict=True), start):
            if ids != encode(text) or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError(f"{name} document {i}: ID or decoding mismatch")
            for idx in set(ids).difference(pieces):
                piece = pieces[idx] = bytes(map(alphabet.__getitem__, tok.id_to_token(idx)))
                try:
                    piece.decode("utf-8")
                    flags[idx] = False
                except UnicodeDecodeError:
                    flags[idx] = True
                if flags[idx] != ("\ufffd" in decode([idx])):
                    raise ValueError(f"{name} token {idx}: strict UTF-8 disagrees with G2")
            splits.update(inspect_bytes(text, list(map(pieces.__getitem__, ids))))
            count = sum(map(flags.__getitem__, ids))
            totals.update(tokens=len(ids), partial=count, affected_docs=int(count > 0))
            digest.update(struct.pack("<II", len(ids), count))
    return {
        **totals, "document_counts_sha256": digest.hexdigest(),
        "split_characters": sum(splits.values()),
        "split_romanian_diacritics": sum(splits[c] for c in ROMANIAN),
        "frequent_splits": {unicodedata.name(c, f"U+{ord(c):04X}"): n for c, n in splits.most_common(10)},
    }


def main():
    from bakeoff.metrics import corpus_key, load_docs
    from bakeoff.normalize import normalize
    from bakeoff.registry import DEFAULT_PATH, load_registry

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/g2/audit.json")
    args = parser.parse_args()
    if corpus_key() != MANIFEST or sha(DEFAULT_PATH) != REGISTRY:
        raise ValueError("Expected the pinned G2 corpus and registry with LF line endings")
    texts = [normalize(doc.text) for doc in load_docs()]
    if any("\ufffd" in t for t in texts):
        raise ValueError("A literal replacement character could bias the fallback count")
    results = {"corpus": MANIFEST, "registry": REGISTRY, "documents": len(texts),
               "romanian_diacritics": sum(sum(c in ROMANIAN for c in t) for t in texts),
               "models": {}, "local_profiles": {}}
    reg = load_registry()
    names = [e["name"] for e in reg.select() if e["name"].startswith("rai-superbpe-")]
    for name in dict.fromkeys([DEFAULT_B, RELEASE, *names]):
        row = results["models"][name] = audit(name, texts, reg.get(name))
        print(name, row, flush=True)
    for name in PROFILES:
        row = results["local_profiles"][name] = audit(name, texts)
        print(name, row, flush=True)
    write(args.output, results)


if __name__ == "__main__":
    main()

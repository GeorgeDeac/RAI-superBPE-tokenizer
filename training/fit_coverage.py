"""Reproduce the two optional SuperBPE B byte-coverage bundles on CPU."""
import argparse
import json
import unicodedata
from collections import Counter
from hashlib import sha256
from itertools import islice, pairwise, product
from pathlib import Path

from rai_superbpe import DEFAULT, MODELS, load, normalize


def valid(piece):
    try:
        return "\ufffd" not in piece.decode("utf8")
    except UnicodeDecodeError:
        return False


def reuse_rules(pieces, ids, partial):
    """Repartition two incomplete pieces into two complete existing stage-one IDs."""
    for a, b in product(sorted(partial), repeat=2):
        data = pieces[a] + pieces[b]
        if not valid(data) or data in ids:
            continue
        for cut in range(1, len(data)):
            left, right = data[:cut], data[cut:]
            if left in ids and right in ids and valid(left) and valid(right):
                yield [a, b, ids[left], ids[right]]
                break


def fit(sample):
    tok = load(DEFAULT, backend="portable")
    pieces = tok._pieces
    ids = {v: i for i, v in pieces.items() if i >= 128}
    partial = {i for i in range(128, tok.cutoff) if not valid(pieces[i])}

    def candidate(a, b):
        if a not in partial or b not in partial:
            return False
        data = pieces[a] + pieces[b]
        return data not in ids and valid(data)

    def block(start, stop):
        for number in range(start, stop):
            char = chr(number)
            if unicodedata.category(char).startswith("C") or normalize(char) != char:
                continue
            for prefix in ("", " "):
                row = tok.encode(prefix + char).ids
                if len(row) == 2 and candidate(*row):
                    yield tuple(row)

    latin = list(dict.fromkeys(block(0xA0, 0x180)))
    preferred = set()
    for lo, hi in [(0x180, 0x530), (0x2000, 0x2070), (0x2190, 0x2300), (0x2500, 0x2600)]:
        preferred.update(block(lo, hi))

    sources, docs, counts = Counter(), Counter(), Counter()
    digest = sha256()
    with sample.open("rb") as f:
        for _ in range(64):
            lines = list(islice(f, 128))
            if len(lines) != 128:
                raise ValueError("Expected the first 8,192 records of the 65% training mix")
            digest.update(b"".join(lines))
            batch = [json.loads(line) for line in lines]
            sources.update(row["source"] for row in batch)
            for ids_row in tok.raw_batch([row["text"] for row in batch]):
                hits = [(a, b) for a, b in pairwise(ids_row) if a in partial and candidate(a, b)]
                counts.update(hits)
                docs.update(set(hits))
    ranked = sorted(counts, key=lambda pair: (-docs[pair], -counts[pair], pair))
    priority = [p for p in ranked if p in preferred]
    extra = list(dict.fromkeys(latin + priority + ranked))[:512]
    if len(extra) != 512:
        raise ValueError("Insufficient UTF-8 pairs")
    profiles = {
        "reuse": {"pairs": list(reuse_rules(pieces, ids, partial))},
        "unicode": {"pairs": extra, "latin": len(latin), "preferred": len(priority),
                        "training_records": sum(sources.values()), "sources": dict(sources),
                        "prefix_sha256": digest.hexdigest()},
    }
    for name, profile in profiles.items():
        extra_rows = len(extra) if name == "unicode" else 0
        manifest = dict(tok.manifest, vocab=tok.get_vocab_size() + extra_rows,
                        rules=len(tok.rules) + extra_rows, coverage=dict(mode=name, **profile))
        yield DEFAULT + "-" + name, (json.dumps(manifest, separators=(",", ":")) + "\n").encode()


def save_profile(output, name, blob):
    """Keep installed profiles compact, but make new training outputs portable."""
    dest = output / name
    dest.mkdir(parents=True, exist_ok=True)
    if output.resolve() != MODELS:
        for filename in ("stage1.json", "rules.tsv", "alignment.json", "fit_to_aligned.json"):
            with (dest / filename).open("xb") as stream:
                stream.write((MODELS / DEFAULT / filename).read_bytes())
    with (dest / "manifest.json").open("xb") as stream:
        stream.write(blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="65% Romanian mix, in training order (JSONL)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Compare manifests without writing")
    args = parser.parse_args()
    for name, blob in fit(args.sample):
        path = args.output / name / "manifest.json"
        if args.check:
            if path.read_bytes() != blob:
                raise ValueError(f"{name} coverage manifest differs")
        else:
            save_profile(args.output, name, blob)
        print(name, sha256(blob).hexdigest())

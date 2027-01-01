"""Replay the frozen vocabulary ablation on Romanian documents and all FLORES-200 sides."""

import argparse
import csv
import io
import json
import tempfile
from pathlib import Path

from benchmarks.common import EXPERIMENT, ROOT, read, sha, write
from benchmarks.coverage_domains import SPLITS, flores
from benchmarks.parallel_inputs import LOCK
from rai_superbpe import DEFAULT, load, load_path, normalize
from rai_superbpe.runtime import _complete
from training.domain_prepare import paragraph_hashes
from training.regional import BASE, BUDGETS, VOCAB, _json, _sha, extend_checkpoint
from training.regional_prepare import CACHE, CORPUS, REPORT, SOURCES, samples

TARGETS = ("ron_Latn", "eng_Latn", "deu_Latn", "hun_Latn", "ukr_Cyrl", "bul_Cyrl", "srp_Cyrl")


def audit(data, training):
    """Audit the frozen training samples. No evaluation string enters fitting."""
    spec = read(VOCAB)["training"]
    documents = set()
    for arm, groups in training.items():
        for lang, rows in groups.items():
            if _sha(_json(rows)) != spec[arm][lang]["sha256"]:
                raise ValueError(f"Different training content for {arm}/{lang}")
            documents.update(normalize(text) for _, text in rows)
    heldout = set()
    sentences = set()
    for domain, texts in data.items():
        if "_" in domain:
            sentences.update(" ".join(normalize(t).split()).encode() for t in texts)
        else:
            for text in texts:
                heldout.update(paragraph_hashes(normalize(text)))
    if any(paragraph_hashes(t) & heldout for t in documents):
        raise ValueError("Held-out paragraph found in training")
    # Check every full sentence as a substring, allowing whitespace differences.
    # Filter by observed prefixes to avoid scanning 5 MB once per sentence.
    flat = {" ".join(text.split()).encode() for text in documents}
    corpus = b"\0".join(flat)
    prefixes = {t[:24] for t in sentences}
    found = {prefix for i in range(len(corpus)) if (prefix := corpus[i:i + 24]) in prefixes}
    matches = {t for t in sentences if (len(t) < 24 or t[:24] in found) and t in corpus}
    # Some archive rows are a single character or a short placeholder. Report
    # every hit (including substrings inside a word) without copying any text.
    hits = [{"subset": name, "index": idx, "bytes": len(line)}
            for name, texts in data.items() if "_" in name
            for idx, text in enumerate(texts)
            if (line := " ".join(normalize(text).split()).encode()) in matches]
    if matches & flat or any(row["bytes"] > 3 or row["subset"] in TARGETS for row in hits):
        raise ValueError(f"Unexpected FLORES overlap: {hits}")
    return {
        "vocab_sha256": sha(VOCAB), "flores_sha256": LOCK["archives"]["flores"]["sha256"],
        "web_sha256": read(EXPERIMENT / "input_hashes.json")["web"],
        "training_strings": len(flat), "heldout_paragraph_hashes": len(heldout),
        "matching_paragraphs": 0, "unique_flores_sentences": len(sentences),
        "matching_full_records": 0, "flores_substring_matches": hits,
    }


def inputs(archive, web):
    data = flores(archive)
    if sha(web) != read(EXPERIMENT / "input_hashes.json")["web"]:
        raise ValueError("Unexpected Romanian web sample")
    docs = {"web": web}
    for domain, expected in SOURCES["public_sha256"].items():
        path = ROOT / f"data/public/{domain}.jsonl"
        if sha(path) != expected:
            raise ValueError(f"Different public input {domain}")
        docs[domain] = path
    for domain, path in docs.items():
        yield domain, [json.loads(row)["text"] for row in path.read_bytes().splitlines()]
    for code in TARGETS:
        yield code, data.pop(code)
    yield from data.items()


def measure(tok, texts, partial, baseline=None):
    lengths = []
    fragments = shorter = 0
    for i in range(0, len(texts), 128):
        batch = texts[i:i + 128]
        for text, ids in zip(batch, tok.raw_batch(batch), strict=True):
            if not ids or min(ids) < 128 or max(ids) >= tok.get_vocab_size():
                raise ValueError("Empty, reserved or invalid IDs")
            if (tok.decode(ids, skip_special_tokens=False) != text
                    or b"".join(map(tok._pieces.__getitem__, ids)) != text.encode()):
                raise ValueError("Inexact literal reconstruction")
            lengths.append(len(ids))
            fragments += sum(map(partial.__getitem__, ids))
    if baseline is not None:
        for new, old in zip(lengths, baseline, strict=True):
            if new > old:
                raise ValueError("Appending merges increased sequence length")
            shorter += new < old
    return lengths, fragments, shorter


def evaluate(data, folder):
    baseline = {}
    for arm, extra in [("base", 0), *((a, n) for n in BUDGETS for a in ("mono", "mixed"))]:
        if extra:
            dest = extend_checkpoint(BASE, folder / f"{arm}-{extra}", extra, arm=arm)
            tok = load_path(dest, normalization="literal")
        else:
            tok = load(DEFAULT, normalization="literal")
            original = tok._pieces
        if any(tok._pieces[i] != piece for i, piece in original.items()):
            raise ValueError("A base ID changed")
        partial = [not _complete(tok._pieces[i]) for i in range(tok.get_vocab_size())]
        for name, texts in data.items():
            lengths, fragments, shorter = measure(tok, texts, partial, baseline.get(name))
            if not extra:
                baseline[name] = lengths
            total, control = sum(lengths), sum(baseline[name])
            if name in TARGETS or "_" not in name:
                print(arm, extra, name, total, f"{100 * (control - total) / control:.3f}%", flush=True)
            yield {
                "dataset": name, "arm": arm, "extra": extra, "vocab": tok.get_vocab_size(),
                "docs": len(texts), "bytes": sum(len(t.encode()) for t in texts),
                "tokens": total, "tokens_per_doc": round(total / len(texts), 6),
                "devtest_tokens": sum(lengths[SPLITS["dev"]:]) if "_" in name else "",
                "shorter": shorter, "longer": 0, "saved_pct": round(100 * (control - total) / control, 6),
                "partial_utf8": fragments, "decode_failures": 0, "lengths_sha256": _sha(_json(lengths)),
            }
        del tok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flores", type=Path, default=ROOT / "out/parallel-inputs/flores.tgz")
    parser.add_argument("--web", type=Path, default=ROOT.parent / "results/audit/recovery/eval/web.jsonl")
    parser.add_argument("--audit", action="store_true", help="Only check the cached training text for overlap")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if read(VOCAB)["sources_sha256"] != sha(REPORT / "sources.json"):
        raise ValueError("Vocabulary provenance differs")
    if args.audit:
        record = audit(dict(inputs(args.flores, args.web)), samples(args.corpus))
        path = REPORT / "overlap.json"
        if args.check:
            if record != read(path):
                raise ValueError("Regional overlap audit differs")
        else:
            write(path, record)
        print(record)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        rows = list(evaluate(dict(inputs(args.flores, args.web)), Path(folder)))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = output.getvalue().encode()
    path = REPORT / "counts.csv"
    if args.check:
        if data != path.read_bytes():
            raise ValueError("Regional scores differ")
    else:
        path.write_bytes(data)
    print(len(rows), "measurements", _sha(data))


if __name__ == "__main__":
    main()

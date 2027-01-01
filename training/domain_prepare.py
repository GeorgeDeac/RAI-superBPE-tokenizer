"""Rebuild tokenizer-bakeoff's proxy locally. See data/domain/NOTICE for changes."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from rai_superbpe import normalize

ROOT = Path(__file__).resolve().parents[1]
PROXY = json.loads((ROOT / "data/domain/proxy.json").read_bytes())
TERMS, TEMPLATES, TECHNICAL_EVAL = (PROXY[k] for k in ("terms", "templates", "technical_eval"))
HASHES = {
    "train.jsonl": "dfa8d6938617eeceb99251693891c5ac4d9f137671c16e175944c217a19ca448",
    "eval.jsonl": "486777466c84fffaf924d3353509c31ba48e0f56974ee48fc251692b76c04b18",
    "terms.json": "c03387bc6459c051904be7d8fbfe8ae23bb16cee2c35965f268a79b74457c1ab"
}


def wikipedia(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=["id", "text"], batch_size=2048):
        yield from batch.to_pylist()


def paragraph_hashes(text):
    return {digest(line.strip()) for line in text.split("\n") if len(line.strip()) >= 40}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def excerpt(text: str) -> str:
    flat = " ".join(normalize(text).split())
    if len(flat.encode("utf-8")) <= 120:
        return flat
    return flat.encode("utf-8")[:120].decode("utf-8", errors="ignore").rsplit(" ", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--wiki", type=Path, required=True, help="20231101.ro, first parquet shard")
    parser.add_argument("--out", type=Path, default=Path("out/domain/proxy"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus
    manifest = [json.loads(line) for line in (corpus / "manifest.jsonl").read_bytes().splitlines()]
    heldout_ids = {row["source_id"] for row in manifest if row["domain"] == "wiki"}
    heldout_docs = {row["sha256_normalised"] for row in manifest}
    heldout_paragraphs = set((corpus / "heldout_paragraphs.sha256").read_text(encoding="utf-8").splitlines())
    assert heldout_docs and heldout_paragraphs
    train, seen = [], set()
    for row in wikipedia(args.wiki):
        if str(row["id"]) in heldout_ids:
            continue
        text = normalize(row["text"])
        if digest(text) in heldout_docs or paragraph_hashes(text) & heldout_paragraphs:
            continue
        snippet = excerpt(text)
        if len(snippet) < 70 or snippet in seen or digest(snippet) in heldout_paragraphs:
            continue
        seen.add(snippet)
        train.append({"id": f"wiki-{row['id']}", "text": snippet})
        if len(train) == 4096:
            break
    assert len(train) == 4096
    combinations = itertools.product(TEMPLATES, TERMS, ("A", "B", "C", "D"), range(8, 24))
    for index, (template, term, team, hour) in enumerate(combinations):
        text = template.format(term=term, team=team, hour=hour)
        if len(text.encode("utf-8")) <= 120:
            train.append({"id": f"synthetic-{index}", "text": text})
    train_text = {row["text"] for row in train}
    evaluation = []
    for path in sorted((corpus / "data").glob("*.jsonl")):
        if path.stem not in {"books", "forums", "legal", "news", "wiki"}:
            continue
        examples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        chosen = set()
        for row in sorted(examples, key=lambda x: digest(x["id"])):
            text = excerpt(row["text"])
            if len(text) < 45 or text in train_text or text in chosen:
                continue
            chosen.add(text)
            evaluation.append({"id": row["id"], "domain": path.stem, "text": text})
            if len(chosen) == 48:
                break
        assert len(chosen) == 48
    for index, text in enumerate(TECHNICAL_EVAL):
        assert text not in train_text
        evaluation.append({"id": f"technical-{index}", "domain": "technical", "text": text})
    assert len(evaluation) == 252
    (args.out / "terms.json").write_text(json.dumps(TERMS, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for name, split in (("train", train), ("eval", evaluation)):
        path = args.out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split), encoding="utf-8", newline="\n")
        print(name, len(split), sum(len(row["text"].encode("utf-8")) for row in split), digest(path.read_text(encoding="utf-8")))

    for name, expected in HASHES.items():
        actual = hashlib.sha256((args.out / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} differs from proxy hash: {actual}")


if __name__ == "__main__":
    main()

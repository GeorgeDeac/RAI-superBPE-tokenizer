"""Audit the archived fits with the private replay inputs. Export aggregates only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from benchmarks.common import EXPERIMENT, domains, read, sha, texts, write
from benchmarks.proxy import Protocol, sample_inputs
from benchmarks.training_data import CONTEXT, DATASETS, validate
from rai_superbpe.train_mix import _records, _ro70

ROMANIAN = ("fineweb2", "hplt2")


def key(text):
    return hashlib.sha256(text.encode()).digest()


def source_index(capped):
    import pyarrow.parquet as pq

    lookup, hashes = {}, {}
    for path in sorted(capped.glob("*.parquet")):
        hashes[path.name] = sha(path)
        batches = pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text", "metadata.source"])
        for batch in batches:
            for row in batch.to_pylist():
                digest = key(row["text"])
                source = row["metadata"]["source"]
                if source not in ROMANIAN:
                    raise ValueError(f"Unknown Romanian source in {path.name}")
                if lookup.setdefault(digest, source) != source:
                    lookup[digest] = None  # reject ambiguous selected rows
    return lookup, hashes


def summarize(rows, lookup, parents):
    stats = {s: dict(documents=0, characters=0, utf8_bytes=0) for s in DATASETS}
    framed = hashlib.sha256()
    shared = set()
    for source, text in rows:
        data = text.encode()
        if source == "ro_web" or (source.endswith(".parquet") and Path(source).parent.name == "capped"):
            digest = hashlib.sha256(data).digest()
            source = lookup.get(digest)
            if not source:
                raise ValueError("Missing or ambiguous source for selected Romanian document")
            if digest in parents:
                shared.add(digest)
        elif source.endswith(".parquet"):
            source = Path(source).parent.name
        item = stats[source]
        item["documents"] += 1
        item["characters"] += len(text)
        item["utf8_bytes"] += len(data)
        framed.update(len(data).to_bytes(8, "big"))
        framed.update(data)
    return dict(sources=stats, framed_sha256=framed.hexdigest(), shared_proxy_parents=len(shared))


def sample_rows(path):
    with path.open("rb") as f:
        for line in f:
            row = json.loads(line)
            yield row["source"], row["text"]


def trace(parts, capped, sample, eval_dir):
    base = read(CONTEXT / "ro70.json")
    if any(sha(parts / filename) != h for filename, h in base["parts"].items()):
        raise ValueError("Partition digest mismatch")
    if sha(sample) != read(CONTEXT / "quota.json")["sha256"]:
        raise ValueError("Sample digest mismatch")
    lookup, hashes = source_index(capped)
    windows = {s: dict(windows=0, utf8_bytes=0) for s in ROMANIAN}
    parents = set()

    def accepted(doc, window):
        digest = key(doc)
        parents.add(digest)
        source = lookup.get(digest)
        if not source:
            raise ValueError("Missing or ambiguous proxy parent")
        windows[source]["windows"] += 1
        windows[source]["utf8_bytes"] += len(window.encode())

    _, meta = sample_inputs(domains(eval_dir, proxy=True), texts(parts / "ro.jsonl"),
                            Protocol(), on_accept=accepted)
    if meta != read(EXPERIMENT / "proxy.json")["inputs"]:
        raise ValueError("Proxy input digest mismatch")
    mixes = {"quota": summarize(sample_rows(sample), lookup, parents)}
    for name, share in (("ro70", 70), ("ro48", 47.5)):
        ro = int(20_000_000 * share)
        skipped = Counter()
        rows = _ro70(lambda group: _records(parts, group), {"ro": ro, "other": 2_000_000_000 - ro},
                     Counter(), skipped)
        mixes[name] = summarize(rows, lookup, parents)
        if skipped:
            raise ValueError("Unexpected overshoot in ordered sample")
    return dict(capped_parquet_sha256=hashes, mixes=mixes, proxy=dict(
        sources=windows, distinct_parents=len(parents), train_sha256=meta["train"]["sha256"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parts", "capped", "sample", "eval-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path, default=CONTEXT / "training-sources.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = trace(args.parts, args.capped, args.sample, args.eval_dir)
    validate(result)
    if args.check:
        if result != read(args.output):
            raise ValueError("Source trace differs from saved data")
        print("Source trace verified.")
    else:
        write(args.output, result)


if __name__ == "__main__":
    main()

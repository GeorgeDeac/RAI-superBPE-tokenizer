"""Reproduce the curated portion of the RAI gate (pax-k/rai, Apache-2.0).

Freeze *counts* for optional external baselines so every bundled candidate
can be evaluated offline. Order and normalization are bound to the fixture.
"""
import argparse
import hashlib
import json
import random
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from rai_superbpe import display_name, EXTERNAL, load, raw_batch
from rai_superbpe.text import RO_DIACRITICS
from rai_superbpe.train_bpe import N_SPECIAL
from .common import ROOT, domains, read

ORDER = ("wiki", "legal", "books")
BASELINES = ("llama-3-8b", "gemma-3-4b-pt", "eurollm-9b")
FIXTURE = ROOT / "data/g2/gate_counts.json"
THRESHOLD = 0.20
RESAMPLES = 1000
WHITESPACE = re.compile(r"[ \t\u00a0]{2,}")
DIACRITIC = re.compile("[" + "".join(sorted(RO_DIACRITICS)) + "]")


def data_hashes(data):
    return {d: hashlib.sha256("\0".join(data[d]).encode()).hexdigest() for d in ORDER}


def prepare(data):
    """Keep document positions so only changed documents need re-encoding."""
    collapsed = {}
    for domain in ORDER:
        collapsed[domain] = [(i, WHITESPACE.sub(" ", t))
                              for i, t in enumerate(data[domain]) if WHITESPACE.search(t)]
    return collapsed


def count(tok, data, collapsed, *, check=True, observer=None):
    counts = {"original": {}, "collapsed": {}}
    checks = {}
    for domain in ORDER:
        docs = data[domain]
        lengths = []
        failures = controls = dia_in = dia_out = 0
        for offset in range(0, len(docs), 32):
            batch = docs[offset:offset + 32]
            encoded = raw_batch(tok, batch)
            if observer:
                observer(domain, offset, batch, encoded)
            for text, ids in zip(batch, encoded, strict=True):
                lengths.append(len(ids))
                if check:
                    decoded = tok.decode(ids, skip_special_tokens=False)
                    failures += decoded != text
                    controls += min(ids, default=N_SPECIAL) < N_SPECIAL
                    dia_in += len(DIACRITIC.findall(text))
                    dia_out += len(DIACRITIC.findall(decoded))
        counts["original"][domain] = lengths
        reduced = lengths.copy()
        for offset in range(0, len(collapsed[domain]), 32):
            batch = collapsed[domain][offset:offset + 32]
            encoded = raw_batch(tok, [text for _, text in batch])
            for (index, _), ids in zip(batch, encoded, strict=True):
                reduced[index] = len(ids)
        counts["collapsed"][domain] = reduced
        if check:
            checks[domain] = {
                "docs": len(docs), "tokens": sum(lengths), "collapsed_tokens": sum(reduced),
                "roundtrip_failures": failures, "docs_with_control_ids": controls,
                "diacritics_in": dia_in, "diacritics_out": dia_out,
                "chars_per_token": sum(map(len, docs)) / sum(lengths),
                "bytes_per_token": sum(len(t.encode()) for t in docs) / sum(lengths),
            }
    return counts, checks


def make_fixture(external_dir, destination):
    data = domains()
    collapsed = prepare(data)
    baselines = {}
    for name in BASELINES:
        tok = load(name, external_dir=external_dir)
        print(f"Counting {display_name(name)}", flush=True)
        counts, _ = count(tok, data, collapsed, check=False)
        baselines[name] = {"sha256": EXTERNAL[name]["sha256"], "counts": counts}
    fixture = {"normalized_sha256": data_hashes(data), "baselines": baselines}
    destination.write_bytes((json.dumps(fixture, separators=(",", ":")) + "\n").encode())


def references(data):
    fixture = read(FIXTURE)
    if fixture["normalized_sha256"] != data_hashes(data):
        raise ValueError("Public corpus differs from the gate fixture")
    rows = fixture["baselines"]
    for name in BASELINES:
        if rows[name]["sha256"] != EXTERNAL[name]["sha256"]:
            raise ValueError(f"Gate baseline changed for {name}")
    return {name: rows[name]["counts"] for name in BASELINES}


@lru_cache(maxsize=4)
def draws(n):
    """Use the same document draws as RAI, including seed and domain order."""
    rng = random.Random(0)
    return np.fromiter((rng.randrange(n) for _ in range(n * RESAMPLES)),
                       dtype=np.int32, count=n * RESAMPLES).reshape(RESAMPLES, n)


def paired(candidate, baseline):
    if not candidate or len(candidate) != len(baseline) or min(baseline) <= 0:
        raise ValueError("Expected paired counts with positive reference lengths")
    indices = draws(len(candidate))
    a, b = [np.asarray(c, dtype=np.int64)[indices].sum(axis=1) for c in (candidate, baseline)]
    stats = np.sort(1 - a / b)
    return {
        "reduction": 1 - sum(candidate) / sum(baseline),
        "lo": float(stats[int(.025 * (RESAMPLES - 1))]),
        "hi": float(stats[int(.975 * (RESAMPLES - 1))]),
    }


def pool(counts):
    return [n for domain in ORDER for n in counts[domain]]


def score(counts, checks, refs):
    reasons = []
    vs = {}
    for name in BASELINES:
        vs[name] = {}
        for view in ("original", "collapsed"):
            candidate, baseline = counts[view], refs[name][view]
            vs[name][view] = {d: paired(candidate[d], baseline[d]) for d in ORDER}
            vs[name][view]["curated"] = paired(pool(candidate), pool(baseline))
        # Compare lengths directly so 1 - 0.8 rounding down cannot reject exactly 20%.
        if sum(pool(counts["original"])) > (1 - THRESHOLD) * sum(pool(refs[name]["original"])):
            reasons.append(f"Below {THRESHOLD:.0%} reduction against {name}")
    for domain in ORDER:
        check = checks[domain]
        if check["roundtrip_failures"]:
            reasons.append(f"Round-trip failure on {domain}")
        if check["diacritics_in"] != check["diacritics_out"]:
            reasons.append(f"Diacritic count changed on {domain}")
        if check["docs_with_control_ids"]:
            reasons.append(f"Literal input emitted a control ID on {domain}")
    return {
        "pass": not reasons, "fail_reasons": reasons, "domains": checks, "vs": vs,
        "tokens": sum(pool(counts["original"])), "collapsed_tokens": sum(pool(counts["collapsed"])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=FIXTURE)
    args = parser.parse_args()
    make_fixture(args.external_dir, args.output)

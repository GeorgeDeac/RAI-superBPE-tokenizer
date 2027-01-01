"""Measure X on the exact document, timing and append inputs of the flat controls."""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import numpy as np

from rai_superbpe import B96, DEFAULT, load
from . import public, runtime
from .common import PUBLIC, ROOT, domains, read, write
from .xvariants import X_KEYS, X_DIR, load_x, coverage_key

DEST = ROOT / "reports/structured"
ENCODERS = X_KEYS[:-1]


def documents(tok, data):
    results, bases, tuples = {}, set(), set()
    for name, docs in data.items():
        counts, digest, collapsed = [], sha256(), 0
        for start in range(0, len(docs), 64):
            batch = docs[start:start + 64]
            changed = []
            for text, row in zip(batch, tok.encode_batch(batch), strict=True):
                if tok.decode(row) != tok.normalize(text):
                    raise ValueError(f"{name} document {len(counts)} failed to round-trip")
                counts.append(len(row))
                digest.update(len(row).to_bytes(4, "little"))
                digest.update(np.asarray(row, dtype="<u4").tobytes())
                tuples.update(row)
                bases.update(pos.base for pos in row)
                flat = public.COLLAPSE.sub(" ", text)
                if flat == text:
                    collapsed += len(row)
                else:
                    changed.append(flat)
            collapsed += sum(map(len, tok.encode_batch(changed)))
        results[name] = dict(counts=counts, tokens=sum(counts), collapsed=collapsed,
                             ids_sha256=digest.hexdigest(), failures=0)
    return dict(domains=results, tokens=sum(r["tokens"] for r in results.values()),
                collapsed=sum(r["collapsed"] for r in results.values()), active=len(bases),
                distinct_tuples=len(tuples), vocab=len(tok.pieces), kind="SuperBPE+ X", failures=0,
                triples=sum(len(r) == 1 for r in tok.encode_batch(public.TRIPLES)))


def measure_documents(out):
    docs, meta = public.corpus()
    if meta != read(ROOT/"reports/public.json")["corpus"]:
        raise ValueError("Public corpus differs")
    rows = {}
    for key in ENCODERS:
        print("Counting", key, flush=True)
        rows[key] = documents(load_x(key), docs)
    write(out/"public.json", dict(corpus=meta, models=rows, aliases={X_KEYS[-1]: X_KEYS[-2]}))


def verify_controls(rows):
    controls = read(DEST/"coverage.json")["models"]
    for key, result in rows.items():
        for domain, row in result["domains"].items():
            ref = controls[coverage_key(key)]["domains"][domain]
            if row["ids_sha256"] != ref["ids_sha256"] or row["tokens"] != ref["positions"]:
                raise ValueError(f"{key} encoding differs on {domain}")


def with_aliases(data):
    return {**data["models"], **{k: data["models"][v] for k,v in data["aliases"].items()}}


def append_timing(tok, texts, repeats):
    from experiments.plus.xstream import XStream

    prev, suffix = [s[:4096] for s in texts], [s[4096:] for s in texts]
    states = [XStream(tok) for _ in texts]
    XStream.append_batch(states, prev)
    if [s.positions for s in states] != tok.encode_batch(prev):
        raise ValueError("Streaming prefix mismatch")
    truth = tok.encode_batch(texts)
    times = {"full": [], "append": []}
    for rep in range(repeats+1):
        clones = [copy.copy(state) for state in states]
        for clone, state in zip(clones, states, strict=True):
            clone._positions = state.positions
        for op in (("full", "append") if rep % 2 else ("append", "full")):
            start = perf_counter()
            if op == "full":
                got = tok.encode_batch(texts)
            else:
                changes = XStream.append_batch(clones, suffix)
                got = [s.positions for s in clones]
            elapsed = perf_counter()-start
            if got != truth:
                raise ValueError("Streaming continuation mismatch")
            if rep:
                times[op].append(elapsed)
    return dict(prompts=len(texts), prefix_chars=4096, append_chars=80, tokens=sum(map(len,truth)),
                previous=sum(len(s.positions) for s in states), reused=sum(d.keep for d in changes),
                speedup=median(times["full"])/median(times["append"]), seconds=times)


def timing(extra, out):
    inputs = domains(extra)
    data = runtime.samples_by_domain({**inputs, "legal_collapsed":
        [public.COLLAPSE.sub(" ", s) for s in inputs["legal"]]})
    pool = [doc for k in (*PUBLIC,"web") for doc in inputs[k] if len(doc) >= 4176]
    random.Random(232).shuffle(pool)
    texts = [doc[:4176] for doc in pool[:512]]
    hashes = {k:sha256("\0".join(v).encode()).hexdigest() for k,v in data.items()}
    digest = sha256("\0".join(texts).encode()).hexdigest()
    replay = X_DIR/"replay"
    if (hashes != read(replay/"runtime.json")["samples_sha256"]
            or digest != read(replay/"streaming.json")[B96]["samples_sha256"]):
        raise ValueError("Runtime input drift")
    result = dict(samples_sha256=hashes, stream_sha256=digest, workers=os.environ.get("RAYON_NUM_THREADS"),
                  repetitions=5, models={}, aliases={X_KEYS[-1]:X_KEYS[-2]})
    for key in (DEFAULT,*ENCODERS):
        print("Timing", key, flush=True)
        if key == DEFAULT:
            _, stats = runtime.time_tokenizer(DEFAULT, data, 5)
            stream = runtime.time_stream(load(DEFAULT), texts, 5)
        else:
            fast, portable = load_x(key, "cython"), load_x(key)
            rng = random.Random(277)
            stats = dict(backend="X + Cython B", domains={})
            for k, docs in data.items():
                reference = portable.encode_batch(docs)
                enc = runtime._time_methods(dict(current=fast.encode_batch, portable=portable.encode_batch),
                                            docs, reference, 5, rng)
                dec = runtime._time_methods(dict(current=lambda batch:[fast.decode(r) for r in batch]),
                                            reference, [fast.normalize(doc) for doc in docs], 5, rng)
                stats["domains"][k] = dict(bytes=sum(len(s.encode()) for s in docs), encode=enc, decode=dec)
            mb = sum(v["bytes"] for v in stats["domains"].values())/1e6
            for field in ("encode","decode"):
                stats[field+"_MBps"] = {method:mb/sum(median(v[field][method]) for v in stats["domains"].values())
                                        for method in stats["domains"]["wiki"][field]}
            stream = append_timing(fast, texts, 5)
        result["models"][key] = dict(timing=stats, stream=stream)
        print(key, stats["encode_MBps"], stream["speedup"], flush=True)
    write(out/"runtime.json",result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"out/structured")
    parser.add_argument("--extra",type=Path,help="Also time the extended sample and 512 appends")
    parser.add_argument("--check",action="store_true",help="Verify deterministic counts and ordered tuples")
    args = parser.parse_args()
    measure_documents(args.out)
    if args.check:
        verify_controls(read(args.out/"public.json")["models"])
    if args.check and read(args.out/"public.json") != read(DEST/"public.json"):
        raise ValueError("X document evidence differs")
    if args.extra:
        timing(args.extra,args.out)


if __name__ == "__main__":
    main()

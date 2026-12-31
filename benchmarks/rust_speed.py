"""Time the same trained IDs through native Rust and the existing exact adapter."""

import argparse
import os
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import tokenizers
import transformers

from rai_superbpe import DEFAULT, MODELS, RAISuperBPETokenizerFast
from rai_superbpe.tokenization_rai_fast import _PACKED

from .common import ROOT, write
from .json_speed import speed_corpus
from .rust_native import exported


def measure(name, directory, texts, size, repeats):
    if not _PACKED:
        raise ValueError("Compare against the optimized adapter using a supported Tokenizers version")
    ref = RAISuperBPETokenizerFast.from_rai(name, runtime_backend="portable")
    raw, hf = exported(directory / name, name, False)
    ids = ref.engine.raw_batch(texts)

    def spans(tok):
        rows = tok(texts, return_attention_mask=False, return_offsets_mapping=True)
        return rows.input_ids, rows.offset_mapping

    methods = {
        "portable_ids": lambda: ref.engine.raw_batch(texts),
        "rust_ids": lambda: [r.ids for r in raw.encode_batch_fast(texts, add_special_tokens=False)],
        "portable_hf": lambda: ref(texts, return_attention_mask=False).input_ids,
        "rust_hf": lambda: hf(texts, return_attention_mask=False).input_ids,
        "portable_spans": lambda: spans(ref),
        "rust_spans": lambda: spans(hf),
        "portable_decode": lambda: [ref.engine.decode(r) for r in ids],
        "rust_decode": lambda: raw.decode_batch(ids),
    }
    rng = random.Random(42)
    times = {key: [] for key in methods}
    expected = spans(ref)
    for iteration in range(repeats + 1):
        keys = list(methods)
        rng.shuffle(keys)
        for key in keys:
            start = perf_counter_ns()
            result = methods[key]()
            duration = perf_counter_ns() - start
            target = texts if key.endswith("decode") else expected if key.endswith("spans") else ids
            if result != target:
                raise ValueError(f"{name} incorrect output in {key}")
            del result
            if iteration:
                times[key].append(duration)
    return {
        "nanoseconds": times,
        "MB_s": {k: size * 1000 / median(t) for k, t in times.items()},
        "ratios": {
            k: median(times["portable_" + k]) / median(times["rust_" + k])
            for k in ("ids", "hf", "spans", "decode")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--exports", type=Path, default=ROOT / "out/rust/exports")
    parser.add_argument("--output", type=Path, default=ROOT / "out/rust/rust-speed.json")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Provide at least one repeat")
    samples, counts, size = speed_corpus()
    report = {
        "documents": counts,
        "source_bytes": size,
        "repeats": args.repeats,
        "cpu": platform.processor(),
        "platform": platform.system(),
        "python": platform.python_version(),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
        "tokenizers": tokenizers.__version__,
        "transformers": transformers.__version__,
        "models": {},
    }
    names = sorted(p.parent.name for p in MODELS.glob("*/stage1.json")) if args.all else [DEFAULT]
    for name in sorted(names, key=lambda x: x != DEFAULT):
        row = measure(name, args.exports, samples, size, args.repeats)
        report["models"][name] = row
        write(args.output, report)
        print(name, row["ratios"], flush=True)


if __name__ == "__main__":
    main()

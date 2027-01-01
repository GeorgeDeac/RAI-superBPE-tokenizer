"""Time the same 90 whole documents through both Transformers interfaces."""
import argparse
import os
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import tokenizers
import transformers

from rai_superbpe import (
    MODELS,
    RAISuperBPETokenizer,
    RAISuperBPETokenizerFast,
    display_name,
)
from rai_superbpe import tokenization_rai_fast as adapter

from .common import read, write
from .public import ROOT, corpus


def benchmark(name, samples, expected, size, repeats):
    slow = RAISuperBPETokenizer.from_rai(name, runtime_backend="portable")
    fast = RAISuperBPETokenizerFast.from_rai(name, runtime_backend="portable")
    ids = slow.engine.raw_batch(samples)
    if sum(map(len, ids)) != expected:
        raise ValueError(f"{name} input drift")

    def all_alignments():
        batch = fast(samples, return_offsets_mapping=True)
        # Include materialization, even for applications accessing every row.
        for encoding in batch.encodings:
            assert isinstance(encoding, tokenizers.Encoding)
        return batch

    def callback():
        with patch.object(adapter, "_PACKED", False):
            return fast(samples, return_offsets_mapping=True)

    methods = {
        "python_ids": lambda: slow(samples, return_attention_mask=False).input_ids,
        "fast_ids": lambda: fast.encode_batch_fast(samples),
        "fast_call": lambda: fast(samples, return_attention_mask=False).input_ids,
        "python_offsets": lambda: slow(samples, return_offsets_mapping=True),
        "fast_offsets": lambda: fast(samples, return_offsets_mapping=True),
        "full_offsets": all_alignments,
        "callback_offsets": callback,
        "python_decode": lambda: slow.batch_decode(ids),
        "fast_decode": lambda: fast.batch_decode(ids),
    }
    reference = methods["python_offsets"]()
    native = [e.__getstate__() for e in callback().encodings]
    timings = {k: [] for k in methods}
    rng = random.Random(42)
    for rep in range(repeats + 1):
        order = list(methods)
        rng.shuffle(order)
        for key in order:
            result = None  # Exclude destruction of the previous result.
            start = perf_counter_ns()
            result = methods[key]()
            duration = perf_counter_ns() - start
            if key.endswith("_offsets"):
                if result.data != reference.data:
                    raise ValueError(f"{name} mismatched {key}")
                if key != "python_offsets" and (
                        not result.is_fast or [e.__getstate__() for e in result.encodings] != native):
                    raise ValueError(f"{name} mismatched native alignments for {key}")
            elif result != (samples if key.endswith("_decode") else ids):
                raise ValueError(f"{name} mismatched {key}")
            if rep:
                timings[key].append(duration)
    return {"tokens": expected, "nanoseconds": timings,
            "MB_s": {k: size * 1000 / median(t) for k, t in timings.items()}}


def run(repeats, destination):
    if repeats < 1:
        raise ValueError("Provide at least one repeat")
    data, meta = corpus()
    reference = read(ROOT / "reports/public.json")
    if meta != reference["corpus"]:
        raise ValueError("Corpus drift")
    samples, counts = [], {}
    for domain, texts in data.items():
        total = 0
        for n, text in enumerate(texts, 1):
            total += len(text.encode())
            samples.append(text)
            if total >= 100_000:
                break
        counts[domain] = n
    size = sum(len(t.encode()) for t in samples)
    report = {
        "documents": counts, "source_bytes": size, "backend": "portable", "repeats": repeats,
        "cpu": platform.processor(), "platform": platform.system(), "python": platform.python_version(),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS"), "tokenizers": tokenizers.__version__,
        "transformers": transformers.__version__, "models": {},
    }
    for name in sorted(p.parent.name for p in MODELS.glob("*/manifest.json")):
        row = reference["models"][name]
        expected = sum(sum(row["domains"][d]["counts"][:n]) for d, n in counts.items())
        measurement = benchmark(name, samples, expected, size, repeats)
        report["models"][name] = measurement
        print(display_name(name), {k: round(v, 2) for k, v in measurement["MB_s"].items()}, flush=True)
        write(destination, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "out/native-fast/fast-speed.json")
    args = parser.parse_args()
    run(args.repeats, args.output)

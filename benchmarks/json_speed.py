"""Time the stock export and the exact implementation on the same whole documents."""

import argparse
import os
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import tokenizers
import transformers
from transformers import AutoTokenizer

from rai_superbpe import DEFAULT, MODELS, RAISuperBPETokenizerFast
from rai_superbpe.native_json import DEFAULT_PROGRAM, check_export, export_native_json
from rai_superbpe.verified import VerifiedEncoder

from .common import ROOT, read, write
from .native_json import reload_candidate
from .public import corpus


def benchmark(name, folder, samples, size, repeats, program=DEFAULT_PROGRAM):
    if not folder.exists():
        export_native_json(folder, name=name, allow_approximate=True, program=program)
    exact = RAISuperBPETokenizerFast.from_rai(name, runtime_backend="portable")
    stats = check_export(folder, exact.engine, program=program)
    if stats["model"] != name or stats["aligned"]:
        raise ValueError("Check the selected variant and ID layout")
    previous = reload_candidate(exact.engine)
    previous.encode_special_tokens = True
    stock = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if stock.get_vocab() != exact.get_vocab():
        raise ValueError("Unexpected vocabulary")

    def raw(backend):
        return [r.ids for r in backend.encode_batch_fast(samples, add_special_tokens=False)]

    verifier = VerifiedEncoder(exact.engine, stock.backend_tokenizer)
    methods = {
        "verified": lambda: verifier.raw_batch(samples),
        "exact": lambda: exact.engine.raw_batch(samples),
        "previous": lambda: raw(previous),
        "compiled": lambda: raw(stock.backend_tokenizer),
        "exact_hf": lambda: exact(samples, return_attention_mask=False).input_ids,
        "compiled_hf": lambda: stock(samples, return_attention_mask=False).input_ids,
    }
    rng = random.Random(42)
    timings = {k: [] for k in methods}
    warm = {}
    for trial in range(repeats + 1):
        keys = list(methods)
        rng.shuffle(keys)
        for key in keys:
            rows = None
            start = perf_counter_ns()
            rows = methods[key]()
            duration = perf_counter_ns() - start
            if not trial:
                warm[key] = rows
            elif rows != warm[key]:
                raise ValueError(f"{name} unstable IDs for {key}")
            else:
                timings[key].append(duration)
    for key in ("exact", "compiled"):
        if warm[key] != warm[key + "_hf"]:
            raise ValueError(f"{key} wrapper changed IDs")
    if warm["verified"] != warm["exact"]:
        raise ValueError("Verified path changed IDs")
    different = {
        key: sum(x != y for x, y in zip(warm["exact"], rows, strict=True)) for key, rows in warm.items()
    }
    return {
        "different_documents": different,
        "nanoseconds": timings,
        "MB_s": {k: size * 1000 / median(t) for k, t in timings.items()},
    }


def speed_corpus():
    """Use whole documents through 100 kB per domain in both JSON benchmarks."""
    data, meta = corpus()
    if meta != read(ROOT / "reports/public.json")["corpus"]:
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
    return samples, counts, sum(len(t.encode()) for t in samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--program", type=Path, default=DEFAULT_PROGRAM)
    parser.add_argument("--exports", type=Path, default=ROOT / "out/native-json/exports")
    parser.add_argument("--output", type=Path, default=ROOT / "out/native-json/verified-speed.json")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Provide at least one repeat")
    samples, counts, size = speed_corpus()
    report = {
        "documents": counts,
        "source_bytes": size,
        "backend": "portable",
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
        row = benchmark(name, args.exports / name, samples, size, args.repeats, args.program)
        report["models"][name] = row
        print(name, row["MB_s"], flush=True)
        write(args.output, report)


if __name__ == "__main__":
    main()

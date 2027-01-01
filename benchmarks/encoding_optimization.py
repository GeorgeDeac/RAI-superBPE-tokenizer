"""Replay the checked 90-document CPU trial in one interpreter per native build."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import platform
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import tokenizers

from rai_superbpe import DEFAULT, MODELS, load, raw_batch
from rai_superbpe.runtime import _quick_normalize

from .common import ROOT, read, sha, write
from .public import corpus, score


def engine(build, export):
    if build != "rust":
        tok = load(DEFAULT, backend="cython")
        if (getattr(tok, "_native_ids", None) is not None) != (build == "after"):
            raise ValueError("Selected runtime and Cython build disagree")
        return tok
    info = read(export / "rust_native.json")
    path = export / "tokenizer.json"
    if (info["model"] != DEFAULT or info["aligned"] or info["tokenizers"] != tokenizers.__version__
            or info["manifest_sha256"] != sha(MODELS / DEFAULT / "manifest.json")
            or info["tokenizer_sha256"] != sha(path)):
        raise ValueError("Expected the matching learned-order Rust export and wheel")
    tok = tokenizers.Tokenizer.from_file(str(path))
    if not tok.encode_special_tokens or not isinstance(tok.model, tokenizers.models.SuperBPE):
        raise ValueError("Expected both native stages with literal controls")
    return tok


def profile(tok, texts, repeats):
    """Time individual baseline operations on fixed inputs. Timings are not additive."""
    fast, slow = [], []
    for text in texts:
        clean = _quick_normalize(text)
        if clean is None:
            slow.append(text)
        else:
            fast.append(clean)
    first = tok._normalized.encode_batch_fast(texts, add_special_tokens=False)
    ids = [row.ids for row in first]
    operations = {
        "normalization_screen": lambda: [_quick_normalize(t) for t in texts],
        "stage1_simple": lambda: tok._normalized.encode_batch_fast(fast, add_special_tokens=False),
        "stage1_complex": lambda: tok._raw.encode_batch_fast(slow, add_special_tokens=False),
        "stage2_including_conversion": lambda: tok._second(first),
        "extract_ids": lambda: [e.ids for e in first],
        "merge_prepared_ids": lambda: [tok._merger.merge(row) for row in ids],
    }
    times = {}
    for name, run in operations.items():
        run()
        times[name] = []
        for _ in range(repeats):
            start = perf_counter_ns()
            result = run()
            times[name].append(perf_counter_ns() - start)
            del result
    return dict(simple=len(fast), complex=len(slow), stage1_ids=sum(map(len, ids)), nanoseconds=times)


def worker(args):
    tok = engine(args.build, args.rust_export)
    data, meta = corpus()
    reference = read(ROOT / "reports/public.json")
    if reference["corpus"] != meta:
        raise ValueError("Unexpected corpus")
    expected = reference["models"][DEFAULT]
    counts = read(ROOT / "reports/throughput.json")["documents"]
    texts = [t for domain, docs in data.items() for t in docs[:counts[domain]]]
    size = sum(len(t.encode()) for t in texts)
    if (len(texts), size) != (90, 309695):
        raise ValueError("Unexpected throughput inputs")
    probe = "\u015f\u0327\u0327"
    probe_ids = raw_batch(tok, [probe])[0]
    if (probe_ids != [420, 264, 228, 264, 227] or tok.encode(probe).ids != probe_ids
            or tok.decode(probe_ids, skip_special_tokens=False) != "\u0219\u0327\u0326"):
        raise ValueError("Repeated cedilla normalization changed")
    # Match benchmarks.throughput.measure, yielding between complete trials.
    gold = raw_batch(tok, texts)
    if [tok.decode(row, skip_special_tokens=False) for row in gold] != texts:
        raise ValueError("Decode mismatch")
    times = {"encode": [], "decode": []}
    for _ in range(args.repeats):
        print("ready", flush=True)
        input()
        start = perf_counter_ns()
        encoded = raw_batch(tok, texts)
        middle = perf_counter_ns()
        decoded = [tok.decode(row, skip_special_tokens=False) for row in gold]
        end = perf_counter_ns()
        if encoded != gold or decoded != texts:
            raise ValueError("Unstable IDs or decoding")
        times["encode"].append(middle - start)
        times["decode"].append(end - middle)
    print("ready", flush=True)
    input()
    digest = hashlib.sha256()
    for row in gold:
        digest.update(len(row).to_bytes(4, "little"))
        digest.update(np.asarray(row, dtype="<u4").tobytes())
    report = dict(model=DEFAULT, build=args.build, tokenizers=tokenizers.__version__,
                  python=platform.python_version(), platform=platform.system(), cpu=platform.processor(),
                  rayon=os.environ.get("RAYON_NUM_THREADS"), openmp=os.environ.get("OMP_NUM_THREADS"),
                  documents=counts, source_bytes=size, ids_sha256=digest.hexdigest(),
                  repeated_cedilla_ids=probe_ids, tokens=sum(map(len, gold)), nanoseconds=times,
                  **{f"{k}_MBps": size * 1000 / median(t) for k, t in times.items()})
    if args.build == "before":
        report["profile"] = profile(tok, texts, args.repeats)
    elif args.build == "after":
        report["fallback_rows"] = tok._native_ids.encode_batch(tuple(texts), True).count(None)
    else:
        report["tokenizer_sha256"] = sha(args.rust_export / "tokenizer.json")
    result = score(tok, data)
    if result != expected:
        raise ValueError("Published counts, digests, probes or round trips differ")
    report["public"] = {key: dict(tokens=row["tokens"], failures=row["failures"],
                                  ids_sha256=row["ids_sha256"], documents=len(row["counts"]))
                        for key, row in result["domains"].items()}
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-src", type=Path, required=True)
    parser.add_argument("--rust-wheel-dir", type=Path, required=True)
    parser.add_argument("--rust-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--build", choices=["before", "after", "rust"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Provide positive repeats")
    if args.build:
        return worker(args)
    paths = {"before": [args.before_src], "after": [ROOT / "src"],
             "rust": [args.rust_wheel_dir, ROOT / "src"]}
    rng = random.Random(42)
    order = [rng.sample(list(paths), len(paths)) for _ in range(args.repeats)]
    jobs, results = {}, {}
    with ExitStack() as stack:
        for key, path in paths.items():
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, path)))
            cmd = [sys.executable, "-m", "benchmarks.encoding_optimization", *sys.argv[1:], "--build", key]
            jobs[key] = stack.enter_context(subprocess.Popen(
                cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
            stack.callback(jobs[key].stdin.close)
            if jobs[key].stdout.readline().strip() != "ready":
                raise ValueError(f"{key} load or warm-up failed")
        for keys in order:
            for key in keys:
                print(file=jobs[key].stdin, flush=True)
                if jobs[key].stdout.readline().strip() != "ready":
                    raise ValueError(f"{key} measurement failed")
        for key, job in jobs.items():
            output, _ = job.communicate("\n")
            if job.returncode:
                raise ValueError(f"{key} public parity failed")
            row = results[key] = json.loads(output)
            print(key, row["ids_sha256"], row["encode_MBps"], row["decode_MBps"], flush=True)
    if len({r["ids_sha256"] for r in results.values()}) != 1:
        raise ValueError("Throughput IDs changed")
    write(args.output, dict(order=order, results=results))


if __name__ == "__main__":
    main()

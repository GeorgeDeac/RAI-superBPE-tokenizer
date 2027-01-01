"""Same-input CPU throughput. Time literal batch IDs and per-document decoding."""
import argparse
import os
import platform
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

os.environ.setdefault("RAYON_NUM_THREADS", "6")

from tokenizers import __version__
from rai_superbpe import display_name, raw_batch

from .common import read, write
from .public import ROOT, candidate, corpus, roster


def measure(tok, texts, nbytes, repeats):
    gold = raw_batch(tok, texts)
    n = sum(map(len, gold))
    decoded = [tok.decode(ids, skip_special_tokens=False) for ids in gold]
    timings = {"encode": [], "decode": []}
    for _ in range(repeats):
        start = perf_counter_ns()
        encoded = raw_batch(tok, texts)
        middle = perf_counter_ns()
        out = [tok.decode(ids, skip_special_tokens=False) for ids in gold]
        end = perf_counter_ns()
        if encoded != gold or out != decoded:
            raise ValueError("Non-deterministic tokenization or decoding")
        timings["encode"].append(middle - start)
        timings["decode"].append(end - middle)
    return dict(backend=getattr(tok, "backend", "tokenizers"), tokens=n, nanoseconds=timings,
                roundtrip_failures=sum(t != d for t, d in zip(texts, decoded, strict=True)),
                **{f"{k}_MBps": nbytes*1000/median(v) for k, v in timings.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", metavar="ID", help="Tokenizer IDs from docs/model-index.md")
    parser.add_argument("--external-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT/"out/throughput.json")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    datasets, meta = corpus()
    records = read(ROOT/"reports/public.json")
    if meta != records["corpus"]:
        raise ValueError("Unexpected corpus")
    texts, counts = [], {}
    for domain, docs in datasets.items():
        size = 0
        for i, t in enumerate(docs, 1):
            texts.append(t)
            size += len(t.encode())
            if size >= 100_000:
                break
        counts[domain] = i
    nbytes = sum(len(t.encode()) for t in texts)
    report = dict(python=platform.python_version(), tokenizers=__version__, cpu=platform.processor(),
                  platform=platform.system(), workers=os.environ["RAYON_NUM_THREADS"], repeats=args.repeats,
                  documents=counts, source_bytes=nbytes, models={})
    selected = set(roster(args.external_dir))
    names = args.models or [k for k in records["models"] if k in selected]
    if not args.models and set(names) != selected:
        raise ValueError("Public counts are missing for the selected timing roster")
    if len(set(names)) != len(names):
        parser.error("Supply each tokenizer ID only once")
    random.Random(42).shuffle(names)
    for name in names:
        row = measure(candidate(name, args.external_dir), texts, nbytes, args.repeats)
        expected = sum(sum(records["models"][name]["domains"][d]["counts"][:n]) for d, n in counts.items())
        if row["tokens"] != expected:
            raise ValueError(f"{name} input drift")
        report["models"][name] = row
        print(f"{display_name(name):52} {row['encode_MBps']:.2f} / {row['decode_MBps']:.2f} MB/s", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write(args.output, report)


if __name__ == "__main__":
    main()

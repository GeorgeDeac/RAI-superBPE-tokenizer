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
from .public import ROOT, candidate, corpus, EXTERNAL, PATCH
from .xvariants import X_KEYS, load_x


def measure(tok, texts, nbytes, repeats, *, structured=False):
    encode = tok.encode_batch if structured else lambda batch: raw_batch(tok, batch)
    decode = tok.decode if structured else lambda row: tok.decode(row, skip_special_tokens=False)
    gold = encode(texts)
    n = sum(map(len, gold))
    decoded = [decode(ids) for ids in gold]
    timings = {"encode": [], "decode": []}
    for _ in range(repeats):
        start = perf_counter_ns()
        encoded = encode(texts)
        middle = perf_counter_ns()
        out = [decode(ids) for ids in gold]
        end = perf_counter_ns()
        if encoded != gold or out != decoded:
            raise ValueError("Non-deterministic tokenization or decoding")
        timings["encode"].append(middle - start)
        timings["decode"].append(end - middle)
    backend = "X + " + tok.b.backend if structured else getattr(tok, "backend", "tokenizers")
    return dict(backend=backend, tokens=n, nanoseconds=timings,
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
    from .xcomparison import DEST, with_aliases
    structured = read(DEST/"public.json")
    if structured["corpus"] != records["corpus"]:
        raise ValueError("Mismatched X corpus")
    records["models"].update(with_aliases(structured))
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
    names = args.models or [k for k in records["models"] if args.external_dir or (k not in EXTERNAL and k != PATCH)]
    random.Random(42).shuffle(names)
    measured = {}
    for name in names:
        key = structured["aliases"].get(name, name)
        if key not in measured:
            tok = load_x(key, "auto") if key in X_KEYS else candidate(key, args.external_dir)
            measured[key] = measure(tok, texts, nbytes, args.repeats, structured=key in X_KEYS)
        row = measured[key]
        expected = sum(sum(records["models"][name]["domains"][d]["counts"][:n]) for d, n in counts.items())
        if row["tokens"] != expected:
            raise ValueError(f"{name} input drift")
        report["models"][name] = row
        print(f"{display_name(name):52} {row['encode_MBps']:.2f} / {row['decode_MBps']:.2f} MB/s", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write(args.output, report)


if __name__ == "__main__":
    main()

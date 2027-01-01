# Literal BPE control and horizontal whitespace handling adapted from
# pax-k/rai, Copyright 2026-2027 rai contributors (Apache-2.0).
"""Time tokenizers, measure fixed CUDA shapes, or project token rates to word rates."""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import tokenizers
from rai_superbpe import display_name, SuperBPE, TokenStream, load, raw_batch
from rai_superbpe.names import COVERAGE

from . import cuda
from .common import MATRIX, MODELS, PUBLIC, domains, output_dir, read, report_name, require_cuda, sha, write


def samples_by_domain(corpus, target=200_000):
    """Keep whole documents, including the first to cross the byte threshold."""
    samples = {}
    for domain, docs in corpus.items():
        size = 0
        samples[domain] = []
        for doc in docs:
            samples[domain].append(doc)
            size += len(doc.encode())
            if size >= target:
                break
    return samples


def _bpe_control(tok, batch):
    # Retain the original offset-tracking control from src/rai/tokenization.py.
    before = tok.encode_special_tokens
    tok.encode_special_tokens = True
    try:
        return [e.ids for e in tok.encode_batch(batch, add_special_tokens=False)]
    finally:
        tok.encode_special_tokens = before


def _time_methods(methods, arg, expected, repeats, rng):
    times = {key: [] for key in methods}
    order = list(methods)
    for rep in range(repeats + 1):
        rng.shuffle(order)
        for key in order:
            start = perf_counter()
            got = methods[key](arg)
            elapsed = perf_counter() - start
            if got != expected:
                raise ValueError(f"{key} disagrees with the reference output")
            if rep:
                times[key].append(elapsed)
    return times


def time_tokenizer(name, samples, repeats):
    tok = load(name)
    decoders = {"current": lambda rows: [tok.decode(row, False) for row in rows]}
    if isinstance(tok, SuperBPE):
        ref = load(name, backend="portable")
        ref.encode_special_tokens = True
        encoders = {
            "current": tok.raw_batch,
            "original": lambda docs: [e.ids for e in ref.encode_batch(docs)],
            "portable": ref.raw_batch,
            "normalized": lambda docs: tok.raw_batch(docs, normalized=True),
        }
        decoders["original"] = lambda rows: [ref.base.decode(ref.expand(row), False) for row in rows]
    else:
        encoders = {"current": lambda docs: _bpe_control(tok, docs)}

    rng = random.Random(277)
    rows = {}
    comparison = {"backend": getattr(tok, "backend", "BPE"), "domains": {}}
    for domain, docs in samples.items():
        n = sum(len(doc.encode()) for doc in docs)
        ids = raw_batch(tok, docs)
        enc = _time_methods(encoders, docs, ids, repeats, rng)
        dec = _time_methods(decoders, ids, docs, repeats, rng)
        comparison["domains"][domain] = dict(bytes=n, encode=enc, decode=dec)
        rows[domain] = dict(
            bytes=n, docs=len(docs), tokens=sum(map(len, ids)),
            encode_s=enc["current"], decode_s=dec["current"],
            encode_MBps=n / 1e6 / median(enc["current"]),
            decode_MBps=n / 1e6 / median(dec["current"]),
        )
    mb = sum(row["bytes"] for row in rows.values()) / 1e6
    for kind, methods in (("encode", encoders), ("decode", decoders)):
        comparison[kind + "_MBps"] = {
            key: mb / sum(median(row[kind][key]) for row in comparison["domains"].values())
            for key in methods
        }
    return rows, comparison


def cpu(corpus, models, out, smoke):
    # Same horizontal whitespace collapse as pax-k/rai's tokenizer gate.
    collapsed = [re.sub(r"[ \t\u00a0]{2,}", " ", doc) for doc in corpus["legal"]]
    samples = samples_by_domain({**corpus, "legal_collapsed": collapsed}, 1024 if smoke else 200_000)
    runs = {}
    report = dict(workers=os.environ.get("RAYON_NUM_THREADS"), smoke=smoke, tokenizers=tokenizers.__version__,
                  samples_sha256={k: hashlib.sha256("\0".join(v).encode()).hexdigest() for k, v in samples.items()},
                  runs={})
    order = list(models)
    random.Random(42).shuffle(order)
    for name in order:
        key = report_name(name)
        runs[key], timing = time_tokenizer(name, samples, 1 if smoke else 5)
        report["runs"][key] = timing
        print(display_name(key), timing["backend"], timing["encode_MBps"], flush=True)
        write(out / "cpu.json", runs)
        write(out / "runtime.json", report)


def time_stream(tok, texts, repeats):
    prefixes = [text[:4096] for text in texts]
    suffixes = [text[4096:] for text in texts]
    previous = tok.raw_batch(prefixes)
    truth = tok.raw_batch(texts)
    states = [tok.stream() for _ in texts]
    TokenStream.append_batch(states, prefixes)
    if [state.ids for state in states] != previous:
        raise ValueError("Streaming prefix IDs differ from full encoding")
    times = {"full": [], "append": []}
    for rep in range(repeats + 1):
        # Share the tokenizer and immutable text, but copy the mutable ID list.
        # Neither prefix encoding nor cloning belongs in the append measurement.
        clones = [copy.copy(state) for state in states]
        for clone, state in zip(clones, states, strict=True):
            clone._ids = state.ids
        for op in (("full", "append") if rep % 2 else ("append", "full")):
            start = perf_counter()
            if op == "full":
                got = tok.raw_batch(texts)
            else:
                changes = TokenStream.append_batch(clones, suffixes)
                got = [s.ids for s in clones]
            elapsed = perf_counter() - start
            if got != truth:
                raise ValueError(f"{op} produced incorrect IDs")
            if rep:
                times[op].append(elapsed)
    return dict(
        prompts=len(texts), prefix_chars=4096, append_chars=80, backend=tok.backend,
        tokens=sum(map(len, truth)), median_chars=median(d.encoded_chars for d in changes),
        reused=sum(d.keep for d in changes), previous=sum(map(len, previous)), seconds=times,
        speedup=median(times["full"]) / median(times["append"]),
    )


def streaming(corpus, models, out, smoke, *, backend="auto"):
    pool = [doc for k in (*PUBLIC, "web") for doc in corpus.get(k, []) if len(doc) >= 4176]
    random.Random(232).shuffle(pool)
    texts = [doc[:4176] for doc in pool[:2 if smoke else 512]]
    if not texts:
        raise ValueError("Streaming needs documents of at least 4176 characters")
    digest = hashlib.sha256("\0".join(texts).encode()).hexdigest()
    results = {}
    for name in models:
        if name.endswith(("-A", "-B", "-C")) or name in COVERAGE:
            tok = load(name, backend=backend)
            row = results[name] = time_stream(tok, texts, 1 if smoke else 5)
            if tok.backend == "rust":
                from .native_compile import digest as ids_digest
                portable = load(name, backend="portable")
                for key, batch in (("prefix", [s[:4096] for s in texts]), ("full", texts)):
                    ids = tok.raw_batch(batch)
                    if ids != portable.raw_batch(batch):
                        raise ValueError(f"{name} Rust and portable IDs disagree on {key}")
                    row[key + "_ids_sha256"] = ids_digest(ids)
                row.update(tokenizers=tokenizers.__version__, workers=os.environ.get("RAYON_NUM_THREADS"))
            row.update(smoke=smoke, samples_sha256=digest)
            print(display_name(name), row["prompts"], "prompts, speedup", round(row["speedup"], 2), flush=True)
            write(out / "streaming.json", results)
    if not results:
        raise ValueError("Streaming requires at least one SuperBPE model")


def run_cuda(out, smoke):
    torch = require_cuda()
    shapes = cuda.ADR0005_SHAPES
    options = {}
    if smoke:
        shapes = [dict(name="smoke", n_layer=1, n_embd=64, n_head=2, n_kv_head=1, ffn=128, train_bs=1)]
        options = dict(seq_len=16, train_steps=1, decode_steps=1, kv_len=16)
    data = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, smoke=smoke,
                padded_vocab=cuda.PADDED_VOCAB, benchmark_sha256=sha(Path(cuda.__file__)), trials=[])
    for seed in range(1 if smoke else 3):
        for shape in shapes:
            torch.manual_seed(seed)
            print("Timing", shape["name"], seed, flush=True)
            result = cuda.bench_shape(shape, **options)
            data["trials"].append(dict(seed=seed, shape=shape["name"], **result))
            write(out / "cuda.json", data)


def token_rates(data):
    expected = {(shape["name"], seed) for shape in cuda.ADR0005_SHAPES for seed in range(3)}
    trials = data["trials"]
    actual = {(row["shape"], row["seed"]) for row in trials}
    if data["padded_vocab"] != cuda.PADDED_VOCAB or actual != expected or len(trials) != len(expected):
        raise ValueError("Projection needs nine distinct full CUDA trials at padded vocabulary 98304")
    if any(row["train"]["status"] != "ok" for row in trials):
        raise ValueError("Cannot project unsuccessful CUDA trials")
    result = {}
    for shape in cuda.ADR0005_SHAPES:
        rows = [row for row in trials if row["shape"] == shape["name"]]
        rates = {k: median(r["decode"][k]["decode_tok_per_sec"] for r in rows) for k in ("c1", "c4", "c16")}
        rates["train"] = median(r["train"]["train_tok_per_sec"] for r in rows)
        result[shape["name"]] = rates
    return result


def fertility(tok, texts):
    tokens = sum(sum(map(len, raw_batch(tok, texts[i:i + 32]))) for i in range(0, len(texts), 32))
    return tokens / sum(len(doc.split()) for doc in texts)


def project(corpus, models, out, source):
    data = read(source)
    rates = token_rates(data)
    public = [doc for key in PUBLIC for doc in corpus[key]]
    ratios = {}
    for name in models:
        tok = load(name)
        ratios[report_name(name)] = dict(
            lab=round(fertility(tok, list(cuda.RO_FERTILITY_CORPUS)), 4),
            public=fertility(tok, public),
        )
        print(display_name(name), ratios[report_name(name)], flush=True)
    table = {}
    for shape, speeds in rates.items():
        estimates = {
            key: {domain: {k: v / ratio for k, v in speeds.items()} for domain, ratio in values.items()}
            for key, values in ratios.items()
        }
        table[shape] = dict(median_tokens_per_second=speeds, projected_words_per_second=estimates)
    write(out / "projection-inputs.json", dict(cuda_sha256=sha(source), gpu=data["gpu"],
                                               torch=data["torch"], tokens_per_word=ratios))
    write(out / "projection.json", table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", nargs="+", choices=("cpu", "streaming", "cuda", "project"))
    parser.add_argument("--models", nargs="+", choices=MODELS, metavar="ID",
                        help="Defaults to four BPE parents and their 12 SuperBPE tokenizers")
    parser.add_argument("--extra-domains", type=Path, help="Directory with web/en/code/maths JSONL files")
    parser.add_argument("--stream-backend", choices=("auto", "cython", "portable", "rust"), default="auto",
                        help="Encoder for the streaming action only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cuda-json", type=Path, help="GPU timing input for project (default OUT/cuda.json)")
    parser.add_argument("--smoke", action="store_true", help="Short timings on two tokenizers or one tiny GPU shape")
    args = parser.parse_args(argv)
    if args.smoke and "project" in args.actions:
        parser.error("project requires full CUDA timings and always uses the complete public data")
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    models = args.models or (("quota-both", "quota-both-B") if args.smoke else MATRIX)
    try:
        out = output_dir(args.out, args.smoke)
        corpus = domains(args.extra_domains) if set(args.actions) - {"cuda"} else {}
        for action in args.actions:
            if action == "cuda":
                run_cuda(out, args.smoke)
            elif action == "project":
                project(corpus, models, out, args.cuda_json or out / "cuda.json")
            elif action == "streaming":
                streaming(corpus, models, out, args.smoke, backend=args.stream_backend)
            else:
                cpu(corpus, models, out, args.smoke)
        print("Reports written to", out)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

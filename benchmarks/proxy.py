"""Compare matched language models on identical UTF-8 windows."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean

from rai_superbpe import load
from rai_superbpe.names import COVERAGE, REGIONAL

from .common import (
    EXPERIMENT, MATRIX, MODELS, domains, output_dir, read, report_name, require_cuda, texts, write,
)
from .cuda import STRIP_DIACRITICS


@dataclass(frozen=True)
class Protocol:
    width: int = 384
    min_bytes: int = 350
    batch_size: int = 16
    steps: int = 256
    examples: int = 64


SMOKE = Protocol(width=64, min_bytes=48, batch_size=2, steps=1, examples=2)
SMOKE_TEXTS = (
    "Pe peronul gării din Brașov, un călător își caută biletul pentru trenul de noapte.",
    "Astăzi, la ora opt, elevii vor planta arțari în grădina din fața bibliotecii.",
)


def window(text, rng, width):
    """Choose one character offset, then cap bytes and drop any partial final code point."""
    start = rng.randrange(max(1, len(text) - width + 1))
    return text[start:start + width].encode()[:width].decode(errors="ignore")


def sample_inputs(corpus, training, protocol, *, on_accept=None):
    rng = random.Random(127)
    samples = {}
    for domain, docs in corpus.items():
        if len(docs) < protocol.examples:
            raise ValueError(f"{domain} needs at least {protocol.examples} documents")
        rows = [window(t, rng, protocol.width) for t in rng.sample(docs, protocol.examples)]
        samples[domain] = rows
        samples[domain + "_plain"] = [s.translate(STRIP_DIACRITICS) for s in rows]
    seen = {s for rows in samples.values() for s in rows}
    train = samples["train"] = []
    target = protocol.batch_size * protocol.steps
    for doc in training:
        s = window(doc, rng, protocol.width)
        if len(s.encode()) >= protocol.min_bytes and s not in seen:
            if on_accept is not None:
                on_accept(doc, s)
            train.append(s)
            seen.add(s)
        if len(train) == target:
            break
    if len(train) != target:
        raise ValueError(f"Found {len(train)} usable training windows, need {target}")
    meta = {
        key: dict(n=len(rows), nbytes=sum(len(s.encode()) for s in rows),
                  sha256=hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest())
        for key, rows in samples.items()
    }
    return samples, meta


def variants(names, matrix, compose):
    for name in names:
        yield name, False
        if (name.endswith(("-A", "-B", "-C")) or name in COVERAGE or name == REGIONAL) and (compose or (matrix and "-both-" in name)):
            yield name, True


def paired_delta(candidate, reference):
    """Average over seeds first, then resample paired windows with replacement."""
    import numpy as np

    a = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 2 or not a.size:
        raise ValueError("Expected matched [seed, window, (bits, bytes)] measurements")
    n = a[0, :, 1]
    if not ((n > 0).all() and (a[:, :, 1] == n).all() and (b[:, :, 1] == n).all()):
        raise ValueError("Paired window byte lengths differ")
    diff = a[:, :, 0].mean(axis=0) - b[:, :, 0].mean(axis=0)
    idx = np.random.default_rng(42).integers(len(n), size=(1000, len(n)))
    draws = diff[idx].sum(1) / n[idx].sum(1)
    return dict(delta_bpb=float(diff.sum() / n.sum()),
                paired_windows_ci95=np.quantile(draws, [.025, .975]).tolist())


def summarize(results, meta, domains_used, seeds):
    pool = "public_web" if "web" in domains_used else "public"
    models, windows = {}, {}
    for name, trials in results.items():
        if [trial["params"]["seed"] for trial in trials] != seeds:
            raise ValueError(f"Unmatched seeds for {name}")
        runs = []
        windows[name] = []
        for trial in trials:
            params = trial["params"]
            if params["inputs"] != meta:
                raise ValueError(f"Different windows for {name}")
            scores = trial["metrics"]
            windows[name].append([(row["bits"], row["nbytes"]) for d in domains_used for row in scores[d]["rows"]])
            runs.append(dict(
                seed=params["seed"], bpb=scores[pool]["bpb"], plain=scores["plain"]["bpb"],
                domains={d: scores[d]["bpb"] for d in domains_used},
                tokens=trial["tokens"], padded_positions=trial["padded_positions"],
                seconds=trial["train_s"], sha256=trial["sha256"], file=trial["file"],
                backend=params["backend"],
                probes={k: {a: b for a, b in v.items() if a != "rows"} for k, v in trial["probes"].items()},
            ))
        models[name] = dict(runs=runs, mean_bpb=mean(r["bpb"] for r in runs),
                            mean_plain=mean(r["plain"] for r in runs))
    for name, row in models.items():
        refs = {"vs_improved": name.split("-")[0] + "-both-BPE", "vs_released": "ro70-baseline-BPE"}
        if name.endswith("-composed"):
            refs["vs_uncomposed"] = name.removesuffix("-composed")
        for field, ref in refs.items():
            if ref in windows:
                row[field] = dict(reference=ref, **paired_delta(windows[name], windows[ref]))
    return dict(inputs=meta, pool=pool, models=models)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="Independent training JSONL ('text' or 't')")
    parser.add_argument("--extra-domains", type=Path, help="Directory holding the optional web.jsonl")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default CUDA, CPU for --smoke")
    parser.add_argument("--smoke", action="store_true", help="One tiny step using two built-in training texts")
    parser.add_argument("--check-inputs", action="store_true", help="Verify historical window hashes and exit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--models", nargs="+", choices=MODELS, metavar="ID",
                       help="Defaults to the parent BPE and SuperBPE B Unicode + regional")
    group.add_argument("--matrix", action="store_true", help="Run the historical 22 variants for each seed")
    parser.add_argument("--compose", action="store_true", help="Also test composed embeddings for selected SuperBPEs")
    parser.add_argument("--seeds", nargs="+", type=int, help="Defaults to 42 and 73, or 42 for --smoke")
    args = parser.parse_args(argv)
    if not args.smoke and not args.train:
        parser.error("--train is required for full runs")
    if args.smoke and (args.train or args.matrix or args.check_inputs):
        parser.error("--smoke uses its own training inputs and cannot run the full matrix or verify historical inputs")
    if args.matrix and args.compose:
        parser.error("--matrix already includes the six composed variants")
    names = MATRIX if args.matrix else args.models or ["quota-both", REGIONAL]
    seeds = args.seeds or ([42] if args.smoke else [42, 73])
    if len(set(seeds)) != len(seeds) or len(set(names)) != len(names):
        parser.error("Use distinct seeds and model names")
    device = args.device or ("cpu" if args.smoke else "cuda")
    protocol = SMOKE if args.smoke else Protocol()
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        corpus = domains(args.extra_domains, proxy=True)
        training = SMOKE_TEXTS if args.smoke else texts(args.train)
        samples, meta = sample_inputs(corpus, training, protocol)
        matches = meta == read(EXPERIMENT / "proxy.json")["inputs"]
        if args.check_inputs:
            if not matches:
                parser.error("Sampled windows differ from the historical experiment")
            print("All window counts, byte totals and hashes match the historical experiment.")
            return
        from .proxy_model import run

        if device == "cuda":
            require_cuda()
        out = output_dir(args.out, args.smoke)
        results = {}
        for name, compose in variants(names, args.matrix, args.compose):
            key = report_name(name) + ("-composed" if compose else "")
            tok = load(name)
            results[key] = [
                run(out, name, tok, seed, compose, samples, meta, protocol, device, args.smoke)
                for seed in seeds
            ]
        report = summarize(results, meta, list(corpus), seeds)
        report.update(smoke=args.smoke, matches_historical_inputs=matches)
        write(out / "proxy.json", report)
        print("Report written to", out / "proxy.json")
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

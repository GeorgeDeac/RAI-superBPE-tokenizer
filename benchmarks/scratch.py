"""Rebuild paired scratch-training scores from eight runs or a redacted archive."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

from rai_superbpe import MODELS, load, load_path, normalize
from rai_superbpe.names import REGIONAL, RELEASE, UNICODE
from . import g4, proxy
from .common import EXPERIMENT, PUBLIC, ROOT, domains, read, sha, texts, write
from .g4_report import GROUPS, qa_stats
from .parallel import read_counts, save
from .rai_context import CHECKSUMS, REVISION

REPORT = ROOT / "reports/scratch"
CAPACITY = 98304
DECODER_PARAMETERS = 141_586_432  # Excludes the tied input/output table.
ACTIVE_ROWS = {"rai": 96000, "unicode": 96512, "balanced": 96512, "regional": CAPACITY}
PACKAGED = {"rai": RELEASE, "unicode": UNICODE, "regional": REGIONAL}
ARMS = tuple(ACTIVE_ROWS)
V13_ARMS = ("rai", "unicode", "balanced")
SEEDS = (42, 73)
DOMAINS = (*PUBLIC, "web")
PROMPT_HASH = "2b5c71bd8b616057f05be1fc09004cc66b372f302c040cb3b70b5438c6ca7ca2"
BALANCED_MANIFEST = "ae2c1a4bde23afc94df0c66d690ee8958ea4ef34b7c525c604ac92a121b4cc7c"


def run_keys(arms):
    return tuple(f"{arm}-{seed}" for arm in arms for seed in SEEDS)


RUNS = run_keys(ARMS)


def archive(source):
    """Regrade each raw output before removing prompts, answers and generated text."""
    prompts = list(g4.questions())
    digest = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()
    data = {}
    for key in RUNS:
        run = read_counts(source / f"{key}.json.gz")
        if run["protocol"]["prompts_sha256"] != digest:
            raise ValueError("G4 prompt order or text changed")
        for item, case in zip(run["answers"], prompts, strict=True):
            raw = item.pop("raw")
            grade = g4.grade(raw, case["expected"], case["locale"], case["family"] == "mix-case")
            if (any(item[k] != grade[k] for k in grade)
                    or any(item[k] != case[k] for k in ("side", "pair_id", "group", "expected"))
                    or item["prompt_bytes"] != len(normalize(case["text"]).encode())):
                raise ValueError("G4 answer or key changed")
            del item["expected"], item["answer"]
            item["complete_line"] = "\n" in raw or item["eos"]
            item["output_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        data[key] = run
    return data


def verify_inputs(data, train, extra, candidate):
    """Reconstruct the ordered windows and check all lengths with portable encoders."""
    protocol = proxy.Protocol()
    samples, inputs = proxy.sample_inputs(domains(extra, proxy=True), texts(train), protocol)
    if inputs != read(EXPERIMENT / "proxy.json")["inputs"]:
        raise ValueError("Different training or held-out text")
    prompts = [normalize(q["text"]) for q in g4.questions()]
    for arm in ARMS:
        if arm == "rai":
            tok = load(RELEASE, normalization="literal")
        else:
            folder = candidate if arm == "balanced" else MODELS / PACKAGED[arm]
            tok = load_path(folder, normalization="literal", backend="portable")
            if sha(folder / "manifest.json") != data[f"{arm}-{SEEDS[0]}"]["tokenizer_sha256"]:
                raise ValueError(f"{arm} manifest changed")
        encoded = {k: g4.encode(tok, rows) for k, rows in samples.items()}
        if arm == "regional":
            # One appended ID can replace more than two tokens.
            rows = encoded["train"]
            cutoff = ACTIVE_ROWS["unicode"]
            uses = Counter(t for row in rows for t in row if t >= cutoff)
            print("SuperBPE B Unicode + regional training", len(uses), "distinct appended IDs,",
                  uses.total(), "uses in", sum(max(row) >= cutoff for row in rows), "windows")
        lengths = {k: list(map(len, rows)) for k, rows in encoded.items()}
        prompt_sizes = [len(row) + 1 for row in g4.encode(tok, prompts)]
        for seed in SEEDS:
            run = data[f"{arm}-{seed}"]
            if [r["input_tokens"] for r in run["answers"]] != prompt_sizes:
                raise ValueError("Prompt token counts changed")
            for step, row in enumerate(run["curve"]):
                group = slice(step * protocol.batch_size, (step + 1) * protocol.batch_size)
                counts = lengths["train"][group]
                if (row["tokens"] != sum(counts) or row["positions"] != len(counts) * 8 * math.ceil(max(counts) / 8)
                        or row["nbytes"] != sum(len(t.encode()) for t in samples["train"][group])):
                    raise ValueError("Training batch order or lengths changed")
            for name in samples.keys() - {"train"}:
                rows = run["metrics"][name]["rows"]
                if ([r["tokens"] for r in rows] != lengths[name]
                        or [r["nbytes"] for r in rows] != [len(t.encode()) for t in samples[name]]):
                    raise ValueError("Evaluation order or lengths changed")


def check_answers(rows):
    if Counter(r["group"] for r in rows) != Counter({k: 2 * n for k, n in GROUPS.items()}):
        raise ValueError("Incomplete G4 set")
    pairs = Counter((r["pair_id"], r["side"]) for r in rows)
    if len(pairs) != len(rows) or any(
        r["side"] not in ("standard", "variant")
        or (r["pair_id"], "standard") not in pairs or (r["pair_id"], "variant") not in pairs
        or not 1 <= r["output_tokens"] <= g4.LIMIT or not 0 < r["input_tokens"] <= 4096 - g4.LIMIT
        or not isinstance(r["correct"], bool) or not isinstance(r["strict"], bool)
        or r["strict"] and not r["correct"] or {"raw", "answer", "expected"}.intersection(r)
        or not re.fullmatch("[0-9a-f]{64}", r["output_sha256"])
        for r in rows
    ):
        raise ValueError("Invalid G4 records")
    return [(r["pair_id"], r["side"], r["group"], r["prompt_bytes"]) for r in rows]


def scores(metrics, inputs, plain):
    suffix, pool = ("_plain", "plain") if plain else ("", "public_web")
    pooled = []
    for domain in DOMAINS:
        key = domain + suffix
        rows = metrics[key]["rows"]
        if (len(rows) != inputs[key]["n"] or any(
            not 0 < r["tokens"] <= r["nbytes"] <= 384 or not 0 < r["bits"] < math.inf for r in rows
        )):
            raise ValueError("Invalid window scores")
        size = sum(r["nbytes"] for r in rows)
        if (metrics[key]["nbytes"] != size or size != inputs[key]["nbytes"]
                or not math.isclose(metrics[key]["bpb"], math.fsum(r["bits"] for r in rows) / size, rel_tol=1e-12)):
            raise ValueError("Mismatched domain BPB")
        pooled.extend((row["bits"], row["nbytes"]) for row in rows)
    size = sum(n for _, n in pooled)
    if (metrics[pool]["nbytes"] != size
            or not math.isclose(metrics[pool]["bpb"], math.fsum(b for b, _ in pooled) / size, rel_tol=1e-12)):
        raise ValueError("Mismatched pooled BPB")
    return pooled


def summarize(data, *, historical=False):
    arms = V13_ARMS if historical else ARMS
    capacity = 96512 if historical else CAPACITY
    keys = run_keys(arms)
    if set(data) != set(keys):
        raise ValueError(f"Expected {len(arms)} arms at two matched seeds")
    protocol = data[keys[0]]["protocol"]
    inputs = read(EXPERIMENT / "proxy.json")["inputs"]
    training = dict(optimizer="AdamW fused", peak_lr=4e-4, warmup=16, decay=64, betas=[.9, .95],
                    weight_decay=.1, clip=1., precision="FP32 master, BF16 autocast, BF16 G4")
    if (protocol["inputs"] != inputs or protocol["windows"] != asdict(proxy.Protocol())
            or any(protocol[k] != v for k, v in training.items())
            or protocol["config_sha256"] != CHECKSUMS["config.json"] or protocol["revision"] != REVISION
            or protocol["capacity"] != capacity or protocol["g4_sha256"] != g4.QUESTION_HASH
            or protocol["g4_limit"] != g4.LIMIT or protocol["prompts_sha256"] != PROMPT_HASH):
        raise ValueError("Unexpected protocol or source inputs")
    initial, trained, tokenizers = {}, set(), {}
    runs, windows, plain, token_counts = {}, {}, {}, {}
    order, answers = None, None
    for key in keys:
        run = data[key]
        arm, seed = run["arm"], run["seed"]
        if (key != f"{arm}-{seed}" or run["protocol"] != protocol
                or run["active_rows"] != ACTIVE_ROWS[arm]
                or run["parameters"] != DECODER_PARAMETERS + capacity * 1024 or not all(
                    re.fullmatch("[0-9a-f]{64}", run[k]) for k in ("initial_sha256", "trained_sha256", "tokenizer_sha256")
                )):
            raise ValueError("Run identity, architecture or protocol changed")
        if (initial.setdefault(seed, run["initial_sha256"]) != run["initial_sha256"]
                or tokenizers.setdefault(arm, run["tokenizer_sha256"]) != run["tokenizer_sha256"]):
            raise ValueError("Unmatched initial weights or tokenizer")
        trained.add(run["trained_sha256"])
        curve = run["curve"]
        sizes = [r["nbytes"] for r in curve]
        if (len(curve) != protocol["windows"]["steps"] or sum(sizes) != inputs["train"]["nbytes"]
                or any(r["step"] != step or not 0 < r["ce"] < math.inf
                       or not 0 < r["tokens"] <= r["positions"] <= 384 * 16
                       or r["lr"] != 4e-4 * min(step / 16, 1., .05 + .95 * (256 - step) / 64)
                       for step, r in enumerate(curve, 1))):
            raise ValueError("Invalid training budget or schedule")
        ids = check_answers(run["answers"])
        if order is not None and (order != sizes or ids != answers):
            raise ValueError("Unpaired training batches or questions")
        order, answers = sizes, ids
        metrics = run["metrics"]
        windows.setdefault(arm, []).append(scores(metrics, inputs, False))
        plain.setdefault(arm, []).append(scores(metrics, inputs, True))
        counts = ([r["input_tokens"] for r in run["answers"]],
                  [(r["tokens"], r["positions"]) for r in curve],
                  [row["tokens"] for name in sorted(inputs) if name != "train" for row in metrics[name]["rows"]])
        if token_counts.setdefault(arm, counts) != counts:
            raise ValueError("Token counts differ between seeds")
        runs[key] = dict(bpb=metrics["public_web"]["bpb"], plain=metrics["plain"]["bpb"],
                         domains={d: metrics[d]["bpb"] for d in DOMAINS},
                         train_tokens=sum(r["tokens"] for r in curve),
                         padded_positions=sum(r["positions"] for r in curve),
                         seconds=run["train_seconds"], peak_train_bytes=run["peak_train_bytes"],
                         qa=dict(**qa_stats(run["answers"]),
                                 distinct_outputs=len({r["output_sha256"] for r in run["answers"]})))
    if (len(set(initial.values())) != len(SEEDS) or len(trained) != len(keys)
            or trained.intersection(initial.values()) or len(set(tokenizers.values())) != len(arms)
            or tokenizers["rai"] != CHECKSUMS["tokenizer.json"]
            or tokenizers["unicode"] != sha(MODELS / UNICODE / "manifest.json")
            or (not historical and tokenizers["regional"] != sha(MODELS / REGIONAL / "manifest.json"))
            or tokenizers["balanced"] != BALANCED_MANIFEST):
        raise ValueError("Unverified tokenizer or parameter fingerprints")
    models = {}
    for arm in arms:
        trials = [runs[f"{arm}-{seed}"] for seed in SEEDS]
        models[arm] = dict(mean_bpb=mean(r["bpb"] for r in trials), mean_plain=mean(r["plain"] for r in trials),
                           mean_domains={d: mean(r["domains"][d] for r in trials) for d in DOMAINS},
                           tokenizer_sha256=tokenizers[arm])
        for reference in arms[:arms.index(arm)]:
            models[arm]["vs_" + reference] = dict(
                original=proxy.paired_delta(windows[arm], windows[reference]),
                plain=proxy.paired_delta(plain[arm], plain[reference]))
    return dict(protocol=protocol, parameters=data[keys[0]]["parameters"], runs=runs, models=models)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Regrade and redact eight raw runs")
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--train", type=Path, help="Also retokenize the original training and evaluation inputs")
    parser.add_argument("--extra-domains", type=Path, help="Historical web.jsonl directory, used with --train")
    parser.add_argument("--candidate", type=Path, default=ROOT / "out/upgrade/refit/balanced")
    parser.add_argument("--check", action="store_true", help="Validate existing artifacts without modifying them")
    args = parser.parse_args(argv)
    path = args.out / "scores.json.gz"
    summary = args.out / "summary.json"
    data = archive(args.source) if args.source else read_counts(path)
    stats = summarize(data)
    if bool(args.train) != bool(args.extra_domains):
        parser.error("--train and --extra-domains must be used together")
    if args.train:
        verify_inputs(data, args.train, args.extra_domains, args.candidate)
    if args.check:
        if stats != read(summary) or (args.source and data != read_counts(path)):
            raise ValueError("Scratch results differ from the archive")
        if args.out.resolve() == REPORT:
            previous = REPORT / "v1.3"
            prior = summarize(read_counts(previous / "scores.json.gz"), historical=True)
            if prior != read(previous / "summary.json"):
                raise ValueError("Historical scratch results differ from the v1.3 archive")
    else:
        if args.source:
            save(path, data)
        write(summary, stats)
    for key, row in stats["runs"].items():
        print(key, row["bpb"], "BPB", row["qa"]["correct"], "/", row["qa"]["n"], "G4 accepted")


if __name__ == "__main__":
    main()

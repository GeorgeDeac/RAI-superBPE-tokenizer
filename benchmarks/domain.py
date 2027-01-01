"""Literal held-out compression, coverage and paired document tests for B Domain."""

import argparse
import gzip
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np

from rai_superbpe import load
from rai_superbpe.domain import BASE, PILOT_TERMS, DomainTokenizer
from training.domain_prepare import HASHES

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (256, 512, 1024, 2048, 4096)


def holdouts(directory, proxy, sample, spec):
    holdout = json.loads((ROOT / "data/domain/holdout.json").read_bytes())
    extras = json.loads((ROOT / "data/domain/proxy.json").read_bytes())
    groups = {"technical": extras["technical_eval"], **holdout}
    evaluation = (proxy / "eval.jsonl").read_bytes()
    if hashlib.sha256(evaluation).hexdigest() != HASHES["eval.jsonl"]:
        raise ValueError("Proxy evaluation split does not match the published hash")
    groups["general"] = [row["text"] for row in map(json.loads, evaluation.splitlines())
                         if row["domain"] != "technical"]
    with gzip.open(ROOT / "data/ud/ro_rrt-ud-test.conllu.gz", "rt", encoding="utf-8") as f:
        groups["rrt"] = [line[9:].rstrip("\n") for line in f if line.startswith("# text = ")]
    hashes = json.loads((ROOT / "data/training.json").read_bytes())["holdout_sha256"]
    for name in ("web", "en", "code", "maths"):
        data = (directory / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[name + ".jsonl"]:
            raise ValueError(f"{name} held-out file differs from the training manifest")
        groups[name] = [json.loads(line)["text"] for line in data.splitlines()]
    used = set()
    sample_count = sum(n for k, n in spec["stats"]["records"].items() if k not in ("wiki", "synthetic"))
    for path, limit in ((sample, sample_count), (proxy / "train.jsonl", None)):
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for line in islice(f, limit):
                digest.update(line)
                used.add(json.loads(line)["text"])
        if digest.hexdigest() != spec["training_sha256"][path.name]:
            raise ValueError(f"Different training data for {path.name}")
    removed = {k: sum(s in used for s in group) for k, group in groups.items()}
    return {k: [s for s in group if s not in used] for k, group in groups.items()}, removed


def intervals(before, after):
    """Paired document bootstrap of corpus token savings. Positive means fewer IDs."""
    rng = np.random.default_rng(42)
    a, b = np.array(before), np.array(after)
    rows = rng.integers(len(a), size=(1000, len(a)))
    draws = 100 * (1 - b[rows].sum(1) / a[rows].sum(1))
    return np.percentile(draws, [2.5, 97.5]).round(5).tolist()


def measure(tok, texts, cutoff, reference=None):
    counts, types, hit_rows, hits = [], set(), 0, 0
    for start in range(0, len(texts), 64):
        batch = texts[start:start + 64]
        for text, ids in zip(batch, tok.raw_batch(batch), strict=True):
            if tok.decode(ids) != text or any(i < 128 for i in ids):
                raise ValueError("Lossy encoding or control token in literal content")
            additions = [i for i in ids if i >= cutoff]
            types.update(additions)
            hits += len(additions)
            hit_rows += bool(additions)
            counts.append(len(ids))
    reference = counts if reference is None else reference
    return counts, dict(tokens=sum(counts), hit_rows=hit_rows, hits=hits, active_additions=len(types),
                        longer_rows=sum(a > b for a, b in zip(counts, reference, strict=True)),
                        savings_pct=round(100 * (1 - sum(counts) / sum(reference)), 5),
                        paired_ci95_pct=intervals(reference, counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--proxy", type=Path, default=Path("out/domain/proxy"))
    parser.add_argument("--vocab", type=Path, default=Path("reports/domain/vocab.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/domain/compression.json"))
    args = parser.parse_args()
    base = load(BASE, normalization="literal")
    spec = json.loads(args.vocab.read_bytes())
    if spec["base"] != BASE or spec["base_size"] != base.get_vocab_size():
        raise ValueError("Expected a B Unicode vocabulary extension")
    groups, removed = holdouts(args.eval, args.proxy, args.sample, spec)
    maximum = len(spec["terms"])
    budgets = sorted({n for n in BUDGETS if n <= maximum} | {maximum})
    models = {"unicode": [], "pilot7": PILOT_TERMS, "space7": [" " + w for w in PILOT_TERMS],
              **{f"domain{n}": spec["terms"][:n] for n in budgets}, **spec["controls"],
              **{f"forced{n}": spec["terms"][:n] for n in (256, maximum)}}
    reference, results = {}, {}
    for name, additions in models.items():
        guarded = not name.startswith("forced") and name not in ("pilot7", "space7")
        tok = DomainTokenizer(base, additions, aligned_only=guarded) if additions else base
        result = {}
        for group, texts in groups.items():
            counts, result[group] = measure(tok, texts, base.get_vocab_size(), reference.get(group))
            reference.setdefault(group, counts)
        results[name] = result
        print(name, {k: v["savings_pct"] for k, v in result.items()}, flush=True)
    report = dict(base=BASE, vocabulary_sha256=hashlib.sha256(args.vocab.read_bytes()).hexdigest(),
                  removed_exact_train_matches=removed,
                  inputs={k: dict(rows=len(v), bytes=sum(len(t.encode()) for t in v),
                                  sha256_utf8_nul=hashlib.sha256("\0".join(v).encode()).hexdigest())
                          for k, v in groups.items()},
                  results=results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

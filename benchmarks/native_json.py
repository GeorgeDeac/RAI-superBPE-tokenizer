"""Measure whether a stock tokenizer.json can replace both trained passes.

The candidates exist only in memory. Assess reload behavior before treating
a serialized tokenizer as compatible with any checkpoint.
"""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, __version__
from rai_superbpe import DEFAULT, MODELS, load
from benchmarks.common import ROOT, read, write
from benchmarks.native_compile import compile_candidate, digest
from benchmarks.public import corpus


BOUNDARIES = r"(?<=\s)(?=[^\S\r\n]\S)|(?<=[^\p{N}\p{L}\s][^\p{N}\p{L}\s])(?=\p{L})"


def reload_candidate(engine, *, controls=True):
    """Split before the final space in a run and after grouped punctuation."""
    spec = json.loads(compile_candidate(engine, "numeric").to_str())
    spec["pre_tokenizer"]["pretokenizers"].insert(0, {
        "type": "Split", "pattern": {"Regex": BOUNDARIES}, "behavior": "Isolated", "invert": False,
    })
    if not controls:
        spec["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))


def control_probe(engine, tok):
    probes = [engine.id_to_token(i) for i in range(128)]
    ids = tok.encode_batch_fast(probes, add_special_tokens=False)
    return {
        "literal_mismatches": sum(a.ids != b for a, b in zip(ids, engine.raw_batch(probes), strict=True)),
        "skip_failures": sum(bool(tok.decode([i], skip_special_tokens=True)) for i in range(128)),
    }


def blocked(engine):
    """Find single-token surfaces a split-only fix cannot recover in isolation."""
    flat = compile_candidate(engine, "flat")
    texts, ids = [], []
    for i in range(engine.cutoff, engine.get_vocab_size()):
        try:
            text = engine._pieces[i].decode("utf-8")
        except UnicodeDecodeError:
            continue
        texts.append(text)
        ids.append(i)
    actual = flat.encode_batch_fast(texts, add_special_tokens=False)
    return {i for i, a, b in zip(ids, actual, engine.raw_batch(texts), strict=True)
            if b == [i] and a.ids != b}


def check(name, data, reference):
    engine = load(name)
    tok = reload_candidate(engine)
    rejected = blocked(engine)
    metrics = dict(controls=control_probe(engine, tok),
                   stripped=control_probe(engine, reload_candidate(engine, controls=False)),
                   blocked_surfaces=len(rejected), affected_documents=0,
                   different_documents=0, roundtrip_failures=0, tokens=0)
    for domain, texts in data.items():
        rows = []
        for i in range(0, len(texts), 64):
            batch = texts[i:i+64]
            gold = engine.raw_batch(batch)
            rows.extend(gold)
            ids = [e.ids for e in tok.encode_batch_fast(batch, add_special_tokens=False)]
            decoded = tok.decode_batch(ids, skip_special_tokens=False)
            for x, y, original, restored in zip(ids, gold, batch, decoded, strict=True):
                metrics["different_documents"] += x != y
                metrics["roundtrip_failures"] += original != restored
                metrics["tokens"] += len(x)
                metrics["affected_documents"] += not rejected.isdisjoint(y)
        if digest(rows) != reference["domains"][domain]["ids_sha256"]:
            raise ValueError(f"{name} reference drift in {domain}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "out/native-json/results.json")
    args = parser.parse_args()
    data, meta = corpus()
    saved = read(ROOT / "reports/public.json")
    if meta != saved["corpus"]:
        raise ValueError("Corpus drift")
    fits = sorted(p.parent.name for p in MODELS.glob("*/stage1.json")) if args.all else [DEFAULT]
    output = dict(tokenizers=__version__, corpus=meta, boundary_pattern=BOUNDARIES, models={})
    for name in sorted(fits, key=lambda n: n != DEFAULT):
        row = check(name, data, saved["models"][name])
        print(name, row, flush=True)
        output["models"][name] = row
        write(args.output, output)


if __name__ == "__main__":
    main()

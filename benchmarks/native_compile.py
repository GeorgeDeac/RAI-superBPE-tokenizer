"""Evaluate single-BPE compilations in memory. Never publish approximate IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, __version__
from rai_superbpe import DEFAULT, MODELS, load
from .common import read, write
from .public import ROOT, corpus

STRATEGIES = ("split", "flat", "numeric", "guarded")


def compile_candidate(engine, strategy):
    """Compile both ranked merge lists and vary only the pre-tokenizer."""
    spec = json.loads(engine.base.to_str())
    model = spec["model"]
    surface = [engine.id_to_token(i) for i in engine.perm]
    model["vocab"] = engine.get_vocab()
    model["merges"].extend([[surface[a], surface[b]] for a, b in engine.rules])
    split, byte_level = spec["pre_tokenizer"]["pretokenizers"]
    if strategy == "flat":
        spec["pre_tokenizer"] = byte_level
    elif strategy in ("numeric", "guarded"):
        # Stage two excludes numeric pieces. Keep the original grouping of
        # numbers but allow phrases to span spaces elsewhere.
        digits = split["pattern"]["Regex"].split("|")[1]
        if strategy == "guarded":
            # Never merge through a sentence end. Keep punctuation runs
            # together and separate excess whitespace before the next word.
            digits += r"| ?[^\s\p{L}\p{N}]*[.!?;:…。؟！？][^\s\p{L}\p{N}]*[\r\n]*|\s*[\r\n]+|\s+(?!\S)"
        split["pattern"]["Regex"] = digits
    elif strategy != "split":
        raise ValueError(f"Unknown strategy {strategy}")
    tok = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    tok.encode_special_tokens = True
    return tok


def digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(len(row).to_bytes(4, "little"))
        h.update(np.asarray(row, dtype="<u4").tobytes())
    return h.hexdigest()


def evaluate(name, docs, expected):
    engine = load(name)
    gold = {}
    for domain, texts in docs.items():
        rows = [r for i in range(0, len(texts), 64) for r in engine.raw_batch(texts[i:i+64])]
        if digest(rows) != expected["domains"][domain]["ids_sha256"]:
            raise ValueError("Reference drift")
        gold[domain] = rows
    probes = ["Și-a luat o carte de la bibliotecă în 2026.", " de la", "10002026", "a  b",
              "x-1.23", "A\\B<T>", "Şi S\u0327", "💡", " a fost", "Cărților!", "x\n\n y"]
    probes += [engine.id_to_token(i) for i in range(128)]
    result = {}
    for variant in STRATEGIES:
        tok = compile_candidate(engine, variant)
        mismatches = failures = tokens = 0
        for domain, texts in docs.items():
            for i in range(0, len(texts), 64):
                batch = texts[i:i+64]
                rows = [r.ids for r in tok.encode_batch_fast(batch, add_special_tokens=False)]
                tokens += sum(map(len, rows))
                mismatches += sum(a != b for a, b in zip(rows, gold[domain][i:i+64], strict=True))
                failures += sum(a != b for a, b in zip(tok.decode_batch(rows, skip_special_tokens=False),
                                                      batch, strict=True))
        probe_errors = sum(e.ids != r for e, r in zip(tok.encode_batch(probes), engine.raw_batch(probes),
                                                       strict=True))
        result[variant] = dict(id_mismatches=mismatches, tokens=tokens, roundtrip_failures=failures,
                               probe_errors=probe_errors, probes=len(probes))
        print(name, variant, mismatches, "documents differ", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"out/native-fast/compilation.json")
    args = parser.parse_args()
    docs, meta = corpus()
    saved = read(ROOT/"reports/public.json")
    if meta != saved["corpus"]:
        raise ValueError("Corpus drift")
    names = sorted(p.parent.name for p in MODELS.glob("*/stage1.json")) if args.all else [DEFAULT]
    output = dict(tokenizers=__version__, corpus=meta, models={})
    for name in sorted(names, key=lambda n: n != DEFAULT):
        output["models"][name] = evaluate(name, docs, saved["models"][name])
        write(args.output, output)


if __name__ == "__main__":
    main()

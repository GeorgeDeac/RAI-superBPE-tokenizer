"""Fit RAI BPE and SuperBPE models from local UTF-8 documents."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer, __version__ as tokenizers_version

from . import load
from .runtime import SuperBPE
from .train_bpe import MIN_VOCAB, VARIANTS, check_vocab, fit_bpe, prefix, split_pattern
from .train_mix import SHARES, mix
from .train_stage2 import BLOCK, encode_corpus, fit_tail


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def read_texts(path: Path) -> Iterator[str]:
    """One document per line. JSONL preserves embedded line breaks."""
    opener = gzip.open if path.suffix == ".gz" else open
    jsonl = path.name.removesuffix(".gz").endswith(".jsonl")
    with opener(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            text = line.removesuffix("\n")
            if jsonl:
                row = json.loads(text)
                text = row.get("text") if isinstance(row, dict) else row
                if not isinstance(text, str):
                    raise ValueError(f"{path}, line {n} needs a string or a string 'text' field")
            yield text


def _sample(path: Path, stats: dict) -> Iterator[str]:
    digest = hashlib.sha256()
    documents = chars = 0
    for text in read_texts(path):
        data = text.encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
        documents += 1
        chars += len(text)
        yield text
    if not chars:
        raise ValueError("Empty training sample")
    stats.update(documents=documents, chars=chars, sample_sha256=digest.hexdigest())


def _parent(value: str) -> tuple[Tokenizer, str]:
    path = Path(value)
    if path.is_dir():
        path /= "tokenizer.json"
    if path.is_file():
        payload = path.read_bytes()
        try:
            tok = Tokenizer.from_buffer(payload)
        except Exception as exc:
            raise ValueError(f"Cannot load BPE file {path}. {exc}") from exc
        digest = hashlib.sha256(payload).hexdigest()
    else:
        try:
            tok = load(value)
        except KeyError:
            raise ValueError(f"Unknown BPE model or file {value!r}") from None
        if not isinstance(tok, Tokenizer):
            raise ValueError("Expected a plain BPE model")
        digest = hashlib.sha256(tok.to_str(pretty=True).encode()).hexdigest()
    check_vocab(tok)
    return tok, digest


def _fit(args, path: Path, size: int) -> tuple[Tokenizer, dict]:
    variant = args.variant or "standard"
    stats = dict(variant=variant, pattern=split_pattern(variant), min_frequency=args.min_frequency,
                 vocab=size, tokenizers=tokenizers_version)
    tok = fit_bpe(_sample(args.input, stats), size, variant, min_frequency=args.min_frequency,
                  identity_template=args.identity_template)
    tok.save(str(path))
    stats.update(tokenizer_sha256=sha256(path), identity_template=args.identity_template)
    return tok, stats


def _encode(parent: Tokenizer, digest: str, source: Path, corpus: Path) -> dict:
    stats = dict(parent_sha256=digest, tokenizers=tokenizers_version)
    tokens = encode_corpus(parent, _sample(source, stats), corpus)
    stats.update(tokens=tokens, sha256=sha256(corpus))
    return stats


def _cached(cache: Path, parent_sha256: str) -> tuple[Path, dict]:
    corpus = cache / "train.u32"
    stats = json.loads((cache / "train.json").read_bytes())
    required = {"sample_sha256", "tokens", "documents", "chars", "sha256", "parent_sha256", "tokenizers"}
    if not isinstance(stats, dict) or not required.issubset(stats):
        raise ValueError("Incomplete cache manifest")
    if any(type(stats[k]) is not int or stats[k] < 0 for k in ("tokens", "documents", "chars")):
        raise ValueError("Invalid cache counts")
    if stats["parent_sha256"] != parent_sha256 or stats["tokenizers"] != tokenizers_version:
        raise ValueError("Cached corpus belongs to another parent or tokenizers version")
    if (corpus.stat().st_size != 4 * (stats["tokens"] + stats["documents"])
            or sha256(corpus) != stats["sha256"]):
        raise ValueError("Cached corpus size or SHA-256 mismatch")
    return corpus, stats


def align(bundle: Path, reference: str) -> dict:
    """Keep the reference ID of each shared string, filling remaining IDs in fit order."""
    tok = SuperBPE(bundle, backend="portable")
    old_model, digest = _parent(reference)
    new, old = tok.get_vocab(), old_model.get_vocab()
    if len(new) != len(old):
        raise ValueError("Alignment requires equal vocabulary sizes")
    free = sorted(old[t] for t in old.keys() - new.keys())
    slots = iter(free)
    perm = [old[t] if t in old else next(slots) for t in sorted(new, key=new.get)]
    path = bundle / "fit_to_aligned.json"
    write_json(path, perm)
    stats = dict(shared=len(old) - len(free), replaced=len(free), reference_sha256=digest,
                 stage1_sha256=tok.manifest["stage1_sha256"], rules_sha256=tok.manifest["rules_sha256"],
                 permutation_sha256=sha256(path))
    write_json(bundle / "alignment.json", stats)
    aligned = SuperBPE(bundle, aligned=True, backend="portable")
    if any(aligned.token_to_id(t) != perm[i] for t, i in new.items()):
        raise ValueError("Alignment check failed")
    return stats


def _superbpe(args, out: Path) -> dict:
    if not (MIN_VOCAB <= args.cutoff <= 2**17 and args.cutoff < args.vocab_size <= 2**18):
        raise ValueError(f"Need {MIN_VOCAB} <= cutoff <= 131072 and cutoff < vocab_size <= 262144")
    if args.min_documents < 1:
        raise ValueError("min_documents must be positive")
    if args.trainer and not args.trainer.is_file():
        raise ValueError(f"Missing trainer executable {args.trainer}")
    stage1 = out / "stage1.json"
    fit = None
    if args.parent:
        if args.variant or args.identity_template or args.min_frequency != 2:
            raise ValueError("A supplied parent already fixes its BPE training settings")
        parent, digest = _parent(args.parent)
    else:
        if args.cache:
            raise ValueError("--cache requires --parent")
        parent, fit = _fit(args, stage1, args.cutoff)
        digest = fit["tokenizer_sha256"]
    base, parts = prefix(parent, args.cutoff)
    if not fit:
        base.save(str(stage1))
    if args.cache:
        corpus, data = _cached(args.cache, digest)
    else:
        corpus = out.parent / "train.u32"
        data = _encode(parent, digest, args.input, corpus)
        if fit and fit["sample_sha256"] != data["sample_sha256"]:
            raise ValueError("Input changed between BPE training and corpus encoding")
    if data["documents"] < args.min_documents:
        raise ValueError(f"min_documents exceeds the {data['documents']} training documents")
    rules = out / "rules.tsv"
    info = fit_tail(base, parts, corpus, rules, args.vocab_size, args.min_documents, args.trainer)
    info.update(parent_sha256=digest, sample_sha256=data["sample_sha256"], train_sha256=data["sha256"],
                documents=data["documents"], chars=data["chars"], tokenizers=tokenizers_version,
                cutoff=args.cutoff, vocab=args.vocab_size, min_documents=args.min_documents,
                blocked="".join(sorted(BLOCK)), stage1_sha256=sha256(stage1), rules_sha256=sha256(rules),
                trainer="executable" if args.trainer else "python")
    if fit:
        info["bpe_fit"] = fit
    if args.trainer:
        info["executable_sha256"] = sha256(args.trainer)
    write_json(out / "manifest.json", info)
    if args.align_to:
        align(out, args.align_to)
    else:
        SuperBPE(out, backend="portable")  # Check the final on-disk bundle.
    return info


def _run(args) -> dict:
    dest = args.output
    if dest.exists():
        raise ValueError(f"Output already exists. Choose a new directory instead of {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "result"
        out.mkdir()
        if args.command == "mix":
            excluded = (text for path in args.exclude for text in read_texts(path))
            info = mix(args.parts, args.recipe, args.budget, excluded, out / "sample.jsonl")
            info["parts"] = {name: sha256(args.parts / name) for name in ("ro.jsonl", "other.jsonl")}
            info["holdout_sha256"] = [sha256(p) for p in args.exclude]
            write_json(out / "manifest.json", info)
        elif args.command == "bpe":
            _, info = _fit(args, out / "tokenizer.json", args.vocab_size)
            write_json(out / "manifest.json", info)
        elif args.command == "prepare":
            parent, digest = _parent(args.parent)
            info = _encode(parent, digest, args.input, out / "train.u32")
            write_json(out / "train.json", info)
        else:
            info = _superbpe(args, out)
        out.rename(dest)
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("mix", help="Draw whole documents from prefiltered RAI parts")
    sample.add_argument("--parts", type=Path, required=True, help="Directory with ro.jsonl and other.jsonl")
    sample.add_argument("--recipe", choices=SHARES, required=True,
                        help="Use ro70 for 70%% Romanian or quota for 65%% Romanian, "
                             "20%% English, 10%% code and 5%% maths by character count.")
    sample.add_argument("--budget", type=int, default=2_000_000_000, help="Characters (default 2000000000)")
    sample.add_argument("--exclude", type=Path, nargs="+", default=[], help="Additional held-out files")
    sample.add_argument("--output", "-o", type=Path, required=True, help="New directory")
    bpe = commands.add_parser("bpe", help="Train a single-stage BPE")
    prepare = commands.add_parser("prepare", help="Cache a parent-encoded corpus for multiple cutoffs")
    super_bpe = commands.add_parser("superbpe", help="Train SuperBPE with a fresh or existing BPE parent")
    for sub in (bpe, prepare, super_bpe):
        sub.add_argument("--output", "-o", type=Path, required=True, help="New directory")
        source = sub.add_mutually_exclusive_group(required=True)
        source.add_argument("--input", "-i", type=Path, help="UTF-8 .txt or .jsonl, optionally gzipped")
        if sub is super_bpe:
            source.add_argument("--cache", type=Path, help="Directory produced by prepare")
        if sub is not bpe:
            sub.add_argument("--parent", required=sub is prepare, help="BPE file, folder or bundled name")
        if sub is not prepare:
            sub.add_argument("--vocab-size", "--vocab", type=int, required=True, help="Final size, including controls")
            sub.add_argument("--variant", choices=VARIANTS,
                             help="First-stage split rule (default standard). Choose 'both' for digits + hyphens.")
            sub.add_argument("--min-frequency", type=int, default=2, help="BPE occurrence threshold (default 2)")
            sub.add_argument("--identity-template", action="store_true",
                             help="Reproduce the released BPE post-processor (70%% Romanian, standard)")
    super_bpe.add_argument("--cutoff", type=int, required=True, help="Stage-one vocabulary size")
    super_bpe.add_argument("--min-documents", type=int, default=100, help="Stage-two document support (default 100)")
    super_bpe.add_argument("--align-to", help="Reference BPE file, folder or bundled name of equal size")
    super_bpe.add_argument("--trainer", type=Path, help="Compiled training/superbpe_train.rs (default Python)")
    args = parser.parse_args(argv)
    try:
        info = _run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

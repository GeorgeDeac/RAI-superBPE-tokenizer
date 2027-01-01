"""Verify standalone Rust exports without any runtime fallback or calibration."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers
import transformers
from transformers import AutoTokenizer

from rai_superbpe import DEFAULT, MODELS, RAISuperBPETokenizerFast, normalize
from rai_superbpe.runtime import _NORMALIZATIONS, _sha
from rai_superbpe.rust_native import export_rust, require_backend

from .common import ROOT, read, write
from .json_compiler import controls, datasets
from .json_stress import cases
from .native_compile import digest


def variants():
    """Include the two manifest-only profiles which share B's stage-one files."""
    return sorted(p.parent.name for p in MODELS.glob("*/manifest.json"))


def exported(folder, name, aligned, normalization="romanian"):
    if not folder.exists():
        export_rust(folder, name=name, aligned=aligned, normalization=normalization)
    info = read(folder / "rust_native.json")
    settings = info["model"], info["aligned"], info.get("normalization", "romanian")
    if settings != (name, aligned, normalization):
        raise ValueError(f"Incorrect export at {folder}")
    if (
        info.get("manifest_sha256") != _sha(MODELS / name / "manifest.json")
        or info["tokenizers"] != tokenizers.__version__
    ):
        raise ValueError(f"Stale model or wheel at {folder}")
    for key, file in (("tokenizer", "tokenizer.json"), ("config", "tokenizer_config.json")):
        if _sha(folder / file) != info[key + "_sha256"]:
            raise ValueError(f"Changed export at {folder}")
    raw = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    hf = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if not all(isinstance(t.model, tokenizers.models.SuperBPE) for t in (raw, hf.backend_tokenizer)):
        raise ValueError(f"Expected two native models for {folder}")
    if not raw.encode_special_tokens or not hf.is_fast or not hf.split_special_tokens:
        raise ValueError(f"Unexpected control policy or wrapper for {folder}")
    return raw, hf


def compare(batch, engine, raw, hf, aligned, hf_aligned, permutation):
    gold = engine.encode_batch(batch, literal=True)
    ids = [row.ids for row in gold]
    rows = raw.encode_batch(batch, add_special_tokens=False)
    fast = raw.encode_batch_fast(batch, add_special_tokens=False)
    call = hf(batch, add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=False)
    mapped = aligned.encode_batch(batch, add_special_tokens=False)
    mapped_fast = aligned.encode_batch_fast(batch, add_special_tokens=False)
    mapped_call = hf_aligned(
        batch, add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=False
    )
    decoded = raw.decode_batch(ids, skip_special_tokens=False)
    aligned_decoded = aligned.decode_batch([row.ids for row in mapped], skip_special_tokens=False)
    for i, text in enumerate(batch):
        expected = ids[i]
        spans = gold[i].offsets
        decoded_text = text if engine.normalization == "literal" else normalize(text)
        checks = {
            "ids": rows[i].ids == fast[i].ids == call.input_ids[i] == expected,
            "offsets": rows[i].offsets
            == mapped[i].offsets
            == call.offset_mapping[i]
            == mapped_call.offset_mapping[i]
            == spans,
            "controls": all(idx >= 128 for idx in expected),
            "aligned": mapped[i].ids
            == mapped_fast[i].ids
            == mapped_call.input_ids[i]
            == [permutation[idx] for idx in expected],
            "words": rows[i].word_ids == mapped[i].word_ids,
            "decode": decoded[i] == aligned_decoded[i] == decoded_text,
        }
        if not all(checks.values()):
            raise ValueError(f"{[k for k, ok in checks.items() if not ok]} failed on {text[:90]!r}")
    return ids


def measure(name, directory, groups, expected, seed, count, normalization):
    with TemporaryDirectory() as temp:
        dest = directory or Path(temp)
        reference = RAISuperBPETokenizerFast.from_rai(
            name, runtime_backend="portable", normalization=normalization
        )
        mapped = RAISuperBPETokenizerFast.from_rai(
            name, aligned=True, runtime_backend="portable", normalization=normalization
        )
        folder, other = dest / name, dest / (name + "-aligned")
        raw, hf = exported(folder, name, False, normalization)
        aligned, hf_aligned = exported(other, name, True, normalization)
        result = {"groups": {}, "stress": {}, "json_bytes": (folder / "tokenizer.json").stat().st_size}
        for key, ref, tok, path in (
            ("controls", reference, hf, folder),
            ("aligned_controls", mapped, hf_aligned, other),
        ):
            if tok.get_vocab() != ref.engine.get_vocab():
                raise ValueError(f"{name} vocabulary drift")
            result[key] = controls(ref, tok, path)
            if result[key]["bare_json_errors"]:
                raise ValueError(f"{name} bare JSON interpreted literal controls")
        args = reference.engine, raw, hf, aligned, hf_aligned, mapped.engine.perm
        result["vocab"] = raw.get_vocab_size()
        result["coverage_rules"] = 0
        if reference.engine.coverage:
            # Exercise each rule directly, even when BPE on standalone text
            # would choose a different first-stage segmentation.
            pairs = reference.engine.manifest["coverage"]["pairs"]
            original = raw.model
            permuted = aligned.model
            probes = []
            for i, (a, b, *out) in enumerate(pairs):
                expected_ids = out or [96_000 + i]
                if original.merge_ids([a, b]) != expected_ids or permuted.merge_ids([a, b]) != [
                    mapped.engine.perm[t] for t in expected_ids
                ]:
                    raise ValueError(f"{name} coverage rule {i} failed")
                surface = reference.engine.decode([a, b])
                probes.extend([surface, "de la" + surface + ". Și text."])
            compare(probes, *args)
            result["coverage_rules"] = len(pairs)
        for key, samples in groups.items():
            rows = []
            for start in range(0, len(samples), 64):
                rows.extend(compare(samples[start : start + 64], *args))
            fingerprint = digest(rows)
            if expected.get(key, {}).get("ids_sha256", fingerprint) != fingerprint:
                raise ValueError(f"{name} {key} trained IDs changed")
            result["groups"][key] = {
                "samples": len(rows),
                "tokens": sum(map(len, rows)),
                "ids_sha256": fingerprint,
            }
        print(name, "passed corpora", flush=True)
        spellings = [reference.engine.id_to_token(i) for i in range(128)]
        generated = cases(spellings, seed, count)
        inputs = hashlib.sha256()
        for start in range(0, count, 512):
            batch = list(islice(generated, 512))
            ids = compare([s for _, s in batch], *args)
            for (family, text), row in zip(batch, ids, strict=True):
                inputs.update(text.encode() + b"\0")
                stats = result["stress"].setdefault(family, {"samples": 0, "tokens": 0})
                stats["samples"] += 1
                stats["tokens"] += len(row)
        result["stress_sha256"] = inputs.hexdigest()
        result["mismatches"] = 0  # compare raises immediately on any discrepancy
        print(name, "passed", count, "stress cases", flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--normalization", choices=_NORMALIZATIONS, default="romanian")
    parser.add_argument("--extra-domains", type=Path)
    parser.add_argument("--lab-wiki", type=Path)
    parser.add_argument("--parallel-dir", type=Path)
    parser.add_argument("--exports", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=742909)
    parser.add_argument("--count", type=int, default=200_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        folder = "rust" if args.normalization == "romanian" else "rust-literal"
        args.output = ROOT / "out" / folder / "parity.json"
    require_backend()
    if args.workers < 1 or args.count < 0:
        parser.error("Use positive workers and a nonnegative stress count")
    groups, metadata = datasets(args)
    report = {
        "normalization": args.normalization,
        "corpus": metadata,
        "seed": args.seed,
        "count": args.count,
        "tokenizers": tokenizers.__version__,
        "transformers": transformers.__version__,
        "models": {},
    }
    expected = read(ROOT / "reports/public.json")["models"]
    names = variants() if args.all else [DEFAULT]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = {
            pool.submit(
                measure,
                name,
                args.exports,
                groups,
                expected[name]["domains"],
                args.seed,
                args.count,
                args.normalization,
            ): name
            for name in sorted(names, key=lambda x: x != DEFAULT)
        }
        for run in as_completed(runs):
            report["models"][runs[run]] = run.result()
            write(args.output, report)


if __name__ == "__main__":
    main()

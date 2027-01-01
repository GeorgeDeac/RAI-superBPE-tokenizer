"""Replay the published ordered ID digests through standalone Transformers exports."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

from rai_superbpe import DEFAULT, MODELS, RAISuperBPETokenizer, display_name
from rai_superbpe.names import COVERAGE
from .public import ROOT, corpus


def replay(name, datasets, expected, engine="transformers", fast_export=False, rust_exports=None):
    from rai_superbpe import RAISuperBPETokenizerFast
    with TemporaryDirectory() as folder:
        if rust_exports:
            from rai_superbpe.rust_native import require_backend
            require_backend()
            folder = rust_exports / name
        else:
            adapter = RAISuperBPETokenizerFast if fast_export else RAISuperBPETokenizer
            adapter.from_rai(name).save_pretrained(folder)
        if engine == "fast":
            from rai_superbpe import register_transformers
            register_transformers()
            tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
            if not isinstance(tok, RAISuperBPETokenizerFast) or not tok.is_fast:
                raise ValueError("Expected registered fast tokenizer")
        elif engine == "transformers":
            tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=not rust_exports, local_files_only=True)
        else:
            from .serve_loader import load_engine_tokenizer
            tok = load_engine_tokenizer(engine, folder, trust_remote_code=not rust_exports)
        if rust_exports:
            from tokenizers.models import SuperBPE
            if not isinstance(tok.backend_tokenizer.model, SuperBPE) or not tok.split_special_tokens:
                raise ValueError("Expected the Rust model with literal control spellings")
            controls = [tok.convert_ids_to_tokens(i) for i in range(128)]
            if any(i < 128 for row in tok(controls).input_ids for i in row):
                raise ValueError("Reserved ID emitted in ordinary text")
        if (fast_export or rust_exports) and not tok.is_fast:
            raise ValueError("Engine did not load the exported fast adapter")
        for domain, texts in datasets.items():
            digest = hashlib.sha256()
            for start in range(0, len(texts), 64):
                batch = texts[start:start + 64]
                aligned = engine == "fast"
                encoded = tok(batch, return_attention_mask=False, return_offsets_mapping=aligned)
                rows = encoded.input_ids
                if aligned:
                    if not encoded.is_fast or rows != tok.encode_batch_fast(batch):
                        raise ValueError(f"{name} alignment and ID-only paths differ")
                    for ids, spans, enc in zip(rows, encoded.offset_mapping, encoded.encodings, strict=True):
                        if enc.ids != ids or enc.offsets != spans:
                            raise ValueError(f"{name} native alignment differs in {domain} batch {start}")
                if tok.batch_decode(rows) != batch:
                    raise ValueError(f"{name} round trip failed in {domain} batch {start}")
                for ids in rows:
                    digest.update(len(ids).to_bytes(4, "little"))
                    digest.update(np.asarray(ids, dtype="<u4").tobytes())
            if digest.hexdigest() != expected["domains"][domain]["ids_sha256"]:
                raise ValueError(f"{name} ordered ID mismatch in {domain}")
        backend = "Rust" if rust_exports else tok.engine.backend
        print(f"{display_name(name):52} {expected['tokens']:,} IDs matched ({engine}, {backend})", flush=True)


def main():
    names = sorted(p.name for p in MODELS.iterdir() if (p / "stage1.json").is_file())
    names.extend(COVERAGE)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Check all twelve fits and both coverage profiles")
    parser.add_argument("--fast-export", action="store_true", help="Bundle fast code in the local test snapshot")
    parser.add_argument("--rust-exports", type=Path, help="Directory of trained-order Rust exports")
    parser.add_argument("--engine", choices=("transformers", "fast", "vllm", "sglang"), default="transformers")
    args = parser.parse_args()
    if args.rust_exports and (args.engine == "fast" or args.fast_export):
        parser.error("Use --rust-exports with transformers, vllm or sglang and no adapter flag")
    datasets, meta = corpus()
    reference = json.loads((ROOT / "reports/public.json").read_bytes())
    if meta != reference["corpus"]:
        raise ValueError("Public corpus differs")
    for name in names if args.all else [DEFAULT]:
        replay(name, datasets, reference["models"][name], args.engine, args.fast_export, args.rust_exports)


if __name__ == "__main__":
    main()

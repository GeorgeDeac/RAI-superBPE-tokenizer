"""Replay the published ordered ID digests through standalone Transformers exports."""
import argparse
import hashlib
import json
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

from rai_superbpe import DEFAULT, MODELS, RAISuperBPETokenizer, display_name
from .public import ROOT, corpus


def replay(name, datasets, expected, engine="transformers"):
    with TemporaryDirectory() as folder:
        RAISuperBPETokenizer.from_rai(name).save_pretrained(folder)
        if engine == "transformers":
            tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
        else:
            from .serve_loader import load_engine_tokenizer
            tok = load_engine_tokenizer(engine, folder)
        for domain, texts in datasets.items():
            digest = hashlib.sha256()
            for start in range(0, len(texts), 64):
                batch = texts[start:start + 64]
                rows = tok(batch, return_attention_mask=False).input_ids
                if tok.batch_decode(rows) != batch:
                    raise ValueError(f"{name} round trip failed in {domain} batch {start}")
                for ids in rows:
                    digest.update(len(ids).to_bytes(4, "little"))
                    digest.update(np.asarray(ids, dtype="<u4").tobytes())
            if digest.hexdigest() != expected["domains"][domain]["ids_sha256"]:
                raise ValueError(f"{name} ordered ID mismatch in {domain}")
        print(f"{display_name(name):52} {expected['tokens']:,} IDs matched ({engine}, {tok.engine.backend})", flush=True)


def main():
    names = sorted(p.name for p in MODELS.iterdir() if (p / "stage1.json").is_file())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Check all twelve fits instead of the default")
    parser.add_argument("--engine", choices=("transformers", "vllm", "sglang"), default="transformers")
    args = parser.parse_args()
    datasets, meta = corpus()
    reference = json.loads((ROOT / "reports/public.json").read_bytes())
    if meta != reference["corpus"]:
        raise ValueError("Public corpus differs")
    for name in names if args.all else [DEFAULT]:
        replay(name, datasets, reference["models"][name], args.engine)


if __name__ == "__main__":
    main()

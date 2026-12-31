"""Verify the installed wheel against all 12 published Hub bundles."""
import argparse
import json
from pathlib import Path

import rai_superbpe
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast


REPO = "XooR/RAI-superBPE-tokenizer"
REVISION = "bbf3547cb4636c64a7918367da4bb427b5338c40"
SAMPLES = ["", "Și-a luat o carte de la bibliotecă în 2026.", "🇷🇴! Şi S\u0327", "<|im_end|>",
           " de la", " a fost", "20261231", " hello  world", "print('x')\n", "Iași-Constanța"]


def check(revision, offline):
    opts = dict(revision=revision, local_files_only=offline, token=False)
    catalog = json.loads(Path(hf_hub_download(REPO, "catalog.json", **opts)).read_bytes())
    expected = {p.parent.name for p in rai_superbpe.MODELS.glob("*/stage1.json")}
    assert {v["id"] for v in catalog["variants"]} == expected
    for variant in catalog["variants"]:
        tok = AutoTokenizer.from_pretrained(REPO, subfolder=variant["subfolder"] or "",
                                            trust_remote_code=False, **opts)
        assert isinstance(tok, PreTrainedTokenizerFast) and tok.is_fast
        assert tok._digests == variant["sha256"]
        ref = rai_superbpe.load(variant["id"])
        texts = SAMPLES + [ref.id_to_token(i) for i in range(128)]
        enc = tok(texts, return_offsets_mapping=True)
        assert enc.input_ids == ref.raw_batch(texts)
        assert enc.offset_mapping == [row.offsets for row in ref.encode_batch(texts, literal=True)]
        assert enc.offset_mapping == [row.offsets for row in enc.encodings]
        assert tok.batch_decode(enc.input_ids) == [rai_superbpe.normalize(t) for t in texts]
        print(variant["id"], "matched", len(texts), "prompts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    check(args.revision, args.offline)

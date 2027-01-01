"""Verify the installed wheel against all 14 Hub bundles or a local release candidate."""
import argparse
import json
from pathlib import Path

import rai_superbpe
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast


REPO = "XooR/RAI-superBPE-tokenizer"
REVISION = "c0834a9e2e3e47553d401c45e35243f398debe0b"  # v1.2.0
SAMPLES = ["", "Și-a luat o carte de la bibliotecă în 2026.", "🇷🇴! Şi S\u0327", "<|im_end|>",
           " de la", " a fost", "20261231", " hello  world", "print('x')\n", "Iași-Constanța", " Č", " ■"]


def check(revision, offline, folder=None, remote_code=False):
    opts = dict(revision=revision, local_files_only=offline, token=False)
    path = folder / "catalog.json" if folder else Path(hf_hub_download(REPO, "catalog.json", **opts))
    catalog = json.loads(path.read_bytes())
    expected = {p.parent.name for p in rai_superbpe.MODELS.glob("*/manifest.json")}
    assert catalog["default"] == rai_superbpe.DEFAULT
    assert len(catalog["variants"]) == len(expected) and {v["id"] for v in catalog["variants"]} == expected
    for variant in catalog["variants"]:
        sub = variant["subfolder"] or ""
        tok = AutoTokenizer.from_pretrained(folder / sub if folder else REPO, subfolder="" if folder else sub,
                                            trust_remote_code=remote_code, **opts)
        assert isinstance(tok, PreTrainedTokenizerFast) and tok.is_fast
        assert type(tok).__module__.startswith("transformers_modules.") == remote_code
        assert tok._digests == variant["sha256"]
        ref = rai_superbpe.load(variant["id"])
        assert tok.vocab_size == variant["vocabulary"] == ref.get_vocab_size()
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
    parser.add_argument("--folder", type=Path, help="Local staging directory instead of the Hub")
    parser.add_argument("--remote-code", action="store_true", help="Run the reviewed exported Python adapter")
    args = parser.parse_args()
    check(args.revision, args.offline, args.folder, args.remote_code)

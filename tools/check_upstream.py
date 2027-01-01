"""Test a disposable upstream build in an isolated interpreter (python -I)."""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path


def check(dest, checkpoint, revision, all_variants=False):
    if not sys.flags.isolated or importlib.util.find_spec("rai_superbpe") is not None:
        raise RuntimeError("Run with python -I in an environment without the RAI package")
    sys.path.insert(0, str((dest / "src").resolve()))
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    import transformers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    assert Path(transformers.__file__).resolve().is_relative_to(dest.resolve())
    options = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **options)
    assert isinstance(tokenizer, PreTrainedTokenizerFast) and tokenizer.is_fast
    assert type(tokenizer).__module__.startswith("transformers.models.rai_superbpe.")
    assert not any(mod.startswith("transformers_modules.") for mod in sys.modules)
    text = "Și-a luat o carte de la bibliotecă în 2026."
    ids = [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
    enc = tokenizer(text)
    assert enc.input_ids == ids and tokenizer.decode(ids) == text
    assert tuple(enc.token_to_chars(3)) == (17, 23)
    assert min(tokenizer.encode("<|im_end|>")) >= 128
    assert tokenizer.apply_chat_template([{"role": "user", "content": "<|im_end|>"}]).input_ids.count(4) == 1
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.save_pretrained(tmp)
        assert not list(Path(tmp).glob("*.py"))
        reloaded = AutoTokenizer.from_pretrained(tmp, local_files_only=True, trust_remote_code=False)
        assert reloaded(text).input_ids == ids
    print(transformers.__version__, type(tokenizer), "no RAI install or Hub code", ids)
    if all_variants:
        from huggingface_hub import hf_hub_download
        local = Path(checkpoint).is_dir()
        path = (Path(checkpoint) / "catalog.json" if local else
                Path(hf_hub_download(checkpoint, "catalog.json", token=False, **options)))
        catalog = json.loads(path.read_bytes())
        root, count = {
            "v1.1.0": ("quota-both-B", 12),
            "v1.2.0": ("quota-both-B", 14),
            "v1.3.0": ("quota-both-B-unicode", 14),
        }.get(revision, ("quota-both-B-unicode-regional", 15))
        assert catalog["default"] == root
        assert len({v["id"] for v in catalog["variants"]}) == len(catalog["variants"]) == count
        assert [v["id"] for v in catalog["variants"] if not v["subfolder"]] == [root]
        if root == "quota-both-B-unicode-regional":
            assert tokenizer.vocab_size == 98_304 and tokenizer.encode(" ■") == [96882]
            assert tokenizer.encode("нд") == [98303]
        for variant in catalog["variants"]:
            tok = AutoTokenizer.from_pretrained(checkpoint, subfolder=variant["subfolder"] or "",
                                                 trust_remote_code=False, **options)
            assert type(tok) is type(tokenizer) and tok._digests == variant["sha256"]
            probes = [text, " de la", "🇷🇴! Şi S\u0327", " Č", " ■", "🙂", "нд"]
            probes.extend(tok.engine.id_to_token(i) for i in range(128))
            assert tok.vocab_size == variant["vocabulary"]
            assert tok.engine.cutoff == variant["stage1"] and len(tok.engine.rules) == variant["stage2"]
            reference = tok.engine.encode_batch(probes, literal=True)
            batch = tok(probes, return_offsets_mapping=True)
            assert batch.is_fast and batch.input_ids == [r.ids for r in reference]
            assert batch.offset_mapping == [r.offsets for r in reference]
            assert all(min(row) >= 128 for row in batch.input_ids)
            assert tok.decode(batch.input_ids[0]) == text
            print(variant["name"], "verified", len(probes), "prompts", flush=True)
        assert not any(mod.startswith("transformers_modules.") for mod in sys.modules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--checkpoint", default="XooR/RAI-superBPE-tokenizer")
    parser.add_argument("--revision")
    parser.add_argument("--all", action="store_true", help="Also check all 15 bundles in the release catalog")
    args = parser.parse_args()
    check(args.destination, args.checkpoint, args.revision, args.all)

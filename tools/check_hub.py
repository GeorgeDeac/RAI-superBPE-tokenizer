"""Verify the installed wheel against the 15 Hub bundles or an earlier pinned release."""
import argparse
import json
import os
from pathlib import Path

REPO = "XooR/RAI-superBPE-tokenizer"
REVISION = "v1.5.0"
SAMPLES = ["", "Și-a luat o carte de la bibliotecă în 2026.", "🇷🇴! Şi S\u0327", "<|im_end|>",
           " de la", " a fost", "20261231", " hello  world", "print('x')\n", "Iași-Constanța", " Č", " ■", "🙂", "нд"]


def catalog_rows(catalog, revision):
    from rai_superbpe import B96, DEFAULT, MODELS, REGIONAL, UNICODE
    from rai_superbpe.names import COVERAGE

    root = {"v1.1.0": B96, "v1.2.0": B96, "v1.3.0": UNICODE}.get(revision, DEFAULT)
    expected = {p.parent.name for p in MODELS.glob("*/manifest.json")}
    if root != REGIONAL:
        expected.remove(REGIONAL)
    if revision == "v1.1.0":
        expected.difference_update(COVERAGE)
    rows = catalog["variants"]
    assert catalog["default"] == root
    assert len(rows) == len(expected) and {v["id"] for v in rows} == expected
    assert len({v["subfolder"] for v in rows}) == len(rows)
    assert [v["id"] for v in rows if not v["subfolder"]] == [root]
    by_id = {v["id"]: v for v in rows}
    for name in (B96, *COVERAGE, REGIONAL):
        if name in by_id:
            path = "variants/ro65-digits-hyphens-b" + name.removeprefix(B96)
            assert by_id[name]["subfolder"] == ("" if name == root else path)
            if name == root and name != B96:
                # The default also has a stable, named path outside the catalog.
                rows = [*rows, dict(by_id[name], subfolder=path)]
    return rows


def check(revision, offline, folder=None, remote_code=False):
    if remote_code:
        os.environ["RAI_SUPERBPE_AUTO_REGISTER"] = "0"
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    import rai_superbpe

    opts = {"revision": revision, "local_files_only": offline, "token": False}
    path = folder / "catalog.json" if folder else Path(hf_hub_download(REPO, "catalog.json", **opts))
    catalog = json.loads(path.read_bytes())
    for variant in catalog_rows(catalog, revision):
        name, sub = variant["id"], variant["subfolder"]
        tok = AutoTokenizer.from_pretrained(folder / sub if folder else REPO, subfolder="" if folder else sub,
                                            trust_remote_code=remote_code, **opts)
        assert isinstance(tok, PreTrainedTokenizerFast) and tok.is_fast
        assert type(tok).__module__.startswith("transformers_modules.") == remote_code
        installed = rai_superbpe.RAISuperBPETokenizer.from_rai(name)
        assert tok._digests == variant["sha256"] == installed._digests
        if name == rai_superbpe.REGIONAL:
            assert tok.vocab_size == 98_304 and tok.encode(" Č") == [96106]
            assert tok.encode(" ■") == [96882] and tok.encode("нд") == [98303]
            assert tok.encode(" ⁄") == [96626, 354]
            if revision == REVISION:
                repaired = AutoTokenizer.from_pretrained(
                    folder / sub if folder else REPO, subfolder="" if folder else sub,
                    trust_remote_code=remote_code, repair_boundaries=True, **opts)
                assert type(repaired) is type(tok)
                assert repaired.encode(" ⁄") == [348, 96324]
                assert repaired.decode([348, 96324]) == " ⁄"
                assert tok.encode(" ⁄") == [96626, 354]
        elif name == rai_superbpe.UNICODE:
            assert tok.vocab_size == 96_512 and tok.encode(" Č") == [96106] and tok.encode(" ■") == [45325, 382]
        elif name == rai_superbpe.B96:
            assert tok.vocab_size == 96_000 and tok.encode(" Č") == [29120, 362]
        ref = installed.engine
        assert tok.vocab_size == variant["vocabulary"] == ref.get_vocab_size()
        assert tok.engine.cutoff == variant["stage1"] == ref.cutoff
        assert len(tok.engine.rules) == variant["stage2"] == len(ref.rules)
        texts = SAMPLES + [ref.id_to_token(i) for i in range(128)]
        enc = tok(texts, return_offsets_mapping=True)
        assert enc.input_ids == ref.raw_batch(texts)
        assert enc.offset_mapping == [row.offsets for row in ref.encode_batch(texts, literal=True)]
        assert enc.offset_mapping == [row.offsets for row in enc.encodings]
        assert tok.batch_decode(enc.input_ids) == [rai_superbpe.normalize(t) for t in texts]
        print(rai_superbpe.display_name(name), sub or "(root)", "matched", len(texts), "prompts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--folder", type=Path, help="Local staging directory instead of the Hub")
    parser.add_argument("--remote-code", action="store_true", help="Run the reviewed exported Python adapter")
    args = parser.parse_args()
    check(args.revision, args.offline, args.folder, args.remote_code)

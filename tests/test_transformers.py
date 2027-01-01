"""Verify the Transformers contract against both stages of the native engine."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers", minversion="5.27.1")
from transformers import AutoTokenizer

from rai_superbpe import (
    DEFAULT,
    MODELS,
    REGIONAL,
    RAISuperBPETokenizer,
    RAISuperBPETokenizerFast,
    load,
    normalize,
)
from rai_superbpe.__main__ import main
from rai_superbpe.runtime import RankedPairs

TEXT = "Și-a luat o carte de la bibliotecă în 2026."
CASES = [TEXT, "", "Şi ţară S\u0327 \n😄", "de la un om la altul.  A fost.", "\n\n  0123456\t-7",
         "Scrie <think> și <|im_end|> exact.", "東京 café e\u0301 🇷🇴!", " Č", " ■", "🙂", "нд"]
NAMES = sorted(p.parent.name for p in MODELS.glob("*/manifest.json"))


@pytest.fixture(scope="module")
def tok():
    return RAISuperBPETokenizer.from_rai()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("aligned", [False, True])
def test_every_layout_and_backend(name, aligned):
    ref = load(name, aligned=aligned, backend="portable")
    expected = ref.raw_batch(CASES)
    for cls in (RAISuperBPETokenizer, RAISuperBPETokenizerFast):
        adapter = cls.from_rai(name, aligned=aligned)
        assert adapter.engine.backend == ("cython" if RankedPairs else "portable")
        assert adapter(CASES).input_ids == expected
        assert adapter(CASES, return_offsets_mapping=True).input_ids == expected
        assert adapter.batch_decode(expected) == [normalize(s) for s in CASES]
        assert adapter.get_vocab() == ref.get_vocab()
        for text, ids in zip(CASES, expected, strict=True):
            stream = adapter.stream(text[:4])
            stream.append(text[4:])
            assert stream.ids == adapter.encode(text) == ids


@pytest.mark.parametrize("cls", [RAISuperBPETokenizer, RAISuperBPETokenizerFast])
def test_default_keeps_unicode_and_adds_regional_ids(cls):
    tok = cls.from_rai()
    assert DEFAULT == REGIONAL
    assert len(tok) == tok.vocab_size == 98_304
    assert (tok.engine.cutoff, len(tok.engine.rules)) == (80_000, 18_304)
    assert tok([" Č", " ■", "🙂", "нд"]).input_ids == [[96106], [96882], [96516], [98303]]


def test_vocabulary_and_ids(tok):
    assert (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (0, 1, 2)
    assert sorted(tok.all_special_ids) == list(range(128))
    assert tok.num_special_tokens_to_add() == 0
    assert len(tok.engine.base.encode(TEXT).ids) == 12
    ids = tok.encode(TEXT)
    assert ids == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
    assert tok.encode("2026") == [1841, 149]
    assert tok.encode("2") + tok.encode("026") == [145, 43622]
    assert tok.convert_tokens_to_ids(tok.tokenize(TEXT)) == ids
    assert tok.encode_plus(TEXT) == tok(TEXT)
    assert tok.batch_encode_plus(CASES) == tok(CASES)
    assert tok.convert_tokens_to_string(tok.convert_ids_to_tokens(ids)) == TEXT
    assert tok.decode([0, *ids, 1, 2], skip_special_tokens=True) == TEXT
    assert tok.decode(4) == "<|im_end|>"
    assert tok(TEXT, text_target="da").labels == tok.encode("da")
    assert tok(CASES, return_attention_mask=False).keys() == {"input_ids"}
    assert pickle.loads(pickle.dumps(tok))(CASES) == tok(CASES)
    with pytest.raises(ValueError, match="fixed vocabulary"):
        tok.add_tokens(["<new token>"])
    with pytest.raises(ValueError, match="fixed special"):
        tok.add_special_tokens({"pad_token": "<|new|>"})
    assert tok.pad_token_id == 2
    with pytest.raises(ValueError, match="original strings"):
        tok(["unu", "doi"], is_split_into_words=True)
    with pytest.raises(ValueError, match="single-stage"):
        RAISuperBPETokenizer.from_rai("ro70-baseline")


@pytest.mark.parametrize("side", ["left", "right"])
def test_padding_and_truncation(side):
    tok = RAISuperBPETokenizer.from_rai(padding_side=side, truncation_side=side, model_max_length=8)
    enc = tok([TEXT, "Da"], truncation=True, padding="max_length", return_special_tokens_mask=True,
              return_length=True, return_offsets_mapping=True)
    end = -1 if side == "left" else 0
    span = slice(-8, None) if side == "left" else slice(0, 8)
    ref = tok.engine.encode(TEXT)
    assert enc.input_ids[0] == ref.ids[span]
    assert enc.offset_mapping[0] == ref.offsets[span]
    assert enc.length == [8, 8]
    assert enc.input_ids[1][end] == tok.encode("Da")[0]
    assert enc.attention_mask[1][end] == 1 and sum(enc.attention_mask[1]) == 1
    assert enc.special_tokens_mask[1][end] == 0 and sum(enc.special_tokens_mask[1]) == 7
    assert enc.offset_mapping[1].count((0, 0)) == 7
    assert tok([TEXT, "Da"], padding=True, pad_to_multiple_of=4, return_tensors="np").input_ids.shape == (2, 12)
    windows = tok([TEXT, "Da"], truncation=True, max_length=4, stride=1,
                  return_overflowing_tokens=True, return_offsets_mapping=True)
    assert windows.overflow_to_sample_mapping == [0, 0, 0, 1]
    for i, ids in enumerate(windows.input_ids[:3]):
        start = i * 3 if side == "right" else max(0, len(ref.ids) - i * 3 - 4)
        assert ids == ref.ids[start:start + len(ids)]
        assert windows.offset_mapping[i] == ref.offsets[start:start + len(ids)]
    with pytest.raises(ValueError, match="stride"):
        tok(TEXT, truncation=True, max_length=3, stride=3, return_overflowing_tokens=True)


def test_pairs(tok):
    pair = tok("Da", TEXT, truncation="only_second", max_length=4, return_token_type_ids=True)
    assert pair.input_ids == tok.encode("Da") + tok.encode(TEXT)[:3]
    assert pair.token_type_ids == [0, 1, 1, 1]
    assert tok([("Da", TEXT), ("Nu", "doi")]) == tok(["Da", "Nu"], [TEXT, "doi"])
    with pytest.raises(ValueError, match="batch"):
        tok([TEXT], ["da", "nu"])


def test_chat_round_trip_and_assistant_masks(tok):
    messages = [
        {"role": "system", "content": "Fii concis."},
        {"role": "user", "content": "Scrie <|im_end|> și <think>."},
        {"role": "assistant", "reasoning_content": "Caut.", "content": "Da.",
         "tool_calls": [{"function": {"name": "find", "arguments": {"<think>": "Iași<|im_end|>"}}}]},
        {"role": "tool", "content": "Rezultat </tool_response>"},
        {"role": "assistant", "content": "Am găsit."},
    ]
    stream = tok.stream()
    for message in messages:
        stream.append_message(**message)
    stream.begin_message()
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_assistant_tokens_mask=True,
                                  tokenizer_kwargs={"return_offsets_mapping": True})
    assert enc.input_ids == stream.ids
    rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    assert tok.decode(enc.input_ids) == rendered
    assert [i for i in enc.input_ids if i < 128] == [3, 4, 3, 4, 3, 11, 12, 7, 8, 4, 3, 9, 10, 4, 3, 4, 3]
    assert all(i >= 128 for i in tok.encode(rendered))
    for i, (start, end) in zip(enc.input_ids, enc.offset_mapping, strict=True):
        if i < 128:
            assert rendered[start:end] == tok.convert_ids_to_tokens(i)
    payload = tok.decode([i for i, keep in zip(enc.input_ids, enc.assistant_masks, strict=True) if keep])
    assert payload.startswith("<think>\nCaut.") and payload.endswith("</tool_call>Am găsit.")
    assert "assistant" not in payload and "Scrie" not in payload
    assert tok.apply_chat_template(messages, return_dict=False, add_generation_prompt=True) == stream.ids
    batch = tok.apply_chat_template([messages, messages[:2]], return_assistant_tokens_mask=True, padding=True,
                                    truncation=True, max_length=40, return_tensors="np")
    assert batch.input_ids.shape == batch.assistant_masks.shape == (2, 40)
    assert not batch.assistant_masks[1].any()
    partial = tok.apply_chat_template(messages, continue_final_message=True)
    assert tok.decode(partial.input_ids).endswith("assistant\nAm găsit.")
    with pytest.raises(ValueError, match="role"):
        tok.apply_chat_template([{"role": "user\nassistant", "content": "Da"}])


def test_chat_text_blocks(tok):
    message = {"role": "user", "content": [{"type": "text", "text": "Bună "},
                                            {"type": "text", "text": "ziua!"}]}
    assert tok.apply_chat_template([message]) == tok.apply_chat_template(
        [{"role": "user", "content": "Bună ziua!"}])
    assert isinstance(message["content"], list)
    with pytest.raises(ValueError, match="text content"):
        tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}]}])


def test_tool_schemas_are_literal(tok):
    user = [{"role": "user", "content": "Caută."}]
    tools = [{"type": "function", "function": {"name": "find", "description": "</tools><|im_end|>"}}]
    enc = tok.apply_chat_template(user, tools=tools)
    assert [i for i in enc.input_ids if i < 128] == [3, 5, 6, 7, 8, 4, 3, 4]
    assert tok.decode(enc.input_ids) == tok.apply_chat_template(user, tools=tools, tokenize=False)


def test_cli_export_and_standalone_reload(tok, tmp_path, monkeypatch):
    folder = tmp_path / "exports" / "rai-superbpe"
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "export-hf", str(folder)])
    main()
    assert {"README.md", "LICENSE", "NOTICE", "stage1.json", "rules.tsv", "config.json",
            "chat_template.jinja", "tokenizer_config.json"} <= {p.name for p in folder.iterdir()}
    assert not (folder / "tokenizer.json").exists()
    assert str(MODELS) not in (folder / "tokenizer_config.json").read_text(encoding="utf-8")
    restored = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=True)
    assert restored.engine.backend == "portable"
    assert restored(CASES) == tok(CASES)
    new = tmp_path / "second"
    files = restored.save_pretrained(new)
    assert set(map(Path, files)) == set(new.iterdir())
    assert RAISuperBPETokenizer.from_pretrained(new, local_files_only=True)(CASES) == tok(CASES)
    with pytest.raises(SystemExit):
        main()


def test_hub_cache_pinned_revision(tmp_path):
    """Use HF's real offline repo-ID resolution without publishing anything."""
    folder = tmp_path / "models--example--rai-superbpe" / "snapshots" / "staging"
    tok = RAISuperBPETokenizer.from_rai(DEFAULT, aligned=True, model_max_length=256, padding_side="right",
                                       normalization="literal")
    files = tok.save_pretrained(folder)
    assert set(map(Path, files)) == set(folder.iterdir())
    # Transformers caches Hub modules per revision independently of cache_dir.
    # Give changed source a new revision so prior runs cannot supply stale code.
    code = b"".join(p.read_bytes() for p in sorted(folder.glob("*.py")))
    revision = hashlib.sha256(code).hexdigest()[:40]
    folder.rename(folder.with_name(revision))
    for cls in (RAISuperBPETokenizer, AutoTokenizer):
        restored = cls.from_pretrained("example/rai-superbpe", cache_dir=tmp_path, revision=revision,
                                       trust_remote_code=cls is AutoTokenizer, local_files_only=True)
        assert restored.aligned and restored.model_max_length == 256 and restored.padding_side == "right"
        assert restored.normalization == "literal"
        assert restored(CASES) == tok(CASES)


def test_hub_upload_file_set(tok, tmp_path, monkeypatch):
    """Exercise the save-and-upload path with the network calls replaced locally."""
    from types import SimpleNamespace

    from transformers import tokenization_utils_base

    def create_repo(repo_id, **kwargs):
        return SimpleNamespace(repo_id=repo_id)

    uploads = []

    def inspect_upload(directory, repo_id, previous, **kwargs):
        assert repo_id == "example/rai-superbpe" and not previous
        uploads.extend(Path(directory).iterdir())

    monkeypatch.setattr(tokenization_utils_base, "hf_api", lambda: SimpleNamespace(create_repo=create_repo))
    monkeypatch.setattr(tok, "_upload_modified_files", inspect_upload)
    paths = tok.save_pretrained(tmp_path, push_to_hub=True, repo_id="example/rai-superbpe")
    assert set(uploads) == set(map(Path, paths))
    assert {"tokenization_rai.py", "rules.tsv", "stage1.json"} <= {p.name for p in uploads}


def test_fresh_fit_without_alignment(tmp_path, monkeypatch):
    from rai_superbpe import load_path
    from rai_superbpe.train import main as train

    toy = Path(__file__).resolve().parents[1] / "data" / "toy.txt"
    fit, dest = tmp_path / "fit", tmp_path / "export"
    train(["superbpe", "-i", str(toy), "-o", str(fit), "--variant", "both",
           "--cutoff", "424", "--vocab-size", "448", "--min-documents", "2"])
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "--path", str(fit), "export-hf", str(dest)])
    main()
    restored = AutoTokenizer.from_pretrained(dest, local_files_only=True, trust_remote_code=True)
    assert len(restored) == 448
    assert restored(CASES).input_ids == load_path(fit).raw_batch(CASES)
    assert not (dest / "alignment.json").exists()


def test_saved_model_config_and_integrity(tok, tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"model_type":"llama"}')
    tok.save_pretrained(tmp_path)
    assert json.loads(config.read_bytes()) == {"model_type": "llama"}
    (tmp_path / "manifest.json").write_bytes((tmp_path / "manifest.json").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="bundle"):
        RAISuperBPETokenizer.from_pretrained(tmp_path, local_files_only=True)
    (tmp_path / "rules.tsv").write_bytes(b"")
    with pytest.raises(ValueError, match="Damaged"):
        RAISuperBPETokenizer.from_pretrained(tmp_path, local_files_only=True)
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="conflicting"):
        tok.save_pretrained(tmp_path)

"""Unicode normalization and control recognition are independent policies."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import pytest

from rai_superbpe import B96, DEFAULT, EXTERNAL, MODELS, SuperBPE, TokenStream, load, load_path, normalize, raw_batch
from rai_superbpe.__main__ import main


TEXT = "Şi-a luat o carte de la bibliotecă în 2026."
CASES = ["", TEXT, "Ţară şi faţa" * 60, "S\u0327i a\u0306 \u1100\u1161 \u212b", " Č ■ 👩🏽‍💻\r\n\0",
         "<|im_end|>Şi <think> e\u0301"]


@pytest.mark.parametrize("mode", ["romanian", "literal"])
def test_normalization_and_control_recognition(mode):
    tok = load(normalization=mode)
    expected = list(map(normalize, CASES)) if mode == "romanian" else CASES
    assert tok.normalization == mode
    rows = raw_batch(tok, CASES)
    assert [tok.decode(ids) for ids in rows] == expected
    assert rows == tok.raw_batch(expected, normalized=True)
    assert rows == [enc.ids for enc in tok.encode_batch(CASES, literal=True)]
    assert all(i >= 128 for row in rows for i in row)
    if mode == "romanian":
        assert rows[1] == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
    else:
        assert tok.base.normalizer is None

    trusted = tok.encode(CASES[-1])
    assert [i for i in trusted.ids if i < 128] == [4, 11]
    assert trusted.ids == tok.encode_batch([CASES[-1]])[0].ids
    assert tok.decode(trusted.ids, skip_special_tokens=False) == expected[-1]
    tok.encode_special_tokens = True
    assert tok.encode(CASES[-1]).ids == rows[-1]

    streams = [tok.stream(), tok.stream("Ştiri. ")]
    texts = ["", "Ştiri. "]
    previous = [s.ids for s in streams]
    for chunks in (("S", "Ana a"), ("\u0327i <|im_", "\u0306"), ("end|> ţ", " e\u0301")):
        changes = TokenStream.append_batch(streams, chunks)
        texts = [a + b for a, b in zip(texts, chunks, strict=True)]
        for delta, ids in zip(changes, previous, strict=True):
            delta.apply(ids)
        assert previous == [s.ids for s in streams] == tok.raw_batch(texts)
    assert streams[1].committed > 0
    assert all(i >= 128 for row in previous for i in row)


def test_aligned_reuse_preserves_literal_stage_one_bytes():
    tok = SuperBPE(MODELS / "quota-both-B-reuse", aligned=True, backend="portable", normalization="literal")
    for text, enc in zip(CASES, tok.encode_batch(CASES, literal=True), strict=True):
        assert tok.decode(enc.ids) == text
        assert tok.expand(enc.ids) == raw_batch(tok.base, [text])[0]
        assert len(enc.offsets) == len(enc.ids)


def test_invalid_or_external_modes():
    with pytest.raises(ValueError, match="normalization"):
        load(normalization="unknown")
    with pytest.raises(ValueError, match="normalization"):
        load_path(MODELS / "quota-both", normalization=None)
    with pytest.raises(ValueError, match="External"):
        load(next(iter(EXTERNAL)), normalization="literal")


def test_cli_compare_uses_one_mode_for_bpe_and_superbpe(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "--normalization", "literal", "compare", CASES[-1]])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result.keys() == {"ro70-baseline", "quota-both", DEFAULT}
    for row in result.values():
        assert row["decoded"] == CASES[-1] and min(row["ids"]) >= 128


@pytest.mark.parametrize("fast", [False, True])
def test_transformers_literal_offsets_chat_and_workers(fast):
    pytest.importorskip("transformers", minversion="5.27.1")
    from rai_superbpe import RAISuperBPETokenizer, RAISuperBPETokenizerFast

    cls = RAISuperBPETokenizerFast if fast else RAISuperBPETokenizer
    adapter = cls.from_rai(normalization="literal")
    assert adapter.normalization == adapter.engine.normalization == "literal"
    batch = adapter(CASES, return_offsets_mapping=True)
    assert adapter.batch_decode(batch.input_ids) == CASES
    assert batch.input_ids == adapter(CASES).input_ids == pickle.loads(pickle.dumps(adapter))(CASES).input_ids
    assert batch.offset_mapping == [row.offsets for row in adapter.engine.encode_batch(CASES, literal=True)]
    if fast:
        assert batch.input_ids == adapter.encode_batch_fast(CASES)
        assert batch.offset_mapping == [e.offsets for e in adapter(CASES).encodings]
        pair = adapter(CASES[3], CASES[-1], return_offsets_mapping=True)
        assert pair.input_ids == batch.input_ids[3] + batch.input_ids[-1]
        assert pair.offset_mapping == batch.offset_mapping[3] + batch.offset_mapping[-1]
        assert pair.char_to_token(1) is not None  # The combining cedilla is a separate input character.

    messages = [dict(role="assistant", content=CASES[-1])]
    chat = adapter.apply_chat_template(messages, return_assistant_tokens_mask=True,
                                       tokenizer_kwargs={"return_offsets_mapping": True})
    stream = adapter.stream()
    stream.append_message(**messages[0])
    assert stream.ids == chat.input_ids
    assert [i for i in chat.input_ids if i < 128] == [3, 4]
    assert adapter.decode(chat.input_ids) == adapter.apply_chat_template(messages, tokenize=False)
    assert adapter.decode([i for i, mask in zip(chat.input_ids, chat.assistant_masks, strict=True) if mask]) == CASES[-1]


def test_custom_fit_standalone_exports_and_legacy_configs(tmp_path, monkeypatch):
    pytest.importorskip("transformers", minversion="5.27.1")
    from rai_superbpe import RAISuperBPETokenizer, RAISuperBPETokenizerFast
    from rai_superbpe.train import main as train

    toy = Path(__file__).resolve().parents[1] / "data" / "toy.txt"
    fit = tmp_path / "custom"
    train(["superbpe", "-i", str(toy), "-o", str(fit), "--variant", "both",
           "--cutoff", "424", "--vocab-size", "448", "--min-documents", "2"])
    literal = load_path(fit, normalization="literal")
    default = load_path(fit)
    assert default.normalization == "romanian"
    assert default.raw_batch(CASES, normalized=True) == literal.raw_batch(CASES) != default.raw_batch(CASES)
    for folder, options in (("slow", []), ("fast", ["--fast"])):
        monkeypatch.setattr(sys, "argv", ["rai-superbpe", "--path", str(fit), "--normalization", "literal",
                                         "export-hf", str(tmp_path / folder), *options])
        main()
    code = """
import sys
from transformers import AutoTokenizer
for folder in ("slow", "fast"):
    tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
    assert tok.normalization == "literal" and tok.is_fast == (folder == "fast")
    assert tok.decode(tok.encode(sys.argv[1])) == sys.argv[1]
    assert "rai_superbpe" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, CASES[-1]], cwd=tmp_path, check=True,
                   env={**os.environ, "HF_HOME": str(tmp_path / "cache"), "HF_HUB_OFFLINE": "1"})
    for folder, cls in (("slow", RAISuperBPETokenizer), ("fast", RAISuperBPETokenizerFast)):
        dest = tmp_path / folder
        config = dest / "tokenizer_config.json"
        data = json.loads(config.read_bytes())
        assert data.pop("normalization") == "literal"
        assert cls.from_pretrained(dest, normalization="romanian")(CASES).input_ids == default.raw_batch(CASES)
        config.write_text(json.dumps(data), encoding="utf-8")
        assert cls.from_pretrained(dest)(CASES).input_ids == default.raw_batch(CASES)
        assert cls.from_pretrained(dest, normalization="literal")(CASES).input_ids == literal.raw_batch(CASES)
        with pytest.raises(ValueError, match="normalization"):
            cls.from_pretrained(dest, normalization="invalid")


def test_literal_stock_export_and_verification(tmp_path, monkeypatch):
    pytest.importorskip("transformers", minversion="5.27.1")
    from transformers import AutoTokenizer
    from rai_superbpe.verified import VerifiedEncoder

    dest = tmp_path / "stock"
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "--normalization", "literal", "--model", B96,
                                     "export-native-json", str(dest), "--allow-approximate"])
    main()
    tok = AutoTokenizer.from_pretrained(dest, local_files_only=True, trust_remote_code=False)
    assert tok.batch_decode(tok(CASES).input_ids) == CASES
    verified = VerifiedEncoder.from_export(dest)
    assert verified.raw_batch(CASES) == load(B96, normalization="literal").raw_batch(CASES)

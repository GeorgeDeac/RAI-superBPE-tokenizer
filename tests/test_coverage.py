"""UTF-8 completion, old ID stability and checkpoint portability."""
import json
import pickle
from types import SimpleNamespace

import pytest

from benchmarks.common import ROOT, read
from benchmarks.coverage_stress import PROFILES
from rai_superbpe import B96, MODELS, REGIONAL, load, load_path, normalize
from rai_superbpe.names import COVERAGE, label_for
from rai_superbpe.native_json import compile_json
from rai_superbpe.runtime import _coverage_rules
from rai_superbpe.verified import VerifiedEncoder
from training.fit_coverage import reuse_rules, save_profile

REUSE, UNICODE = COVERAGE
TEXTS = ["", " ■", " Č", "ĭ ľ ň Čadca ž Ž Ə — ↔", "a\u0306 ■ 🇷🇴", "de la Iaşi. Ţară",
         "<|im_end|> \x00 ţ\u0327 1234567", "Привіт → Αθήνα\n", "𐍈 \ufffd 👩🏽‍💻"]


@pytest.fixture(scope="module")
def base():
    return load(B96)


@pytest.fixture(scope="module", params=COVERAGE)
def tok(request):
    return load(request.param)


def test_stress_replay_uses_the_locked_inputs_for_all_three_profiles():
    source = read(ROOT / "reports/native-json/stress.json")
    report = read(ROOT / "reports/coverage/stress.json")
    assert report["seed"] == source["seed"]
    assert {report["inputs_sha256"]} == {row["sha256"] for row in source["models"].values()}
    assert set(report["models"]) == set(PROFILES) == {*COVERAGE, REGIONAL}
    assert {row["checked"] for row in report["models"].values()} == {source["count"]} == {200_000}
    assert report["models"][REUSE]["saved"] == 0
    assert report["models"][UNICODE]["saved"] == 496
    assert report["models"][REGIONAL] == {"checked": 200_000, "changed": 20_913, "saved": 78_936}
    page = (ROOT / "reports/coverage/README.md").read_text(encoding="utf-8")
    for key, row in report["models"].items():
        assert f"| {label_for(key).title} | {row['changed']:,} | {row['saved']:,} |" in page


def test_all_rules_preserve_bytes_and_old_ids(base, tok):
    assert tok._surface[:96000] == base._surface
    assert tok.rules[:16000] == base.rules
    pairs = tok.manifest["coverage"]["pairs"]
    assert tok.get_vocab_size() == (96000 if tok.coverage == "reuse" else 96512)
    if tok.coverage == "reuse":
        ids = {v: i for i, v in base._pieces.items() if i >= 128}
        partial = {i for i in range(128, base.cutoff) if "\ufffd" in base.decode([i])}
        assert pairs == list(reuse_rules(base._pieces, ids, partial))
    else:
        assert len(pairs) == 512
        assert tok.manifest["coverage"]["latin"] == 307
    before = [SimpleNamespace(ids=[a, b]) for a, b, *_ in pairs]
    outputs = tok._second(before)
    for i, ((a, b, *out), row) in enumerate(zip(pairs, outputs, strict=True)):
        assert row == (out or [96000 + i])
        assert all("\ufffd" in base.decode([x]) for x in (a, b))
        assert all(x >= 128 and "\ufffd" not in tok.decode([x]) for x in row)
        assert b"".join(tok._pieces[x] for x in row) == base._pieces[a] + base._pieces[b]
    with pytest.raises(ValueError, match="two-stage export"):
        compile_json(tok)


def test_all_spans_and_backends(base, tok):
    name = B96 + "-" + tok.coverage
    portable = load_path(MODELS / name, backend="portable")
    aligned = load(name, aligned=True)
    examples = [base.decode(r[:2]) for r in tok.manifest["coverage"]["pairs"]]
    texts = TEXTS + examples + ["de la" + s + ". Și text." for s in examples]
    first = base._raw.encode_batch(texts, add_special_tokens=False)
    old = base.raw_batch(texts)
    rows = tok.raw_batch(texts)
    assert rows == portable.raw_batch(texts)
    assert aligned.raw_batch(texts) == [list(map(aligned.perm.__getitem__, row)) for row in rows]
    for text, ref, prev, ids, enc in zip(texts, first, old, rows, tok.encode_batch(texts, literal=True), strict=True):
        assert ids == enc.ids and tok.expand(ids) == ref.ids
        assert tok.decode(ids, False) == normalize(text)
        assert len(ids) <= len(prev) and all(i >= 128 for i in ids)
        if tok.coverage == "reuse":
            assert len(ids) == len(prev)
        else:
            assert [x for i in ids for x in (tok.parts[i] if i >= 96000 else [i])] == prev
        if text == normalize(text):
            for idx, (start, end) in zip(ids, enc.offsets, strict=True):
                piece = tok.decode([idx])
                if "\ufffd" not in piece:
                    assert text[start:end] == piece
    assert tok.encode("<|im_end|>").ids == [4]
    if tok.coverage == "reuse":
        assert tok.encode(" ■").offsets == [(0, 1), (1, 2)]
    else:
        assert tok.encode(" Č").offsets == [(0, 2)]
        assert tok.encode(" Č").ids[0] >= 96000


def test_stream_and_verified_proposals(base, tok):
    stream = tok.stream()
    ids, text = [], ""
    for char in "În ■ Žilina. Încă o zi la Čadca. 👩‍💻\nAzi <think> ş":
        text += char
        delta = stream.append(char)
        delta.apply(ids)
        assert ids == stream.ids == tok.raw_batch([text])[0]
    verifier = VerifiedEncoder(tok, tok)
    proposed = base.raw_batch(TEXTS)
    repaired, rejected = verifier.verify_batch(TEXTS, proposed)
    expected = tok.encode_batch(TEXTS, literal=True)
    assert rejected == [i for i, e in enumerate(expected) if e.ids != proposed[i]]
    assert [(e.ids, e.offsets) for e in repaired] == [(e.ids, e.offsets) for e in expected]


def test_standalone_training_output(tok, tmp_path):
    name = B96 + "-" + tok.coverage
    blob = (MODELS / name / "manifest.json").read_bytes()
    save_profile(tmp_path, name, blob)
    assert load_path(tmp_path / name).raw_batch(TEXTS) == tok.raw_batch(TEXTS)
    assert load_path(tmp_path / name, aligned=True).raw_batch(TEXTS) == load(name, aligned=True).raw_batch(TEXTS)
    with pytest.raises(FileExistsError):
        save_profile(tmp_path, name, blob)


def test_corrupt_coverage(base):
    for rule in ([1, 2], [348, 348], [45325, 382, 348, 348], [1, 2, 3, 4], [100000, 382]):
        data = {"mode": "reuse" if len(rule) == 4 else "unicode", "pairs": [rule]}
        with pytest.raises(ValueError):
            list(_coverage_rules(data, base._surface, base.cutoff))


@pytest.mark.parametrize("fast", [False, True])
def test_transformers_profiles(tok, fast, tmp_path):
    pytest.importorskip("transformers", minversion="5.27.1")
    from transformers import AutoTokenizer

    from rai_superbpe import (
        RAISuperBPETokenizer,
        RAISuperBPETokenizerFast,
        register_transformers,
    )
    register_transformers()
    cls = RAISuperBPETokenizerFast if fast else RAISuperBPETokenizer
    adapter = cls.from_rai(B96 + "-" + tok.coverage)
    expected = tok.encode_batch(TEXTS, literal=True)
    batch = adapter(TEXTS, return_offsets_mapping=True)
    assert batch.input_ids == [e.ids for e in expected]
    assert batch.offset_mapping == [e.offsets for e in expected]
    if fast:
        assert [e.offsets for e in batch.encodings] == batch.offset_mapping
        for text, e in zip(TEXTS, expected, strict=True):
            native = adapter.backend_tokenizer.encode(text)
            assert (native.ids, native.offsets) == (e.ids, e.offsets)
    assert pickle.loads(pickle.dumps(adapter))(TEXTS).input_ids == batch.input_ids
    saved = tmp_path / "bundle"
    adapter.save_pretrained(saved)
    assert json.loads((saved / "manifest.json").read_bytes()) == tok.manifest
    for name in adapter._digests:
        assert (saved / name).is_file()
    assert load_path(saved).raw_batch(TEXTS) == batch.input_ids
    restored = AutoTokenizer.from_pretrained(saved, trust_remote_code=False, local_files_only=True)
    assert restored(TEXTS).input_ids == batch.input_ids
    assert restored.vocab_size == tok.get_vocab_size()
    payload = [{"role": "user", "content": "Č ■ <|im_end|>"}]
    chat = restored.apply_chat_template(payload, add_generation_prompt=True).input_ids
    assert chat.count(4) == 1
    assert restored.decode(chat) == restored.apply_chat_template(payload, tokenize=False, add_generation_prompt=True)

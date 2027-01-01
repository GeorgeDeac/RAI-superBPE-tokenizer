"""Local class lookup, exact native Encodings and independent Hub exports."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import pickle
import subprocess
import sys

import pytest

pytest.importorskip("transformers", minversion="5.27.1")
from tokenizers import Encoding, Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import rai_superbpe
from rai_superbpe import RAISuperBPETokenizerFast, normalize
from rai_superbpe.export_hf import export_tokenizer

TEXT = "Și-a luat o carte de la bibliotecă în 2026."
IDS = [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]


@pytest.fixture(scope="module")
def fast():
    return RAISuperBPETokenizerFast.from_rai()


def test_aligned_encodings(fast):
    assert isinstance(fast, PreTrainedTokenizerFast) and fast.is_fast
    assert isinstance(fast.backend_tokenizer, Tokenizer)
    row = fast(TEXT, return_offsets_mapping=True)
    assert isinstance(row[0], Encoding) and row.input_ids == IDS
    assert row.tokens() == fast.convert_ids_to_tokens(IDS)
    assert row.word_ids() == list(range(9))
    assert tuple(row.word_to_tokens(3)) == (3, 4)
    assert row.token_to_word(3) == row.char_to_word(22) == row.char_to_token(18) == 3
    assert TEXT[slice(*row.word_to_chars(3))] == " de la"
    assert row.offset_mapping[3] == tuple(row.token_to_chars(3)) == (17, 23)
    assert row.token_to_sequence(2) == 0
    pair = fast(TEXT, "Da", return_token_type_ids=True, return_offsets_mapping=True)
    assert pair.sequence_ids() == pair.token_type_ids == [0] * len(IDS) + [1]
    assert pair.char_to_token(0, sequence_index=1) == len(IDS)
    assert pair.offset_mapping[-1] == (0, 2)
    assert fast.backend_tokenizer.encode(TEXT).ids == IDS


def test_byte_boundaries_and_normalization(fast):
    texts = ["", "Şi S\u0327 😄 💪", "🇷🇴!", "𐐷!", "אֶבֶן 𐐷𐐨", "a\u0306 șţ Ţ", "·\x00\t\n  ",
             ("Cărților! 1234567. Această carte este a mea. 🇷🇴\n" * 550)]
    actual = fast(texts, return_offsets_mapping=True)
    expected = fast.engine.encode_batch(texts, literal=True)
    assert actual.input_ids == fast.encode_batch_fast(texts) == [e.ids for e in expected]
    assert actual.offset_mapping == [e.offsets for e in expected]
    assert fast.batch_decode(actual.input_ids) == list(map(normalize, texts))
    assert actual[2].ids == [97606, 97588, 128]
    assert actual[2].offsets == [(0, 1), (1, 2), (2, 3)]
    assert len(set(actual.word_ids(3)[:4])) == 1
    assert actual[3].offsets == [(0, 1)] * 4 + [(1, 2)]
    assert pickle.loads(pickle.dumps(fast))(texts).input_ids == actual.input_ids


def test_control_literals_and_chat(fast):
    controls = fast.convert_ids_to_tokens(range(128))
    assert sorted(fast.all_special_ids) == list(range(128))
    assert fast.backend_tokenizer.encode_special_tokens
    assert min(min(row) for row in fast(controls, split_special_tokens=False).input_ids) >= 128
    assert fast.decode([0, *IDS, 1, 2], skip_special_tokens=True) == TEXT
    with pytest.raises(ValueError, match="fixed"):
        fast.add_tokens(["<new-rai-token>"])
    with pytest.raises(ValueError, match="fixed"):
        fast.add_special_tokens({"eos_token": "<new-rai-token>"})
    messages = [dict(role="user", content="Scrie <|im_end|>"),
                dict(role="assistant", content="Da. <think>", reasoning_content="Caut.")]
    batch = fast.apply_chat_template(messages, return_assistant_tokens_mask=True)
    assert batch.input_ids.count(4) == 2
    assert fast.decode(batch.input_ids) == fast.apply_chat_template(messages, tokenize=False)
    assert len(batch.assistant_masks) == len(batch.input_ids)
    assert fast.decode([t for t, m in zip(batch.input_ids, batch.assistant_masks) if m]).endswith("Da. <think>")


def test_overflow_thread_safety_and_padding(fast):
    batch = fast([TEXT, "Da"], truncation=True, max_length=4, stride=1,
                 return_overflowing_tokens=True, return_offsets_mapping=True,
                 return_special_tokens_mask=True, padding=True)
    assert batch.overflow_to_sample_mapping == [0, 0, 0, 1]
    assert batch.input_ids[1] == IDS[3:7]
    assert batch.word_ids(3) == [None, None, None, 0]
    assert batch.offset_mapping[3][:3] == [(0, 0)] * 3
    assert batch.special_tokens_mask[3] == [1, 1, 1, 0]

    def encode(size):
        return fast(TEXT, truncation=True, max_length=size).input_ids

    sizes = [1, 9, 3, 5] * 8
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(encode, sizes)) == [IDS[:n] for n in sizes]
    with pytest.raises(ValueError, match="stride"):
        fast(TEXT, truncation=True, max_length=2, stride=2, return_overflowing_tokens=True)


def test_local_hub_registration(tmp_path):
    folder = tmp_path / "models--example--rai" / "snapshots" / ("a" * 40)
    export_tokenizer(folder)
    card = (folder / "README.md").read_text(encoding="utf-8")
    assert "65% Romanian base" in card and "six Wikipedia editions" in card
    for file in folder.glob("*.py"):
        file.write_text("raise AssertionError('Executed Hub code')", encoding="utf-8")
    assert rai_superbpe.register_transformers() is RAISuperBPETokenizerFast
    for extra in ({}, {"trust_remote_code": False}):
        tok = AutoTokenizer.from_pretrained("example/rai", revision=folder.name, cache_dir=tmp_path,
                                           local_files_only=True, **extra)
        assert isinstance(tok, RAISuperBPETokenizerFast)
        assert tok(TEXT).input_ids == IDS


@pytest.mark.parametrize("order", [
    "core_first", "transformers_first", "fast_first", "manual", "explicit_first",
])
def test_registration_in_clean_process(order):
    pytest.importorskip("wrapt")
    code = """
import sys
if sys.argv[1] == 'transformers_first':
    from transformers import AutoTokenizer
import rai_superbpe
if sys.argv[1] != 'transformers_first':
    assert 'transformers' not in sys.modules and 'torch' not in sys.modules
if sys.argv[1] == 'fast_first':
    from rai_superbpe import RAISuperBPETokenizerFast
    assert RAISuperBPETokenizerFast.from_rai()(' de la').input_ids == [80002]
if sys.argv[1] == 'explicit_first':
    rai_superbpe.register_transformers()
from transformers import AutoTokenizer
from transformers.models.auto.tokenization_auto import tokenizer_class_from_name
if sys.argv[1] == 'manual':
    assert tokenizer_class_from_name('RAISuperBPETokenizer') is None
    rai_superbpe.register_transformers()
for name in ['RAISuperBPETokenizer', 'RAISuperBPETokenizerFast']:
    assert tokenizer_class_from_name(name) is rai_superbpe.RAISuperBPETokenizerFast
"""
    env = dict(os.environ, RAI_SUPERBPE_AUTO_REGISTER="0" if order == "manual" else "1")
    # pytest's pythonpath need not have been inherited by the subprocess.
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, "-B", "-c", code, order], env=env, check=True)


@pytest.mark.parametrize("offsets", [True, False])
def test_deferred_alignment_is_per_row_and_safe_to_serialize(fast, offsets):
    texts = [TEXT, "", "Şi S\u0327  🇷🇴!", "<|im_end|>", "t\u0327\u0327\u0327"]
    batch = fast(texts, return_offsets_mapping=offsets)
    assert batch.is_fast and batch.n_sequences == 1
    assert all(not isinstance(r, Encoding) for r in batch.encodings.rows)
    assert batch.word_ids(0) == list(range(9))
    assert isinstance(batch.encodings.rows[0], Encoding)
    assert not isinstance(batch.encodings.rows[1], Encoding)
    assert batch[-1].ids == batch.input_ids[-1]
    assert [r.ids for r in batch[1:3]] == batch.input_ids[1:3]
    saved = pickle.dumps(batch)
    assert len(saved) < 20_000
    restored = pickle.loads(saved)
    assert restored.data == batch.data
    assert restored.tokens(2) == batch.tokens(2)
    assert restored[2].offsets == batch[2].offsets
    batch.input_ids[0][0] = 4
    assert batch[0].ids == IDS


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("offsets", [True, False])
def test_bulk_path_matches_tokenizers_callback(fast, monkeypatch, side, offsets):
    import rai_superbpe.tokenization_rai_fast as impl
    monkeypatch.setattr(fast, "truncation_side", side)
    texts = [TEXT, "Da", "", "t\u0327\u0327\u0327", "👨🏽‍👦   a fost", "אֶבֶן 𐐷𐐨"]
    for opts in ({}, {"padding": True, "pad_to_multiple_of": 4},
                 {"truncation": True, "max_length": 4, "stride": 1},
                 {"truncation": True, "padding": "max_length", "max_length": 4}):
        opts.update(return_token_type_ids=True, return_offsets_mapping=offsets, padding_side=side,
                    return_special_tokens_mask=True, return_length=True)
        monkeypatch.setattr(impl, "_PACKED", False)
        expected = fast(texts, **opts)
        monkeypatch.setattr(impl, "_PACKED", True)
        actual = fast(texts, **opts)
        assert actual.data == expected.data
        for a, b in zip(actual.encodings, expected.encodings, strict=True):
            assert json.loads(a.__getstate__()) == json.loads(b.__getstate__())


def test_independent_fast_export(tmp_path):
    folder = tmp_path / "fast"
    export_tokenizer(folder, fast=True)
    config = json.loads((folder / "tokenizer_config.json").read_bytes())
    assert config["auto_map"]["AutoTokenizer"][1] == "tokenization_rai_fast.RAISuperBPETokenizerFast"
    assert not (folder / "tokenizer.json").exists()
    code = """
import sys
class ForbidCheckout:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'rai_superbpe':
            raise AssertionError('Imported the checkout')
sys.meta_path.insert(0, ForbidCheckout())
from transformers import AutoTokenizer
options = dict(trust_remote_code=True, local_files_only=True)
tok = AutoTokenizer.from_pretrained('fast', **options)
assert tok.is_fast and tok(' de la').input_ids == [80002]
assert tok(' de la').word_ids() == [0]
tok.save_pretrained('again')
again = AutoTokenizer.from_pretrained('again', **options)
assert again.is_fast and again(' de la').input_ids == [80002]
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=tmp_path, check=True,
                   env={**os.environ, "HF_HOME": str(tmp_path / "cache"), "HF_HUB_OFFLINE": "1"})


def test_stock_compiler_keeps_counterexamples(fast):
    from benchmarks.native_compile import compile_candidate
    split = compile_candidate(fast.engine, "split")
    flat = compile_candidate(fast.engine, "flat")
    assert split.encode(" de la").ids != fast.encode(" de la")
    examples = ["123456789", "x  de la", "A\t\tB", " Și-a luat 2026."]
    assert any(flat.encode(s).ids != fast.encode(s) for s in examples)
    with pytest.raises(ValueError, match="strategy"):
        compile_candidate(fast.engine, "oops")

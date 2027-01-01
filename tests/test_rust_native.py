"""Contract tests for the pinned Hugging Face Tokenizers extension."""

import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers

from rai_superbpe import B96, DEFAULT, load, normalize
from rai_superbpe.names import COVERAGE
from rai_superbpe.rust_native import export_rust, require_backend, rust_tokenizer

native = pytest.mark.skipif(not hasattr(models, "SuperBPE"), reason="Requires native SuperBPE wheel")
TEXT = "Și-a luat o carte de la bibliotecă în 2026."
IDS = [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]


def test_stock_build_has_actionable_error(monkeypatch, tmp_path):
    monkeypatch.delattr(tokenizers.models, "SuperBPE", raising=False)
    with pytest.raises(ImportError, match="docs/rust-native"):
        require_backend()
    with pytest.raises(ImportError, match="SuperBPE build"):
        export_rust(tmp_path / "missing")
    with pytest.raises(ImportError, match="SuperBPE build"):
        load(backend="rust")
    assert not (tmp_path / "missing").exists()


@native
def test_binding_and_pickle(tmp_path):
    base = models.BPE({"a": 0, "b": 1}, [])
    model = models.SuperBPE(base, [(0, 1), (2, 0)])
    raw = Tokenizer(model)
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    assert [t.id for t in model.tokenize("aba")] == [3]
    assert isinstance(raw.model, models.SuperBPE)
    assert raw.encode("a b a").ids == [3]
    assert raw.encode(["a", "b"], is_pretokenized=True).ids == [0, 1]
    assert raw.encode("a", "b").ids == [0, 1]
    assert pickle.loads(pickle.dumps(raw)).encode("a b").ids == [2]
    restored = pickle.loads(pickle.dumps(model))
    assert Tokenizer(restored).encode("aba").ids == [3]
    assert model.save(str(tmp_path))
    assert json.loads((tmp_path / "superbpe.json").read_bytes())["pairs"] == [[0, 1], [2, 0]]
    assert Tokenizer(base).encode("aba").ids == [0, 1, 0]


@native
def test_invalid_input_and_unknown_model():
    base = models.BPE({"<c>": 0, "a": 1, "b": 2}, [])
    for pairs in ([(1, 3)], [(0, 1)], [(1, 2)] * 2, [(1, 1), (1, 3), (3, 1)]):
        with pytest.raises(ValueError):
            models.SuperBPE(base, pairs, reserved=1)
    with pytest.raises(TypeError, match="BPE base"):
        models.SuperBPE(models.WordLevel({"a": 0}), [])
    with pytest.raises(ValueError, match="permutation"):
        models.SuperBPE(base, [], id_map=[1, 0, 2], reserved=1)
    with pytest.raises(TypeError, match="two-stage"):
        rust_tokenizer(load("ro70-baseline"))
    with pytest.raises(ValueError, match="expansion"):
        models.SuperBPE(base, [(1, 1)] + [(i, i) for i in range(3, 25)])


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    pytest.importorskip("transformers", minversion="5.27.1")
    dest = tmp_path_factory.mktemp("rust") / "export"
    export_rust(dest)
    return dest


@native
def test_json_alone_and_special_tokens(folder):
    raw = Tokenizer.from_file(str(folder / "tokenizer.json"))
    assert raw.encode_special_tokens
    assert raw.encode(TEXT).ids == IDS
    assert raw.get_vocab_size() == 96_512
    assert raw.encode(" Č").ids == [96106]
    assert raw.encode(" Č").offsets == [(0, 2)]
    meta = json.loads((folder / "rust_native.json").read_bytes())
    assert meta["model"] == DEFAULT and meta["coverage"] == "unicode" and not meta["aligned"]
    assert meta["normalization"] == "romanian" and raw.normalizer is not None
    assert raw.encode("    def").ids == [80023]
    assert raw.encode(" de la").ids == [80002]
    assert raw.encode("\n\t\tiffoo").ids == [326, 86110, 8052]
    controls = [raw.id_to_token(i) for i in range(128)]
    for i, row in enumerate(raw.encode_batch(controls)):
        assert all(t >= 128 for t in row.ids)
        assert raw.decode(row.ids) == controls[i]
        assert raw.decode([i]) == ""
        assert raw.decode([i], skip_special_tokens=False) == controls[i]
    raw.encode_special_tokens = False
    assert [row.ids for row in raw.encode_batch(controls)] == [[i] for i in range(128)]
    assert Tokenizer.from_str(raw.to_str()).encode_special_tokens
    assert raw.add_tokens(["<new_piece>"]) == 1
    assert raw.encode("<new_piece>").ids == [raw.get_vocab_size() - 1]


@native
def test_literal_cli_export_and_reload(tmp_path, monkeypatch):
    pytest.importorskip("transformers", minversion="5.27.1")
    from transformers import AutoTokenizer

    from rai_superbpe import RAISuperBPETokenizerFast
    from rai_superbpe.__main__ import main
    from rai_superbpe.native_json import native_chat_ids

    dest = tmp_path / "literal"
    args = ["rai-superbpe", "--aligned", "--normalization", "literal", "export-rust", str(dest)]
    monkeypatch.setattr(sys, "argv", args)
    main()
    meta = json.loads((dest / "rust_native.json").read_bytes())
    assert meta["normalization"] == "literal" and meta["aligned"]
    raw = Tokenizer.from_file(str(dest / "tokenizer.json"))
    assert raw.normalizer is None and raw.encode_special_tokens
    hf = AutoTokenizer.from_pretrained(dest, local_files_only=True, trust_remote_code=False)
    ref = RAISuperBPETokenizerFast.from_rai(aligned=True, runtime_backend="portable", normalization="literal")
    text = "Şi a\u0306 <|im_end|> Ţară"
    gold = ref(text, return_offsets_mapping=True)
    row = raw.encode(text)
    assert (row.ids, row.offsets) == (gold.input_ids, gold.offset_mapping)
    assert hf(text, return_offsets_mapping=True).data == gold.data
    assert all(i >= 128 for i in row.ids)
    assert hf.decode(row.ids) == raw.decode(row.ids) == text
    messages = [{"role": "user", "content": text}]
    assert native_chat_ids(hf, messages) == ref.apply_chat_template(messages, return_dict=False)


@native
def test_hf_reload_alignment_padding_and_truncation(folder, tmp_path):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    assert not list(folder.glob("*.py"))
    assert "auto_map" not in json.loads((folder / "tokenizer_config.json").read_bytes())
    tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
    assert isinstance(tok, PreTrainedTokenizerFast) and tok.is_fast
    row = tok(TEXT, return_offsets_mapping=True)
    assert row.input_ids == IDS and row.word_ids() == list(range(len(IDS)))
    assert row.offset_mapping[3] == (17, 23)
    assert row.char_to_token(18) == 3
    assert row.tokens() == tok.convert_ids_to_tokens(IDS)
    pair = tok(TEXT, "Da", return_token_type_ids=True, return_offsets_mapping=True)
    assert pair.sequence_ids() == pair.token_type_ids == [0] * len(IDS) + [1]
    assert pair.offset_mapping[-1] == (0, 2)
    batch = tok([TEXT, " de la"], padding=True, truncation=True, max_length=4, return_tensors="np")
    assert batch.input_ids.tolist() == [IDS[:4], [2, 2, 2, 80002]]
    assert batch.attention_mask.tolist() == [[1] * 4, [0, 0, 0, 1]]
    overflow = tok(TEXT, truncation=True, max_length=4, stride=1, return_overflowing_tokens=True)
    assert overflow.input_ids == [IDS[:4], IDS[3:7], IDS[6:]]
    tok.save_pretrained(tmp_path)
    again = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False, local_files_only=True)
    assert again.encode(TEXT) == IDS
    assert all(t >= 128 for t in again.encode("<|im_end|>"))
    with pytest.raises(FileExistsError):
        export_rust(folder)


@native
def test_batch_offsets_stream_decode_and_concurrency(folder):
    from tokenizers.decoders import DecodeStream

    raw = Tokenizer.from_file(str(folder / "tokenizer.json"))
    gold = load(backend="portable")
    strings = ["", "Şi eu Ţi-am zis.", "a\u0306 s\u0326", TEXT, "👩‍💻\t京", "<think>", " de la" * 250]
    expected = gold.encode_batch(strings, literal=True)
    actual = raw.encode_batch(strings)
    assert [r.ids for r in raw.encode_batch_fast(strings)] == [r.ids for r in expected]
    for ref, row, text in zip(expected, actual, strings, strict=True):
        assert (ref.ids, ref.offsets) == (row.ids, row.offsets)
        stream = DecodeStream()
        assert "".join(stream.step(raw, i) or "" for i in row.ids) == normalize(text)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda s: raw.encode(s).ids, strings * 8)) == [r.ids for r in expected] * 8


@native
def test_trusted_chat_delimiters(folder):
    from transformers import AutoTokenizer

    from rai_superbpe import RAISuperBPETokenizerFast
    from rai_superbpe.native_json import native_chat_ids

    hf = AutoTokenizer.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
    reference = RAISuperBPETokenizerFast.from_rai()
    messages = [
        {"role": "user", "content": "Scrie <|im_end|> și <think>."},
        {
            "role": "assistant",
            "reasoning_content": "Caut.",
            "content": "",
            "tool_calls": [{"name": "meteo", "arguments": {"q": "<tool_call>"}}],
        },
        {"role": "tool", "content": "Iași"},
    ]
    expected = reference.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True
    )
    assert native_chat_ids(hf, messages, add_generation_prompt=True) == expected


@native
@pytest.mark.parametrize("name", [B96, *COVERAGE])
@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("normalization", ["romanian", "literal"])
def test_native_runtime_rules_spans_and_stream(name, aligned, normalization):
    from tokenizers.decoders import DecodeStream

    engine = load(name, aligned=aligned, backend="rust", normalization=normalization)
    gold = load(name, aligned=aligned, backend="portable", normalization=normalization)
    assert engine.backend == "rust" and not hasattr(engine, "tail")
    assert engine.encode("<|im_end|>").ids == [4]
    engine.encode_special_tokens = True
    assert engine.encode("<|im_end|>").ids == gold.raw_batch(["<|im_end|>"])[0]
    engine.encode_special_tokens = False
    pairs = gold.manifest.get("coverage", {}).get("pairs", [])
    raw = engine._rust
    model = raw.model
    for i, (a, b, *out) in enumerate(pairs):
        assert model.merge_ids([a, b]) == [gold.perm[idx] for idx in (out or [96000 + i])]
    mixed = "Şi a\u0306<|im_end|>Ţară"
    trusted = engine.encode_batch([mixed])[0]
    assert trusted.ids == engine.encode(mixed).ids == gold.encode(mixed).ids
    assert trusted.offsets == gold.encode(mixed).offsets
    assert trusted.ids.count(4) == 1
    texts = ["", " Č", " ■", "Şi eu Ţi-am zis.", "a\u0306 ■ 🇷🇴", mixed, TEXT]
    texts.extend(gold.decode([gold.perm[a], gold.perm[b]]) for a, b, *_ in pairs)
    refs = gold.encode_batch(texts, literal=True)
    actual = engine.encode_batch(texts, literal=True)
    ids = [row.ids for row in refs]
    decoded = texts if normalization == "literal" else list(map(normalize, texts))
    assert engine.raw_batch(texts) == engine.raw_batch(decoded, normalized=True) == ids
    assert all(i >= 128 for row in ids for i in row)
    assert engine.get_vocab() == raw.get_vocab() == gold.get_vocab()
    for text, ref, row in zip(decoded, refs, actual, strict=True):
        assert (ref.ids, ref.offsets) == (row.ids, row.offsets)
        assert engine.expand(row.ids) == ref._base.ids
        stream = DecodeStream()
        assert "".join(stream.step(raw, i) or "" for i in row.ids) == text
    state = engine.stream()
    text, current = "", []
    for char in "În ■ Žilina. Încă o zi la Čadca. 👩‍💻\nAzi <think> ş a\u0306":
        text += char
        delta = state.append(char)
        keep, tail = state.cache_update(delta, len(current))
        delta.apply(current)
        assert current == state.ids == gold.raw_batch([text])[0]
        assert current[keep:] == tail
    state.control("<|im_end|>")
    assert state.ids[-1] == 4


@native
@pytest.mark.parametrize("name", COVERAGE)
@pytest.mark.parametrize("normalization", ["romanian", "literal"])
def test_rust_fast_adapter_alignment_and_state(name, normalization):
    pytest.importorskip("transformers", minversion="5.27.1")
    from rai_superbpe import RAISuperBPETokenizerFast as Fast

    adapter = Fast.from_rai(name, runtime_backend="rust", aligned=True, normalization=normalization)
    reference = Fast.from_rai(name, runtime_backend="portable", aligned=True, normalization=normalization)
    assert isinstance(adapter.backend_tokenizer.model, models.SuperBPE)
    texts = [" de la ■", " Čadca ■. Și eu.", "a\u0306 <|im_end|>"]
    actual = adapter(texts, return_offsets_mapping=True, padding=True)
    expected = reference(texts, return_offsets_mapping=True, padding=True)
    assert actual.data == expected.data
    for i in range(len(texts)):
        assert actual.word_ids(i) == expected.word_ids(i)
        assert actual.tokens(i) == expected.tokens(i)
    adapter(texts, truncation=True, max_length=2)
    assert adapter.engine.raw_batch(texts) == reference.engine.raw_batch(texts)
    chat = [{"role": "user", "content": "Şi a\u0306 Č ■ <|im_end|>"}]
    assert adapter.apply_chat_template(chat).input_ids == reference.apply_chat_template(chat).input_ids
    restored = pickle.loads(pickle.dumps(adapter))
    assert restored.normalization == restored.engine.normalization == normalization
    assert isinstance(restored.backend_tokenizer.model, models.SuperBPE)
    assert restored(texts).input_ids == reference(texts).input_ids

"""Opt-in boundary repair preserves bytes, sequence lengths and the frozen model."""

import hashlib
import json
import pickle
import shutil
import sys
from types import SimpleNamespace

import pytest

from benchmarks import repair
from rai_superbpe import (
    B96,
    DEFAULT,
    MODELS,
    UNICODE,
    TokenStream,
    load,
    load_path,
    normalize,
    raw_batch,
    resolve_repair_boundaries,
)
from rai_superbpe.__main__ import main
from rai_superbpe.export_hf import export_tokenizer
from rai_superbpe.names import COVERAGE
from rai_superbpe.native_json import compile_json
from rai_superbpe.runtime import RankedPairs, _complete
from rai_superbpe.verified import VerifiedEncoder
from training.fit_coverage import reuse_rules

TEXTS = ["", " ⁄", " 🌈\n", "🚀}{", " ⁄ ⁄. Azi 🌈\nAzi", "\x00'� � ��", "Şi S\u0327 ă a\u0306 ⁄",
         "A<|im_end|> ⁄<think>🚀}{", "ˆ東京 𐍈 🇷🇴 👩🏽‍💻", "a\u0306 ⁄", " de la ⁄ un om"]


@pytest.fixture(scope="module")
def base():
    return load()


@pytest.fixture(scope="module")
def repaired():
    return load(DEFAULT, repair_boundaries=True)


def rules(tok):
    ids = {piece: i for i, piece in tok._pieces.items() if i >= 128}
    partial = [i for piece, i in ids.items() if not _complete(piece)]
    return list(reuse_rules(tok._pieces, ids, partial))


def check_spans(tok, text, enc):
    """Independent byte-to-character map, including a scalar split across several IDs."""
    by_byte = [i for i, char in enumerate(text) for _ in char.encode()]
    pos = 0
    for idx, span in zip(enc.ids, enc.offsets, strict=True):
        end = pos + len(tok._pieces[idx])
        assert span == (by_byte[pos], by_byte[end - 1] + 1)
        pos = end
    assert pos == len(by_byte)


def test_all_rules_use_the_full_frozen_vocabulary(base, repaired):
    assert not base.repair_boundaries and not base._repairs
    assert base.manifest == repaired.manifest
    assert base.rules == repaired.rules and base.get_vocab() == repaired.get_vocab()
    assert base.encode(" ⁄").ids == [96626, 354]
    assert repaired.encode(" ⁄").ids == [348, 96324]
    assert repaired.encode(" 🌈\n").ids == [97118, 326]
    assert repaired.encode(" 🌈\n").offsets == [(0, 2), (2, 3)]
    expected = rules(base)
    assert len(expected) == sum(map(len, repaired._repairs.values())) == 550
    assert any(a >= base.cutoff for a, *_ in expected)
    assert any(base._widths[x] == 3 for _, _, x, y in expected)
    for a, b, x, y in expected:
        p = base._pieces
        assert not _complete(p[a]) and not _complete(p[b])
        assert min(a, b, x, y) >= 128 and _complete(p[x]) and _complete(p[y])
        assert p[a] + p[b] == p[x] + p[y]
        assert repaired._repair([a, b, a, b]) == [x, y, x, y]
        assert repaired._repair([a, 4, b]) == [a, 4, b]
        assert repaired._repair([x, y]) == [x, y]
    # The replacement character is valid UTF-8. Historical reuse_rules also
    # excludes a possible repartition of an apostrophe + U+FFFD.
    assert _complete(base._pieces[19104])
    assert repaired._repair([58637, 15293]) == [58637, 15293]
    assert repaired.decode([58637, 15293]) == "'�"
    assert repaired.raw_batch(["�", "��", " �"]) == base.raw_batch(["�", "��", " �"])


@pytest.mark.parametrize("normalization", ["literal", "romanian"])
def test_layouts_backends_and_offsets(base, normalization):
    examples = [base.decode(pair[:2]) for pair in rules(base)]
    texts = TEXTS + examples + [f"Iași de la{t}. Aici" for t in examples]
    portable = load_path(MODELS / DEFAULT, backend="portable", normalization=normalization, repair_boundaries=True)
    aligned = load(aligned=True, normalization=normalization, repair_boundaries=True)
    assert aligned.backend == ("cython" if RankedPairs else "portable")
    rows = raw_batch(portable, texts)
    assert rows == portable.raw_batch(texts, normalized=normalization == "literal")
    mapped = [[aligned.perm[i] for i in row] for row in rows]
    assert aligned.raw_batch(texts) == mapped
    assert aligned.encode_batch([]) == portable.raw_batch([]) == []
    for tok, expected in ((portable, rows), (aligned, mapped)):
        encoded = tok.encode_batch(texts, literal=True)
        for text, ids, enc in zip(texts, expected, encoded, strict=True):
            target = normalize(text) if normalization == "romanian" else text
            assert ids == enc.ids and all(i >= 128 for i in ids)
            assert tok.decode(ids, False) == target
            assert b"".join(map(tok._pieces.__getitem__, ids)) == target.encode()
            assert tok.expand(iter(ids)) == enc._base.ids
            if target == text:
                check_spans(tok, text, enc)
            else:
                assert len(enc.offsets) == len(ids)
        tok.encode_special_tokens = True
        for text, enc in zip(texts, encoded, strict=True):
            single = tok.encode(text)
            assert (single.ids, single.offsets) == (enc.ids, enc.offsets)
        tok.encode_special_tokens = False
        chat = tok.encode(" ⁄<|im_end|> 🌈\n")
        assert chat.ids[2] == 4 and chat.offsets[2] == (2, 12)
        assert tok.expand(chat.ids) == chat._base.ids
        assert tok.decode(chat.ids, False) == " ⁄<|im_end|> 🌈\n"
        assert tok.decode(chat.ids) == " ⁄ 🌈\n"
        assert tok.encode("a\u0306 ⁄").offsets[-2:] == [(2, 3), (3, 4)]
        with pytest.raises(ValueError, match="Invalid ID"):
            tok.expand([*chat.ids, -1])
    if normalization == "romanian":
        original = base.raw_batch(texts)
        assert rows == [portable._repair(row.copy()) for row in original]
        assert rows == portable.raw_batch(list(map(normalize, texts)), normalized=True)
        assert list(map(len, original)) == list(map(len, rows))


def test_stream_control_prefixes_and_cache(repaired):
    streams = [repaired.stream(), repaired.stream()]
    texts, cache = ["", ""], [[], []]
    edits = [("Text. A ", "🌈"), ("⁄", "\n"), (" ⁄. A", "Azi "), ("<|im_end|>", "⁄"), ("", " 🌈\n")]
    for chunks in edits:
        deltas = TokenStream.append_batch(streams, chunks)
        for i, (state, delta, chunk) in enumerate(zip(streams, deltas, chunks, strict=True)):
            texts[i] += chunk
            old = cache[i]
            for cached in (len(old), max(len(old) - 1, 0), 0):
                keep, suffix = state.cache_update(delta, cached)
                assert old[:keep] + suffix == state.ids
                live = old[:cached]
                fake = SimpleNamespace(get_seq_length=live.__len__, crop=lambda n, ids=live: ids.__delitem__(slice(n, None)))
                remaining = state.update_cache(delta, fake)
                assert live == old[:keep] and live + remaining == state.ids
            delta.apply(old)
            assert old == state.ids == repaired.raw_batch([texts[i]])[0]
    state = streams[0]
    before = state.ids
    state.control("<|im_end|>")
    state.append(" ⁄")
    assert state.ids == before + [4, 348, 96324]


def test_proposals_and_legacy_gates(repaired, base):
    with pytest.raises(ValueError, match="two-stage export"):
        compile_json(repaired)
    verifier = VerifiedEncoder(repaired, base)
    proposed = base.raw_batch(TEXTS)
    expected = repaired.encode_batch(TEXTS, literal=True)
    encodings, rejected = verifier.verify_batch(TEXTS, proposed)
    assert rejected == [i for i, row in enumerate(expected) if proposed[i] != row.ids]
    assert 1 in rejected and not verifier.accepts(expected[1]._base.ids, proposed[1])
    assert [(e.ids, e.offsets) for e in encodings] == [(e.ids, e.offsets) for e in expected]
    assert verifier.verify_batch(TEXTS, proposed, offsets=False) == ([r.ids for r in expected], rejected)
    for model in (B96, UNICODE, COVERAGE[0], "quota-both"):
        with pytest.raises(ValueError, match="Boundary repair"):
            load(model, repair_boundaries=True)
    with pytest.raises(TypeError, match="boolean"):
        load(repair_boundaries="false")
    assert load(COVERAGE[0]).encode(" ■").offsets == [(0, 1), (1, 2)]


def test_rederive_for_refit_and_reject_changed_prefix(base, tmp_path):
    folder = tmp_path / "variant"
    shutil.copytree(MODELS / DEFAULT, folder)
    path = folder / "rules.tsv"
    data = path.read_bytes().splitlines(keepends=True)
    manifest = base.manifest.copy()

    def swap(a, b):
        i, j = a - base.cutoff, b - base.cutoff
        data[i], data[j] = data[j], data[i]
        path.write_bytes(b"".join(data))
        manifest["rules_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    used = {idx for pair in base.rules for idx in pair}
    x = next(i for r in rules(base) for i in r[2:] if 97792 <= i < 98303 and i not in used)
    swap(x, 98303)
    trial = load_path(folder, repair_boundaries=True)
    assert trial._pieces[98303] == base._pieces[x]
    assert any(98303 in pair for pair in trial._reused)
    assert sorted([a, b, *out] for a, table in trial._repairs.items() for b, out in table.items()) == rules(trial)
    swap(96510, 96511)
    with pytest.raises(ValueError, match="prefix"):
        load_path(folder, repair_boundaries=True)


def test_local_repair_setting_and_strict_overrides(tmp_path):
    folder = shutil.copytree(MODELS / DEFAULT, tmp_path / "custom")
    config = folder / "tokenizer_config.json"
    assert resolve_repair_boundaries(folder) is False
    assert load_path(folder).encode(" ⁄").ids == [96626, 354]
    for saved in (True, False):
        config.write_text(json.dumps({"repair_boundaries": saved}))
        assert resolve_repair_boundaries(str(folder)) is saved
        assert load_path(folder).repair_boundaries is saved
        assert load_path(folder, repair_boundaries=not saved).repair_boundaries is not saved
    for invalid in ("false", "true", 0, 1, None, [], {}):
        config.write_text(json.dumps({"repair_boundaries": invalid}))
        with pytest.raises(TypeError, match="repair_boundaries"):
            load_path(folder)
        assert resolve_repair_boundaries(folder, False) is False
        assert resolve_repair_boundaries(folder, True) is True
    with pytest.raises(TypeError, match="repair_boundaries"):
        resolve_repair_boundaries(folder, 0)
    config.write_text("[]")
    with pytest.raises(ValueError, match="tokenizer_config.json"):
        load_path(folder)


def test_repair_cli(tmp_path, monkeypatch, capsys):
    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["rai-superbpe", *args])
        main()
        return json.loads(capsys.readouterr().out)

    assert cli("--repair-boundaries", "encode", " ⁄") == [348, 96324]
    results = cli("compare", " ⁄", "--repair-boundaries")
    assert results[DEFAULT]["ids"] == [348, 96324]
    assert results["quota-both"]["decoded"] == " ⁄"
    folder = shutil.copytree(MODELS / DEFAULT, tmp_path / "custom")
    (folder / "tokenizer_config.json").write_text('{"repair_boundaries":true}')
    assert cli("--path", str(folder), "encode", " ⁄") == [348, 96324]
    assert cli("--path", str(folder), "encode", " ⁄", "--no-repair-boundaries") == [96626, 354]
    for args in (["--model", B96, "encode", " ⁄"], ["--model", "quota-both", "compare", " ⁄"],
                 ["export-native-json", str(tmp_path / "bad"), "--allow-approximate"]):
        with pytest.raises(SystemExit) as exc:
            cli("--repair-boundaries", *args)
        assert exc.value.code == 2 and "Boundary repair" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("fast", [False, True])
def test_transformers_roundtrip(repaired, fast, tmp_path):
    pytest.importorskip("transformers", minversion="5.27.1")
    from transformers import AutoTokenizer

    from rai_superbpe import (
        RAISuperBPETokenizer,
        RAISuperBPETokenizerFast,
        register_transformers,
    )

    register_transformers()
    cls = RAISuperBPETokenizerFast if fast else RAISuperBPETokenizer
    adapter = cls.from_rai(repair_boundaries=True)
    texts = TEXTS + [repaired.decode(r[:2]) for r in rules(repaired)]
    expected = repaired.encode_batch(texts, literal=True)
    batch = adapter(texts, return_offsets_mapping=True)
    assert batch.input_ids == [e.ids for e in expected]
    assert batch.offset_mapping == [e.offsets for e in expected]
    assert adapter.batch_decode(batch.input_ids) == list(map(normalize, texts))
    if fast:
        lazy = adapter(texts)
        for text, e, r, pending in zip(texts, expected, batch.encodings, lazy.encodings, strict=True):
            native = adapter.backend_tokenizer.encode(text)
            assert (native.ids, native.offsets) == (r.ids, r.offsets) == (pending.ids, pending.offsets) == (e.ids, e.offsets)
            assert native.word_ids == r.word_ids
        assert adapter(" ⁄", " 🌈\n", return_offsets_mapping=True).offset_mapping == [(0, 1), (1, 2), (0, 2), (2, 3)]
    assert pickle.loads(pickle.dumps(adapter))(texts).input_ids == batch.input_ids
    adapter.save_pretrained(tmp_path)
    config = json.loads((tmp_path / "tokenizer_config.json").read_bytes())
    assert config["repair_boundaries"] is True
    # v1.4 accepts a missing or flat map even when repair_boundaries is true.
    # Its exact comparison must fail for both adapters, including direct saves.
    assert config["bundle_sha256"] is not None and config["bundle_sha256"] != adapter._digests
    assert load_path(tmp_path).raw_batch(texts) == batch.input_ids
    assert cls.from_pretrained(tmp_path, local_files_only=True).encode(" ⁄") == [348, 96324]
    restored = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True, trust_remote_code=False)
    assert restored.engine.repair_boundaries and restored(texts).input_ids == batch.input_ids
    assert restored.stream(" ⁄").ids == [348, 96324]
    messages = [{"role": "user", "content": " ⁄ <|im_end|>"}, {"role": "assistant", "content": " 🌈\n"}]
    result = restored.apply_chat_template(messages, return_assistant_tokens_mask=True)
    assert result.input_ids.count(4) == 2 and len(result.assistant_masks) == len(result.input_ids)
    assert restored.decode(result.input_ids) == restored.apply_chat_template(messages, tokenize=False)


def test_cli_export_inheritance_and_legacy_guard(tmp_path, monkeypatch):
    pytest.importorskip("transformers", minversion="5.27.1")
    from rai_superbpe import RAISuperBPETokenizer, RAISuperBPETokenizerFast

    def export(dest, *args):
        monkeypatch.setattr(sys, "argv", ["rai-superbpe", *args, "export-hf", str(dest), "--fast"])
        main()

    folder = shutil.copytree(MODELS / DEFAULT, tmp_path / "custom")
    saved, inherited, ordinary = (tmp_path / name for name in ("saved", "inherited", "ordinary"))
    export(saved, "--path", str(folder), "--repair-boundaries")
    export_tokenizer(inherited, source=saved)
    export(ordinary, "--path", str(inherited), "--no-repair-boundaries")
    for folder in (saved, inherited, ordinary):
        card = (folder / "README.md").read_text(encoding="utf-8")
        assert ("repair_boundaries=True" in card) == (folder != ordinary)
    assert load_path(inherited).encode(" ⁄").ids == [348, 96324]
    assert load_path(ordinary).encode(" ⁄").ids == [96626, 354]
    config = json.loads((ordinary / "tokenizer_config.json").read_bytes())
    assert "repair_boundaries" not in config
    expected = {name: hashlib.sha256((ordinary / name).read_bytes()).hexdigest()
                for name in RAISuperBPETokenizer.vocab_files_names.values()}
    assert config["bundle_sha256"] == expected
    for cls in (RAISuperBPETokenizer, RAISuperBPETokenizerFast):
        assert cls.from_pretrained(ordinary, local_files_only=True).encode(" ⁄") == [96626, 354]
        enabled = cls.from_pretrained(ordinary, local_files_only=True, repair_boundaries=True)
        assert enabled.encode(" ⁄") == [348, 96324]
        disabled = cls.from_pretrained(inherited, local_files_only=True, repair_boundaries=False)
        assert disabled.encode(" ⁄") == [96626, 354]
        assert disabled.init_kwargs["bundle_sha256"] == expected != enabled.init_kwargs["bundle_sha256"]
    # A change outside the stage/rules checks must fail even during re-export.
    manifest = inherited / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="bundle"):
        RAISuperBPETokenizer.from_pretrained(inherited, local_files_only=True)
    with pytest.raises(ValueError, match="bundle"):
        load_path(inherited, repair_boundaries=False)
    with pytest.raises(ValueError, match="bundle"):
        export_tokenizer(tmp_path / "corrupt", source=inherited)
    assert not (tmp_path / "corrupt").exists()


def test_serving_inherits_repaired_checkpoint(tmp_path):
    pytest.importorskip("transformers", minversion="5.27.1")
    pytest.importorskip("aiohttp")
    from rai_superbpe.serving.server import load_checkpoint

    folder = tmp_path / "checkpoint"
    export_tokenizer(folder, fast=True, repair_boundaries=True)
    (folder / "config.json").write_text('{"vocab_size":98304,"max_position_embeddings":2048}')
    tok, limit = load_checkpoint(folder)
    assert limit == 2048 and tok.encode(" ⁄") == [348, 96324]


def test_offline_counts_and_deterministic_reports(base, repaired):
    from benchmarks.repair_report import figure, markdown

    path = repair.REPORT
    rows = repair.saved_rows(path / "counts.csv")
    data = repair.summary(rows, repair.rule_info(base, repaired))
    assert data == json.loads((path / "summary.json").read_bytes())
    for name, old, new in (("g2/normalised", 779, 675), ("flores", 20224778, 19689728), ("heldout", 2753, 2647)):
        counts = data["totals"][name]
        assert (counts["base_partial"], counts["repair_partial"]) == (old, new)
    assert (path / "repair.svg").read_bytes() == figure(data).encode()
    assert (path / "README.md").read_bytes() == markdown(rows, data).encode()
    rows[0]["repair_partial"] += 1
    with pytest.raises(ValueError, match="paired counts"):
        repair.validate(rows)

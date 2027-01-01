"""Regression checks independent of the installed accelerator and training data."""
import shutil

import pytest

from rai_superbpe import B96, DEFAULT, UNICODE, MODELS, SuperBPE, available, load, load_path, normalize, raw_batch


@pytest.fixture(scope="module")
def tok():
    return load()


def test_catalog_and_modes(tok):
    assert len(available()) == 28
    assert tok.get_vocab_size() == 98_304
    base = load("bpe-96k-ro70")
    assert [base.id_to_token(i) for i in range(128)] == [tok.id_to_token(i) for i in range(128)]
    for model in [base, tok]:
        markers = "".join(model.id_to_token(i) for i in range(128))
        texts = ["", markers, "S\u0327tiri 👩‍🔬\r\n", "a\u0306", "faţa 003 şi ţară", "\0"]
        for text, ids in zip(texts, raw_batch(model, texts), strict=True):
            assert all(i >= 128 for i in ids)
            assert model.decode(ids, skip_special_tokens=False) == normalize(text)
        assert not model.encode_special_tokens
        assert model.encode("<|end_of_text|>").ids == [1]
    with pytest.raises(KeyError):
        load("../external")
    with pytest.raises(ValueError):
        load("ro70-baseline", aligned=True)


def test_reference_replay_and_offsets(tok):
    for text in ["Am plecat de la țară.", " În ceea ce privește casa: am ajuns la ea.", " de la"*9]:
        base = tok.base.encode(text)
        ids = base.ids
        for i, (a, b) in enumerate(tok.rules, tok.cutoff):
            new = []
            for item in ids:
                if new and new[-1] == a and item == b:
                    new[-1] = i
                else:
                    new.append(item)
            ids = new
        enc = tok.encode(text)
        assert enc.ids == ids and len(ids) < len(base.ids)
        assert tok.expand(ids) == base.ids
        assert len(enc.offsets) == len(ids)
        assert enc.offsets[-1][-1] == len(text)
        assert all(tok.decode([i]) == text[l:r] for (l, r), i in zip(enc.offsets, ids))


def test_boundary_and_corruption(tok, tmp_path):
    for marker in (".", "!", "?", ":", "\n", tok.id_to_token(1)):
        prompt = "Am plecat de la țară" + marker
        first = tok.encode(prompt).ids
        assert first == tok.encode(prompt+" În ceea ce privește casa").ids[:len(first)]
    shutil.copytree(MODELS/B96, tmp_path/"copy")
    for filename, pattern, aligned in [
        ("fit_to_aligned.json", "Alignment", True),
        ("rules.tsv", "Damaged", False),
    ]:
        with (tmp_path/"copy"/filename).open("ab") as f:
            f.write(b"0 1 4 4 4\n")
        with pytest.raises(ValueError, match=pattern):
            load_path(tmp_path/"copy", aligned=aligned)


def test_embeddings_and_alignment(tok):
    torch = pytest.importorskip("torch")
    aligned = SuperBPE(MODELS/DEFAULT, aligned=True)
    w = torch.randn(tok.get_vocab_size(), 8)
    old = w.clone()
    distributed = torch.empty_like(w)
    distributed[aligned.perm] = old
    tok.initialize_embeddings(w)
    aligned.initialize_embeddings(distributed)
    torch.testing.assert_close(w, distributed[aligned.perm])
    torch.testing.assert_close(w[:tok.cutoff], old[:tok.cutoff])
    for i in range(tok.cutoff, len(w), 101):
        parts = list(tok.parts[i])
        torch.testing.assert_close(w[i], .8 * old[parts].sum(0)/len(parts)**.5 + .6*old[i])


def test_regional_default_and_legacy_ids(tok):
    assert DEFAULT == "quota-both-B-unicode-regional"
    previous = load(UNICODE)
    assert previous.get_vocab_size() == 96_512
    assert tok.rules[:16_512] == previous.rules
    assert tok._surface[:96_512] == previous._surface
    assert tok.encode("🙂").ids == [96516]
    assert tok.encode("нд").ids == [98303]
    assert previous.encode("🙂").ids != [96516]
    assert tok.encode(" Č").ids == [96106]
    legacy = load(B96)
    assert legacy.get_vocab_size() == 96000
    assert legacy.encode(" Č").ids == [29120, 362]
    assert tok._surface[:96000] == legacy._surface


def test_cli_default_and_legacy_ids(monkeypatch, capsys):
    import sys
    from rai_superbpe.__main__ import main

    for args, expected in (([], "[96106]"), (["--model", B96], "[29120, 362]")):
        monkeypatch.setattr(sys, "argv", ["rai-superbpe", *args, "encode", " Č"])
        main()
        assert capsys.readouterr().out.strip() == expected

    for args, model in (([], DEFAULT), (["--model", UNICODE], UNICODE)):
        monkeypatch.setattr(sys, "argv", ["rai-superbpe", *args, "encode", "🙂нд"])
        main()
        assert capsys.readouterr().out.strip() == str(load(model).encode("🙂нд").ids)


def test_release_is_the_reproducible_append_only_fit(tmp_path):
    from training.selection import build

    dest = tmp_path / "regional"
    build("append", dest)
    for filename in ("manifest.json", "stage1.json", "rules.tsv", "alignment.json", "fit_to_aligned.json"):
        assert (dest / filename).read_bytes() == (MODELS / DEFAULT / filename).read_bytes()
    current, old = load(aligned=True), load(UNICODE, aligned=True)
    assert current._surface[:96_512] == old._surface
    assert current.perm == old.perm + list(range(96_512, 98_304))

"""Train from small, local documents and check the actual runtime outputs."""

import gzip
import json
import random
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from rai_superbpe import load_path, normalize, raw_batch
from rai_superbpe.train import main, read_texts, sha256
from rai_superbpe.train_bpe import SPECIAL_TOKENS, fit_bpe, prefix
from rai_superbpe.train_stage2 import allowed, learn_rules

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "data" / "toy.txt"
DOCS = list(read_texts(TOY))
SUPER = ["superbpe", "--cutoff", "424", "--vocab-size", "448", "--min-documents", "2"]


@pytest.mark.parametrize("variant,words,numbers", [
    ("standard", ["mi", "-a"], ["1", "2", "3", "4"]),
    ("digits", ["mi", "-a"], ["123", "4"]),
    ("hyphen", ["mi-a"], ["1", "2", "3", "4"]),
    ("both", ["mi-a"], ["123", "4"]),
])
def test_plain_bpe(variant, words, numbers):
    tok = fit_bpe(iter(DOCS), 448, variant)
    assert tok.get_vocab_size() == 448
    assert [tok.id_to_token(i) for i in range(128)] == list(SPECIAL_TOKENS)
    split = tok.pre_tokenizer.pre_tokenize_str("mi-a1234")
    assert [s for s, _ in split] == words + numbers
    text = "Şi ţară S\u0327 \n😄" + "".join(SPECIAL_TOKENS)
    ids, = raw_batch(tok, [text])
    assert min(ids) >= 128 and tok.decode(ids) == normalize(text)
    assert tok.encode("<|end_of_text|>").ids == [1]


def test_prefix_replays_bpe_and_checks_order():
    parent = fit_bpe(DOCS, 448, "both", identity_template=True)
    texts = DOCS + ["", "<think>", " Șiiiii 123456?", "A\u0306 🥳"]
    for cutoff in (384, 414, 448):
        tok, parts = prefix(parent, cutoff)
        assert tok.get_vocab_size() == cutoff
        assert [[p for i in row for p in parts[i]] for row in raw_batch(parent, texts)] == raw_batch(tok, texts)
    spec = json.loads(parent.to_str())
    merges = spec["model"]["merges"]
    merges[0], merges[1] = merges[1], merges[0]
    with pytest.raises(ValueError, match="merge order"):
        prefix(Tokenizer.from_str(json.dumps(spec)), 414)
    with pytest.raises(ValueError, match="Cutoff"):
        prefix(parent, 449)
    with pytest.raises(ValueError, match="reached"):
        fit_bpe(["x"], 450)


def test_pair_counts_ties_overlaps_and_barriers():
    for marker in ["123", "⅓", "aa?", "\n", "�", "a…", "。", "\u2029"]:
        assert not allowed(384, marker)
    assert not allowed(127, "abc")
    assert allowed(128, " cu ")
    # Frequent (2,2) only occurs in one document. (0,0) ties (1,1) and wins by ID.
    docs = [[2] * 20] + [[1] * 4 + [0] * 4] * 2
    rows = list(learn_rules(docs, list("abc"), [True] * 3, 5, 2))
    assert rows == [(0, 0, 6, 2, 4), (1, 1, 6, 2, 4)]
    # The first concatenation already exists. The blocked symbol stays isolated.
    assert list(learn_rules([[0, 1, 2, 3]], ["a", "b", "ab", "."], [True] * 3 + [False], 5, 1)) == [
        (1, 2, 1, 1, 1)
    ]
    with pytest.raises(ValueError, match="supported"):
        list(learn_rules([[0], [1]], ["a", "b"], [True] * 2, 3, 1))


def _bpe(tmp_path):
    parent = tmp_path / "bpe"
    main(["bpe", "-i", str(TOY), "-o", str(parent), "--variant", "both", "--vocab-size", "448"])
    return parent / "tokenizer.json"


def test_train_fresh_from_parent_and_cached(tmp_path):
    parent = _bpe(tmp_path)
    cache = tmp_path / "cache"
    fresh, direct, cached = (tmp_path / d for d in ("fresh", "direct", "cached"))
    main([*SUPER, "--input", str(TOY), "--variant", "both", "--output", str(fresh)])
    main([*SUPER, "--input", str(TOY), "--parent", str(parent), "--output", str(direct),
          "--align-to", str(parent)])
    main(["prepare", "-i", str(TOY), "--parent", str(parent), "-o", str(cache)])
    main([*SUPER, "--cache", str(cache), "--parent", str(parent), "--output", str(cached)])
    for name in ("stage1.json", "rules.tsv"):
        assert (fresh / name).read_bytes() == (direct / name).read_bytes() == (cached / name).read_bytes()
    tok = load_path(direct, backend="portable")
    aligned = load_path(direct, aligned=True, backend="portable")
    assert tok.manifest["train_sha256"] == sha256(cache / "train.u32")
    assert tok.manifest["rules"] == 24 and tok.get_vocab_size() == 448
    assert tok.manifest["min_observed_docs"] >= 2
    assert tok.manifest["replacements"] == sum(map(len, raw_batch(tok.base, DOCS))) - sum(map(len, tok.raw_batch(DOCS)))
    old = load_path(parent).get_vocab()
    assert all(aligned.token_to_id(t) == old[t] for t in old.keys() & tok.get_vocab().keys())
    assert aligned.perm[:128] == list(range(128))
    for text in DOCS + ["<|end_of_text|> Şi 123", "", "🍒ş"]:
        ids, = tok.raw_batch([text])
        remapped, = aligned.raw_batch([text])
        assert remapped == [aligned.perm[i] for i in ids]
        assert aligned.expand(remapped) == tok.expand(ids) == raw_batch(tok.base, [text])[0]
        assert aligned.decode(remapped) == normalize(text)


def test_cache_framing_controls_and_integrity(tmp_path, capsys):
    parent = _bpe(tmp_path)
    cache = tmp_path / "cache"
    source = tmp_path / "docs.jsonl.gz"
    texts = ["<|end_of_text|>\n a", "", "Şi ţară 🦊"]
    with gzip.open(source, "wt", encoding="utf-8") as f:
        for text in texts:
            f.write(json.dumps({"text": text}) + "\n")
    assert list(read_texts(source)) == texts
    main(["prepare", "-i", str(source), "--parent", str(parent), "-o", str(cache)])
    encoded = cache / "train.u32"
    ids = [i for i, in struct.iter_unpack("<I", encoded.read_bytes())]
    expected = raw_batch(load_path(parent), texts)
    assert ids == [i for row in expected for i in [*row, 1]]
    assert [i for i in ids if i < 128] == [1] * 3
    out = tmp_path / "out"
    args = [*SUPER, "--cache", str(cache), "--parent", str(parent), "--output", str(out)]
    data = encoded.read_bytes()
    encoded.write_bytes(b"\0" * len(data))
    with pytest.raises(SystemExit):
        main(args)
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not out.exists()
    fit_bpe(DOCS, 444).save(str(parent))
    with pytest.raises(SystemExit):
        main(args)
    assert "another parent" in capsys.readouterr().err
    assert not out.exists()


def test_failed_training_leaves_no_bundle(tmp_path, capsys):
    out = tmp_path / "failed"
    with pytest.raises(SystemExit):
        main(["superbpe", "-i", str(TOY), "-o", str(out), "--cutoff", "424",
              "--vocab-size", "444", "--min-documents", "21"])
    assert "exceeds" in capsys.readouterr().err
    assert not out.exists()
    parent = _bpe(tmp_path)
    other = tmp_path / "other.json"
    fit_bpe(DOCS, 430).save(str(other))
    with pytest.raises(SystemExit):
        main([*SUPER, "-i", str(TOY), "-o", str(out), "--parent", str(parent), "--align-to", str(other)])
    assert "equal vocabulary sizes" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.skipif(shutil.which("rustc") is None, reason="Optional large-corpus trainer needs rustc")
def test_optional_trainer_matches_reference(tmp_path):
    binary = tmp_path / "train.exe"
    subprocess.run(["rustc", "--edition", "2021", ROOT / "training" / "superbpe_train.rs",
                    "-o", binary], check=True)
    args = [*SUPER, "--input", str(TOY), "--parent", str(_bpe(tmp_path))]
    main([*args, "-o", str(tmp_path / "python")])
    main([*args, "-o", str(tmp_path / "compiled"), "--trainer", str(binary)])
    assert (tmp_path / "python" / "rules.tsv").read_bytes() == (tmp_path / "compiled" / "rules.tsv").read_bytes()

    # Challenge the incremental learner with overlapping runs, nonmergeable
    # symbols, a duplicate spelling, empty records and many frequency ties.
    pieces = list("_|abcdefgh") + ["aa", "ba"]
    eligible = [i >= 2 for i in range(len(pieces))]
    spec, corpus, rules = (tmp_path / p for p in ("pieces.tsv", "corpus.u32", "rules.tsv"))
    spec.write_text("".join(f"{int(ok)}\t{piece}\n" for ok, piece in zip(eligible, pieces)), encoding="ascii")
    for seed in range(6):
        rng = random.Random(seed)
        docs = [[2] * 19, [2] * 21, [9] * 999, [], [2, 3] * 30]
        docs += [rng.choices(range(2, 9), k=rng.randrange(15, 100)) for _ in range(70)]
        expected = list(learn_rules(docs, pieces, eligible, 98, 3))
        ids = [i for doc in docs for i in [*doc, 1]]
        corpus.write_bytes(struct.pack(f"<{len(ids)}I", *ids))
        subprocess.run([binary, corpus, spec, rules, "98", "3"], check=True)
        assert [tuple(map(int, row.split())) for row in rules.read_text().splitlines()] == expected

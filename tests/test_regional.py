"""Offline tests for the regional training mix, frozen pairs and both ID layouts."""

import csv
from collections import Counter

import pytest

from benchmarks.common import read, sha
from rai_superbpe import B96, UNICODE, MODELS, load, load_path
from training.domain_prepare import digest
from training.regional import BASE, VOCAB, extend_checkpoint, regional_pairs
from training.regional_eval import TARGETS
from training.regional_fit import interleave
from training.regional_prepare import LANGS, REPORT, fetch, select


def test_exclude_pages_paragraphs_and_duplicates():
    good = "• română " * 120
    phrase = "never train on this paragraph " * 20
    rows = [{"id": str(i), "text": text} for i, text in enumerate(
        ["A" * 800, "B" * 800, phrase + "\nextra", good, good, "tiny"]
    )]
    blocked = ({"0"}, {digest("B" * 800)}, {digest(phrase.strip())})
    result = select(rows, "ro", blocked, 601)
    assert len(result) == 1 and good.startswith(result[0][1])
    assert 598 <= len(result[0][1].encode()) <= 601
    with pytest.raises(ValueError, match="Insufficient"):
        select(rows, "ro", blocked, 2000)


def test_corrupt_cached_range_is_rejected(tmp_path):
    part = tmp_path / "part"
    part.write_bytes(b"PAR1")
    with pytest.raises(ValueError, match="Corrupt"):
        fetch(part, "", {"sha256": digest("PAR2"), "bytes": 4}, tail=False, download=False)


def test_quota_collisions_and_exhaustion():
    def queue(items):
        for i in items:
            yield bytes([i]), i, 128, 3, 5

    ranked = interleave({b"\x01"}, {"ro": queue([1, 2]), "de": queue([2, 3, 4])}, 3)
    assert [(r[0], r[2]) for r in ranked] == [(2, "ro"), (3, "de"), (4, "de")]
    with pytest.raises(ValueError, match="Insufficient"):
        interleave(set(), {"ro": queue([1])}, 2)


def test_frozen_fit_and_overlap_evidence():
    spec = read(VOCAB)
    assert spec["manifest_sha256"] == sha(BASE / "manifest.json")
    assert spec["sources_sha256"] == sha(REPORT / "sources.json")
    training = spec["training"]
    assert set(training["mixed"]) == set(LANGS)
    assert set(training["mono"]) == {"ro"}
    assert {sum(s["bytes"] for s in group.values()) for group in training.values()} == {2_999_999}
    for arm, groups in training.items():
        rows = spec[arm]
        assert len(rows) == len({(a, b) for a, b, *_ in rows}) == 1152
        assert all(128 <= min(a, b) <= max(a, b) < 96512 and 3 <= docs <= freq
                   and docs <= groups[lang]["articles"] for a, b, lang, docs, freq in rows)
        for n in (512, 1024):
            counts = Counter(r[2] for r in rows[:n])
            assert set(counts) == set(groups)
            assert max(counts.values()) - min(counts.values()) <= 1
    audit = read(REPORT / "overlap.json")
    assert audit["vocab_sha256"] == sha(VOCAB)
    assert audit["matching_full_records"] == audit["matching_paragraphs"] == 0
    assert all(r["subset"] not in TARGETS and r["bytes"] == 3 for r in audit["flores_substring_matches"])


def test_checkpoint_and_exact_decode(tmp_path):
    source = load(UNICODE, normalization="literal")
    with pytest.raises(ValueError, match="budget"):
        regional_pairs(source, extra=513)
    folder = extend_checkpoint(BASE, tmp_path / "trial", 512)
    with pytest.raises(FileExistsError):
        extend_checkpoint(BASE, folder, 512)
    tok = load_path(folder, backend="portable", normalization="literal")
    assert tok.get_vocab_size() == 97024
    assert source.get_vocab().items() <= tok.get_vocab().items()
    assert tok.rules[:len(source.rules)] == source.rules
    assert tok.rules[-512:] == [(a, b) for a, b, *_ in read(VOCAB)["mixed"][:512]]
    aligned = load_path(folder, aligned=True, normalization="literal")
    original = read(MODELS / B96 / "fit_to_aligned.json")
    assert aligned.perm == original + list(range(len(original), 97024))
    texts = ["", "Şi s\u0326 <|im_start|>\r\n\x00", "München az ősz", "Україна, България и Србија 🫱🏾‍🫲🏿"]
    before, after = source.raw_batch(texts), tok.raw_batch(texts)
    assert any(len(y) < len(x) for x, y in zip(before, after, strict=True))
    for text, old, ids, permuted in zip(texts, before, after, aligned.raw_batch(texts), strict=True):
        assert all(i >= 128 for i in ids)
        assert len(ids) <= len(old)
        assert tok.expand(ids) == source.expand(old)
        assert [aligned.perm[i] for i in ids] == permuted
        assert tok.decode(ids) == aligned.decode(permuted) == text


def test_saved_counts():
    with (REPORT / "counts.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["dataset"], r["arm"], int(r["extra"])): r for r in rows}
    assert len(index) == len(rows) == (204 + 4) * 5
    assert {r["dataset"] for r in rows if "_" not in r["dataset"]} == {"web", "wiki", "books", "legal"}
    for (name, arm, extra), row in index.items():
        base = index[name, "base", 0]
        old, new = int(base["tokens"]), int(row["tokens"])
        assert (row["docs"], row["bytes"]) == (base["docs"], base["bytes"])
        assert int(row["vocab"]) == 96512 + extra
        assert row["decode_failures"] == row["longer"] == "0"
        assert new <= old and int(row["partial_utf8"]) <= int(base["partial_utf8"])
        assert float(row["saved_pct"]) == round(100 * (old - new) / old, 6)
        if "_" in name:
            assert int(row["docs"]) == 2009 and 0 < int(row["devtest_tokens"]) < new
        if extra == 1024:
            assert new <= int(index[name, arm, 512]["tokens"])
    for code in TARGETS[2:]:
        for extra in (512, 1024):
            assert int(index[code, "mixed", extra]["tokens"]) < int(index[code, "mono", extra]["tokens"])

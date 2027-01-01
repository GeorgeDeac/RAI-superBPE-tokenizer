"""Small offline checks for the fixed regional budget and archived evidence."""

import random
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction

import pytest

from benchmarks import adaptive_regional as bench
from benchmarks.common import read, sha
from rai_superbpe import load_path
from training import adaptive_regional as ar
from training import unicode_upgrade
from training.regional import BASE


def test_letter_splits_and_largest_remainders():
    pieces = [b"a", b" ", b"\xc8", b"\x99", b"ab", b".", b"z"]
    # One boundary within ș, one between ș and a. Ignore punctuation and spaces.
    assert ar._splits("a șab.z", range(len(pieces)), pieces) == (5, 2)
    assert ar._apportion({"a": 1, "b": 1, "c": 1}, 5) == {"a": 2, "b": 2, "c": 1}
    assert ar._apportion({"a": Fraction(1, 3), "b": Fraction(2, 3)}, 8) == {"a": 3, "b": 5}
    with pytest.raises(ValueError, match="weights"):
        ar._apportion({"a": 0, "b": 0})


def test_marginal_gains_exclude_overlap_and_reward_spread():
    blocked = bytearray(10)
    positions = [(0, 0), (0, 1), (0, 2), (1, 6)]
    assert ar._gains(positions, blocked) == [2, 1, 0, 0, 0, 0]
    assert not any(blocked)
    ar._gains([(0, 1)], blocked, apply=True)
    assert ar._gains(positions, blocked) == [0, 1, 0, 0, 0, 0]
    assert ar._score([3, 3], False) < ar._score([7, 0], False)
    assert ar._score([3, 3], True) > ar._score([7, 0], True)


def test_weighted_rotation_keeps_turn_after_collision():
    def queue(values):
        return [(bytes([i]), i, 128, 3, 7) for i in values]
    queues = {"ro": queue([1, 2, 3]), "de": queue([2, 4, 5])}
    rows = ar._rotate({b"\x01"}, queues, {"ro": 1, "de": 2})
    assert [(r[0], r[2]) for r in rows] == [(2, "ro"), (4, "de"), (5, "de")]
    with pytest.raises(ValueError, match="Insufficient"):
        ar._rotate(set(), queues, {"ro": 1, "de": 4})
    with pytest.raises(ValueError, match="guarantee"):
        ar._rotate(set(), {"ro": queue([1]), "de": queue([2, 3, 4])}, {"ro": 2, "de": 2})


def test_refit_writes_a_loadable_independent_checkpoint(monkeypatch, tmp_path):
    # Synthetic articles keep the unit test independent of PyArrow and Wikipedia.
    rng = random.Random(42)
    groups = {}
    for lang in ar.LANGS:
        text = "".join(rng.choices("abcdefghijklmnopqrstuvwxy ", k=2800))
        groups[lang] = [(str(i), text + str(i)) for i in range(3)]
    monkeypatch.setattr(ar, "training_sample", lambda corpus: groups)
    with pytest.raises(ValueError, match="mode"):
        ar.extend_checkpoint(BASE, tmp_path / "bad", "unknown")
    with pytest.raises(ValueError, match="97,792"):
        ar.extend_checkpoint(BASE, tmp_path / "bad")
    source = unicode_upgrade.extend_checkpoint(BASE, tmp_path / "source", 1280)
    folder = ar.extend_checkpoint(source, tmp_path / "trial")
    with pytest.raises(FileExistsError):
        ar.extend_checkpoint(source, folder)
    before = load_path(source, normalization="literal")
    after = load_path(folder, normalization="literal")
    aligned = load_path(folder, normalization="literal", aligned=True)
    assert after.get_vocab_size() == 98_304
    assert after.rules[:-512] == before.rules
    assert after._surface[:ar.SIZE] == before._surface
    assert aligned.perm[-512:] == list(range(ar.SIZE, ar.SIZE + 512))
    assert after.manifest["regional"]["source_rules_sha256"] == sha(source / "rules.tsv")
    texts = [groups["ro"][0][1], "München ősz Şi s\u0326 <|im_start|>\r\n\x00", "Київ, България и Србија 🫱🏾‍🫲🏿"]
    rows = after.raw_batch(texts)
    assert any(i >= ar.SIZE for row in rows for i in row)
    for text, old, ids, permuted in zip(texts, before.raw_batch(texts), rows, aligned.raw_batch(texts), strict=True):
        assert len(ids) <= len(old) and after.expand(ids) == before.expand(old)
        assert [aligned.perm[i] for i in ids] == permuted
        assert after.decode(ids) == aligned.decode(permuted) == text


def test_saved_observations_and_independent_render(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["adaptive", "--render", "--report-dir", str(tmp_path)])
    bench.main()
    for path in bench.REPORT.iterdir():
        if path.is_file():
            assert sha(path) == sha(tmp_path / path.name)
    summary = read(tmp_path / "summary.json")
    for mode in ar.MODES:
        slots = summary["allocations"][mode]["nominations"]
        assert sum(slots.values()) == ar.BUDGET
        if mode in ("minimum", "shared"):
            assert min(slots.values()) >= ar.FLOOR
    for name in ("allocation.svg", "savings.svg"):
        chart = ET.parse(tmp_path / name)
        assert chart.findtext("{*}title") and chart.findtext("{*}desc")
    bad = {"lengths": [10], "savings": {"shared": [[0, 1], [0, 1]]}}
    with pytest.raises(ValueError, match="Invalid savings"):
        bench._lengths(bad, "shared")

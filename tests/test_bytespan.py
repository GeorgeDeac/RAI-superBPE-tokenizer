"""Causality, byte alignment, exact greedy updates and replay of the archived pilot."""

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from benchmarks import bytespan as bench
from rai_superbpe.train_stage2 import EOS, allowed, learn_rules
from training import bytespan as train


def test_byte_lm_is_causal_and_smoothed_and_resets_at_document_edges():
    model = train.ByteLM(["xă", "xă", "y\0", "y"])
    for _, probs, entropy in model.tables:
        assert probs.shape[1] == 256 and (probs > 0).all()
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        np.testing.assert_allclose(entropy, -np.sum(probs * np.log2(probs), axis=1))
    one = model.score(["xă"])
    two = model.score(["z", "xă", "xw"])
    assert two["offsets"].tolist() == [0, 1, 4, 6]
    for signal in ("entropy", "surprisal"):
        np.testing.assert_array_equal(one[signal], two[signal][1:4])
        assert two[signal][1] == two[signal][4]
    # Before seeing byte 2 the forecast is identical, the outcome is different.
    assert two["entropy"][2] == two["entropy"][5]
    assert two["surprisal"][2] < two["surprisal"][5]
    assert np.isfinite(model.score(["🚀"])["surprisal"]).all()
    keys, _, _ = train.contexts(["\0", "x", "y", "x\0a"])
    assert list(keys[:4]) == [0] * 4 and keys[-1] == ((ord("x") + 1) << 9) + 1
    with pytest.raises(ValueError):
        train.contexts([""])


def test_constraint_uses_strict_decrease_or_strict_threshold():
    values = np.array([4.0, 4.0, 3.5, 3.0, 3.0, 1.0, 2.0, 7.0])
    assert train.admission(values).tolist() == [False, False, True, True, False, True, True, False]


def test_byte_loss_matches_hand_counted_interpolation_and_unseen_backoff():
    model = train.ByteLM(["abc", "abc", "abd"])
    # Each context ending in b predicts two c outcomes out of three.
    p = (2 + 0.5) / (9 + 256 * 0.5)
    for _ in range(3):
        p = (2 + 8 * p) / 11
    predicted = model.score(["abc", "zyxc"])["surprisal"]
    assert predicted[2] == pytest.approx(-np.log2(p))
    # No context ending with x was seen, including at the bigram level.
    assert predicted[-1] == pytest.approx(-np.log2(2.5 / 137))


def test_prefix_is_deduplicated_in_order_and_pinned(monkeypatch, tmp_path):
    rows = ["șablon", "a", "şablon nou", "b", "b"]
    raw = b"".join((json.dumps({"t": s}) + "\n").encode() for s in rows)
    (tmp_path / "parts").mkdir()
    path = tmp_path / "parts/ro.jsonl"
    path.write_bytes(raw)
    monkeypatch.setattr(train, "LM_DOCS", 2)
    monkeypatch.setattr(train, "FIT_DOCS", 3)
    monkeypatch.setattr(train, "LIMIT", 6)
    monkeypatch.setattr(train, "PREFIX_SHA", hashlib.sha256(raw).hexdigest())
    assert train.partitions(tmp_path) == (["șablon", "a"], ["b"])
    path.write_bytes(raw.replace(b"b", b"c"))
    with pytest.raises(ValueError, match="training prefix"):
        train.partitions(tmp_path)


def toy(rows):
    pieces = [f"<{i}>".encode() for i in range(128)] + [b"a", b"b", b"c", b"d", b".", b"1"]
    docs = [[pieces.index(bytes([value])) for value in text.encode()] for text in rows]
    ids = np.asarray([i for doc in docs for i in [*doc, EOS]], dtype=np.uint32)
    encoded = {"ids": ids, "folded": np.zeros(len(ids), "u1"), "swapped": np.zeros(len(ids), "u1")}
    offsets = np.cumsum([0, *map(len, rows)])
    signals = {"offsets": offsets, "surprisal": np.zeros(offsets[-1]), "entropy": np.zeros(offsets[-1])}
    return pieces, docs, encoded, signals


def test_lazy_merges_match_full_recount_with_overlaps_blockers_and_ties():
    pieces, docs, encoded, signals = toy(["aaaaaab.cd1bcbca", "aaaacda.ab1bcbca"] * 3)
    expected = list(
        learn_rules(docs, pieces, [allowed(i, s.decode()) for i, s in enumerate(pieces)], len(pieces) + 8, 2)
    )
    assert any(a >= len(pieces) or b >= len(pieces) for a, b, *_ in expected)
    assert any(n > applied for _, _, n, _, applied in expected)
    for variant in train.VARIANTS:
        rules, _ = train.fit_rules(variant, pieces, encoded, signals, budget=8, support=2, seeds=2)
        assert rules == expected


def test_variants_select_different_reachable_pairs_and_handoff_to_frequency():
    pieces, _, encoded, signals = toy(["ab"] * 5 + ["cd"] * 4)
    signals["surprisal"][:10] = [1, 5] * 5
    signals["entropy"][10:] = [1, 6] * 4
    ab, cd = (128, 129), (130, 131)

    def run(variant):
        rules, votes = train.fit_rules(variant, pieces, encoded, signals, budget=2, support=2, seeds=1)
        return [r[:2] for r in rules], votes

    assert run("frequency")[0] == [ab, cd]
    assert run("surprisal")[0] == [cd, ab]
    assert run("entropy")[0] == [ab, cd]
    assert run("seeded") == ([cd, ab], [4])
    signals["surprisal"][:] = 0
    encoded["folded"][:15] = encoded["swapped"][:15] = 1
    assert run("surprisal")[0] == [ab, cd]
    assert run("combined")[0] == [cd, ab]
    signals["offsets"][-1] -= 1
    with pytest.raises(ValueError, match="offsets"):
        run("combined")


def test_seed_requires_all_interior_bytes_and_document_support():
    pieces, _, encoded, signals = toy(["ab"] * 4 + ["cd"] * 3)
    pieces[128] = "ă".encode()
    signals.update(offsets=np.cumsum([0] + [3] * 4 + [2] * 3), surprisal=np.array([1, 5, 1] * 4 + [2, 1] * 3))
    rules, _ = train.fit_rules("seeded", pieces, encoded, signals, budget=2, support=2, seeds=1)
    assert rules[0][:2] == (130, 131)
    pieces, _, encoded, signals = toy(["abababab"])
    with pytest.raises(ValueError, match="Insufficient"):
        train.fit_rules("frequency", pieces, encoded, signals, budget=1, support=2)


def test_offline_evidence(tmp_path):
    bench.main(["--check"])
    (tmp_path / "counts.npz").write_bytes(b"bad")
    (tmp_path / "evidence.json").write_text(json.dumps({"counts_sha256": "wrong"}))
    with pytest.raises(ValueError, match="Damaged"):
        bench.main(["--check", "--report-dir", str(tmp_path)])


def test_redirected_render_and_stale_file_detection(tmp_path):
    for name in ("counts.npz", "evidence.json"):
        shutil.copyfile(bench.REPORT / name, tmp_path / name)
    bench.main(["--render", "--report-dir", str(tmp_path)])
    for figure in ("comparison", "usage", "validation"):
        svg = ET.parse(tmp_path / f"{figure}.svg")
        assert svg.findtext("{*}title") and svg.findtext("{*}desc")
    (tmp_path / "metrics.csv").write_text("stale")
    with pytest.raises(ValueError, match="Stale metrics.csv"):
        bench.main(["--check", "--report-dir", str(tmp_path)])


def test_data_writes_follow_explicit_refresh_destinations(monkeypatch, tmp_path):
    work, report, inputs = (tmp_path / key for key in ("work", "report", "inputs"))
    calls = []
    monkeypatch.setattr(train, "prepare", lambda *args: calls.append(("prepare", *args)))
    monkeypatch.setattr(train, "fit", lambda *args: calls.append(("fit", *args)))
    monkeypatch.setattr(bench, "collect", lambda *args: calls.append(("collect", *args)))
    monkeypatch.setattr(bench, "render", lambda *args: calls.append(("render", *args)))
    bench.main(["--refresh", "--work", str(work), "--report-dir", str(report), "--recovery", str(inputs)])
    assert calls == [
        ("prepare", inputs, work),
        ("fit", work),
        ("collect", inputs, work, report),
        ("render", report, False),
    ]

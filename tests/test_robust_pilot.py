"""Offline tests for the opt-in paired training experiment. No external corpus required."""

import json
import random

import pytest

from rai_superbpe.train_stage2 import learn_rules
from training import robust_pilot as pilot


def row(ids):
    return [(token, i, i + 1) for i, token in enumerate(ids)]


def test_frequency_matches_reference_with_dependencies_overlaps_and_barriers():
    rng = random.Random(102)
    docs = [[rng.randrange(5) for _ in range(50)] for _ in range(30)] + [[2] * 30]
    pieces, eligible = [*list("abcd."), "ab"], [True] * 4 + [False, True]
    expected = list(learn_rules(docs, pieces, eligible, len(pieces) + 32, 2))
    for copies in (1, 3):
        actual = pilot.learn([[row(doc)] * copies for doc in docs], pieces, eligible, 32, 2)
        assert actual == expected
    assert any(max(a, b) >= len(pieces) for a, b, *_ in expected)
    assert any(n > applied for _, _, n, _, applied in expected)
    assert not any(4 in rule[:2] or rule[:2] == (0, 1) for rule in expected)


def test_survival_requires_matched_positions_and_changes_ranking():
    # The most frequent pair in clean text reappears elsewhere in the edit.
    # Only the rarer pair retains its original spans.
    docs = [[row([0, 1, 4, 0, 1, 4, 2, 3, 4, 4]), row([4, 4, 4, 4, 4, 4, 2, 3, 0, 1])] for _ in range(3)]
    args = (list("abcd."), [True] * 4 + [False], 1, 2)
    assert pilot.learn([doc[:1] for doc in docs], *args)[0][:2] == (0, 1)
    assert pilot.learn([[clean, edit, edit] for clean, edit in docs], *args)[0][:2] == (2, 3)
    with pytest.raises(ValueError, match="budget"):
        pilot.learn(docs[:1], *args)


def test_edit_integrity_and_leak_detection():
    train = ["Școala începe mâine.", "a aa", "Sâmbătă"]
    variants = pilot.views(train, evaluate=True)
    assert pilot.BOTH not in pilot.views(train)
    assert variants[pilot.PLAIN][0] == "Scoala incepe maine."
    assert variants[pilot.TYPO][1] == train[1]
    for original, swap in zip(train, variants[pilot.TYPO], strict=True):
        assert sorted(original) == sorted(swap)
        assert swap == pilot.transpose(original)
    assert variants[pilot.TYPO][0] != train[0]
    with pytest.raises(ValueError, match="Overlap"):
        pilot.audit_split(train, {"Test": pilot.views(["SAMBATA"])})


def test_unverified_training_source_is_rejected(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="training file"):
        pilot.training_split(source)


def test_end_to_end_small_runtime_and_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "CUTOFF", 400)
    monkeypatch.setattr(pilot, "RULES", 8)
    train = [f"Școala de mâine este aici în orașul meu {n}" for n in range(12)]
    stage_one, arms = pilot.fit(train)
    for rules in arms.values():
        model = pilot.build(stage_one, rules, tmp_path)
        assert model.get_vocab_size() == 408
        assert model.manifest["stage1_sha256"] == pilot.digest(stage_one)
        assert all(max(a, b) < 400 + i for i, (a, b, *_) in enumerate(rules))
        texts = ["Școala de mâine este aici în orașul meu <think> 25"]
        counts, encoded = pilot.measure(model, texts, texts)
        assert counts["first_stage_tokens"] == len(model.expand(encoded[0].ids))
        assert counts["surviving_merges"] == counts["clean_merges"] > 0
        assert counts["split_merges"] == 0
        changed = [texts[0].translate(pilot.FOLD)]
        other, edited = pilot.measure(model, changed, texts, encoded)
        overlap = set(pilot.spans(encoded[0])) & set(pilot.spans(edited[0]))
        assert other["surviving_merges"] == sum(t >= 400 for t, *_ in overlap)
        assert other["changed_rows"] == 1
        assert other["bytes"] < counts["bytes"]


def test_check_refuses_stale_reports_without_rewriting(tmp_path, monkeypatch):
    data = json.loads((pilot.REPORT / "pilot.json").read_bytes())
    monkeypatch.setattr(pilot, "REPORT", tmp_path)
    monkeypatch.setattr(pilot, "run", lambda path: data)
    pilot.main([])
    pilot.main(["--check"])
    report = tmp_path / "pilot.md"
    report.write_text("stale", encoding="utf-8")
    with pytest.raises(SystemExit):
        pilot.main(["--check"])
    assert report.read_text(encoding="utf-8") == "stale"


def test_archived_evaluation_complete_and_consistent():
    data = json.loads((pilot.REPORT / "pilot.json").read_bytes())
    assert data["training"]["rows"] == 3584
    assert data["rule_budget"] == pilot.RULES
    assert 0 < data["shared_new_spellings"] < pilot.RULES
    assert set(data["models"]) == {pilot.CONTROL, pilot.ROBUST}
    left, right = (data["models"][key]["evaluation"] for key in (pilot.CONTROL, pilot.ROBUST))
    for edit, delta in data["paired_changes"].items():
        a, b = left["Pooled"][edit], right["Pooled"][edit]
        assert delta["delta_tokens"] == b["tokens"] - a["tokens"]
        assert a["first_stage_tokens"] == b["first_stage_tokens"]
        assert delta["lower_percent"] <= delta["delta_percent"] <= delta["upper_percent"]
    for arm in data["models"].values():
        scores = arm["evaluation"]
        assert set(scores) == {"Wikipedia", *pilot.GENRES, "Pooled"}
        assert 0 < arm["dependent_rules"] < pilot.RULES
        for edit, row_data in scores["Pooled"].items():
            for field in ("tokens", "words", "surviving_merges", "split_merges", "clean_merges"):
                assert row_data[field] == sum(scores[k][edit][field] for k in data["held_out"])
            assert row_data["surviving_merges"] + row_data["split_merges"] <= row_data["clean_merges"]
    assert pilot.markdown(data) == (pilot.REPORT / "pilot.md").read_text(encoding="utf-8")

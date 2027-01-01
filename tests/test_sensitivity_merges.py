"""Check aligned merge accounting, local retokenization and causal prefix replay."""

import json
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from benchmarks import romanian_pairs as source
from benchmarks import sensitivity_merges as audit
from benchmarks.sensitivity_merges_report import figure, markdown
from rai_superbpe import B96, DEFAULT, REGIONAL, display_name
from rai_superbpe.names import COVERAGE, label_for


def test_alignment_ties_and_multibyte_insertions():
    assert audit.align("aaa", "aa") == ([0, 1, None], 1)
    assert audit.align("ab", "ba") == ([None, None], 2)
    pair = audit.Pair("șț", "șxț")
    assert pair.forward == [0, 1, 3, 4]
    assert pair.reverse == [0, 1, None, 2, 3]
    assert pair.reach == [1, 1, 1, 1]
    assert audit.project(pair.forward, 2, 4) == (3, 5)
    assert audit.project(pair.forward, 0, 4) is None
    assert audit.project(pair.reverse, 2, 3) is None
    assert audit.Pair("unu doi", "un udoi").intact == []
    assert audit.Pair("ab", "abc").intact == []
    assert audit.Pair("abc", "abc").reach == [0, 0, 0]


def test_repeated_id_elsewhere_cannot_rescue_lost_occurrence():
    pair = audit.Pair("ab ab", "x ab ab")
    events = audit.occurrences(pair, [(0, 2, 7), (3, 5, 7)], [(5, 7, 7)])
    assert events["survived"] == events["lost_context"] == 1
    assert events["lost_edit"] == events["gained_context"] == 0
    assert pair.reach == [1, 2, 3, 4, 5]


def test_nested_tree_excludes_ordinary_and_coverage_ids():
    tok = SimpleNamespace(
        cutoff=3, rules=[(0, 1), (3, 2), (1, 2)], _pieces=[b"a", b" ", b"b", b"a ", b"a b", b" b"]
    )
    seq = audit.spans(tok, [4, 5, 0], "a b ba")
    tree = audit.learned(tok, seq, limit=5)
    assert tree == {(0, 2, 3), (0, 3, 4)}
    assert audit.learned(tok, seq, limit=4) == {(0, 2, 3)}
    assert audit.multiword(tree, [(0, 1), (2, 3)]) == {(0, 3, 4)}
    with pytest.raises(ValueError, match="normalized input"):
        audit.spans(tok, [3], "a")


def test_change_spills_into_intact_word_and_evicts_unchanged_suffix():
    pair = audit.Pair("a b c", "a x c")
    old = [(0, 3, 7), (3, 5, 9)]
    new = [(0, 1, 1), (1, 3, 2), (3, 5, 9)]
    metrics, affected = audit.context(pair, old, new)
    assert affected == {(0, 1)}
    assert metrics["prefix_ids"] == 0
    assert metrics["rollback_bytes"] == metrics["reach_chars"] == 2
    assert metrics["invalidated"] == 2
    assert metrics["invalidated_edit"] == metrics["invalidated_stable"] == 1
    assert metrics["prefill"] == 3
    old = [(0, 1, 1), (1, 3, 4), (3, 5, 9)]
    metrics, affected = audit.context(pair, old, new)
    assert not affected
    assert metrics["id_edits"] == metrics["prefix_ids"] == 1
    assert metrics["invalidated"] == 2


@pytest.mark.parametrize(
    ("name", "text", "metric", "count"),
    [
        (COVERAGE[0], " ■", "coverage_rewrites", 1),
        (COVERAGE[1], " Č", "coverage_savings", 1),
        (REGIONAL, " 🎉", "coverage_savings", 2),
    ],
)
def test_real_coverage_repairs_and_append_replay(name, text, metric, count):
    pairs = [audit.Pair(text, text), audit.Pair("de la", "de pe")]
    model, rows = audit.model_rows(name, pairs)
    assert model["learned_rules"] == 16000
    same, edited = rows
    assert same[metric + "_standard"] == same[metric + "_variant"] == count
    assert same["rules_standard"] == same["roots_standard"] == same["final_invalidated"] == 0
    assert same["final_append_removed"] == 0
    assert edited["final_append_prefix"] >= edited["final_append_removed"]
    assert edited["final_invalidated"] > 0


def test_pooled_counts_match_the_independent_paired_archive():
    data = json.loads((audit.REPORT / "merges.json").read_bytes())
    assert data["synthetic_sha256"] == audit.sha(audit.DATA / "pairs.jsonl")
    assert (data["families"], data["draws"], data["seed"]) == (90, 5000, 20270101)
    models = data["models"]
    assert tuple(models) == source.SUPER and len(models) == 15
    archived = source.read_counts(source.REPORT / "counts.json.gz")
    ids = {row["id"] for row in source.load_rows() if row["relation"] == "equivalent"}
    indices = [i for i, uid in enumerate(archived["inputs"]["ids"]) if uid in ids]
    assert len(indices) == 450
    for name, model in models.items():
        assert model["label"] == display_name(name)
        t = model["totals"]
        assert (t["pairs"], t["intact_words"], t["normalized_equal"]) == (450, 3740, 45)
        topics = model["by_phenomenon"]
        assert len(topics) == 14 and topics["cedilla"]["final_invalidated"] == 0
        assert all(sum(row[k] for row in topics.values()) == v for k, v in t.items())
        for side in audit.SIDES:
            count = sum(archived["models"][name][side][i][0] for i in indices)
            extra = t["coverage_savings_" + side]
            assert count == t["final_" + side] == t["first_" + side] - t["rules_" + side] - extra
            assert t["coverage_rewrites_" + side] == 0
            assert extra == (20 if name == REGIONAL and side == "variant" else 0)
        for key in ("rules_", "roots_", "multi_"):
            for side, change in (("standard", "lost_"), ("variant", "gained_")):
                assert t[key + side] == t[key + "survived"] + t[key + change + "edit"] + t[key + change + "context"]
        for k in ("first_", "final_"):
            assert t[k + "standard"] == t[k + "prefix_ids"] + t[k + "invalidated"]
            assert t[k + "variant"] == t[k + "prefix_ids"] + t[k + "prefill"]
            assert t["common_bytes"] == t[k + "prefix_bytes"] + t[k + "rollback_bytes"]
            assert t[k + "invalidated"] == sum(t[k + "invalidated_" + x] for x in ("edit", "context", "stable"))
        for metric, estimate in audit.estimates(t).items():
            point, low, high = model["intervals"][metric]
            assert point == pytest.approx(estimate, abs=1e-7)
            assert low <= point <= high
    assert all(models[name]["totals"] == models[B96]["totals"] for name in COVERAGE)
    assert models[DEFAULT]["totals"]["rules_survived"] == 406
    assert models[DEFAULT]["learned_rules"] == 16000
    for topic in ("chat", "punctuation"):
        assert models[DEFAULT]["by_phenomenon"][topic]["coverage_savings_variant"] == 10


def test_rebuild_reports_and_detect_stale_output(monkeypatch, tmp_path):
    data = json.loads((audit.REPORT / "merges.json").read_bytes())
    svg, report = figure(data), markdown(data)
    labels = [node.text for node in ElementTree.fromstring(svg).findall("{*}text")]
    for key, model in data["models"].items():
        item = label_for(key)
        assert item.title in labels and item.detail in labels and model["label"] in report
    monkeypatch.setattr(audit, "benchmark", lambda: data)
    audit.main(["--check"])
    audit.main(["--out", str(tmp_path)])
    stale = tmp_path / "merges.svg"
    stale.write_bytes(b"stale")
    with pytest.raises(SystemExit):
        audit.main(["--check", "--out", str(tmp_path)])
    assert stale.read_bytes() == b"stale"

"""Check the G4 sensitivity replay against independently aggregated prompt scores."""

import json
import sys
from collections import Counter
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks import sensitivity_downstream as ds
from benchmarks.parallel import read_counts
from rai_superbpe.names import UNICODE, label_for


@pytest.fixture(scope="module")
def archive():
    return read_counts(ds.SOURCE)["runs"]


@pytest.fixture(scope="module")
def results():
    files = ds.artifacts()
    for name, content in files.items():
        assert (ds.DEST / name).read_bytes() == content.encode()
    ElementTree.fromstring(files["downstream.svg"])
    return json.loads(files["downstream.json"])


def test_seven_matched_runs_and_separate_contrasts(archive, results):
    assert set(results["runs"]) == set(ds.RUNS)
    for seed in ds.SEEDS:
        key = f"unicode-{seed}"
        assert archive[key]["rows"] == 96512
        assert results["runs"][key]["model"] == f"{label_for(UNICODE).title} · {seed}"
    for k, run in results["runs"].items():
        e, c = run["equivalent"], run["contrast"]
        rows = [r for r in archive[k]["answers"] if r["group"] == "equivalent"]
        assert len(rows) == 900
        assert sum(c.values()) == 100
        assert e["both"] + e["neither"] + e["flips"] == 450
        assert e["flips"] == e["lost"] + e["gained"]
        assert e["standard"] == e["both"] + e["lost"]
        assert e["variant"] == e["both"] + e["gained"]
        assert e["change_pp"]["estimate"] == round(100 * (e["gained"] - e["lost"]) / 450, 4)
        assert e["token_change"] == sum(r["input_tokens"] * (1 if r["side"] == "variant" else -1) for r in rows)
    assert [results["runs"][k]["equivalent"]["flips"] for k in ds.RUNS] == [50, 62, 53, 47, 60, 49, 52]
    assert results["runs"]["unicode-12"]["contrast"]["both"] == 8
    assert results["runs"]["unicode-12"]["equivalent"]["flips_at_unchanged_tokens"] == 19


@pytest.mark.parametrize("seed,expected", [("12", 1.5556), ("42", 1.1111)])
def test_paired_difference_resamples_families_once(archive, results, seed, expected):
    # Independently add the four signed score contributions per template.
    by_family = Counter()
    for model, sign in [(f"unicode-{seed}", 1), (f"rai-{seed}", -1)]:
        for r in archive[model]["answers"]:
            if r["group"] == "equivalent":
                by_family[r["family"]] += sign * r["correct"] * (1 if r["side"] == "variant" else -1)
    assert len(by_family) == 90
    values = [by_family[f] for f in sorted(by_family)]
    draws = np.random.default_rng(42).choice(values, size=(10_000, 90))
    ci = np.percentile(100 * draws.sum(axis=1) / 450, [2.5, 97.5]).round(4).tolist()
    comparison = results["comparisons"][seed]
    assert comparison["difference_in_differences_pp"] == {"estimate": expected, "interval": ci}
    assert comparison["flip_gap_pp"]["estimate"] == (-2.0 if seed == "12" else -2.4444)
    assert comparison["strict_difference_in_differences_pp"]["estimate"] == 0.6667


def test_pair_ids_survive_reordering_and_reject_broken_pairs(archive):
    rows = [r for r in archive["released"]["answers"] if r["group"] == "equivalent"]
    a = ds.paired(rows)
    b = ds.paired(reversed(rows))
    np.testing.assert_array_equal(a.change, b.change)
    np.testing.assert_array_equal(a.tokens, b.tokens)
    for bad in (rows[:-1], [*rows, rows[0]], [rows[0] | {"family": "other"}, *rows[1:]]):
        with pytest.raises(ValueError):
            ds.paired(bad)


def test_family_slope_refits_each_draw():
    x = np.array([[-1, 0, 1], [-1, 0, 2]])
    y = np.array([[1, 0, -1], [0, 1, 1]])
    draws = np.array([[0, 0], [1, 1], [1, 0]])
    estimate = ds.slope(x, y, draws)

    def fit(ix):
        return 100 * np.polyfit(x[ix].ravel(), y[ix].ravel(), 1)[0]

    assert estimate["estimate"] == pytest.approx(fit([0, 1]), abs=0.00005)
    expected = np.percentile([fit(ix) for ix in draws], [2.5, 97.5])
    assert estimate["interval"] == pytest.approx(expected, abs=0.00005)
    with pytest.raises(ValueError, match="constant"):
        ds.slope(np.zeros_like(x), y, draws)


def test_shared_baseline_recomputes_denominator_per_draw(results):
    a = np.array([[1, 0, 0], [1, 1, 1]])
    b = np.array([[1, 1, 0], [1, 1, 1]])
    target = ds.Outcomes(a, np.array([[0, 1, 0], [1, 1, 1]]), a, a)
    reference = ds.Outcomes(b, np.array([[1, 0, 0], [0, 1, 1]]), b, b)
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    shared = ds.shared_baseline(target, reference, 1, draws)
    assert shared["pairs"] == 4 and shared["families"] == 2
    expected = np.percentile([-100, 0, 100 / 3], [2.5, 97.5]).round(4).tolist()
    assert shared["variant_gap_pp"] == {"estimate": 0.0, "interval": expected}
    for seed, n in [("12", 117), ("42", 107)]:
        losses = results["comparisons"][seed]["both_standard_correct"]
        assert losses["pairs"] == n
        assert losses["target_flips"] - losses["reference_flips"] == 2


def test_check_rejects_stale_file_without_rewriting(tmp_path, monkeypatch):
    stale = tmp_path / "downstream.md"
    stale.write_bytes(b"stale")
    monkeypatch.setattr(ds, "DEST", tmp_path)
    monkeypatch.setattr(ds, "artifacts", lambda: {stale.name: "fresh"})
    monkeypatch.setattr(sys, "argv", ["sensitivity_downstream", "--check"])
    with pytest.raises(ValueError, match="differs"):
        ds.main()
    assert stale.read_bytes() == b"stale"

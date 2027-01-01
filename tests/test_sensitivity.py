"""Independent checks for paired rewrite estimates and design assumptions."""

import csv
import io
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import sensitivity as report
from benchmarks import sensitivity_stats as stats
from benchmarks.parallel import read_counts
from rai_superbpe import B96, DEFAULT, UNICODE
from rai_superbpe.names import RELEASE, label_for


def test_holm_and_pareto_ties():
    assert stats.holm([0.04, 0.01, 0.011, 0.9]) == pytest.approx([0.08, 0.04, 0.04, 0.9])
    x = [[1, 3], [2, 2], [2, 2], [2, 3], [3, 4], [3, 1]]
    assert stats.pareto(x).tolist() == [True, True, True, False, False, True]
    assert stats.pareto([x, x[::-1]])[1].tolist() == stats.pareto(x)[::-1].tolist()
    with pytest.raises(ValueError):
        stats.holm([0.5, 1.1])
    with pytest.raises(ValueError):
        stats.pareto([[1, np.nan]])


def test_tost_stratified_mean():
    # Two equal-weight strata with sample variance 2 each. Standard error is sqrt(1/2).
    result = stats.tost([-2, 0, 0, 2], ["a", "a", "b", "b"], [0.1, 3])
    assert result["df"] == pytest.approx(2)
    assert result["se"] == pytest.approx(np.sqrt(0.5))
    assert result["ci90"] == pytest.approx(np.array([-1, 1]) * 2.91998558 / np.sqrt(2))
    assert [t["equivalent"] for t in result["tests"]] == [False, True]
    assert stats.tost([1, 1], ["a", "a"])["tests"] == []
    with pytest.raises(ValueError):
        stats.tost([1, 1], ["a", "b"])


def test_random_intercept_and_zero_boundary():
    fit = stats.random_intercept([[0, 2], [2, 4], [2, 4], [4, 6]], ["a", "a", "b", "b"])
    assert fit["components"] == pytest.approx(
        {"topic": 1, "tokenizer": 1, "interaction": 0, "family": 2, "residual": 0}
    )
    fit = stats.random_intercept([[1, -1], [-1, 1]], ["a", "a"])
    assert fit["components"]["family"] == 0
    assert fit["components"]["residual"] == pytest.approx(2)
    with pytest.raises(ValueError):
        stats.random_intercept([[0, 1]], ["a"])


def test_rewrite_costs_keep_both_sides_together():
    q = stats.quantities(
        np.array([[2], [2]]),
        np.array([[1], [3]]),
        np.array([[1, 1], [2, 1]]),
        np.eye(2, dtype=int),
        np.array([[2, 0], [0, 2]]),
    )
    assert q["net"].ravel().tolist() == [0, -1, 1]
    assert q["absolute"].ravel().tolist() == [1, 1, 1]
    assert q["longer_pct"].ravel().tolist() == [50, 0, 100]
    assert q["overhead_pp"].ravel() == pytest.approx([50, -50, 200])


@pytest.mark.parametrize("required", [DEFAULT, UNICODE])
def test_archive_rejects_changed_controls(required):
    archive = read_counts(stats.REPORT / "counts.json.gz")
    archive["models"][B96]["standard"][0][0] += 1
    with pytest.raises(ValueError, match="alias"):
        stats.analyse(archive)
    del archive["models"][required]
    with pytest.raises(ValueError, match="Missing tokenizer"):
        stats.analyse(archive)


def test_paired_archive_and_figures():
    data = stats.run()
    assert len(data["models"]) == 24
    assert data["reference"] == DEFAULT
    assert len(data["tests_use"]) == 22
    assert {DEFAULT, UNICODE} <= set(data["tests_use"])
    assert len(data["inference"]["wilcoxon"]) == 42
    assert sum(row["n"] for row in data["topics"].values()) == 450
    assert sum(row["families"] for row in data["topics"].values()) == 90
    default, base = (data["models"][k] for k in (DEFAULT, RELEASE))
    assert (default["standard"], default["variant"]) == (5740, 5873)
    assert (default["shorter"], default["same"], default["longer"]) == (72, 246, 132)
    assert (base["standard"], base["variant"]) == (6547, 6608)
    assert data["models"][B96] == data["models"][UNICODE]
    assert data["models"][UNICODE]["variant"] == 5893
    assert default["estimates"]["absolute"][0] == pytest.approx(337 / 450)
    assert data["frontier"][DEFAULT]["front"]
    assert not data["frontier"][UNICODE]["front"]
    assert sum(d["front"] for d in data["frontier"].values()) == 4
    assert base["default_minus_row"]["net"][0] == pytest.approx((133 - 61) / 450)
    _, lo, hi = base["default_minus_row"]["absolute"]
    assert lo < 0 < hi
    assert all(r["extra_net"] > 0 for r in data["composition"]["without_topic"].values())
    for name, body in report.outputs(data):
        if name.endswith(".svg"):
            assert ET.fromstring(body).tag.endswith("svg")
            if name != "pilot.svg":
                assert label_for(DEFAULT).title in body
        if name == "summary.csv":
            assert len(list(csv.DictReader(io.StringIO(body)))) == 24 * 16
        assert (report.DEST / name).read_bytes() == body.encode()

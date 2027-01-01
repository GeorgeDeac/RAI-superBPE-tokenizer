"""Audit vocabulary statistics and reproduce the frozen report offline."""

import csv
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from benchmarks import utilization as study
from rai_superbpe import REGIONAL, load


def test_uniform_observed_vs_capacity_and_imbalance():
    row = study.distribution([0, 0, 3, 3])
    assert row["tokens"] == 6 and row["seen"] == row["unseen"] == 2
    assert row["used_pct"] == 50 and row["rare_tokens"] == 6
    assert row["gini"] == 0.5 and row["top_1pct_mass_pct"] == 50
    assert row["renyi_observed"] == pytest.approx(1)
    assert row["renyi_capacity"] == pytest.approx(0.5)
    assert row["effective_shannon"] == row["effective_renyi"] == 2


def test_renyi_power_and_rare_cutoffs():
    freqs = [0, 1, 9, 10, 99, 100]
    row = study.distribution(freqs)
    h = math.log2(sum((count / 219) ** 2.5 for count in freqs)) / -1.5
    assert row["renyi_bits"] == pytest.approx(h)
    assert row["effective_renyi"] == pytest.approx(2**h)
    assert row["renyi_observed"] == pytest.approx(h / math.log2(5))
    assert row["renyi_capacity"] == pytest.approx(h / math.log2(6))
    assert row["effective_renyi"] < row["effective_shannon"] < row["seen"]
    assert row["singletons"] == 1 and row["at_least_100"] == 1
    assert row["rare_1_9"] == 2 and row["rare_tokens"] == 10
    assert study.distribution([0, 2])["renyi_observed"] is None
    assert study.distribution([0, 2])["renyi_capacity"] == 0
    for invalid in ([], [0, 0], [-1, 3], [0.5], [[1]]):
        with pytest.raises(ValueError):
            study.distribution(invalid)


def test_reverse_binary_rules_account_for_shared_and_repeated_children():
    # 2 = 0 + 0, 3 = 2 + 1. ID 2 occurs both alone and inside ID 3.
    result = dict(study.prefixes(np.array([1, 0, 2, 3]), [(0, 0), (2, 1)], 2, [2, 3, 4]))
    assert result[4].tolist() == [1, 0, 2, 3]
    assert result[3].tolist() == [1, 3, 5]
    assert result[2].tolist() == [11, 3]
    with pytest.raises(ValueError):
        list(study.prefixes(np.array([1, 0]), [], 2, [1]))


def test_measurement_distinguishes_inputs_targets_and_evaluation():
    tok = load(study.RELEASE)
    docs = {p: ["Instituțiile publice."] for p in study.PANELS[:-1]}
    docs["train"] = ["În sat, în sat, în sat.", "Școala e aici."]
    meta, counts = study.measure_one(tok, docs, "test")
    expected = [tok.encode(s, add_special_tokens=False).ids for s in docs["train"]]
    for i, stop in ((-2, None), (-1, -1)):
        ids = [token for row in expected for token in row[:stop]]
        np.testing.assert_array_equal(counts[i], np.bincount(ids, minlength=96000))
    assert meta["controls"] == list(range(128))
    assert not counts[:, :128].any()


@pytest.fixture(scope="module")
def evidence():
    return study.archive(study.REPORT)


def test_frozen_sources_and_marginals(evidence):
    meta, counts = evidence
    assert set(counts) == set(study.ROSTER)
    assert meta["sources"]["train"]["nbytes"] == 1_571_728
    assert meta["sources"]["clean"]["nbytes"] == 93_176
    vectors = study.pooled(counts[REGIONAL])
    assert vectors["train"].sum() == 269_095
    assert vectors["lookups"].sum() == 264_999
    assert np.count_nonzero(vectors["train"][96512:]) == 38
    assert vectors["train"][96512:].sum() == 45
    assert np.count_nonzero(vectors["lookups"][96512:]) == 37
    assert vectors["clean"][vectors["lookups"] < 10].sum() == 8461
    assert vectors["public"].sum() == 2_236_619
    assert np.count_nonzero(vectors["public"]) == 62586
    with (study.REPORT / "marginal.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert all(int(r["added"]) > 0 and int(r["saved"]) >= 0 for r in rows)
    assert all(r["panel"] != "lookups" for r in rows)
    last = next(r for r in rows if r["panel"] == "regional" and r["after_ids"] == "98304")
    assert int(last["saved"]) == 108418 and int(last["added"]) == 512
    assert float(last["saved_per_1000"]) == pytest.approx(108418 * 1000 / 512)
    assert float(last["saved_pct_per_1000"]) == pytest.approx(108418 * 100000 / (512 * 756513))


def test_check_rebuilds_every_table_and_figure():
    study.main(["--check"])
    for file in ("marginal.svg", "exposure.svg", "utilization.svg"):
        root = ET.parse(study.REPORT / file).getroot()
        assert root.findtext("{*}title") and root.findtext("{*}desc")
        assert "SuperBPE B Unicode + regional" in "".join(root.itertext())


def test_failed_digest_and_frozen_output_protection(evidence):
    meta, counts = evidence
    modified = counts[REGIONAL].copy()
    modified[0, 128] += 1
    with pytest.raises(ValueError, match="Invalid ID counts"):
        study.validate(meta, {**counts, REGIONAL: modified})
    with pytest.raises(SystemExit):
        study.main(
            [
                "--extra-checkpoint",
                "dummy",
                "--out",
                str(study.REPORT),
                "--train",
                "t",
                "--extra-domains",
                "d",
            ]
        )
    with pytest.raises(SystemExit):
        study.main(["--measure", "--check"])


def test_render_only_updates_markdown_and_figures(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "REPORT", tmp_path)
    monkeypatch.setattr(study, "archive", lambda folder: (folder, "sample"))
    (tmp_path / "metrics.csv").write_bytes(b"frozen")

    def render(folder, data):
        assert folder == tmp_path and data == "sample"
        return {"summary.md": "Updated", "chart.svg": "<svg/>", "metrics.csv": "changed"}

    monkeypatch.setattr(study, "render", render)
    study.main(["--render"])
    assert (tmp_path / "summary.md").read_bytes() == b"Updated"
    assert (tmp_path / "chart.svg").read_bytes() == b"<svg/>"
    assert (tmp_path / "metrics.csv").read_bytes() == b"frozen"
    assert len(list(tmp_path.iterdir())) == 3
    for options in (["--out", str(tmp_path)], ["--measure"], ["--check"], ["--extra-checkpoint", "dummy"]):
        with pytest.raises(SystemExit):
            study.main(["--render", *options])

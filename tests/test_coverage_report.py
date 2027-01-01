"""Recheck the seed comparison using the compact, text-free measurements."""
from statistics import mean
from xml.etree import ElementTree

import pytest

from benchmarks.common import EXPERIMENT, read
from benchmarks.coverage_report import BASES, REPORT, SEEDS, figure
from rai_superbpe import REGIONAL
from rai_superbpe.names import label_for


def test_paired_coverage_proxy():
    report = read(REPORT / "proxy.json")
    assert not report["smoke"] and report["inputs"] == read(EXPERIMENT / "proxy.json")["inputs"]
    models = report["models"]
    assert REGIONAL not in models and REGIONAL + "-composed" not in models
    for suffix in ("", "-composed"):
        ref, reuse, unicode = [models[key + suffix] for key in BASES]
        for row in (ref, reuse, unicode):
            assert [r["seed"] for r in row["runs"]] == SEEDS
            assert row["mean_bpb"] == mean(r["bpb"] for r in row["runs"])
        for row in (reuse, unicode):
            delta = row["vs_b"]
            assert delta["reference"] == BASES[0] + suffix
            assert delta["delta_bpb"] == pytest.approx(row["mean_bpb"] - ref["mean_bpb"])
        for b, r, u in zip(ref["runs"], reuse["runs"], unicode["runs"], strict=True):
            assert b["tokens"] == r["tokens"] == u["tokens"] + report["unicode_usage"]["train"]["occurrences"]
            assert b["parameters"] == r["parameters"] == u["parameters"] - 512 * 256
    expected = figure(report)
    labels = {node.text for node in ElementTree.fromstring(expected).findall("{*}text")}
    assert {label_for(key).title for key in BASES} <= labels
    assert label_for(REGIONAL).title not in labels
    assert expected == (REPORT / "quality.svg").read_text(encoding="utf-8")

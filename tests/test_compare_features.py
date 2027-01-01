"""Independent checks for the all-tokenizer follow-up comparisons."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks.common import read
from benchmarks.compare_common import DEST, ROSTER, SHOW, name, short
from benchmarks.compare_features import COUNTS, examples, score, validate
from benchmarks.compare_features_report import reports
from benchmarks.compare_features_stats import paired, rank, short_probes, throughput
from benchmarks.parallel import ALL, read_counts
from rai_superbpe import DEFAULT, REGIONAL, UNICODE, load
from rai_superbpe.names import RELEASE


def test_roster_and_competition_ranks():
    assert DEFAULT == REGIONAL
    assert len(set(ALL)) == len({name(k) for k in ALL}) == 68
    assert len(set(ROSTER)) == len({short(k) for k in ROSTER}) == 29
    assert {REGIONAL, UNICODE} <= set(SHOW) <= set(ROSTER) <= set(ALL)
    values = {k: {"total": t} for k, t in zip("dcba", [2, 1, 1, 4], strict=True)}
    assert rank(values, "total") == {"b": 1, "c": 1, "d": 3, "a": 4}
    assert rank(values, "total", True) == {"a": 1, "d": 2, "b": 3, "c": 3}


def test_pooled_absolute_is_distinct_from_net_and_mean_percentage():
    row = paired(np.array([1, 9]), np.array([3, 7]))
    assert row["absolute"] == row["p95"] == 2
    assert row["net"] == row["growth"] == 0
    assert row["relative"] == 40
    assert row["both"] == 20


def test_reencode_default_and_validate_prior_evidence():
    data = read_counts(DEST / COUNTS)
    rows, groups = examples()
    validate(data, rows, groups)
    for model in (DEFAULT, UNICODE):
        tok = load(model)
        for key, texts in groups.items():
            assert score(tok, texts, set()) == data["models"][model][key]
    data["models"][UNICODE]["technical"]["counts"][0] += 1
    with pytest.raises(ValueError, match="Different technical holdout"):
        validate(data, rows, groups)
    data["models"][UNICODE]["technical"]["counts"][0] -= 1
    data["models"][DEFAULT]["rai108"]["counts"][5] += 1
    with pytest.raises(ValueError, match="disagrees with rai108"):
        validate(data, rows, groups)


def test_rewrites_and_decoding_eligibility():
    data = read(DEST / "features.json")
    full, other = (data[key] for key in ("rewrites", "without_cedilla"))
    for table, n in [(full, 450), (other, 405)]:
        assert len(table) == 68
        assert table[DEFAULT]["absolute"] == 337 / n and rank(table, "absolute")[DEFAULT] == 1
        assert table[UNICODE]["absolute"] == 347 / n and rank(table, "absolute")[UNICODE] == 2
        assert table[UNICODE]["both"] - table[DEFAULT]["both"] == 20
        assert table[UNICODE]["default_diff_ci"][1] < 0 < table[UNICODE]["default_diff_ci"][2]
        assert table[DEFAULT]["front"] and table[DEFAULT]["default_diff_ci"] == [0, 0, 0]
        assert sum(r["absolute"] == 347 / n for r in table.values()) == 4
        for r in table.values():
            if r["loss"] or r["unk"]:
                assert "front" not in r and "frequency" not in r
            else:
                assert r["front"] == (
                    not any(
                        not (t["loss"] or t["unk"])
                        and t["absolute"] <= r["absolute"]
                        and t["both"] <= r["both"]
                        and (t["absolute"] < r["absolute"] or t["both"] < r["both"])
                        for t in table.values()
                    )
                )
    assert rank(full, "relative")[DEFAULT] == 23
    assert full[DEFAULT]["changed"] == 45 and other[DEFAULT]["changed"] == 0
    assert full["lab-unigram-32k-aug5"]["unk"] == 60
    assert full["neurograf-80k"]["absolute"] == 765 / 450
    assert other["neurograf-80k"]["absolute"] == 368 / 405
    _, lo, hi = full[RELEASE]["default_diff_ci"]
    assert lo < 0 < hi


def test_probe_ranks_and_endpoints():
    prompts, digits, tech = short_probes(read_counts(DEST / COUNTS)["models"])
    assert rank(prompts, "after")[DEFAULT] == rank(tech, "total")[DEFAULT] == 4
    assert rank(prompts, "absolute")[DEFAULT] == 27
    assert prompts[DEFAULT]["absolute"] == 84 / 108
    assert sum(r["single"] == 1000 for r in digits.values()) == 16
    assert sum(r["single"] == 0 for r in digits.values()) == 37
    assert digits[DEFAULT]["single"] == 1000 and digits[RELEASE]["single"] == 0
    assert tech[DEFAULT]["total"] == 474 and min(t["total"] for t in tech.values()) == 465
    timing = throughput()
    for table in (prompts, digits, tech):
        assert table[DEFAULT] == table[UNICODE]
    assert len(timing["models"]) == 59 and int(timing["workers"]) == 6
    assert timing["models"][DEFAULT]["tokens"] == 58431
    assert timing["models"][UNICODE]["tokens"] == 58514
    assert rank(timing["models"], "encode_MBps", True)[DEFAULT] == 6
    assert rank(timing["models"], "decode_MBps", True)[DEFAULT] == 8


def test_regenerated_text_and_svg_match_repository():
    rows, _ = examples()
    for file, body in reports(read_counts(DEST / COUNTS), rows).items():
        assert body.encode() == (DEST / file).read_bytes()
        if file.endswith(".svg"):
            root = ET.fromstring(body)
            assert root.findtext("{*}title") and root.findtext("{*}desc")
            labels = {n.text for n in root.findall("{*}text")}
            assert {short(DEFAULT), short(UNICODE)} <= labels

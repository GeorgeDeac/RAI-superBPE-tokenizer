"""Cross-check aligned premiums without external models, archives or network access."""

import csv
from xml.etree import ElementTree

import pytest

from benchmarks import premiums as bench
from benchmarks.common import read, sha
from rai_superbpe import DEFAULT, UNICODE


def records(file):
    with (bench.DEST / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_script_repeats_english_and_pools_bytes_before_dividing():
    def row(size, tokens, normalized):
        return {"input_bytes": size, "tokens": tokens, "normalized_bytes": normalized, "docs": 2, "changed": 1}

    rows = {
        (bench.EN, DEFAULT): row(10, 4, 8),
        ("one", DEFAULT): row(10, 8, 10),
        ("two", DEFAULT): row(30, 4, 28),
    }
    result = bench.premiums(rows, ["one", "two"], DEFAULT)
    assert result["byte_premium"] == 2
    assert result["token_premium"] == 1.5
    assert result["relative_tokens_per_byte"] == 0.75
    assert result["normalized_byte_premium"] == 38 / 16
    assert result["normalized_relative_tokens_per_byte"] == pytest.approx((12 / 38) / (4 / 8))


def test_every_side_uses_its_own_models_english_counts():
    table = records("premiums.csv")
    lookup = {(row["language"], row["model"]): row for row in table}
    assert len(lookup) == len(table) == 204 * 16
    original = bench.board.original_rows()
    for (lang, model), row in lookup.items():
        en = lookup[bench.EN, model]
        assert int(row["docs"]) == 2009
        assert row["input_bytes"] == lookup[lang, DEFAULT]["input_bytes"]
        relative_bytes = int(row["input_bytes"]) / int(en["input_bytes"])
        relative_tokens = int(row["tokens"]) / int(en["tokens"])
        assert float(row["byte_premium"]) == pytest.approx(relative_bytes)
        assert float(row["token_premium"]) == pytest.approx(relative_tokens)
        assert float(row["relative_tokens_per_byte"]) == pytest.approx(relative_tokens / relative_bytes)
        if model in bench.CONTROL:
            assert not any(row[k] for k in row if k.startswith("normalized_"))
        else:
            assert int(row["tokens"]) == original[lang, model]["tokens"]
            assert int(row["normalized_bytes"]) == original[lang, model]["normalized_bytes"]
            nbp = int(row["normalized_bytes"]) / int(en["normalized_bytes"])
            assert float(row["normalized_byte_premium"]) == pytest.approx(nbp)
            assert float(row["normalized_relative_tokens_per_byte"]) == pytest.approx(relative_tokens / nbp)
    assert lookup["kas_Deva", DEFAULT]["input_bytes"] == "619681"
    assert lookup["kas_Deva", DEFAULT]["normalized_bytes"] == "635191"
    assert lookup[bench.RO, DEFAULT]["tokens"] == "47965"
    assert lookup[bench.EN, DEFAULT]["tokens"] == "45994"
    assert lookup[bench.EN, "gemma4"]["tokens"] == "52995"


def test_replay_and_article_intervals_match_parallel_study(monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("The offline replay must use only saved counts")

    monkeypatch.setattr(bench, "measure", offline)
    monkeypatch.setattr(bench, "load", offline)
    bench.main(["--check"])
    summary = read(bench.DEST / "summary.json")
    assert summary["regional_counts_sha256"] == sha(bench.DEST / bench.SAMPLES)
    assert summary["normalized_byte_total_differs"] == 33
    bootstrap = summary["bootstrap"]
    assert (bootstrap["articles"], bootstrap["draws"], bootstrap["seed"]) == (562, 10000, 42)
    parallel = read(bench.PARALLEL.parent / "summary.json")["corpora"]["flores"]["models"]
    paired = bootstrap["estimates"]
    assert set(paired) == set(bench.FOCUS)
    for model in bench.MODELS:
        expected = [1 + value / 100 for value in parallel[model]["gap"]]
        assert paired[bench.RO]["models"][model]["token_premium"] == pytest.approx(expected, abs=0.000001)
        assert paired[bench.EN]["models"][model]["relative_tokens_per_byte"] == [1, 1, 1]
    assert paired[bench.RO]["models"][DEFAULT]["relative_tokens_per_byte"] == [0.877689, 0.872244, 0.883284]
    assert paired["srp_Cyrl"]["saved_vs_unicode_pct"] == [21.141334, 20.981041, 21.298623]
    assert set(paired["ukr_Cyrl"]["models"]) == {DEFAULT, UNICODE}


def test_script_partition_and_reference_selection():
    summary = read(bench.DEST / "summary.json")
    models = summary["models"]
    scripts = records("scripts.csv")
    assert len(scripts) == 29 * 16
    for model in bench.MODELS:
        rows = [r for r in scripts if r["model"] == model]
        assert sum(int(row["variants"]) for row in rows) == 204
        assert sum(int(row["tokens"]) for row in rows) == models[model]["total_tokens"]
        assert sum(int(row["changed"]) for row in rows) == models[model]["changed"]
    assert models[DEFAULT]["total_tokens"] == 42164138
    assert models[DEFAULT]["below_english_rate"] == 1
    assert models["gemma4"]["total_tokens"] == 20639725
    assert models["o200k"]["shortest"] == 87
    chart = ElementTree.parse(bench.DEST / "premiums.svg")
    labels = [point.findtext("{*}title") for point in chart.findall("{*}circle")]
    assert len(set(labels)) == len(labels) == 204 * 3
    for model in (DEFAULT, "gemma4", "o200k"):
        assert sum(label.startswith(bench.name(model) + " · ") for label in labels) == 204
    regional = ElementTree.parse(bench.DEST / "regional.svg")
    text = {node.text for node in regional.findall("{*}text")}
    assert {bench.name(DEFAULT), "Romanian", *bench.REGION.values()} <= text


def test_rejects_missing_rows_or_mismatched_counts():
    _, rows, counts = bench.evidence()
    data = records(bench.SAMPLES)
    with pytest.raises(ValueError, match="number of regional rows"):
        bench.intervals(bench.csv_text(data[1:]), rows, counts)
    data[0]["ron_Latn_bytes"] = str(1 + int(data[0]["ron_Latn_bytes"]))
    with pytest.raises(ValueError, match="Unmatched bytes totals on ron_Latn"):
        bench.intervals(bench.csv_text(data), rows, counts)


def test_wrong_archive_is_rejected_before_encoding(tmp_path):
    path = tmp_path / "flores.tgz"
    path.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="Digest mismatch"):
        bench.measure(path, {}, {})


def test_check_refuses_stale_output_without_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "DEST", tmp_path)
    monkeypatch.setattr(bench, "render", lambda path: {"premiums.csv": "changed"})
    output = tmp_path / "premiums.csv"
    output.write_bytes(b"saved")
    with pytest.raises(ValueError, match="premiums.csv differs"):
        bench.main(["--check"])
    assert output.read_bytes() == b"saved"

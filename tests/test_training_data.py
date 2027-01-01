"""Check the published dataset breakdown without fetching any of the corpora."""
import hashlib
from xml.etree import ElementTree

import pytest

from benchmarks.common import ROOT, read, sha
from benchmarks.training_data import CONTEXT, DATASETS, chart, section, table_rows, totals, validate
from rai_superbpe import B96, MODELS, REGIONAL, UNICODE
from rai_superbpe.names import COVERAGE
from training.trace_sources import key, summarize


def test_training_trace_matches_artifacts_and_reports():
    data = read(CONTEXT / "training-sources.json")
    validate(data)
    expected = {"quota": (515238, 1998021121, 2051640822), "ro70": (506014, 1998030232, 2053168322),
                "ro48": (469255, 1998060152, 2038760935)}
    guide = (ROOT / "docs/training-data.md").read_text(encoding="utf-8")
    for recipe, record in data["mixes"].items():
        rows = record["sources"]
        assert tuple(totals(rows).values()) == expected[recipe]
        block = guide.split(f"<!-- {section(recipe)} -->")[1].split(f"<!-- /{section(recipe)} -->")[0]
        for row in table_rows(rows):
            assert "| " + " | ".join(row) + " |" in block
        assert record["framed_sha256"] in (ROOT / "docs/training.md").read_text(encoding="utf-8")
    for recipe in ("quota", "ro70"):
        manifests = {p.parent.name: read(p) for p in MODELS.glob(f"{recipe}-*/manifest.json")}
        extensions = {name for name, m in manifests.items() if "coverage" in m or "regional" in m}
        assert len(manifests) - len(extensions) == 6
        assert extensions == {
            name for name in (*COVERAGE, REGIONAL) if name.startswith(recipe + "-")
        }
        for manifest in manifests.values():
            if "coverage" in manifest:
                parent = manifests[B96]
                for field in ("train_sha256", "stage1_sha256", "rules_sha256"):
                    assert manifest[field] == parent[field]
            assert manifest["documents"] == expected[recipe][0]
            assert manifest["sample_sha256"] == read(CONTEXT / (recipe + ".json"))["sha256"]
    assert data["proxy"]["sources"]["fineweb2"] == {"windows": 4096, "utf8_bytes": 1571728}
    assert data["proxy"]["distinct_parents"] == 4096
    assert {k: m["shared_proxy_parents"] for k, m in data["mixes"].items()} == {
        "quota": 2300, "ro70": 4096, "ro48": 4096}


def test_regional_training_trace():
    source = MODELS / UNICODE / "manifest.json"
    parent = read(source)
    manifest = read(MODELS / REGIONAL / "manifest.json")
    for field in ("train_sha256", "stage1_sha256", "sample_sha256", "documents"):
        assert manifest[field] == parent[field]
    upgrade, regional = manifest["unicode_upgrade"], manifest["regional"]
    assert upgrade["source_manifest_sha256"] == sha(source)
    assert upgrade["source_rules_sha256"] == parent["rules_sha256"]
    assert upgrade["source_coverage"] == parent["coverage"]
    assert parent["vocab"] + upgrade["extra"] == regional["source_vocab"] == 97_792
    assert regional["source_vocab"] + regional["extra"] == manifest["vocab"] == 98_304

    vocab = ROOT / "reports/regional/vocab.json"
    assert regional["vocab_sha256"] == sha(vocab)
    assert regional["arm"] == "mixed"
    rows = read(vocab)["training"][regional["arm"]]
    assert set(rows) == {"ro", "de", "hu", "uk", "bg", "sr"}
    assert tuple(sum(row[key] for row in rows.values()) for key in ("articles", "characters", "bytes")) == (
        325, 2_281_407, 2_999_999
    )


def test_chart_displays_observed_shares():
    data = read(CONTEXT / "training-sources.json")
    svg = chart(data["mixes"])
    assert svg == (ROOT / "reports/figures/training-mix.svg").read_text(encoding="utf-8").strip()
    figure = ElementTree.fromstring(svg)
    assert len(figure.findall("{*}path")) == len(DATASETS)
    assert len(figure.findall("{*}g")) == 14  # No maths in the 70% sample.
    for value in ("35.62%", "29.38%", "20.00%", "10.00%", "5.00%"):
        assert value in {t.text for t in figure.findall("{*}text")}
    data["mixes"]["ro70"]["sources"]["maths"]["characters"] = 1
    with pytest.raises(ValueError):
        validate(data)


def test_trace_counts_utf8_and_repeated_parents():
    text = "Țară"
    digest, body = key(text), text.encode()
    rows = [("ro_web", text), ("outputs/full/capped/part.parquet", text),
            ("corpora/other_full/code/train.parquet", "x")]
    result = summarize(rows, {digest: "hplt2"}, {digest})
    assert result["sources"]["hplt2"] == dict(documents=2, characters=8, utf8_bytes=12)
    assert result["sources"]["code"] == dict(documents=1, characters=1, utf8_bytes=1)
    assert result["shared_proxy_parents"] == 1
    framed = b"".join(len(b).to_bytes(8, "big") + b for b in (body, body, b"x"))
    assert result["framed_sha256"] == hashlib.sha256(framed).hexdigest()
    for lookup in ({}, {digest: None}):
        with pytest.raises(ValueError, match="Missing or ambiguous"):
            summarize(rows, lookup, set())

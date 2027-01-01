"""Verify the compact G2 evidence offline. Only regeneration needs tokenizer-bakeoff."""
import csv
import xml.etree.ElementTree as ET
from statistics import mean

import numpy as np
import pytest

from benchmarks import coverage_g2 as g2
from benchmarks.common import ROOT, read, sha
from benchmarks.g2_audit import DEFAULT_B, PROFILES, local_name
from benchmarks.parallel import read_counts
from rai_superbpe import DEFAULT, MODELS


def test_count_split_code_points_once_even_when_one_token_straddles_two():
    pieces = [b"a\xc8", b"\x99\xf0", b"\x9f", b"\xa7", b"\xaa", "ț".encode()]
    assert g2.splits("aș🧪ț", pieces, "șț") == (2, 1)
    assert g2.splits("Șî", ["Ș".encode(), "î".encode()], "Șî") == (0, 0)
    with pytest.raises(ValueError, match="reconstruct"):
        g2.splits("ș", [b"s"], "ș")


def test_per_document_checks_detect_hidden_regressions_and_rate_changes():
    a = {k: np.zeros(3, dtype=np.int64) for k in g2.METRICS}
    b = {k: v.copy() for k, v in a.items()}
    a.update(tokens=np.array([9, 10, 5]), partial=np.array([0, 2, 2]))
    b.update(tokens=np.array([10, 10, 10]), partial=np.array([2, 0, 2]))
    checks = g2.document_comparison(a, b)
    assert checks["tokens"] == [2, 1, 0]
    assert checks["partial"] == [1, 1, 1]  # same total, different documents
    assert checks["fallback"] == [1, 0, 2]  # fewer tokens can raise the rate
    b["tokens"] = b["tokens"][:1]
    with pytest.raises(ValueError, match="Document counts"):
        g2.document_comparison(a, b)


def test_regional_rate_can_increase_only_with_fewer_tokens():
    base = {k: np.zeros(1, dtype=np.int64) for k in g2.METRICS}
    base.update(tokens=np.array([10]), partial=np.array([2]))
    shorter = {**base, "tokens": np.array([9])}
    data = {k: dict.fromkeys(g2.VARIANTS, row) for k, row in
            ((g2.B, base), (g2.UNICODE, shorter), (g2.REGIONAL, shorter))}
    assert g2.check_documents(data, g2.REGIONAL, g2.B)["normalised"]["fallback"] == [0, 0, 1]
    with pytest.raises(ValueError, match="regressed on fallback"):
        g2.check_documents(data, g2.UNICODE, g2.B)
    shorter["partial"] = np.array([3])
    with pytest.raises(ValueError, match="regressed on partial"):
        g2.check_documents(data, g2.REGIONAL, g2.B)


def test_registered_control_checks_document_order_unknowns_and_round_trips():
    row = {"tokens": np.array([4, 4]), "partial": np.array([2, 0]), "unknown": np.array([0, 1]),
           "inexact": np.array([0, 1]), "lossy": np.array([0, 0])}
    official = {"tokens": {"original": [4, 4]}, "roundtrip_failures": {"original": [1]},
                "partial_tokens": {"original": {"0": 2}}, "unk_tokens": {"original": {"1": 1}},
                "roundtrip_loose_failures": []}
    g2.verify_control({"original": row}, official)
    for metric in ("partial", "unknown", "inexact", "lossy"):
        changed = row[metric][::-1] if metric != "lossy" else np.array([0, 1])
        with pytest.raises(ValueError, match="registry replay"):
            g2.verify_control({"original": {**row, metric: changed}}, official)


@pytest.fixture(scope="module")
def evidence():
    with (g2.REPORT / "g2-domains.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return read(g2.REPORT / "g2.json"), rows


def test_provenance_and_independent_registry_replay(evidence):
    results, _ = evidence
    assert results["manifest_sha256"] == g2.MANIFEST
    assert results["registry_sha256"] == g2.REGISTRY
    assert (results["documents"], results["words"], results["romanian_diacritics"]) == (3806, 1899833, 540020)
    assert (results["seed"], results["replicates"]) == (20260101, 1000)
    assert DEFAULT == g2.REGIONAL and g2.SIZES[DEFAULT] == 98_304
    assert set(results["models"]) == set(g2.SIZES)
    prior = ROOT / "reports" / "g2-bakeoff"
    check = read(prior / "audit.json")
    audit = check["models"] | check["local_profiles"]
    with (prior / "summary.csv").open(encoding="utf-8", newline="") as stream:
        ready = {row["tokenizer"]: row for row in csv.DictReader(stream)}
    assert len(ready) == 57
    ids = {**g2.REGISTERED, **{key: name for name, key in PROFILES.items()}}
    for key, model in results["models"].items():
        assert model["vocab"] == g2.SIZES[key]
        assert model["registry_id"] == g2.REGISTERED.get(key)
        for file, digest in model["sha256"].items():
            assert sha(MODELS / key / file) == digest
        name = ids[key]
        assert ready[name]["source"] == ("registry" if key in g2.REGISTERED else "local")
        assert int(ready[name]["vocab"]) == model["vocab"]
        assert model["document_counts_sha256"] == audit[name]["document_counts_sha256"]
        assert model["normalised"]["splits"] == audit[name]["split_characters"]
        assert model["normalised"]["ro_splits"] == audit[name]["split_romanian_diacritics"]
        for v in g2.VARIANTS:
            assert model[v]["tokens"] == int(ready[name][v])
        for avg in ("macro", "pooled"):
            assert float(ready[name][avg + "_fr"]) == pytest.approx(model["normalised"][avg + "_fr"][0], abs=6e-8)
            for v, column, metric in (("normalised", "fallback", "fallback"), ("original", "original_fallback", "fallback"),
                                      ("stripped", "to_stripped", "overhead"), ("cedilla", "to_cedilla", "overhead")):
                values = [float(ready[name][f"{avg}_{column}_pct{s}"]) for s in ("", "_lo95", "_hi95")]
                assert values == pytest.approx(model[v][f"{avg}_{metric}_pct"], abs=1.1e-8)


def test_domain_counts_reproduce_every_headline_rate(evidence):
    results, rows = evidence
    assert len(rows) == len(g2.SIZES) * len(g2.VARIANTS) * 5
    for key, model in results["models"].items():
        base = {r["domain"]: int(r["tokens"]) for r in rows if r["model"] == key and r["variant"] == "normalised"}
        for v in g2.VARIANTS:
            total = model[v]
            group = [r for r in rows if r["model"] == key and r["variant"] == v]
            assert {r["domain"] for r in group} == {"books", "forums", "legal", "news", "wiki"}
            assert sum(int(r["docs"]) for r in group) == results["documents"]
            assert sum(int(r["words"]) for r in group) == results["words"]
            for k in (*g2.METRICS, "affected"):
                assert sum(int(r[k]) for r in group) == total[k]
            assert total["unknown"] == total["lossy"] == 0
            assert total["inexact"] == {"original": 289, "cedilla": 3375}.get(v, 0)
            assert total["ro_splits"] == int(key == g2.RELEASE and v != "stripped")
            for metric, num, den, scale, offset in [("fr", "tokens", "words", 1, 0),
                                                     ("fallback_pct", "partial", "tokens", 100, 0),
                                                     ("overhead_pct", "tokens", None, 100, 1)]:
                x = [int(r[num]) for r in group]
                y = [int(r[den]) if den else base[r["domain"]] for r in group]
                values = [scale * (a / b - offset) for a, b in zip(x, y, strict=True)]
                assert [float(r[metric]) for r in group] == pytest.approx(values, abs=1e-8)
                assert total["macro_" + metric][0] == pytest.approx(mean(values), abs=1e-8)
                pooled = scale * (sum(x) / sum(y) - offset)
                assert total["pooled_" + metric][0] == pytest.approx(pooled, abs=1e-8)


@pytest.mark.parametrize("field,reference", [("documents_vs_B", g2.B), ("documents_vs_unicode", g2.UNICODE)])
def test_per_document_counts_and_rates_on_every_spelling(evidence, field, reference):
    results, _ = evidence
    assert set(results[field]) == (set(PROFILES.values()) if reference == g2.B else {g2.REGIONAL})
    replay = read_counts(ROOT / "reports" / "g2-bakeoff" / "paired-counts.json.gz")["models"]
    counts = {local_name(k): replay[k] for k in (DEFAULT_B, *PROFILES)}
    for key, variants in results[field].items():
        assert set(variants) == set(g2.VARIANTS)
        for variant, metrics in variants.items():
            assert set(metrics) == {*g2.METRICS, "fallback"}
            for name, (better, same, worse) in metrics.items():
                assert better + same + worse == results["documents"]
                if key == g2.REGIONAL and name == "fallback":
                    assert 0 < worse <= metrics["tokens"][0]
                else:
                    assert worse == 0
            assert metrics["partial"][0] > 0
            assert (metrics["tokens"][0] > 0) == (key != g2.REUSE)
            a, b = counts[key], counts[reference]
            x, y = np.array(a[variant]), np.array(b[variant])
            assert metrics["tokens"][0] == np.count_nonzero(x < y)
            if variant in ("normalised", "original"):
                p, q = np.array(a["partial_" + variant]), np.array(b["partial_" + variant])
                assert metrics["partial"][0] == np.count_nonzero(p < q)
                delta = p * y - q * x
                assert metrics["fallback"] == [np.count_nonzero(c) for c in (delta < 0, delta == 0, delta > 0)]


def test_paired_contrasts_and_chart(evidence):
    results, rows = evidence
    replay = read(ROOT / "reports" / "g2-bakeoff" / "paired.json")
    comparisons = [{"model": local_name(p["candidate"]), "reference": local_name(p["reference"]),
                    **{k: v for k, v in p.items() if k not in ("candidate", "reference")}}
                   for p in replay["comparisons"]]
    assert len(comparisons) == len(results["paired"]) == 10
    assert all(p in comparisons for p in results["paired"])
    assert len({frozenset((p["model"], p["reference"])) for p in results["paired"]}) == 10
    for pair in results["paired"]:
        a, b = [results["models"][k]["normalised"] for k in (pair["model"], pair["reference"])]
        for avg in ("macro", "pooled"):
            rate = avg + "_fallback_pct"
            delta = pair[avg + "_fallback_delta_pp"]
            assert delta[0] == pytest.approx(a[rate][0] - b[rate][0], abs=1.1e-8)
            assert delta[1] <= delta[2]
        assert pair["pooled_savings_pct"][0] == pytest.approx(100 * (1 - a["tokens"] / b["tokens"]), abs=1e-8)
        if pair["reference"] == g2.B or pair["model"] == g2.REGIONAL:
            assert pair["macro_fallback_delta_pp"][2] < 0
            assert pair["macro_fallback_reduction_pct"][1] > 0
        if pair["model"] == g2.B and pair["reference"] == g2.RELEASE:
            for name in ("macro_fallback_delta_pp", "macro_fallback_reduction_pct"):
                assert pair[name] == replay[name]
            for avg in ("macro", "pooled"):
                assert pair[avg + "_savings_pct"] == replay[avg + "_token_savings_pct"]
    svg = (g2.REPORT / "g2.svg").read_text(encoding="utf-8")
    assert svg == g2.figure(results, rows)
    chart = ET.fromstring(svg)
    assert chart.attrib["role"] == "img"
    assert set(g2.LABELS.values()) <= {node.text for node in chart.findall("{*}text")}


def test_coverage_summary_matches_the_g2_replay(evidence):
    results, _ = evidence
    page = (g2.REPORT / "README.md").read_text(encoding="utf-8").replace("**", "")
    keys = (g2.B, g2.REUSE, g2.UNICODE, g2.REGIONAL)
    models = [results["models"][k] for k in keys]
    norm = [model["normalised"] for model in models]
    rows = [
        [g2.LABELS[k] for k in keys],
        [f"{model['vocab']:,}" for model in models],
        [f"{r['macro_fallback_pct'][0]:.4f}%" for r in norm],
        [f"{r['affected']:,}" for r in norm],
        [f"{r['splits']:,}" for r in norm],
        [f"{norm[0]['tokens'] - r['tokens']:,}" for r in norm],
    ]
    for fields in rows:
        assert "| " + " | ".join(fields) + " |" in page


def test_published_tables_match_data(evidence):
    results, _ = evidence
    report = (g2.REPORT / "g2.md").read_text(encoding="utf-8")
    for field, ref in (("documents_vs_B", g2.B), ("documents_vs_unicode", g2.UNICODE)):
        checks = results[field][g2.REGIONAL]
        assert checks["normalised"] == checks["original"] == checks["cedilla"]
        for variant, label in (("normalised", "Normalised, original or cedilla, each"), ("stripped", "Stripped")):
            row = checks[variant]
            counts = " | ".join(f"{n:,}" for n in (row["tokens"][0], *row["fallback"]))
            assert f"| {g2.LABELS[ref]} | {label} | {counts} |" in report
    for key, model in results["models"].items():
        n = model["normalised"]
        row = (f"| {g2.LABELS[key]} (`{key}`) | {model['vocab']:,} | {n['partial']:,} / {n['tokens']:,} | "
               f"{n['macro_fallback_pct'][0]:.4f}% | {n['pooled_fallback_pct'][0]:.4f}% | "
               f"{n['splits']:,} | {n['affected']:,} |")
        assert row in report
        original, cedilla, stripped = (model[k] for k in ("original", "cedilla", "stripped"))
        row = (f"| {g2.LABELS[key]} | {n['macro_fr'][0]:.5f} | {original['macro_fallback_pct'][0]:.4f}% | "
               f"{original['macro_overhead_pct'][0]:g}% | {cedilla['macro_overhead_pct'][0]:g}% | "
               f"{stripped['macro_overhead_pct'][0]:+.4f}% | {stripped['tokens']:,} |")
        assert row in report
    for pair in results["paired"]:
        delta = [f"{v:+.4f}".replace("-", "−") for v in pair["macro_fallback_delta_pp"]]
        savings = [f"{v:.4f}" if v else "0" for v in pair["pooled_savings_pct"]]
        assert (f"| {g2.LABELS[pair['model']]} vs {g2.LABELS[pair['reference']]} "
                f"| {delta[0]} [{delta[1]}, {delta[2]}] | "
                f"{savings[0]} [{savings[1]}, {savings[2]}] |") in report

"""FLORES+ replay, metric definitions and article-level inference, all offline."""

import csv
from itertools import combinations
from math import comb
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks.common import sha
from benchmarks.flores_plus import (
    DATA,
    EURO,
    LANGS,
    PROFILES,
    REGIONAL,
    REPORT,
    REUSE,
    UNICODE,
    B,
    archive_path,
    reference,
)
from benchmarks.parallel import read_counts
from rai_superbpe import DEFAULT, EXTERNAL, MODELS


def rows_for(tag):
    with (REPORT / f"{tag}.csv").open(encoding="utf-8", newline="") as src:
        return {r["tokenizer"]: r for r in csv.DictReader(src)}


def test_frozen_roster_and_aligned_additions():
    manifest, published = reference()
    data = read_counts(DATA / "frozen-counts.json.gz")
    more = read_counts(DATA / "additions-counts.json.gz")
    regional = read_counts(archive_path("regional"))
    inputs, models = data["inputs"], data["models"]
    assert inputs["pairs_sha256"] == more["pairs_sha256"] == manifest["pairs_sha256"]
    assert inputs["ids"] == [str(i) for i in range(1012)]
    assert len(inputs["article"]) == 1012 and set(inputs["article"]) == set(range(281))
    assert set(inputs) == {"article", "ids", "pairs_sha256", "ro", "en"}
    assert len(models) == 55 and models.keys() == published.keys()
    assert sum(m["source"] == "registry" for m in models.values()) == 54
    assert published[EURO]["status"] == "gated" and models[EURO]["source"] == "local-control"
    assert models[EURO]["files"]["tokenizer.json"] == EXTERNAL[EURO]["sha256"]
    assert set(more["models"]) == {REUSE, UNICODE}
    assert regional["pairs_sha256"] == manifest["pairs_sha256"]
    assert set(regional["models"]) == {REGIONAL}
    new = regional["models"][REGIONAL]
    assert PROFILES[REGIONAL][0] == DEFAULT and new["vocab_size"] == 98304
    for name, row in (more["models"] | regional["models"]).items():
        key, expected = PROFILES[name]
        assert row["source"] == "local-profile"
        assert row["files"]["manifest.json"] == expected == sha(MODELS / key / "manifest.json")
    for lang in LANGS:
        assert set(inputs[lang]) == {"words", "chars", "utf8_bytes"}
        assert models["utf8-bytes"][lang] == inputs[lang]["utf8_bytes"]
        base = np.array(models[B][lang])
        assert len(base) == 1012 and np.array_equal(base, more["models"][REUSE][lang])
        delta = base - np.array(more["models"][UNICODE][lang])
        assert delta.min() == 0 and delta.sum() == 6 and np.count_nonzero(delta) == 4
        savings = np.array(more["models"][UNICODE][lang]) - new[lang]
        assert savings.min() == 0 and len(savings) == 1012
        assert (savings.sum(), np.count_nonzero(savings)) == {"ro": (7, 6), "en": (2, 2)}[lang]


def test_extended_counts_reproduce_the_focused_savings_and_keep_frozen_rows():
    pytest.importorskip("scipy.stats")
    from benchmarks.flores_plus_stats import inputs_for

    _, models, published = inputs_for(True)
    frozen, extended = rows_for("frozen"), rows_for("extended")
    assert frozen.keys() == published.keys()
    assert extended.keys() == models.keys() == published.keys() | PROFILES.keys()
    for name, model in models.items():
        row = extended[name]
        for side in LANGS:
            ref, focus = np.array(model[side]), np.array(models[REGIONAL][side])
            assert int(row[side + "_tokens"]) == ref.sum()
            assert int(row[side + "_fewer"]) == (focus < ref).sum()
            assert int(row[side + "_more"]) == (focus > ref).sum()
            assert float(row[side + "_saved_pct"]) == pytest.approx(100 * (1 - focus.sum() / ref.sum()), abs=5.1e-7)
            if name in frozen:
                assert frozen[name][side + "_tokens"] == row[side + "_tokens"]


def test_pr_bootstrap_and_both_totals_for_every_row():
    pytest.importorskip("scipy.stats")
    from benchmarks.flores_plus_stats import inputs_for, pair_ratios, verify_pr

    inputs, models, published = inputs_for(False)
    matrix = np.column_stack(
        [inputs[s][k] for k in ("words", "chars") for s in LANGS] + [m[s] for m in models.values() for s in LANGS]
    )
    draws = pair_ratios(matrix)
    assert draws.shape == (1001, 55)
    local = {}
    check = rows_for("pr-check")
    assert check.keys() == published.keys()
    for i, (name, counts) in enumerate(models.items()):
        bounds = np.percentile(draws[1:, i], [2.5, 97.5])
        ratio = [round(float(x), 6) for x in (draws[0, i], *bounds)]
        local[name] = {"ro_tokens": sum(counts["ro"]), "en_tokens": sum(counts["en"]), "pair_ro_en": ratio}
        assert check[name]["match"] == "True"
    verify_pr(published, local)
    local[EURO]["pair_ro_en"][2] += 0.000001
    with pytest.raises(ValueError, match=EURO):
        verify_pr(published, local)


def test_pooled_rates_and_ties_in_article_blocks():
    pytest.importorskip("scipy.stats")
    from benchmarks.flores_plus_stats import article_sums, rank, rates

    # RO has 20% more words and 10% more tokens. Both tokenizers have the same gap.
    data = np.array([[6, 5, 35, 29, 6, 4, 12, 8], [6, 5, 25, 21, 5, 6, 10, 12], [4, 3, 10, 8, 3, 2, 4, 3]])
    sums = article_sums(data, [7, 7, 9])
    np.testing.assert_array_equal(sums[0], data[:2].sum(axis=0))
    metrics = rates(sums)
    assert metrics["ro_cr"][0, 0] == pytest.approx(60 / 11)
    assert metrics["ro_fr"][0, 0] == pytest.approx(11 / 12)
    assert metrics["gap_pct"][0, 0] == pytest.approx(10)
    assert metrics["to_pct"][0, 0] == pytest.approx(100 * (11 / 12 - 1))
    assert metrics["to_pct"][0, 0] == metrics["to_pct"][0, 1]
    rows = {k: {"ro_tokens": v, "en_tokens": 2, "both_tokens": v + 2} for k, v in enumerate([20, 20, 21])}
    rank(rows)
    assert [r["ro_rank"] for r in rows.values()] == [1, 1, 3]


@pytest.mark.parametrize(("tag", "size"), [("frozen", 55), ("extended", 58)])
def test_family_sizes_effects_and_roster_separation(tag, size):
    rows = rows_for(tag)
    stats = read_counts(REPORT / f"{tag}-tests.json.gz")
    assert len(rows) == size
    assert set(rows).intersection(PROFILES) == (set() if size == 55 else {REUSE, UNICODE, REGIONAL})
    assert all(r["focus"] == (B if size == 55 else REGIONAL) for r in rows.values())
    omnibus, pairs = stats["friedman"], stats["wilcoxon"]
    assert len(omnibus) == 6 and omnibus.keys() == pairs.keys()
    assert omnibus["gap_pct"] == omnibus["to_pct"]
    assert all(r["n"] == 281 and r["k"] == size and r["family"] == 6 for r in omnibus.values())
    expected = set(combinations(sorted(rows), 2))
    for tests in pairs.values():
        assert {(r["first"], r["second"]) for r in tests} == expected
        assert len(tests) == comb(size, 2)
        assert all(r["family"] == 6 * len(tests) and r["fewer"] + r["equal"] + r["more"] == 281 for r in tests)
    for tests in stats["languages"].values():
        assert tests.keys() == rows.keys() and all(v["family"] == 2 * size for v in tests.values())
    assert stats["languages"]["fr"][B]["rank_biserial"] < 0 < stats["languages"]["tokens"][B]["rank_biserial"]
    if tag == "extended":
        for key in ("ro_fr", "en_fr"):
            contrasts = {(t["first"], t["second"]): t for t in pairs[key]}
            assert contrasts[B, REUSE]["rank_biserial"] is None
            delta = contrasts[B, UNICODE]
            assert delta["equal"] == 277 and delta["p"] == 0.125 and delta["p_adj"] == 1
            regional = contrasts[UNICODE, REGIONAL]
            assert (regional["more"], regional["p"]) == {"ro_fr": (6, 0.03125), "en_fr": (2, 0.5)}[key]
            assert regional["fewer"] == 0 and regional["p_adj"] == 1
        assert tuple(int(rows[REGIONAL][s + "_rank"]) for s in ("ro", "en", "both")) == (8, 7, 5)
        assert tuple(int(rows[UNICODE][s + "_rank"]) for s in ("ro", "en", "both")) == (9, 8, 6)


def test_distinct_figure_rosters_and_stale_report():
    for name, count in (("overhead", 55), ("translation", 58)):
        root = ElementTree.parse(REPORT / f"{name}.svg").getroot()
        assert root.attrib["role"] == "img" and f"{count} tokenizers" in " ".join(root.itertext())
        assert ("SuperBPE B Unicode + regional" in " ".join(root.itertext())) == (name == "translation")
    pytest.importorskip("scipy.stats")
    from benchmarks.flores_plus_report import render

    with pytest.raises(ValueError, match="Stale"):
        render({"frozen.csv": "changed"}, check=True)

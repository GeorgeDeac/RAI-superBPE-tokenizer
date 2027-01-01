"""Paired tests, decoding, and archived study integrity without external model weights."""

import csv
import re
import xml.etree.ElementTree as ET
from itertools import product
from math import comb

import numpy as np
import pytest

from benchmarks.common import ROOT, read
from benchmarks.efficiency_report import REPORT, paired_index
from benchmarks.g2_audit import DEFAULT_B, REGIONAL, REUSE, UNICODE
from benchmarks.g2_audit import RELEASE as G2_BPE
from benchmarks.parallel import read_counts
from benchmarks.rai_context import TARGET, WIDTHS, completion_metrics, windows
from rai_superbpe import B96, DEFAULT, load
from rai_superbpe.names import COVERAGE, RELEASE, label_for


def test_effect_direction_exact_sign_flips_and_bonferroni():
    stats = pytest.importorskip("scipy.stats")
    from benchmarks.efficiency_stats import omnibus, paired_tests, signed_rank

    delta = [0, -1, 2, 2, 3, 5]
    ranks = stats.rankdata(np.abs(delta[1:]))
    observed = abs(ranks @ np.sign(delta[1:]))
    exact = np.mean([abs(ranks @ signs) >= observed for signs in product([-1, 1], repeat=5)])
    row = signed_rank(delta, 3)
    assert row["method"] == "exact" and row["p"] == exact and row["p_adj"] == min(1.0, exact * 3)
    assert row["rank_biserial"] == pytest.approx(observed / sum(ranks))
    assert signed_rank([0, 0], 2)["rank_biserial"] is None
    assert omnibus(np.ones((4, 3)), 2)["p_adj"] == 1
    sample = delta * 12
    assert signed_rank(sample, 1)["p"] == pytest.approx(stats.wilcoxon(sample, method="approx").pvalue, rel=1e-8)
    with pytest.raises(ValueError):
        paired_tests(["a", "b", "c"], [[1, 2, 0]], [1], [1])
    with pytest.raises(ValueError):
        signed_rank([np.nan], 1)


def test_paired_families_orientation_and_ties():
    stats = read(REPORT / "statistics.json")
    pairs = read_counts(REPORT / "pairs.json.gz")
    for group, k, blocks, n in (("g2", 57, 1, 3806), ("public", 68, 1, 3126), ("spelling", 3, 57, 3806)):
        family = blocks * 2 * comb(k, 2)
        assert len(pairs[group]) == family
        assert all(
            r["family"] == family and r["n"] == n == r["fewer"] + r["equal"] + r["more"] for r in pairs[group]
        )
        tests = stats[group].values() if group == "spelling" else [stats[group]]
        for test in tests:
            assert test["fr"]["k"] == test["cr"]["k"] == k
            assert test["fr"]["family"] == test["cr"]["family"] == 2 * blocks
            assert test["fr"]["kendall_w"] == pytest.approx(test["cr"]["kendall_w"])
    get = paired_index(pairs)
    for study, candidate, previous, fewer, equal in (
        ("public", DEFAULT, COVERAGE[1], 807, 2319),
        ("g2", REGIONAL, UNICODE, 815, 2991),
    ):
        row = get(study, candidate, previous)
        assert (row["fewer"], row["equal"], row["more"]) == (fewer, equal, 0)
        assert row["rank_biserial"] == -1
        assert get(study, candidate, previous, metric="cr")["rank_biserial"] == 1
    assert get("g2", REGIONAL, G2_BPE)["fewer"] == 3736
    assert get("spelling", "cedilla", "normalised", REGIONAL)["equal"] == 3806
    assert get("spelling", "stripped", "normalised", REGIONAL)["more"] == 2219
    assert get("g2", DEFAULT_B, G2_BPE)["fewer"] == 3725
    assert get("g2", DEFAULT_B, REUSE)["equal"] == 3806
    assert get("g2", DEFAULT_B, UNICODE)["more"] == 204
    assert get("g2", UNICODE, DEFAULT_B)["rank_biserial"] == -1
    assert get("g2", DEFAULT_B, UNICODE)["rank_biserial"] == 1
    assert get("g2", UNICODE, DEFAULT_B, metric="cr")["rank_biserial"] == 1
    assert get("spelling", "cedilla", "normalised", DEFAULT_B)["p_adj"] == 1
    assert get("spelling", "stripped", "normalised", DEFAULT_B)["more"] == 2115


def test_decoder_cohorts_and_permutation_units():
    stats = read(REPORT / "statistics.json")["correlations"]
    assert COVERAGE[1] in stats["coverage"]["models"] and DEFAULT not in stats["coverage"]["models"]
    for key, n, permutations in (("historical", 16, 24**4), ("superbpe", 12, 6**4), ("coverage", 5, 120)):
        s = stats[key]
        assert len(s["models"]) == n
        assert s["scores"]["mean"]["permutations"] == permutations
        assert all(not name.endswith("-composed") for name in s["models"])
        for row in s["models"].values():
            assert row["mean"] == pytest.approx((row["42"] + row["73"]) / 2)
            assert row["cr"] * row["tokens"] == pytest.approx(89084)
    scipy = pytest.importorskip("scipy.stats")
    from benchmarks.efficiency_stats import association

    test = association([4, 1, 2, 2], [1, 2, 3, 4], [[0, 1], [2, 3]])
    assert test["rho"] == pytest.approx(scipy.spearmanr([4, 1, 2, 2], [1, 2, 3, 4]).statistic)
    assert test["permutations"] == 4 and test["p"] == 1
    with pytest.raises(ValueError):
        association([2, 1], [3, 4], [[0], [0]])


def test_stop_clipping_and_repeated_fourgrams():
    assert completion_metrics([3] * 7 + [0, 4], [3] * 5, 0) == {
        "generated": 7,
        "eos": True,
        "exact": False,
        "grams": 4,
        "repeated": 3,
        "overlap": 2,
    }
    assert completion_metrics([0, 1], [1], 0)["generated"] == 0
    assert completion_metrics([1, 2], [1, 2], 0)["exact"]


def test_native_targets_and_standalone_prompt_counts():
    docs = read(REPORT / "rai-context.json")["documents"]
    prompts = read(REPORT / "denominators.json")["prompts"]
    assert {B96, *COVERAGE, DEFAULT, RELEASE} <= set(prompts["models"])
    assert len(prompts["models"]) == 17 and len(docs) == 72
    assert [sum(prompts["models"][DEFAULT][str(w)]) for w in WIDTHS] == [15652, 62685, 125676, 242465]
    samples = windows()
    native = load(RELEASE)
    stats = read(REPORT / "statistics.json")
    for width in map(str, WIDTHS):
        repeated = []
        for i, ((meta, prompt, target), doc) in enumerate(zip(samples, docs, strict=True)):
            assert all(doc[k] == v for k, v in meta.items())
            assert len(target) == TARGET and len(prompt) == max(WIDTHS)
            if native.decode(target, False) in native.decode(prompt[-int(width) :], False):
                repeated.append(i)
        assert repeated == prompts["target_in_prompt"][width]
        assert repeated == [i for i, d in enumerate(docs) if d["runs"][width]["exact"]]
        values = stats["context"][width]
        assert values["bpb"] == pytest.approx(
            sum(d["runs"][width]["bits"] for d in docs) / sum(d["nbytes"] for d in docs)
        )
        assert stats["without_repeats"][width]["n"] == 71 and stats["without_repeats"][width]["exact"] == 0
        assert all(len(v[width]) == 72 for v in prompts["models"].values())


def test_efficiency_figures_and_generation_table_are_visible_in_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    visible = re.sub(r"<details>.*?</details>", "", readme, flags=re.DOTALL)
    charts = ("g2-rates", "g2-paired", "translation-rates", "compression-loss", "prompt-savings", "rai-context")
    for chart in charts:
        path = f"reports/figures/{chart}.svg"
        assert re.search(r"!\[[^\]]+\]\(" + re.escape(path) + r"\)", visible)
        svg = ET.parse(ROOT / path)
        assert svg.findtext("{*}title") and svg.findtext("{*}desc")
        for node in svg.iterfind(".//{*}text"):
            assert not re.search(r"(?<!SuperBPE )\b[BX]\b|\bbaseline\b", node.text)
    context = read(REPORT / "statistics.json")["context"]
    for w, row in context.items():
        metrics = " | ".join(f"{row[k]:.2f}%" for k in ("accuracy", "overlap", "repeated"))
        assert f"| {int(w):,} | {row['bpb']:.4f} | {metrics} |" in visible


def test_chart_values_follow_the_archived_counts():
    figures = ROOT / "reports/figures"

    def labels(name):
        return [t.text for t in ET.parse(figures / f"{name}.svg").findall("{*}text")]

    with (ROOT / "reports/g2-bakeoff/summary.csv").open(encoding="utf-8") as file:
        rows = {r["tokenizer"]: r for r in csv.DictReader(file)}
    for k in (DEFAULT_B, REUSE, UNICODE, REGIONAL, G2_BPE):
        for field in ("macro_cr", "macro_fr"):
            assert f"{float(rows[k][field]):.4f}" in labels("g2-rates")
    denominators = read(REPORT / "denominators.json")
    corpora = read(ROOT / "reports/parallel/summary.json")["corpora"]
    bilingual = labels("translation-rates")
    for chart in ("translation-rates", "g2-rates", "g2-paired", "prompt-savings"):
        assert any(label_for(DEFAULT).title in text for text in labels(chart))
    for dataset in ("flores", "wmt"):
        for side in ("ro", "en"):
            totals = denominators["translations"][dataset][side]
            n = corpora[dataset]["models"][DEFAULT][side]["tokens"]
            assert f"{totals['characters'] / n:.3f}" in bilingual
            assert f"{n / totals['words']:.3f}" in bilingual
    counts = denominators["prompts"]["models"]
    savings = labels("prompt-savings")
    for w in counts[DEFAULT]:
        a, b = counts[DEFAULT][w], counts[RELEASE][w]
        assert f"{100 * (1 - sum(a) / sum(b)):.2f}%" in savings
        assert f"{sum(x < y for x, y in zip(a, b, strict=True))} / {len(a)}" in savings

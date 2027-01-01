"""Offline tests for article resampling, vocabulary prefixes and both paired corpora."""
import json
from hashlib import sha256

import numpy as np
import pytest

from benchmarks.common import ROOT, read
from benchmarks.parallel import ALL, DEST, PARENT, RAI128, check, read_counts, save, score_side
from benchmarks.parallel_inputs import LOCK, Pairs, parse_sgm, pattern_from_source, verified
from benchmarks.parallel_stats import FOCUS, comparison, draws, label, projection
from benchmarks.pruning import GRID, prefix_lengths, rai_curve
from rai_superbpe import B96, DEFAULT, load, raw_batch
from rai_superbpe.names import COVERAGE


def test_paired_article_bootstrap_preserves_ratios_and_weights():
    # The second article contains two sentences. Its combined contribution is
    # twice the first one's at a common sentence length.
    samples = draws([[2, 4], [8, 16], [8, 16]], ["x", "y", "y"], n=50)
    assert samples[0].tolist() == [6, 12]
    assert set(samples[:, 0]) == {2, 6, 8}
    assert np.array_equal(samples[:, 1], 2*samples[:, 0])
    scores = comparison(samples, 2*samples)
    assert scores["ro"]["saved"] == [50]*3
    assert scores["en"]["capacity_gain"] == [100]*3
    assert projection(40, 2, rate=1.5, window=8000) == dict(
        usd_per_million_sentences=30, sentences_per_window=400)
    with pytest.raises(ValueError):
        draws([[1], [2]], ["x"])
    with pytest.raises(ValueError):
        projection(10, 0)


def test_article_alignments_and_segment_errors():
    doc = ['<doc docid="abc" origlang="ro">', '<seg id="1">Fata are o carte.</seg>', '</doc>']
    assert parse_sgm(doc) == ([("abc", "1")], ["Fata are o carte."], ["ro"])
    with pytest.raises(ValueError, match="Repeated"):
        parse_sgm(doc * 2)
    with pytest.raises(ValueError, match="Malformed"):
        parse_sgm(doc[1:])
    with pytest.raises(ValueError, match="Unaligned"):
        Pairs(["unu"], ["one", "two"], ["1"], ["dev"])
    with pytest.raises(ValueError, match="Empty"):
        Pairs(["unu"], [" "], ["1"], ["dev"])


def test_digest_check_and_literal_regex(tmp_path):
    path = tmp_path / "ranks"
    spec = {"sha256": sha256(b"ranks").hexdigest()}
    with pytest.raises(FileNotFoundError):
        verified(path, spec, False)
    path.write_bytes(b"ranks")
    assert verified(path, spec, False) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        verified(path, spec, True)
    source = 'raise RuntimeError("do not import")\npat_str = "|".join(["a", "b"])'
    assert pattern_from_source(source) == "a|b"
    with pytest.raises(ValueError):
        pattern_from_source('pat_str = "|".join([str(2)])')


def test_count_archive_and_subset_checker(tmp_path):
    data = {"inputs": {"a": [1]}, "models": {"a": [1, 2], "b": [3]}}
    a, b = tmp_path / "a.gz", tmp_path / "b.gz"
    save(a, data)
    save(b, read_counts(a))
    assert a.read_bytes() == b.read_bytes()
    check({"models": {"b": [3]}}, data)
    with pytest.raises(ValueError, match="paired counts"):
        check({"models": {"a": [2, 1]}}, data)
    with pytest.raises(ValueError, match="paired inputs"):
        check({"inputs": {}}, data)


def test_prefix_lengths_undo_each_binary_merge():
    rules = [(128, 129), (384, 384), (385, 128)]
    assert prefix_lengths([386], rules, [256, 257, 258, 259]).tolist() == [5, 3, 2, 1]
    for grid in ([], [258, 257], [258, 258], [255], [260]):
        with pytest.raises(ValueError):
            prefix_lengths([386], rules, grid)
    with pytest.raises(ValueError, match="control"):
        prefix_lengths([0], rules, [256])


def test_pruned_superbpe_matches_direct_stage_two():
    tok = load()
    texts = ["Am luat o carte de la bibliotecă în 2026.", "He was one of the first to do so."]
    lengths = rai_curve(tok, texts, [79872, 80174, 95872])
    for i, ids in enumerate(raw_batch(tok.base, texts)):
        assert len(ids) == lengths[0, i]
        for output, (left, right) in enumerate(tok.rules[:302], 80000):
            merged = []
            j = 0
            while j < len(ids):
                if ids[j:j+2] == [left, right]:
                    merged.append(output)
                    j += 2
                else:
                    merged.append(ids[j])
                    j += 1
            ids = merged
        assert len(ids) == lengths[1, i]
    assert np.any(lengths[0] > lengths[1])
    diagnostic = score_side(tok, ["şcoală", "școală", "<|im_end|>"])
    assert diagnostic["changed"] == 1 and diagnostic["failures"] == 0
    assert diagnostic["counts"][-1] > 1


def test_paired_evidence_and_offline_calculator():
    summary = read(DEST/"summary.json")
    data = read_counts(DEST/"counts.json.gz")
    html = (DEST/"index.html").read_text(encoding="utf-8")
    page = json.loads(html.split('<script type="application/json" id="evidence">')[1].split("</script>")[0])
    assert page["labels"] == {n: label(n) for n in ALL}
    assert len(ALL) == len(set(ALL)) == len(set(page["labels"].values())) == 67
    assert "across 67 tokenizer configurations" in html
    assert set(data["models"]) == set(summary["layout"]["models"]) == set(ALL)
    assert data["archives"] == {k:v["sha256"] for k,v in LOCK["archives"].items()}
    assert data["inputs"]["flores"]["groups"] == data["inputs"]["raw"]["groups"]
    for k, size, articles in (("flores", 2009, 562), ("raw", 2009, 562), ("wmt", 1999, 93)):
        src = summary["corpora"][k]
        assert (src["n"], src["articles"]) == (size, articles)
        assert len(set(data["inputs"][k]["groups"])) == articles
        for n in ALL:
            for lang in ("ro", "en"):
                side = src["models"][n][lang]
                counts = data["models"][n][k][lang]["counts"]
                assert min(counts) > 0 and len(counts) == size and sum(counts) == side["tokens"]
                assert page["corpora"][k]["rows"][n][lang]["tokens"] == side["tokens"]
                assert abs(side["mean"][0] - side["tokens"]/size) <= 0.000001
                if n in (B96, *COVERAGE):
                    assert side["failures"] == 0
    rows = summary["corpora"]["flores"]["models"]
    assert [round(rows[n]["gap"][0], 1) for n in FOCUS[-12:]] == [
        8.2, -12.7, 49.8, 57.0, 57.5, 62.8, 64.3, 54.8, 72.3, 85.8, 86.7, 89.6]
    assert rows[DEFAULT]["ro"]["tokens"] == 47976
    assert rows[DEFAULT]["en"]["tokens"] == 45998
    assert rows[DEFAULT]["vs_parent"] == rows[PARENT]["default_vs_row"]
    assert rows[RAI128]["default_vs_row"]["ro"]["saved"][0] == pytest.approx(100*(1-47976/59037))
    assert summary["corpora"]["wmt"]["models"][DEFAULT]["gap"][2] < 0
    assert summary["layout"]["removed"]["legal"] == 570416


def test_coverage_length_changes_on_matched_inputs():
    pairs = read_counts(DEST / "counts.json.gz")["models"]
    spacing = read_counts(DEST / "spacing.json.gz")["models"]
    assert set(spacing) == set(ALL)
    reuse, unicode = "quota-both-B-reuse", "quota-both-B-unicode"
    assert pairs[reuse] == pairs[B96]
    assert spacing[reuse] == spacing[B96]

    def check_reduction(before, after, saved):
        assert all(0 < y <= x for x, y in zip(before, after, strict=True))
        assert sum(before) - sum(after) == saved

    for corpus, saved in (("flores", 8), ("raw", 8), ("wmt", 0)):
        for lang in ("ro", "en"):
            check_reduction(pairs[B96][corpus][lang]["counts"], pairs[unicode][corpus][lang]["counts"], saved)
    for field, saved in (("before", 1722), ("after", 1720)):
        check_reduction(spacing[B96][field], spacing[unicode][field], saved)


def test_savings_distinguish_ties_from_small_differences():
    from xml.etree import ElementTree
    from benchmarks.parallel_report import savings_interval

    models = read(DEST/"summary.json")["corpora"]["wmt"]["models"]
    base, unicode = models[B96], models[DEFAULT]
    for lang, total in (("ro", 43938), ("en", 44980)):
        assert all(models[n][lang]["tokens"] == total for n in (B96, *COVERAGE))
        assert savings_interval(base["default_vs_row"][lang]["saved"], base, unicode, lang) == "Tie"
    assert savings_interval([0, -0.02, 0.02], base, unicode, "ro") == "Tie [-0.020, 0.020]"
    different = {"ro": {"tokens": 43939}}
    for x in (-0.002, 0.002):
        assert savings_interval([x, x, x], base, different, "ro").startswith(f"{x:.3f}%")

    svg = ElementTree.parse(DEST.parent/"figures/paired-savings.svg")
    labels = [node.text for node in svg.iterfind(".//{*}text")]
    assert labels.count("Tie") == 4
    assert labels.count("0.017%") == 4
    assert "0.0%" not in labels
    report = (DEST/"README.md").read_text(encoding="utf-8")
    for n in (B96, COVERAGE[0]):
        assert f"| {label(n)} | Tie | Tie | Tie | Tie |" in report
        assert f"| {label(n)} | 0.017%" in report


def test_saved_sweep_shares_parent_until_second_stage():
    data = read_counts(DEST/"sweep.json.gz")
    assert data["grid"] == GRID and len(GRID) == 32
    assert sum(map(len, data["models"].values())) == 379
    assert set(COVERAGE).isdisjoint(data["models"])
    for parent in (PARENT, "ro70-both"):
        for letter, cutoff in zip("ABC", (63872, 79872, 87872), strict=True):
            rows = data["models"][parent + "-" + letter]
            for k, row in rows.items():
                assert len(row["ro"]) == len(row["en"]) == 1999
                if int(k) <= cutoff:
                    assert row == data["models"][parent][k]
            assert rows["95872"] != data["models"][parent]["95872"]


def test_readme_leaderboards_use_full_field_ranks():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    summary = read(DEST / "summary.json")

    def rows(section):
        body = readme.split(f"<!-- {section} -->")[1].split(f"<!-- /{section} -->")[0]
        return [line.strip("|").split(" | ") for line in body.strip().splitlines()[2:]]

    docs, translations = rows("documents"), rows("translations")
    highlights = rows("highlights")
    assert all(row in docs for row in highlights)
    corpus = read(ROOT / "reports/public.json")["corpus"]
    for row in docs:
        tokens = int(row[2].replace(",", ""))
        assert row[3] == f"{tokens/sum(d['words'] for d in corpus.values()):.3f}"
        assert row[4] == f"{sum(d['chars'] for d in corpus.values())/tokens:.3f}"
    assert {label(n) for n in (B96, *COVERAGE)} <= {row[1].removesuffix(" †").strip("*") for row in highlights}
    means = {label(n): [f'{summary["corpora"][c]["models"][n][s]["mean"][0]:.3f}'
                        for c in ("flores", "wmt") for s in ("ro", "en")] for n in ALL}
    for row in translations:
        assert [field.strip() for field in row[2:]] == means[row[1].removesuffix(" †").strip("*")]
    for ranking, totals in (
        (docs, {label(n): r["original"] for n, r in summary["layout"]["models"].items()}),
        (translations, {label(n): r["ro"]["tokens"] for n, r in summary["corpora"]["flores"]["models"].items()}),
    ):
        names = [row[1].removesuffix(" †").strip("*") for row in ranking]
        assert len(names) == len(set(names)) == len(ALL)
        assert set(names) == set(totals)
        assert [totals[n] for n in names] == sorted(totals.values())
        for row, name in zip(ranking, names, strict=True):
            assert int(row[0]) == 1 + sum(count < totals[name] for count in totals.values())

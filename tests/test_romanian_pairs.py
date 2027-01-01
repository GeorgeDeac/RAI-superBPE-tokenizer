"""Offline checks for Romanian pair data, grading cases and archived CPU results."""

import csv
import json
from collections import Counter
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks import romanian_pairs as pairs
from benchmarks import romanian_pairs_data as source
from benchmarks.g2 import CEDILLA, PLAIN
from benchmarks.romanian_pairs_report import report
from benchmarks.romanian_pairs_review import (
    REVIEW_FIELDS,
    cases,
    check_review,
    export,
    load_rows,
    review_sheet,
    validate,
)
from benchmarks.romanian_pairs_stats import family_matrix, ratios, resample, sign_test
from rai_superbpe import B96, DEFAULT, REGIONAL, UNICODE, load
from rai_superbpe.names import COVERAGE, RELEASE, label_for


def archive():
    return pairs.read_counts(pairs.REPORT / "counts.json.gz")


def test_synthetic_is_standalone_and_pilot_requires_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(source, "TSV", tmp_path / "pairs.tsv")
    pairs.main(["validate"])
    assert not (source.DATA / "pairs.tsv").exists()
    rows = load_rows()
    assert len(rows) == 631 and len({row["family"] for row in rows}) == 122
    assert {row["origin"] for row in rows} == {"synthetic"}
    assert Counter(row["relation"] for row in rows) == {
        "equivalent": 450,
        "contrast": 100,
        "ambiguous": 46,
        "collision": 35,
    }
    assert len({r["standard"] for r in rows}) == len(rows)
    assert len({r["variant"] for r in rows}) == len(rows) - 20
    assert all(all(isinstance(v, str) for v in r.values()) for r in rows)
    assert {r["phenomenon"] for r in rows} == {
        "diacritics",
        "cedilla",
        "abbreviations",
        "contractions",
        "regional",
        "numbers",
        "dates",
        "currency",
        "legal",
        "mixed",
        "names",
        "chat",
        "ocr",
        "punctuation",
    }
    joined = "\n".join(r["variant"] for r in rows).lower()
    for form in ("pt", "dc", "ms", "nș", "fb", "bn", "îs", "no", "îi", "n-am", "nu-i", "și-am", "ce-ai"):
        assert form in pairs.WORDS.findall(joined)
    with pytest.raises(FileNotFoundError, match="download"):
        list(source.pilot())
    source.TSV.write_bytes(b"partial")
    with pytest.raises(ValueError, match="pinned"):
        list(source.pilot())
    assert len(list(source.pilot_index())) == 26


def test_transforms_keys_and_collisions():
    rows = load_rows()
    for row in rows:
        a, b = [row[k] for k in source.SIDES]
        x, y = [row[k] for k in source.KEYS]
        if row["relation"] == "equivalent":
            assert x == y and x
        elif row["relation"] == "contrast":
            assert x != y and x and y
        else:
            assert x == y == "" and row["note"]
        if row["phenomenon"] == "cedilla":
            assert a.translate(CEDILLA) == b
        if row["relation"] == "collision":
            assert a.translate(PLAIN) == b
    assert set("şŞţŢ").issubset("".join(r["variant"] for r in rows))
    ambiguous = [r for r in rows if r["relation"] == "collision"]
    assert Counter(Counter(r["variant"] for r in ambiguous).values()) == {2: 10, 3: 5}


@pytest.mark.parametrize(
    ("family", "patch"),
    [
        ("girl", {"expected": ""}),
        ("neg-flip", {"expected": "da"}),
        ("unclear-mama", {"expected": "x"}),
        ("legacy-heading", {"variant": "Changed."}),
        ("collapse-fata", {"variant": "other"}),
        ("group-digits", {"locale": ""}),
        ("mix-case", {"relation": "invented"}),
        ("chat-pt", {"id": "../unsafe"}),
    ],
)
def test_invalid_pairs_rejected(family, patch):
    rows = source.generate()
    next(r for r in rows if r["family"] == family).update(patch)
    with pytest.raises(ValueError):
        validate(rows)


def test_blinded_sheet_requires_independent_entries_and_detects_conflicts():
    rows = load_rows()[:2]
    queue = review_sheet(rows)
    assert all(not item[k] for item in queue for k in REVIEW_FIELDS)
    assert not set(queue[0]).intersection({"id", "family", "note", "origin"})
    with pytest.raises(ValueError, match="Incomplete"):
        check_review(rows, queue)
    for item in queue:
        item.update(reviewer="test fixture", decision="revise", relation="ambiguous", comment="fixture")
    assert check_review(rows, queue)["needs_adjudication"] == [r["id"] for r in rows]
    with pytest.raises(ValueError, match="complete"):
        check_review(rows, queue[:1])
    with pytest.raises(ValueError, match="repeated"):
        check_review(rows, queue + queue[:1])
    queue[0]["standard"] += "!"
    with pytest.raises(ValueError, match="modified"):
        check_review(rows, queue)


def test_lab_export_is_paired_locale_aware_and_excludes_unanswerable(tmp_path):
    rows = load_rows()
    by_id = {c["caseId"]: c for c in cases(rows)}
    assert len(by_id) == 1100
    assert not list(cases(rows, pilot_only=True))
    for row in rows:
        for side, field in zip(source.SIDES, source.KEYS, strict=True):
            cid = f"ro-pairs-{row['id']}-{side}"
            answer = row[field]
            if not answer:
                assert cid not in by_id
                continue
            case = by_id[cid]
            assert case["prompt"].split("\n", 1)[1] == row[side]
            assert case["reviewStatus"] == "draft_review"
            grader = case["grader"]
            if row["locale"]:
                assert grader["expected"] == float(answer.replace(",", "."))
                assert grader["numberLocale"] == "ro" and grader["tolerance"] == 0
            elif row["family"] == "mix-case":
                assert grader == {"type": "exact", "expected": answer, "caseSensitive": True}
            else:
                assert answer in grader["acceptedAnswers"]
    assert export(rows[:1], tmp_path) == 2
    for path in tmp_path.glob("ro/*.json"):
        assert json.loads(path.read_bytes()) == by_id[path.stem]
    with pytest.raises(ValueError, match="empty"):
        export(rows[:1], tmp_path)


def test_shared_words_and_separate_denominators():
    assert pairs.WORDS.findall("N-am 1.570,04 lei la Cluj-Napoca.") == [
        "N-am",
        "1.570,04",
        "lei",
        "la",
        "Cluj-Napoca",
    ]
    rates = ratios(np.array([10, 0, 0, 0, 0, 40, 5, 45]), np.array([9, 2, 0, 0, 0, 27, 3, 32]))
    assert rates["raw_change_pct"] == pytest.approx(-10)
    assert rates["to_pct"] == pytest.approx(50)
    assert rates["standard_cr"] == 4 and rates["variant_fr"] == 3
    assert rates["variant_fallback_pct"] == pytest.approx(200 / 9)


def test_cluster_weights_preserve_whole_templates_and_topic_counts():
    rows = [r for r in load_rows() if r["relation"] == "equivalent"]
    mat, topics = family_matrix(rows, range(len(rows)))
    assert mat.shape == (90, 450) and (mat.sum(1) == 5).all()
    weights = resample(topics, draws=64)
    assert np.array_equal(weights, resample(topics, draws=64))
    for topic in set(topics):
        assert (weights[:, np.asarray(topics) == topic].sum(1) == topics.count(topic)).all()
    multiplicities = weights @ mat
    assert (multiplicities[:, :5] == multiplicities[:, :1]).all()
    assert sign_test(np.zeros(8), 3)["p_adj"] == 1
    assert sign_test(np.array([-1] * 5 + [0]), 3)["p_adj"] == pytest.approx(3 / 16)


def test_archived_roster_pilot_and_profiles():
    data = archive()
    rows = pairs.offline_rows(data)
    models = data["models"]
    assert len(pairs.SUPER) == 15
    assert DEFAULT == REGIONAL and models[REGIONAL]["vocab"] == 98304
    assert models[UNICODE]["vocab"] == 96512
    assert set(models) == {*pairs.LOCAL, *pairs.CONTROLS, pairs.BYTE, *(k + "-literal" for k in pairs.LITERAL)}
    assert len(rows) == 657 and not any("standard" in r or "variant" in r for r in rows[:26])
    assert [r["origin"] for r in rows[:26]] == ["pr4"] * 26
    for name, expected in [(DEFAULT, [309, 322]), (RELEASE, [355, 362]), (pairs.BYTE, [1473, 1325])]:
        assert [sum(r[0] for r in models[name][s][:26]) for s in source.SIDES] == expected
    for key in (B96, *COVERAGE):
        assert models[key]["same_as_unicode"] == [1] * 1314
        for side in source.SIDES:
            assert models[key][side + "_sha256"] == models[UNICODE][side + "_sha256"]
    same = models[REGIONAL]["same_as_unicode"]
    assert same[: len(rows)] == [1] * len(rows)
    variants = [i for i, equal in enumerate(same[len(rows) :]) if not equal]
    assert Counter(rows[i]["phenomenon"] for i in variants) == {"chat": 10, "punctuation": 5}
    assert all(rows[i]["relation"] == "equivalent" for i in variants)
    assert sum(models[UNICODE]["variant"][i][0] - models[DEFAULT]["variant"][i][0] for i in variants) == 20
    assert sum(models[UNICODE]["variant"][i][1] for i in variants) == 35
    assert all(row[1] == 0 for row in models[DEFAULT]["variant"])
    for row in models.values():
        assert all(not (unknown or loss) for side in source.SIDES for _, _, unknown, _, loss in row[side])
    data["inputs"]["ids"].reverse()
    with pytest.raises(ValueError, match="Changed inputs"):
        pairs.offline_rows(data)


def test_local_replay_and_literal_cedillas():
    rows = load_rows()
    data = archive()
    index = [i for i, r in enumerate(rows) if r["phenomenon"] == "cedilla"]
    for literal in (False, True):
        tok = load(DEFAULT, normalization="literal" if literal else "romanian")
        measured, sequences = pairs.measure(tok, rows)
        # All new savings on this panel come from the Unicode extension.
        assert max(map(max, sequences)) < tok.manifest["regional"]["source_vocab"]
        saved = data["models"][DEFAULT + ("-literal" if literal else "")]
        for key in (*source.SIDES, "same_ids"):
            assert measured[key] == saved[key][26:]
        assert sum(measured["same_ids"]) == (0 if literal else 45)
        assert sum(measured["variant"][i][0] for i in index) == (1048 if literal else 699)
        assert sum(measured["variant"][i][1] for i in index) == (314 if literal else 0)
        assert sum(measured["variant"][i][3] for i in index) == (0 if literal else 45)


def test_report_rebuilt_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(source, "TSV", tmp_path / "missing.tsv")
    data = archive()
    report(data, pairs.offline_rows(data), tmp_path)
    for file in ("summary.csv", "intervals.csv", "tests.csv", "overhead.svg", "savings.svg", "tables.md"):
        assert (tmp_path / file).read_bytes() == (pairs.REPORT / file).read_bytes()
    for file in tmp_path.glob("*.svg"):
        assert ElementTree.parse(file).getroot().attrib["role"] == "img"
        assert label_for(DEFAULT).title in file.read_text(encoding="utf-8")
    with (tmp_path / "intervals.csv").open(encoding="utf-8") as stream:
        bands = {
            r["tokenizer"]: r for r in csv.DictReader(stream)
            if r["origin"] == "synthetic" and r["phenomenon"] == "all"
        }
    assert float(bands[DEFAULT]["default_saved_both_pct"]) == 0
    assert float(bands[UNICODE]["default_saved_both_pct"]) == pytest.approx(100 * 20 / 11633)
    with (tmp_path / "tests.csv").open(encoding="utf-8") as stream:
        tests = list(csv.DictReader(stream))
    assert len(tests) == 23 and {r["candidate"] for r in tests} == {DEFAULT}
    previous = next(r for r in tests if r["reference"] == UNICODE)
    assert [int(previous[k]) for k in ("shorter", "same", "longer")] == [3, 87, 0]
    release = next(r for r in tests if r["reference"] == RELEASE)
    assert [int(release[k]) for k in ("shorter", "same", "longer")] == [75, 10, 5]
    assert 0 < float(release["p_adj"]) < 1e-14

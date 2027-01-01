"""Verify the G2 comparison without a network connection or the separate bake-off environment."""
import csv
import xml.etree.ElementTree as ET
from statistics import mean

import pytest

from benchmarks.common import ROOT, read
from benchmarks.g2_audit import DEFAULT_B, MANIFEST, PROFILES, RELEASE, REUSE, UNICODE, inspect_bytes, local_name
from benchmarks.g2_controls import LOCAL, profile_entries
from benchmarks.g2_fallback import check_replay, rank_rows, report_table, vectors
from benchmarks.g2_figures import FOCUS, SELECTED, figure, leaderboard, spelling
from rai_superbpe import B96, available

REPORT = ROOT / "reports/g2-bakeoff"


def records(name):
    with (REPORT / name).open(encoding="utf-8", newline="") as src:
        return [{k: v if k in {"tokenizer", "domain", "source"} else None if not v else float(v) if "." in v else int(v)
                 for k, v in row.items()} for row in csv.DictReader(src)]


def test_utf8_character_is_counted_once_even_across_multiple_tokens():
    assert inspect_bytes("aș🧪b", [b"a\xc8", b"\x99\xf0", b"\x9f", b"\xa7\xaab"]) == {"ș": 1, "🧪": 1}
    assert not inspect_bytes("a ș.", [b"a", " ș".encode(), b"."])
    with pytest.raises(ValueError, match="reconstruct"):
        inspect_bytes("a ș.", [b"a"])


def test_unknown_ids_are_separate_and_replay_checks_document_order():
    raw = {"docs": 2, "tokens": {k: [3, 5] for k in ("normalised", "original", "cedilla", "stripped")},
           "partial_tokens": {"normalised": {"0": 2}, "original": {}},
           "unk_tokens": {"normalised": {"1": 1}, "original": {}},
           "roundtrip_failures": {"normalised": [0, 1]}, "roundtrip_loose_failures": [1]}
    counts = vectors(raw)
    assert counts["partial_normalised"] == [2, 0]
    assert counts["unk_normalised"] == [0, 1]
    assert counts["inexact_docs"] == [1, 1] and counts["lossy_docs"] == [0, 1]
    import hashlib
    import struct
    replay = {"document_counts_sha256": hashlib.sha256(struct.pack("<4I", 3, 2, 5, 0)).hexdigest()}
    check_replay(counts, replay)
    counts["partial_normalised"].reverse()
    with pytest.raises(ValueError, match="differ"):
        check_replay(counts, replay)


def test_every_published_rate_from_domain_counts():
    rows = records("summary.csv")
    controls = records("local.csv")
    assert {r["tokenizer"] for r in controls} == {"local-" + k for k in LOCAL}
    assert len(rows) == len({r["tokenizer"] for r in rows}) == 56
    details = records("domains.csv")
    assert len(details) == 5 * (len(rows) + len(controls))
    for row in rows + controls:
        parts = [d for d in details if d["tokenizer"] == row["tokenizer"]]
        assert {d["domain"] for d in parts} == {"books", "forums", "legal", "news", "wiki"}
        assert sum(d["docs"] for d in parts) == 3806
        for key in ("normalised", "partial_normalised", "original", "partial_original",
                    "unk_normalised", "cedilla", "stripped", "affected_docs", "inexact_docs", "lossy_docs",
                    "words", "characters"):
            assert row[key] == sum(d[key] for d in parts)
        for key, a, b in [("cr", "characters", "normalised"), ("fr", "normalised", "words")]:
            for d in parts:
                assert d[key] == pytest.approx(d[a] / d[b], abs=5.1e-8)
            for avg, expected in (("macro", mean(d[a] / d[b] for d in parts)), ("pooled", row[a] / row[b])):
                metric = f"{avg}_{key}"
                assert row[metric] == pytest.approx(expected, abs=5.1e-8)
                assert row[metric+"_lo95"] <= row[metric] <= row[metric+"_hi95"]
        for key, a, b, delta in [
            ("fallback", "partial_normalised", "normalised", 0),
            ("original_fallback", "partial_original", "original", 0),
            ("unk", "unk_normalised", "normalised", 0),
            ("to_stripped", "stripped", "normalised", 1),
            ("to_cedilla", "cedilla", "normalised", 1),
        ]:
            macro = 100 * (mean(d[a] / d[b] for d in parts) - delta)
            pooled = 100 * (row[a] / row[b] - delta)
            assert row[f"macro_{key}_pct"] == pytest.approx(macro, abs=1e-8)
            assert row[f"pooled_{key}_pct"] == pytest.approx(pooled, abs=1e-8)
    tables = (REPORT / "table.md").read_text(encoding="utf-8")
    assert report_table(rows, controls) == tables


def test_combined_and_registered_rankings_share_ties_and_exclude_controls():
    rows = records("summary.csv")
    registered = [r for r in rows if r["source"] == "registry"]
    assert len(registered) == 54
    assert {r["tokenizer"] for r in rows if r["source"] == "local"} == set(PROFILES)
    assert {e["name"]: e["options"]["key"] for e in profile_entries()} == PROFILES
    for r in rows:
        for col, metric in (("fr_rank", "macro_fr"), ("fallback_rank", "macro_fallback_pct")):
            assert r[col] == sorted(x[metric] for x in rows).index(r[metric]) + 1
            if r in registered:
                assert r["registry_" + col] == sorted(x[metric] for x in registered).index(r[metric]) + 1
            else:
                assert r["registry_" + col] is None
    reranked = [{"tokenizer": r["tokenizer"], "macro_fr": r["macro_fr"],
                 "macro_fallback_pct": r["macro_fallback_pct"]} for r in reversed(rows)]
    rank_rows(reranked)
    assert all(r.items() <= old.items() for r, old in zip(reranked, rows, strict=True))
    ranks = {r["tokenizer"]: (r["fr_rank"], r["fallback_rank"]) for r in rows}
    assert (ranks[UNICODE], ranks[REUSE], ranks[DEFAULT_B], ranks[RELEASE]) == ((4, 10), (5, 18), (5, 21), (26, 32))
    svg = (REPORT / "leaderboard.svg").read_text(encoding="utf-8")
    assert svg == leaderboard(rows)
    assert len(ET.fromstring(svg).findall("{*}circle")) == len(rows)


def test_release_replay_and_spacing_controls():
    rows = {r["tokenizer"]: r for r in records("summary.csv")}
    audit = read(REPORT / "audit.json")
    assert audit["corpus"] == MANIFEST and local_name(DEFAULT_B) == B96
    assert len(audit["models"]) == 13
    assert audit["local_profiles"].keys() == PROFILES.keys()
    for name, result in (audit["models"] | audit["local_profiles"]).items():
        assert local_name(name) in available()
        assert rows[name]["partial_normalised"] == result["partial"]
        assert rows[name]["normalised"] == result["tokens"]
        assert rows[name]["affected_docs"] == result["affected_docs"]
        assert rows[name]["unk_normalised"] == rows[name]["inexact_docs"] == 0
    assert audit["models"][DEFAULT_B]["split_romanian_diacritics"] == 0
    spaces = read(REPORT / "spaces.json")
    assert spaces["corpus"] == MANIFEST
    assert set(spaces["models"]) == {*FOCUS, "matched-bpe-96k", "stage1-80k"}
    for name in FOCUS:
        control = spaces["models"][name]["normalised"]
        assert rows[name]["partial_normalised"] == control["partial"]
        assert rows[name]["normalised"] == control["tokens"]
        assert rows[name]["macro_fallback_pct"] == pytest.approx(control["fallback_macro_pct"][0], abs=5.1e-7)
        for state in spaces["models"][name].values():
            assert mean(v[0] for v in state["domain_pct"].values()) == pytest.approx(state["fallback_macro_pct"][0], abs=1e-6)
            assert state["fallback_pooled_pct"][0] == pytest.approx(100 * state["partial"] / state["tokens"], abs=5.1e-7)
    svg = (REPORT / "fallback.svg").read_text(encoding="utf-8")
    assert figure(spaces) == svg
    assert "Byte fallback in Romanian text" in svg
    assert f"{rows[DEFAULT_B]['macro_fallback_pct']:.4f}%" in svg
    paired = read(REPORT / "paired.json")
    difference = rows[DEFAULT_B]["macro_fallback_pct"] - rows[RELEASE]["macro_fallback_pct"]
    assert paired["macro_fallback_delta_pp"][0] == pytest.approx(difference, abs=1.1e-8)


def test_spelling_and_readme_tables_follow_stored_scores():
    rows = records("summary.csv")
    data = {r["tokenizer"]: r for r in rows}
    report = (REPORT / "README.md").read_text(encoding="utf-8").replace("**", "")
    main = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
    audit = read(REPORT / "audit.json")
    svg = (REPORT / "spelling.svg").read_text(encoding="utf-8")
    assert svg == spelling(rows)
    assert ET.fromstring(svg).attrib["role"] == "img"
    for key, label in SELECTED.items():
        r = data[key]
        name = label + (" · local" if key in PROFILES else "")
        stripped, cedilla = r["macro_to_stripped_pct"], r["macro_to_cedilla_pct"]
        end = f"{cedilla:+.2f}%" if cedilla else "0.00%"
        line = (f"| {name} | {r['fallback_rank']} | {r['macro_fallback_pct']:.4f}% | {r['fr_rank']} | "
                f"{r['macro_fr']:.4f} | {stripped:+.2f}% | {end} |")
        assert line.replace("-", "−") in report
        if key in FOCUS:
            intervals = []
            for col in ("macro_cr", "macro_fr"):
                intervals.append(f"{r[col]:.4f} [{r[col+'_lo95']:.4f}, {r[col+'_hi95']:.4f}]")
            assert f"| {label.split(' · ')[0]} | {' | '.join(intervals)} |" in report
            result = (audit["models"] | audit["local_profiles"])[key]
            tie = " (tie)" if sum(x["fr_rank"] == r["fr_rank"] for x in rows) > 1 else ""
            assert (f"| {r['vocab']:,} | {r['macro_fallback_pct']:.4f}% | {r['fallback_rank']} | "
                    f"{r['fr_rank']}{tie} | {result['split_characters']:,} | {r['normalised']:,} |") in main


def test_registered_replay_preserves_all_measurements():
    from benchmarks import g2_registered as replay

    record = read(REPORT / "registered.json")
    assert record["documents"] == 3806 and record["corpus"] == MANIFEST
    assert (record["registry"], record["commit"]) == (replay.REGISTRY, replay.COMMIT)
    names = {row["tokenizer"].removeprefix("local-") for row in records("summary.csv")}
    assert len(names) == 56 and names == record["measurement_hashes"].keys()
    assert all(len(value) == 64 for value in record["measurement_hashes"].values())
    example = {"tokenizer": "local-test", "tokens": {"normalised": [1, 2]}, "partial_tokens": {}}
    assert replay.digest(example) == replay.digest(example | {"tokenizer": "test", "computed_at": "later"})
    assert replay.digest(example) != replay.digest(example | {"partial_tokens": {"normalised": {"0": 1}}})

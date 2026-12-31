"""Offline CPU checks for the matched X evaluation and its text-free summary."""
import json
from statistics import median
from types import SimpleNamespace

import pytest

from benchmarks.common import PUBLIC, read, sha
from experiments.plus import xeval as ev
from experiments.plus.compositional import MARKS, Position
from rai_superbpe import DEFAULT, normalize


@pytest.fixture(scope="module")
def models():
    x = ev.xcodec.XTokenizer()
    return {"B": x.b, "X": x}


def test_project_requires_exact_whole_spans_and_handles_byte_fragments():
    pieces = {128: b"\xc8", 129: b"\x99", 130: b"!", 131: b"\x99!", 132: b"x"}
    tok = SimpleNamespace(pieces=pieces, piece=pieces.__getitem__)
    ids = [128, 129, 130]
    offsets = [(0, 1), (0, 1), (1, 2)]
    assert ev.project(tok, [128, 131], ids, offsets) == (1, [(0, 1), (0, 2)])
    with pytest.raises(ValueError, match="whole"):
        ev.project(tok, ids, [128, 131])
    with pytest.raises(ValueError, match="disagree"):
        ev.project(tok, [132, 131], ids)
    with pytest.raises(ValueError, match="suffix"):
        ev.project(tok, [128], ids)


def test_both_views_preserve_literal_controls_and_detect_archive_drift(models):
    docs = ["Ştiinţă a\u0306", "Cărților! 💡", ev.SPECIAL_TOKENS[0]]
    expected = list(map(len, models["B"].raw_batch(docs)))
    rows, lengths = ev.both_views(models, docs, expected)
    raw, literal_lengths = ev.both_views(models, docs, expected, literal_first=True)
    for name, row in rows.items():
        assert row["changed_by_normalization"] == 1
        assert row["positions"] == sum(lengths[name])
        assert row["literal"]["positions"] == sum(literal_lengths[name])
        assert raw[name]["ids_sha256"] == row["literal"]["ids_sha256"] != row["ids_sha256"]
        assert raw[name]["normalized"]["ids_sha256"] == row["ids_sha256"]
        assert row["round_trip_failures"] == row["literal"]["round_trip_failures"] == 0
    with pytest.raises(ValueError, match="archive"):
        ev.both_views(models, docs, [expected[0]+1, expected[1]-1, expected[2]])
    assert docs[1] not in json.dumps(rows, ensure_ascii=False)


def test_offsets_cover_complete_form_and_original_character_boundaries(models):
    x = models["X"]
    text = "Cărților! 💡"
    view = ev.OffsetView(x)
    encoded = view.encode(text)
    assert encoded.offsets[0] == (0, len("Cărților!"))
    assert ev.g2.span_ids(encoded, 0, len("Cărților")) == encoded.ids[:1]
    assert encoded.offsets[-1][1] == len(text)
    legacy = "S\u0327tiinţă"
    raw = ev.OffsetView(x, literal=True).encode(legacy)
    assert x.decode(raw.ids) == legacy
    assert x.decode(view.encode(legacy).ids) == normalize(legacy)
    assert view.inputs == 2 and view.changed == 1
    with pytest.raises(ValueError, match="Content-only"):
        view.encode(text, add_special_tokens=True)


def test_stability_counts_changed_modifiers_even_with_the_same_base(models):
    x = models["X"]
    a, b = "Cărților", "Cărților!"
    first, = x.encode(a)
    assert x.encode(b) == [Position(first.base, first.ending, first.shape, MARKS.index("!"))]
    row = ev.stability(x, [(a, b), (a, a)])
    assert row["rollback"] == {"0": 1, "1": 1}
    assert row["reused_pct"] == 50 and row["changed"] == 1


def test_aggregate_compares_pooled_totals_and_preserves_alignment():
    lengths = {
        "wiki": {"B": [10, 5], "X": [8, 5]},
        "books": {"B": [5], "X": [4]},
        "legal": {"B": [20], "X": [3]},
    }
    domains = {d: {name: dict(positions=sum(ns), inputs=len(ns), words=5)
                   for name, ns in data.items()} for d, data in lengths.items()}
    pooled = ev.public_totals(domains, lengths)
    stats = pooled["X"]["vs_B"]
    assert pooled["X"]["positions_per_word"] == pytest.approx(20 / 15)
    assert stats["savings_pct"] == 50 and stats["shorter"] == 3 and stats["same"] == 1
    assert pooled["B"]["vs_B"]["ci95"] == [0, 0]


def test_summary_matches_control_archives_and_documents_all_views():
    report = read(ev.DEST / "coverage.json")
    models = report["models"]
    assert set(models) == {"B", "X", "learned", "adaptive"}
    old_b = read(ev.ARCHIVE / f"eval-{DEFAULT}.json")
    old_x = read(ev.ARCHIVE / "x-coverage.json")
    ev.check_diagnostics(models["B"], old_b, read(ev.ARCHIVE / f"verify-{DEFAULT}.json")["stream"])
    assert report["environment"]["rayon_threads"] <= 3
    assert report["source_sha256"] == ev.provenance()
    assert report["bundle_sha256"] == old_b["metadata"]["model_sha256"]
    for mode in ("learned", "adaptive"):
        assert report["source_sha256"][f"reports/x2/{mode}.json"] == sha(ev.DEST / f"{mode}.json")
    expected, _ = ev.evaluate.control_counts(DEFAULT)
    for d, row in models["B"]["domains"].items():
        assert row["positions"] == sum(expected[d])
        if d in PUBLIC:
            ev.check_x({k: r["domains"][d] for k, r in models.items()}, old_x["domains"][d])
    for key in ("flores", "raw", "wmt"):
        for side in ("ro", "en"):
            ev.check_x({k: r["parallel"][key][side] for k, r in models.items()},
                       old_x["parallel"][key][side], parallel_view=True)
    for name, model in models.items():
        total, domains = model["public"], model["domains"]
        assert set(domains) == {*PUBLIC, *ev.evaluate.EXTRA, "rai108", "rai108_plain"}
        assert total["positions"] == sum(domains[d]["positions"] for d in PUBLIC)
        assert total["inputs"] == 3126 and total["utf8_bytes"] == 11670415
        for d, row in domains.items():
            assert row["inputs"] == len(expected[d])
            assert row["round_trip_failures"] == row["literal"]["round_trip_failures"] == 0
            for ref in ("B", "X"):
                paired = row["vs_" + ref]
                assert sum(paired[k] for k in ("shorter", "same", "longer")) == row["inputs"]
                ref_size = models[ref]["domains"][d]["positions"]
                assert paired["savings_pct"] == pytest.approx(100 * (1 - row["positions"] / ref_size))
            if name != "B":
                assert row["vs_B"]["longer"] == 0 and row["modified"] <= row["positions"]
        for key, row in model["parallel"].items():
            assert row["ro"]["inputs"] == row["en"]["inputs"] == (1999 if key == "wmt" else 2009)
            gap = 100 * (row["ro"]["positions"] / row["en"]["positions"] - 1)
            assert row["gap_pct"] == pytest.approx(gap, abs=1e-6)
            for lang in ("ro", "en"):
                assert row[lang]["round_trip_failures"] == row[lang]["normalized"]["round_trip_failures"] == 0
        assert model["syntax"]["inputs"] == 9524 and model["syntax"]["overall"]["count"] == 208940
        assert model["g2"]["overall"]["words"] == 704
        assert model["numbers"]["triples"] == model["numbers"]["isolated"] == 1000
        assert model["numbers"]["digit_grouping_changes"] == 0
        for key, row in model["prompts"].items():
            assert sum(row["rollback"].values()) == row["n"] == (14633 if key == "extended" else 500)
            assert row["rolled_back_positions"] == sum(int(k)*n for k, n in row["rollback"].items())
        speed = model["speed"]
        for kind in ("encode", "decode"):
            samples = speed["nanoseconds"][kind]
            assert len(samples) == report["protocol"]["timing_passes"] and min(samples) > 0
            assert speed[kind + "_MB_s"] == pytest.approx(1000 * total["utf8_bytes"] / median(samples))
    blob = json.dumps(report)
    for field in ("text", "passage", "question", "examples", "counts", "tokens_by_doc", "ids"):
        assert f'"{field}":' not in blob

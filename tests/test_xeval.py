"""Offline CPU checks for the matched X evaluation and its text-free summary."""
import csv
import json
from statistics import median
from types import SimpleNamespace

import pytest

from benchmarks.common import PUBLIC, read, sha
from benchmarks.xvariants import coverage_key
from experiments.plus import xeval as ev
from experiments.plus.compositional import MARKS, Position
from rai_superbpe import B96, DEFAULT, normalize


@pytest.fixture(scope="module")
def models():
    x = ev.xcodec.XTokenizer()
    return {"B": x.b, "X": x}


@pytest.fixture(scope="module")
def literal_models():
    x = ev.xcodec.XTokenizer(normalization="literal")
    return {"B": x.b, "X": x}


def test_default_and_historical_x_bases_are_distinct(models, monkeypatch):
    current = models["X"]
    legacy = ev.xcodec.XTokenizer(base_name=B96)
    assert current.base_name == DEFAULT and current.b.get_vocab_size() == 96_512
    assert legacy.b.get_vocab_size() == 96_000
    text = " ¡"
    assert current.encode(text) == [Position(96_000)]
    assert len(legacy.encode(text)) == 2
    for tok in (current, legacy):
        assert tok.decode(tok.encode(text)) == text
    assert read(ev.SPECS / "coverage.json")["tokenizer"] == B96
    monkeypatch.setattr(ev, "run", lambda *_: pytest.fail("Refuse archive writes before measuring"))
    with pytest.raises(SystemExit) as exc:
        ev.main(["--output", str(ev.SPECS / "coverage.json")])
    assert exc.value.code == 2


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


def test_both_views_preserve_literal_controls_and_detect_archive_drift(models, literal_models, monkeypatch):
    docs = ["Ştiinţă a\u0306", "Cărților! 💡", ev.SPECIAL_TOKENS[0]]
    expected = list(map(len, models["B"].raw_batch(docs)))
    seen = []
    default_batch = models["X"].encode_batch

    def observe(texts):
        seen.append(texts)
        return default_batch(texts)

    monkeypatch.setattr(models["X"], "encode_batch", observe)
    rows, lengths, literal_lengths = ev.both_views(models, literal_models, docs, expected)
    assert seen == [docs]
    for name, row in rows.items():
        assert row["changed_by_normalization"] == 1
        assert row["positions"] == sum(lengths[name])
        assert row["literal"]["positions"] == sum(literal_lengths[name])
        assert row["literal"]["ids_sha256"] != row["ids_sha256"]
        assert row["utf8_bytes"] == sum(len(normalize(t).encode()) for t in docs)
        assert row["literal"]["utf8_bytes"] == sum(len(t.encode()) for t in docs)
        assert row["round_trip_failures"] == row["literal"]["round_trip_failures"] == 0
    with pytest.raises(ValueError, match="archive"):
        ev.both_views(models, literal_models, docs, [expected[0]+1, expected[1]-1, expected[2]])
    with pytest.raises(ValueError, match="literal normalization"):
        ev.both_views(models, models, docs, expected)
    assert docs[1] not in json.dumps(rows, ensure_ascii=False)


def test_heldout_digest_checks_document_order(models, monkeypatch, tmp_path):
    tok = models["B"]
    domain = "web"
    texts = ["Salut", "București, România."]
    controls = ev.evaluate.coverage_domains
    reference, pairs = controls.score(tok, controls.piece_tables(tok), texts, domain)
    assert pairs[0, 0] != pairs[1, 0]
    fixture = tmp_path / "domains.csv"
    fixture.write_text(
        f"domain,model,document_counts_sha256\n{domain},{DEFAULT},{reference['document_counts_sha256']}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ev.evaluate, "HELDOUT", fixture)
    monkeypatch.setattr(ev.evaluate, "EXTRA", (domain,))
    assert ev.evaluate.heldout_counts(DEFAULT, tok, {domain: texts}) == {domain: pairs[:, 0].tolist()}
    with pytest.raises(ValueError, match="heldout counts changed"):
        ev.evaluate.heldout_counts(DEFAULT, tok, {domain: texts[::-1]})


def test_offsets_cover_complete_form_and_original_character_boundaries(models, literal_models):
    x = models["X"]
    text = "Cărților! 💡"
    view = ev.OffsetView(x)
    encoded = view.encode(text)
    assert encoded.offsets[0] == (0, len("Cărților!"))
    assert ev.g2.span_ids(encoded, 0, len("Cărților")) == encoded.ids[:1]
    assert encoded.offsets[-1][1] == len(text)
    legacy = "S\u0327tiinţă și cărți"
    raw = ev.OffsetView(literal_models["X"]).encode(legacy)
    assert literal_models["X"].decode(raw.ids) == legacy
    default = view.encode(legacy)
    assert x.decode(default.ids) == normalize(legacy)
    assert default.offsets[-1][1] == raw.offsets[-1][1] == len(legacy)
    assert default.ids == x.encode(normalize(legacy)) != raw.ids
    assert view.inputs == 2 and view.changed == 1
    with pytest.raises(ValueError, match="Content-only"):
        view.encode(text, add_special_tokens=True)


def test_offset_probes_check_real_scalar_and_batch_results(models, monkeypatch):
    tok = models["X"]
    text = "Ştiinţa şi a\u0306!"
    view = ev.OffsetView(tok)
    monkeypatch.setattr(tok, "encode_with_offsets", lambda raw: (tok.encode(raw), []))
    with pytest.raises(ValueError, match="offsets differ"):
        view.encode(text)
    monkeypatch.setattr(tok, "encode_batch_with_offsets", lambda texts: [([], []) for t in texts])
    with pytest.raises(ValueError, match="IDs differ"):
        view.encode_batch([text])


def test_g2_spelling_probes_use_default_and_literal_apis(models, literal_models, monkeypatch):
    probes = ev.g2.load_probes()
    tok = models["X"]
    seen = []
    encode = tok.encode

    def observe(text):
        seen.append(text)
        return encode(text)

    monkeypatch.setattr(tok, "encode", observe)
    default = ev.g2.evaluate(ev.OffsetView(tok), probes)
    literal = ev.g2.evaluate(ev.OffsetView(literal_models["X"]), probes)
    assert any(t != normalize(t) for t in seen)
    for key in ("cedilla_exact_id_match_pct", "nfd_exact_id_match_pct"):
        assert default[key] == 100
        assert literal[key] == 0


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


def test_live_x_inputs_match_independent_measurements():
    models = read(ev.DEST / "coverage.json")["models"]
    public = read(ev.DEST / "public.json")
    parallel = ev.parallel.read_counts(ev.parallel.DEST / "x-counts.json.gz")
    for name, measurements in parallel["models"].items():
        row = models[coverage_key(name)]
        documents = public["models"][public["aliases"].get(name, name)]
        assert row["public"]["positions"] == documents["tokens"]
        for domain, data in documents["domains"].items():
            assert row["domains"][domain]["ids_sha256"] == data["ids_sha256"]
        for key, sides in measurements.items():
            for side, data in sides.items():
                measured = row["parallel"][key][side]
                assert measured["positions"] == sum(data["counts"])
                assert measured["changed_by_normalization"] == data["changed"]


@pytest.mark.parametrize("key", ["flores", "raw", "wmt"])
def test_parallel_comparisons_pair_the_same_spelling_mode(key):
    models = read(ev.DEST / "coverage.json")["models"]
    sides = {name: m["parallel"][key] for name, m in models.items()}
    for row in sides.values():
        assert row["ro"]["inputs"] == row["en"]["inputs"] == (1999 if key == "wmt" else 2009)
        for lang in ("ro", "en"):
            default = row[lang]
            literal = default["literal"]
            assert default["round_trip_failures"] == literal["round_trip_failures"] == 0
            assert (default["ids_sha256"] == literal["ids_sha256"]) == (key == "wmt")
            extra = 0 if key == "wmt" else (2 if lang == "ro" else 4)
            assert literal["positions"] == default["positions"] + extra
    for mode in ("romanian", "literal"):
        def view(record):
            return record if mode == "romanian" else record["literal"]

        for row in sides.values():
            ro, en = [view(row[s])["positions"] for s in ("ro", "en")]
            gap = 100 * (ro / en - 1)
            stats = view(row)
            assert stats["gap_pct"] == pytest.approx(gap, abs=1e-6)
            assert stats["gap_ci95"][0] <= gap <= stats["gap_ci95"][1]
            for lang, count in (("ro", ro), ("en", en)):
                for ref in ("B", "X"):
                    control = view(sides[ref][lang])["positions"]
                    saved = 100 * (1 - count / control)
                    assert stats["vs_" + ref][lang][0] == pytest.approx(saved, abs=1e-6)


def test_summary_matches_control_archives_and_documents_all_views():
    report = read(ev.DEST / "coverage.json")
    models = report["models"]
    assert set(models) == {"B", "X", "learned", "adaptive"}
    pins, base = ev.reference()
    assert report["tokenizer"] == DEFAULT and report["schema"] == 2
    assert report["protocol"]["normalization"] == "romanian"
    assert report["inputs"] == pins
    ev.check_diagnostics(models["B"], base)
    assert report["environment"]["rayon_threads"] <= 3
    assert report["source_sha256"] == ev.provenance()
    assert report["bundle_sha256"] == ev.bundle_hashes()
    for mode in ("learned", "adaptive"):
        assert report["source_sha256"][f"reports/x2/{mode}.json"] == sha(ev.SPECS / f"{mode}.json")
    expected = ev.evaluate.control_counts(DEFAULT)
    sizes = {d: len(v) for d, v in expected.items()}
    for d, vector in expected.items():
        row = models["B"]["domains"][d]
        assert row["positions"] == sum(vector)
        if d in PUBLIC:
            assert row["ids_sha256"] == base["public"]["domains"][d]["ids_sha256"]
    with ev.evaluate.HELDOUT.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            d = record["domain"]
            if record["model"] == DEFAULT and d in ev.evaluate.EXTRA:
                sizes[d] = int(record["docs"])
                assert models["B"]["domains"][d]["positions"] == int(record["tokens"])
    archived = ev.parallel.read_counts(ev.PARALLEL_COUNTS)["models"][DEFAULT]
    for key in ("flores", "raw", "wmt"):
        for side in ("ro", "en"):
            row = models["B"]["parallel"][key][side]
            assert row["positions"] == sum(archived[key][side]["counts"])
            assert row["changed_by_normalization"] == archived[key][side]["changed"]
    for name, model in models.items():
        total, domains = model["public"], model["domains"]
        assert set(domains) == {*PUBLIC, *ev.evaluate.EXTRA, "rai108", "rai108_plain"}
        assert total["positions"] == sum(domains[d]["positions"] for d in PUBLIC)
        assert total["inputs"] == 3126 and total["utf8_bytes"] == 11670415
        for d, row in domains.items():
            assert row["inputs"] == sizes[d]
            assert row["round_trip_failures"] == row["literal"]["round_trip_failures"] == 0
            assert row["changed_by_normalization"] == int(d == "maths")
            assert (row["literal"]["ids_sha256"] != row["ids_sha256"]) == (d == "maths")
            assert row["literal"]["positions"] == row["positions"] + (10 if d == "maths" else 0)
            for ref in ("B", "X"):
                paired = row["vs_" + ref]
                assert sum(paired[k] for k in ("shorter", "same", "longer")) == row["inputs"]
                ref_size = models[ref]["domains"][d]["positions"]
                assert paired["savings_pct"] == pytest.approx(100 * (1 - row["positions"] / ref_size))
            if name != "B":
                assert row["vs_B"]["longer"] == 0 and row["modified"] <= row["positions"]
        assert model["syntax"]["vocab_size"] == model["g2"]["vocab_size"] == 96_512
        assert model["syntax"]["inputs"] == 9524 and model["syntax"]["overall"]["count"] == 208940
        assert model["syntax"]["changed_by_normalization"] == 1
        assert model["syntax"]["literal_changes"] == {"tokens": model["syntax"]["tokens"] + 2}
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

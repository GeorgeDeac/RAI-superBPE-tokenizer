"""Verify the structured linguistic rows against both sets of archived inputs."""
import pytest

from benchmarks import gate, linguistic, linguistic_report, xlinguistic
from benchmarks.common import ROOT, read
from benchmarks.xvariants import X_KEYS, load_x
from rai_superbpe import DEFAULT, display_name


def snapshots():
    return {k: read(linguistic.REPORTS / f"{k}.json") for k in linguistic_report.PAGES}


def test_full_render_keeps_flat_snapshots_and_separates_structured_rows():
    data = snapshots()
    pages = linguistic_report.pages(linguistic.REPORTS, data)
    assert data == snapshots()
    labels = list(map(display_name, X_KEYS))
    for path, text in pages.items():
        assert "[X coverage](../structured/coverage.json)" in text
        if path.stem == "g2":
            assert "96,512 base IDs" in text
            assert "100% parity with the default Romanian normalization" in text
            assert '0% parity with `normalization="literal"`' in text
        tables = [block for block in text.split("\n\n") if block.startswith("| Tokenizer |")]
        if path.stem == "diagnostics":
            # Flat pair rules and frequent merges have separate X packing tables.
            assert all(labels[0] not in t for t in tables[:2])
            tables = tables[2:]
        assert len(tables) == {"README": 1, "g2": 4, "syntax": 4, "diagnostics": 4, "gate": 3}[path.stem]
        for table in tables:
            rows = [line.split(" | ") for line in table.splitlines()[2:]]
            if path.stem != "diagnostics":
                expected_flat = 58 if path.stem in ("g2", "syntax") else 27
                assert len(rows) == expected_flat + len(X_KEYS)
            assert [r[0] for r in rows[-4:]] == [f"| {label}" for label in labels]
            assert rows[-1][1:] == rows[-2][1:]  # parallel and adaptive
            assert all(len(r) == len(table.splitlines()[0].split(" | ")) for r in rows)
        if path.stem == "gate":
            assert all(line.endswith("| — |") for line in tables[0].splitlines()[-4:])
            assert "26 of 27 flat tokenizers passed" in text
        if path.stem == "diagnostics":
            assert f"| {labels[0]} | 14.4% | 97.0% | 0.0% | 0.0% | 0.0% | 98.29% | 4 |" in text


def test_subset_excludes_x_and_full_render_rejects_mismatched_protocol():
    data = snapshots()
    data["gate"]["seed"] += 1
    with pytest.raises(ValueError, match="protocol"):
        linguistic_report.pages(linguistic.REPORTS, data)
    data["gate"]["seed"] -= 1
    data["syntax"]["models"][DEFAULT]["tokens"] += 1
    with pytest.raises(ValueError, match="SuperBPE B"):
        linguistic_report.pages(linguistic.REPORTS, data)
    for topic in data.values():
        topic["models"] = {DEFAULT: topic["models"][DEFAULT]}
    pages = linguistic_report.pages(linguistic.REPORTS, data)
    assert all(display_name(DEFAULT) in body and display_name("x-fixed") not in body for body in pages.values())


def test_render_rejects_stale_x_tuple_digest(monkeypatch):
    audit = read(xlinguistic.PUBLISHED)
    audit["models"]["X"]["domains"]["wiki"]["ids_sha256"] = "stale"
    monkeypatch.setattr(linguistic_report, "read", lambda path: audit if path == xlinguistic.PUBLISHED else read(path))
    with pytest.raises(ValueError, match="Inconsistent X measurements for x-fixed"):
        linguistic_report.structured(snapshots())


@pytest.mark.parametrize("path", [xlinguistic.COVERAGE, xlinguistic.PUBLISHED])
def test_render_rejects_nondefault_x_protocol(monkeypatch, path):
    data = read(path)
    protocol = data["protocol"] if path == xlinguistic.COVERAGE else data
    protocol["normalization"] = "literal"
    monkeypatch.setattr(linguistic_report, "read", lambda p: data if p == path else read(p))
    with pytest.raises(ValueError, match="protocol"):
        linguistic_report.structured(snapshots())


def test_archived_packing_and_gate_totals():
    results = snapshots()
    x = linguistic_report.structured(results)
    assert tuple(x) == X_KEYS
    assert all(r["g2"]["vocab_size"] == r["syntax"]["vocab_size"] == 96_512 for r in x.values())
    assert x["x-adaptive"] == x["x-parallel"]
    control = results["gate"]["models"][DEFAULT]["tokens"]
    public = read(ROOT / "reports/structured/public.json")
    for name, row in x.items():
        evidence = public["models"][public["aliases"].get(name, name)]
        audit = row["audit"]
        assert "pass" not in audit
        assert sum(audit["widths"].values()) == row["public"]["collapsed_spans"]
        saved = sum((int(k) - 1) * n for k, n in audit["widths"].items())
        assert control - saved == audit["positions"] == row["public"]["positions"]
        assert row["numbers"]["triples"] == row["numbers"]["isolated"] == 1000
        assert row["g2"]["changed_by_normalization"] == 2 * results["g2"]["spelling_pairs"]
        for field in ("cedilla_exact_id_match_pct", "nfd_exact_id_match_pct"):
            assert row["g2"][field] == 100
            assert row["g2"]["literal_changes"][field] == 0
        for field in ("g2", "syntax"):
            assert row[field]["round_trip_failures"] == row[field]["literal_round_trip_failures"] == 0
        for key, domain in audit["domains"].items():
            assert domain["ids_sha256"] == row["domains"][key]["ids_sha256"]
            assert domain["collapsed_positions"] == evidence["domains"][key]["collapsed"]
            assert domain["diacritics_in"] == domain["diacritics_out"]
            assert domain["roundtrip_failures"] == domain["docs_with_control_ids"] == 0
        for view, field in (("original", "positions"), ("collapsed", "collapsed_positions")):
            assert audit[field] == sum(d[field] for d in audit["domains"].values())
            for name in gate.BASELINES:
                ratio = audit[field] / results["gate"]["baselines"][name][view]
                interval = audit["vs"][name][view]
                assert interval["lo"] <= interval["reduction"] == 1 - ratio <= interval["hi"]


def test_measure_uses_matched_documents_and_checks_digest(monkeypatch):
    from experiments.plus.xeval import score

    tok = load_x("x-fixed")
    docs = ["Cărților!  O notă.", "Art. 1.\nNoua  lege.", "Știință și  cultură."]
    data = {domain: [text] for domain, text in zip(gate.ORDER, docs, strict=True)}
    coverage = {"domains": {}, "public": {"collapsed_spans": 0}}
    for domain, texts in data.items():
        rows, _ = score({"B": tok.b, "X": tok}, texts)
        coverage["domains"][domain] = rows["X"]
        coverage["public"]["collapsed_spans"] += rows["X"]["collapsed_spans"]
    counts = {d: [10] for d in gate.ORDER}
    refs = {"example": {"original": counts, "collapsed": counts}}
    row = xlinguistic.measure(tok, data, gate.prepare(data), refs, coverage)
    lengths = [len(tok.encode(text)) for text in docs]
    assert row["vs"]["example"]["original"] == gate.paired(lengths, [10] * len(docs))
    assert row["collapsed_positions"] == sum(len(tok.encode(t.replace("  ", " "))) for t in docs)
    with monkeypatch.context() as patch:
        encode = tok.encode_batch
        patch.setattr(tok, "encode_batch", lambda texts: [r[::-1] for r in encode(texts)])
        with pytest.raises(ValueError, match="packing differs"):
            xlinguistic.measure(tok, data, gate.prepare(data), refs, coverage)
    coverage["domains"]["wiki"]["ids_sha256"] = "changed"
    with pytest.raises(ValueError, match="digest changed on wiki"):
        xlinguistic.measure(tok, data, gate.prepare(data), refs, coverage)

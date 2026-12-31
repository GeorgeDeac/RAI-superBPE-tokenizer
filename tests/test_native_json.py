"""Keep the remaining single-file failures visible until parity is exact."""
from benchmarks.common import ROOT, read
from benchmarks.native_json import BOUNDARIES, control_probe, reload_candidate
from benchmarks.native_compile import compile_candidate
from rai_superbpe import DEFAULT, MODELS, load


def test_reloaded_single_stage_boundaries_and_control_policy():
    engine = load()
    candidate = reload_candidate(engine)
    phrase, code = " de la", "    def"
    assert engine.raw_batch([phrase, code]) == [[80002], [80023]]
    assert candidate.encode(phrase).ids == [80002]
    assert candidate.encode(code).ids == [457, 807]
    assert candidate.decode([457, 807]) == engine.decode([80023]) == code
    # The unbroken string already fails with the concatenated merge ranks.
    # Introducing a boundary inside the string cannot give it one ID.
    assert compile_candidate(engine, "flat").encode(code).ids == [404, 1734]
    assert control_probe(engine, candidate) == dict(literal_mismatches=128, skip_failures=0)
    stripped = reload_candidate(engine, controls=False)
    assert control_probe(engine, stripped) == dict(literal_mismatches=0, skip_failures=128)


def test_single_file_report_uses_same_fits_and_corpus():
    results = read(ROOT / "reports/native-json/results.json")
    previous = read(ROOT / "reports/native-fast/compilation.json")
    assert results["boundary_pattern"] == BOUNDARIES
    assert results["corpus"] == previous["corpus"] == read(ROOT / "reports/public.json")["corpus"]
    assert results["models"].keys() == {p.parent.name for p in MODELS.glob("*/stage1.json")}
    assert results["models"][DEFAULT]["different_documents"] == 87
    assert results["models"][DEFAULT]["blocked_surfaces"] == 449
    for name, row in results["models"].items():
        assert 0 < row["different_documents"] < previous["models"][name]["numeric"]["id_mismatches"]
        assert row["roundtrip_failures"] == 0
        assert row["controls"] == dict(literal_mismatches=128, skip_failures=0)
        assert row["stripped"] == dict(literal_mismatches=0, skip_failures=128)

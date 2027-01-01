"""Keep the remaining single-file failures visible until parity is exact."""
from benchmarks.common import ROOT, read
from benchmarks.native_json import BOUNDARIES, control_probe, reload_candidate
from benchmarks.native_compile import compile_candidate
from rai_superbpe import B96, MODELS, load


def test_reloaded_single_stage_boundaries_and_control_policy():
    engine = load(B96)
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
    assert results["models"].keys() == {p.parent.name for p in MODELS.glob("*/stage1.json") if p.parent.name.endswith(("-A", "-B", "-C"))}
    assert results["models"][B96]["different_documents"] == 87
    assert results["models"][B96]["blocked_surfaces"] == 449
    for name, row in results["models"].items():
        assert 0 < row["different_documents"] < previous["models"][name]["numeric"]["id_mismatches"]
        assert row["roundtrip_failures"] == 0
        assert row["controls"] == dict(literal_mismatches=128, skip_failures=0)
        assert row["stripped"] == dict(literal_mismatches=0, skip_failures=128)


def test_archived_first_compiler_measurements_and_cpu_trials():
    from statistics import median

    folder = ROOT / "reports/native-json"
    previous = read(folder / "results.json")
    current = read(folder / "compiled.json")
    speed = read(folder / "speed.json")
    assert current["corpus"] == previous["corpus"]
    assert current["models"].keys() == previous["models"].keys() == speed["models"].keys()
    assert sum(speed["documents"].values()) == 90
    for name, result in current["models"].items():
        assert result["compiler"]["model"] == name and result["compiler"]["approximate"]
        g = result["groups"]
        assert len(g) == 23 and sum(row["samples"] for row in g.values()) == 36064
        assert sum(g[key]["before"] for key in current["corpus"]) == previous["models"][name]["different_documents"]
        assert all(row["decode_errors"] == 0 for row in g.values())
        assert all(row["newly_failing"] <= row["after"] <= row["samples"] for row in g.values())
        assert result["controls"] == dict(cases=128, bare_json_errors=128, flagged_json_errors=0,
                                          hf_literal_errors=0, skip_errors=0, keep_errors=0, chat_errors=0)
        trial = speed["models"][name]
        for key, times in trial["nanoseconds"].items():
            assert len(times) == speed["repeats"] == 5
            assert speed["source_bytes"] * 1000 / median(times) == trial["MB_s"][key]
    default = current["models"][B96]["groups"]
    assert sum(r["after"] for r in default.values()) == default["code"]["after"] == 10
    assert sum(r["offset_errors"] for r in default.values()) == default["code"]["offset_errors"] == 10
    assert sum(default[d]["compiled_tokens"] for d in current["corpus"]) == 2241911

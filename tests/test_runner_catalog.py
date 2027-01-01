"""Published study inventory and replay plans. Do not execute expensive drivers here."""

import re
from pathlib import Path

import pytest

from benchmarks.common import ROOT
from benchmarks.runner import catalog
from rai_superbpe import B96, REGIONAL, UNICODE
from rai_superbpe.names import COVERAGE, RELEASE


def test_domain_figures(monkeypatch, tmp_path):
    # CI runs this renderer in the repository and inspects git diff. The replay
    # check must preserve a contributor's working files, even when they are stale.
    from benchmarks import domain_figures

    published = domain_figures.HERE
    monkeypatch.setattr(domain_figures, "HERE", tmp_path)
    for name in ("rai150m.json", "compression.json"):
        (tmp_path / name).write_bytes((published / name).read_bytes())
    domain_figures.bpb()
    domain_figures.savings()
    for name in ("bpb.svg", "savings.svg"):
        assert (tmp_path / name).read_bytes() == (published / name).read_bytes()


def test_generated_inventory_is_current_and_links_to_the_evidence():
    page = catalog.markdown()
    assert (ROOT / "docs/benchmark-index.md").read_bytes() == page.encode()
    assert page.endswith("\n") and tuple(catalog.CATALOG) == catalog.SUITES
    for suite, studies in catalog.CATALOG.items():
        assert studies
        for study in studies:
            assert f"| `{suite}` | [{study.title}](../{study.evidence})" in page
            assert (ROOT / study.evidence.split("#")[0]).exists()


def test_all_tests_have_focused_suites(tmp_path):
    plan = catalog.jobs(ROOT, {}, tmp_path, "check")
    assert plan["tests"] == [("check-tests", ["-m", "pytest", "-q"])]
    modules = set()
    for suite in catalog.SUITES:
        if suite == "tests":
            continue
        args = dict(plan[suite])[f"check-{suite}-tests"]
        assert args[:3] == ["-m", "pytest", "-q"] and args[3:]
        for selector in args[3:]:
            file, _, node = selector.partition("::")
            path = ROOT / file
            modules.add(path)
            if node:
                assert f"def {node.partition('[')[0]}(" in path.read_text(encoding="utf-8")
    assert modules == set((ROOT / "tests").glob("test_*.py"))


def test_replay_preserves_pinned_profiles_alongside_regional(tmp_path):
    check = catalog.jobs(ROOT, {}, tmp_path, "check")
    runtime = dict(check["runtime"])["check-runtime-tests"]
    assert "tests/test_benchmarks.py::test_default_profile_runtime_matches_pinned_inputs_and_raw_traces" in runtime
    for suite, job in (("compression", "check-public"), ("linguistic", "check-linguistic")):
        argv = dict(check[suite])[job]
        assert argv[argv.index("--models") + 1:argv.index("--output")] == [
            "quota-both-A", B96, *COVERAGE, REGIONAL, RELEASE
        ]
    measure = catalog.jobs(ROOT, {}, tmp_path, "measure")
    jobs = {name: argv for group in measure.values() for name, argv in group}
    for name in ("coverage-cpu", "coverage-projection", "proxy-coverage"):
        argv = jobs["measure-" + name]
        assert UNICODE in argv and REGIONAL not in argv
    for name in ("default-cpu", "default-projection"):
        argv = jobs["measure-" + name]
        assert UNICODE in argv and REGIONAL in argv
    proxy = jobs["measure-proxy-regional"]
    assert proxy[proxy.index("--models") + 1:proxy.index("--out")] == [RELEASE, REGIONAL, "--compose"]


def test_replay_plans_are_stable_and_do_not_execute(tmp_path):
    out = tmp_path / "scratch space"
    ids = set()
    for mode in ("check", "measure", "render"):
        plan = catalog.jobs(ROOT, {}, out, mode)
        assert tuple(plan) == catalog.SUITES
        assert plan == catalog.jobs(ROOT, {}, out, mode)
        for group in plan.values():
            for name, args in group:
                assert re.fullmatch(f"{mode}-[a-z0-9-]+", name) and name not in ids
                ids.add(name)
                assert args and all(isinstance(s, str) for s in args)
                assert "--download" not in args
                if args[0] == "-m":
                    if args[1] not in ("pytest", "bakeoff.run"):
                        assert ROOT.joinpath(*args[1].split(".")).with_suffix(".py").is_file()
                else:
                    assert args[0].endswith(".py") and (ROOT / args[0]).is_file()
    assert not out.exists()
    with pytest.raises(ValueError, match="mode"):
        catalog.jobs(ROOT, {}, out, "unsupported")


@pytest.mark.parametrize("mode", ["measure", "check"])
def test_fresh_results_stay_out_of_publications(tmp_path, mode):
    out = tmp_path / "scratch"
    with pytest.raises(ValueError, match="scratch"):
        catalog.jobs(ROOT, {}, ROOT / "out/../reports/experiment", mode)
    for group in catalog.jobs(ROOT, {}, out, mode).values():
        for name, args in group:
            if mode == "check":
                assert not {"--external-dir", "--inputs", "--extra-domains", "--train"} & set(args)
                assert (
                    "--check" in args
                    or args[1] == "pytest"
                    or args[1:] == ["benchmarks.romanian_pairs", "validate"]
                )
            if name == "measure-coverage-fit":
                # This option selects the manifests to compare against, not an output folder.
                assert "--check" in args
                continue
            for flag in ("--out", "--output", "--exports", "--save", "--results"):
                if flag in args:
                    assert Path(args[args.index(flag) + 1]).is_relative_to(out), name
            if args[1] in ("benchmarks.public", "benchmarks.supplement", "benchmarks.linguistic"):
                assert "--output" in args and "--check" in args


def test_render_uses_saved_counts_and_stages_only_with_catalog(tmp_path):
    inputs = {"hub_catalog": tmp_path / "catalog.json"}
    out = tmp_path / "new run"
    original = catalog.jobs(ROOT, inputs, out, "render")
    assert original["reports"] == [("render-report", ["-m", "benchmarks.report"])]
    inputs["hub_catalog"].touch()
    jobs = catalog.jobs(ROOT, inputs, out, "render")
    assert jobs["reports"][-1] == (
        "render-hub",
        ["tools/prepare_hub.py", str(inputs["hub_catalog"]), str(out / "hub-release"), "--release"],
    )
    args = {name: argv for group in jobs.values() for name, argv in group}
    assert "--render-only" in args["render-linguistic"]
    assert "--from-counts" in args["render-compare-noise"]
    assert "--render" in args["render-context"]
    assert "--measure" not in args["render-features"]
    assert all(not jobs[key] for key in ("tests", "integration", "runtime", "gpu"))


def test_measurement_inputs_and_chained_jobs(tmp_path):
    inputs = {k: tmp_path / f"local {k}" for k in catalog.INPUTS}
    out = tmp_path / "run"
    plan = catalog.jobs(ROOT, inputs, out, "measure")
    args = {name: argv for group in plan.values() for name, argv in group}
    assert "--measure" in args["measure-features"] and "--check" in args["measure-features"]
    assert "--check" in args["measure-trace"]
    assert all("--previous" not in argv for argv in args.values())
    for key in ("parallel", "sweep", "spacing"):
        replay = args[f"measure-{key}"]
        assert {"--extended", "--check", str(inputs["external"]), str(inputs["parallel"])} <= set(replay)
    assert str(inputs["flores_plus"]) in args["measure-flores-plus"]
    assert str(inputs["g2"]) in args["measure-domain-inputs"]
    assert str(inputs["wiki"]) in args["measure-domain-inputs"]
    assert str(inputs["rai150m"]) in args["measure-g4"]
    for producer, source, consumer, target in (
        ("domain-fit", "--output", "domain", "--vocab"),
        ("proxy-matrix", "--out", "proxy-replay", "--matrix"),
        ("proxy-coverage", "--out", "coverage-report", "--quality"),
        ("transfer", "--save", "g4", "--adapted"),
        ("json-compile", "--exports", "json-stress", "--exports"),
    ):
        first, second = "measure-" + producer, "measure-" + consumer
        assert list(args).index(first) < list(args).index(second)
        assert args[first][args[first].index(source) + 1] == args[second][args[second].index(target) + 1]

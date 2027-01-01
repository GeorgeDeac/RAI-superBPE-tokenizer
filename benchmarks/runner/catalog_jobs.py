"""Replay commands for the published comparisons. Building a plan never starts a driver."""

import os
from pathlib import Path

from rai_superbpe.names import B96, COVERAGE, REGIONAL, RELEASE

Job = tuple[str, list[str]]

# pytest selectors are relative to tests/test_*.py. Split cross-suite modules
# so a focused check needn't exercise unrelated corpora or backends.
TESTS = {
    "compression": (
        "evidence",
        "compare_features",
        "train",
        "train_mix",
        "runner_romanian::test_compression_replays_matched_rows_and_integrity_checks",
        "runner_romanian::test_small_checkpoint_does_not_depend_on_registered_ids",
        "runner_romanian::test_smoke_flags_unexpected_content_loss",
    ),
    "fallback": (
        "unicode_upgrade",
        "coverage",
        "coverage_g2",
        "coverage_domains",
        "g2_fallback",
        "runner_romanian::test_legacy_and_title_forms_preserve_case_and_unknowns_are_not_fallback",
        "runner_romanian::test_g2_macro_rates_weight_domains_equally_and_pair_the_same_draws",
        "runner_romanian::test_dependencies_and_untrusted_g2_manifest",
        "runner_romanian::test_pinned_g2_replays_domain_rates_intervals_and_document_digest_when_available",
    ),
    "linguistic": ("linguistic", "runner_romanian::test_linguistic_replays_counts_offsets_and_short_probes"),
    "sensitivity": (
        "selection",
        "romanian_pairs",
        "sensitivity",
        "sensitivity_merges",
        "sensitivity_noise",
        "sensitivity_downstream",
        "compare_noise",
        "robust_pilot",
        "runner_panels::test_sensitivity_replays_both_paired_panels_and_all_doses",
        "runner_panels::test_rank_tests_group_duplicate_treatments",
        "runner_panels::test_uncatalogued_fit_uses_actual_checkpoint",
    ),
    "parallel": (
        "parallel",
        "runner_panels::test_full_local_inputs_when_available[parallel]",
        "runner_panels::test_external_inputs_are_independent_and_locked",
    ),
    "multilingual": ("regional", "flores_plus", "runner_panels::test_full_local_inputs_when_available[multilingual]"),
    "domains": (
        "domain",
        "compare_domains",
        "runner_panels::test_full_local_inputs_when_available[domains]",
        "runner_panels::test_loss_is_flagged_without_saving_input_text",
        "runner_catalog::test_domain_figures",
    ),
    "context": (
        "efficiency",
        "compare_context",
        "runner_panels::test_context_replays_all_windows_appends_and_rewrites",
    ),
    "runtime": (
        "runtime",
        "normalization",
        "stream",
        "benchmarks::test_cpu_and_streaming_smoke",
        "benchmarks::test_default_profile_runtime_matches_pinned_inputs_and_raw_traces",
        "runner_systems::test_cpu_and_streaming",
        "runner_systems::test_dependencies_are_suite_specific",
    ),
    "integration": (
        "transformers",
        "ecosystem",
        "serving",
        "native_fast",
        "native_json",
        "json_compiler",
        "verified",
        "runner_systems::test_offline_export_and_parity",
    ),
    "quality": (
        "scratch",
        "coverage_report",
        "g4",
        "benchmarks::test_public_samples_and_historical_windows",
        "benchmarks::test_window_exclusions_and_output_guard",
        "benchmarks::test_matrix_and_byte_weighted_pairing",
        "benchmarks::test_proxy_smoke_and_checkpoint_integrity",
        "runner_systems::test_proxy_trains_on_registered_ids",
        "runner_systems::test_proxy_supplied_inputs_and_unmatched_references",
        "runner_systems::test_proxy_pairing_replays_archived_interval",
    ),
    "gpu": (
        "benchmarks::test_projection_protocol",
        "runner_systems::test_archived_cuda_counts_only_the_candidate",
        "runner_systems::test_full_gpu_projections_match_only_the_selected_trials",
        "runner_systems::test_cuda_requires_hardware_or_suitable_trials",
    ),
    "research": ("repair", "premiums", "utilization", "optimized_unicode", "adaptive_regional",
                 "morphology", "bytespan", "interactions", "unicode_explorer"),
    "reports": ("names", "training_data", "hub_release", "runner", "runner_catalog"),
    "tests": (),
}
SUITES = tuple(TESTS)
# The original proxy replay and coverage reports have a fixed roster.
PROFILES = (B96, *COVERAGE)
CURRENT_PROFILES = (*PROFILES, REGIONAL)


def _job(name: str, driver: str, *args: str | Path) -> Job:
    module = driver if "." in driver else "benchmarks." + driver
    entry = [driver] if driver.endswith(".py") else ["-m", module]
    return name, [*entry, *map(str, args)]


def checks(out: Path) -> dict[str, list[Job]]:
    # These three drivers still write the selected results with --check.
    sample = ("--models", "quota-both-A", *CURRENT_PROFILES, RELEASE)
    groups = {
        "compression": [
            _job("public", "public", "--check", *sample, "--output", out / "public.json"),
            _job("supplement", "supplement", "--check", "--output", out / "supplement.json"),
            _job("features", "compare_features", "--check"),
        ],
        "linguistic": [_job("linguistic", "linguistic", "--check", *sample, "--output", out / "linguistic")],
        "sensitivity": [
            _job("pairs", "romanian_pairs", "validate"),
            _job("sensitivity", "sensitivity", "--check"),
            _job("merges", "sensitivity_merges", "--check"),
            _job("noise", "sensitivity_noise", "--check"),
            _job("downstream", "sensitivity_downstream", "--check"),
            _job("compare-noise", "compare_noise", "--check"),
            _job("selection", "selection", "--check"),
        ],
        "parallel": [_job("parallel", "parallel_stats", "--check")],
        "multilingual": [_job("flores-plus", "flores_plus_report", "--check")],
        "domains": [_job("domains", "compare_domains", "--check")],
        "context": [
            _job("efficiency", "efficiency_stats", "--check"),
            _job("context", "compare_context", "--check"),
        ],
        "quality": [_job("coverage", "coverage_report", "--check"), _job("g4", "g4_report", "--check"),
                    _job("scratch", "scratch", "--check")],
        "research": [_job(key.replace("_", "-"), key, "--check")
                     for key in (*TESTS["research"], "repair_probe")],
        "reports": [_job("report", "report", "--check")],
    }
    for suite, selectors in TESTS.items():
        paths = []
        for selector in selectors:
            file, sep, node = selector.partition("::")
            paths.append(f"tests/test_{file}.py{sep}{node}")
        name = f"{suite}-tests" if selectors else "tests"
        groups.setdefault(suite, []).append((name, ["-m", "pytest", "-q", *paths]))
    return groups


def renders(root: Path, inputs: dict[str, Path], out: Path) -> dict[str, list[Job]]:
    reports = root / "reports"
    boards = reports / "leaderboards"
    groups = {
        "compression": [_job("features", "compare_features")],
        "linguistic": [_job("linguistic", "linguistic", "--render-only", "--output", reports / "linguistic")],
        "sensitivity": [
            _job("pairs", "romanian_pairs", "report", "--out", reports / "romanian-pairs"),
            _job("sensitivity", "sensitivity"),
            _job("downstream", "sensitivity_downstream"),
            _job("selection", "selection", "--render"),
            _job(
                "compare-noise",
                "compare_noise",
                "--from-counts",
                boards / "noise-counts.json.gz",
                "--output",
                boards,
            ),
        ],
        "parallel": [_job("parallel", "parallel_stats")],
        "multilingual": [_job("flores-plus", "flores_plus_report")],
        "domains": [
            _job("domains", "compare_domains", "--output", boards),
            _job("domain-figures", "domain_figures"),
        ],
        "context": [_job("efficiency", "efficiency_stats"), _job("context", "compare_context", "--render")],
        "quality": [_job("g4", "g4_report")],
        "research": [
            _job("repair", "repair", "--render"),
            _job("premiums", "premiums", "--output", reports / "premiums"),
            _job("utilization", "utilization", "--render"),
            _job("optimized-unicode", "optimized_unicode", "--render"),
            _job("repair-probe", "repair_probe"),
            _job("adaptive-regional", "adaptive_regional", "--render"),
            _job("morphology", "morphology"),
            _job("bytespan", "bytespan", "--render"),
            _job("interactions", "interactions", "--render"),
            _job("unicode-explorer", "unicode_explorer"),
        ],
        # Keep the shared pages after their statistics, and stage the card last.
        "reports": [_job("report", "report")],
    }
    catalog = inputs.get("hub_catalog")
    if catalog and catalog.is_file():
        groups["reports"].append(
            _job("hub", "tools/prepare_hub.py", catalog, out / "hub-release", "--release")
        )
    return groups


def _g2(out: Path, external: Path) -> list[Job]:
    # The pinned bakeoff checkout supplies both its registry and its corpus.
    # Its original 54 entries and three additional profiles use separate runs.
    folder = out / "g2"
    return [
        # Windows spawn must serialize a large corpus to each subprocess.
        _job(
            "g2-registered",
            "bakeoff.run",
            "--jobs",
            "1" if os.name == "nt" else "4",
            "--results",
            folder / "counts",
        ),
        _job("g2-profiles", "g2_controls", "--profiles", "--output", folder),
        _job("g2-combine", "g2_controls", "--combine", folder / "counts", "--output", folder),
        _job("g2-audit", "g2_audit", "--output", folder / "audit.json"),
        _job("g2-spaces", "g2_controls", "--output", folder),
        _job("g2-local", "g2_controls", "--external-dir", external, "--output", folder),
        _job(
            "g2-fallback",
            "g2_fallback",
            "--results",
            folder / "combined",
            "--checks",
            folder,
            "--local",
            folder / "local",
            "--output",
            folder / "report",
        ),
        _job("g2-coverage", "coverage_g2", "--official", folder / "counts", "--output", out / "coverage"),
    ]


def _integration(out: Path, corpora: tuple) -> list[Job]:
    stock, fit = out / "exports", out / "fit"
    diagnostic = out / "regression"
    program = ("--program", diagnostic / "native_rules.json", "--exports", diagnostic / "exports")
    return [
        _job("hf-python", "hf_parity", "--all"),
        _job("hf-fast", "hf_parity", "--all", "--engine", "fast"),
        _job("hf-export", "hf_parity", "--all", "--fast-export"),
        _job("native-compile", "native_compile", "--all", "--output", out / "compilation.json"),
        _job("json-split", "native_json", "--all", "--output", out / "results.json"),
        _job("json-refine", "refine_json", "--out", fit),
        _job(
            "json-compile",
            "json_compiler",
            "--all",
            "--check",
            "--exports",
            stock,
            *corpora,
            "--output",
            out / "verified.json",
        ),
        _job("json-stress", "json_stress", "--all", "--exports", stock, "--output", out / "stress.json"),
        _job(
            "json-speed",
            "json_speed",
            "--all",
            "--exports",
            stock,
            "--repeats",
            "5",
            "--output",
            out / "verified-speed.json",
        ),
        _job("json-regression-fit", "refine_json", "--regression", *corpora, "--out", diagnostic),
        _job(
            "json-regression",
            "json_compiler",
            "--all",
            *program,
            *corpora,
            "--output",
            diagnostic / "results.json",
        ),
        _job(
            "json-regression-stress", "json_stress", "--all", *program, "--output", diagnostic / "stress.json"
        ),
    ]


def _research(out, external, heldout, parallel, train, g2, emoji) -> list[Job]:
    fits = out / "bytespan/models"
    optimized = out / "optimized/report"
    work = out / "interactions"
    args = ("--work", work, "--fits", fits)
    return [
        _job("repair", "repair", "--measure", "--flores", parallel / "flores.tgz",
             "--extra", heldout, "--output", out / "repair"),
        _job("premiums", "premiums", "--flores", parallel / "flores.tgz", "--output", out / "premiums"),
        _job("utilization", "utilization", "--measure", "--inputs", parallel, "--external-dir", external,
             "--extra-domains", heldout, "--train", train, "--out", out / "utilization"),
        _job("optimized-unicode", "optimized_unicode", "--refresh", "--parts", train.parent,
             "--heldout", heldout, "--emoji-test", emoji, "--checkpoint", out / "optimized/model",
             "--report-dir", optimized),
        _job("repair-probe", "repair_probe", "--measure", "--optimized-report", optimized,
             "--out", out / "repair-probe"),
        _job("adaptive-regional", "adaptive_regional", "--refresh", "--corpus", g2,
             "--heldout", heldout, "--flores", parallel / "flores.tgz", "--output", out / "adaptive/model",
             "--report-dir", out / "adaptive/report"),
        _job("morphology", "morphology", "--measure", "--external-dir", external, "--inputs", parallel,
             "--output", out / "morphology"),
        _job("bytespan", "bytespan", "--refresh", "--recovery", train.parent.parent,
             "--work", fits, "--report-dir", out / "bytespan/report"),
        _job("interactions-build", "interactions", *args, "--build", "--g2", g2,
             "--optimized-report", optimized),
        _job("interactions-text", "interactions", *args, "--part", "text", "--g2", g2,
             "--heldout", heldout, "--parallel", parallel),
        _job("interactions-morphology", "interactions", *args, "--part", "morphology"),
        _job("interactions-quality", "interactions", *args, "--part", "quality",
             "--train", train, "--heldout", heldout, "--g2", g2),
        _job("interactions", "interactions", *args, "--assemble", "--out", work / "report"),
        _job("unicode-explorer", "unicode_explorer", "--external-dir", external, "--check"),
    ]


def measurements(root: Path, inputs: dict[str, Path], out: Path) -> dict[str, list[Job]]:
    # Planning one suite must work even when inputs for other suites are absent.
    # Leave missing prerequisites visible in the plan for the drivers to validate.
    def path(key: str, default: str) -> Path:
        return inputs.get(key, root / default)

    parallel = path("parallel", "out/parallel-inputs")
    external = path("external", "external")
    heldout = path("heldout", "heldout")
    sample = path("sample", "out/quota/sample.jsonl")
    model = path("rai150m", "out/rai-150m-base")
    bakeoff = path("bakeoff", "out/bakeoff")
    controls = ("--external-dir", external)
    panel = (*controls, "--inputs", parallel)
    extra = ("--extra-domains", heldout)
    history = (*extra, "--lab-wiki", path("lab_wiki", "clean.jsonl"))
    training = ("--train", path("train", "data/local/train.jsonl"), *extra)
    domain = out / "domain"
    proxy = domain / "proxy"
    gpu = out / "gpu"
    matrix, coverage = gpu / "matrix", gpu / "coverage-matrix"

    def prepare(name: str, folder: Path) -> Job:
        return _job(
            name,
            "training/domain_prepare.py",
            "--corpus",
            inputs.get("g2", bakeoff / "corpus"),
            "--wiki",
            path("wiki", "data/local/wiki.parquet"),
            "--out",
            folder,
        )

    groups = {
        "compression": [
            _job("public", "public", *controls, "--check", "--output", out / "public.json"),
            _job(
                "supplement",
                "supplement",
                *controls,
                *history,
                "--check",
                "--output",
                out / "supplement.json",
            ),
            _job("features", "compare_features", "--measure", *panel, "--check"),
        ],
        "fallback": [
            _job(
                "coverage-fit",
                "training.fit_coverage",
                sample,
                "--output",
                root / "src/rai_superbpe/models",
                "--check",
            ),
            _job("coverage-stress", "coverage_stress", "--check"),
            _job(
                "coverage-domains", "coverage_domains", "--flores", parallel / "flores.tgz", *extra, "--check"
            ),
            *_g2(out, external),
            _job("unicode-build", "training.unicode_upgrade", "--output", out / "unicode"),
            _job("unicode-padded", "training.unicode_upgrade", "--padded", "--output", out / "unicode"),
            _job("unicode-scores", "training.unicode_upgrade", "--evaluate", "--output", out / "unicode",
                 "--flores", parallel / "flores.tgz", "--heldout", heldout),
            _job("unicode-usage", "training.unicode_upgrade", "--training-prefix", sample,
                 "--output", out / "unicode"),
        ],
        "linguistic": [
            _job("linguistic", "linguistic", *controls, "--check", "--output", out / "linguistic"),
            _job("gate", "gate", *controls, "--output", out / "linguistic/gate_counts.json"),
        ],
        "sensitivity": [
            _job("pairs", "romanian_pairs", "run", *controls, "--check", "--out", out / "romanian-pairs"),
            _job("merges", "sensitivity_merges", "--check"),
            _job("noise", "sensitivity_noise", "--check"),
            _job("compare-noise", "compare_noise", *panel, "--output", out / "leaderboards/noise"),
            prepare("pilot-inputs", out / "pilot"),
            _job("robust-pilot", "training/robust_pilot.py", "--train", out / "pilot/train.jsonl", "--check"),
            _job("selection", "selection", "--work", out / "selection", "--output", out / "selection/report",
                 "--external-dir", external, "--g2", inputs.get("g2", bakeoff / "corpus")),
        ],
        "parallel": [
            _job(name, "parallel", *panel, "--extended", *options, "--check", "--out", out / "parallel")
            for name, options in (("parallel", ()), ("sweep", ("--sweep",)), ("spacing", ("--spacing",)))
        ],
        "multilingual": [
            _job("regional", "training.regional_eval", "--check", "--flores", parallel / "flores.tgz",
                 "--web", heldout / "web.jsonl"),
            _job(
                "flores-plus",
                "flores_plus",
                "--inputs",
                parallel,
                "--controls",
                inputs.get("flores_plus", bakeoff / "artifacts/local.yaml"),
                "--check",
            ),
        ],
        "domains": [
            _job("domains", "compare_domains", *panel, *extra, "--check"),
            prepare("domain-inputs", proxy),
            _job(
                "domain-fit",
                "training/domain_fit.py",
                "--sample",
                sample,
                "--proxy",
                proxy / "train.jsonl",
                "--budget",
                "4096",
                "--output",
                domain / "vocab.json",
            ),
            _job(
                "domain",
                "domain",
                "--sample",
                sample,
                "--eval",
                heldout,
                "--proxy",
                proxy,
                "--vocab",
                domain / "vocab.json",
                "--output",
                domain / "compression.json",
            ),
        ],
        "context": [
            _job(
                "efficiency-inputs",
                "efficiency_inputs",
                "--inputs",
                parallel,
                *extra,
                "--output",
                out / "efficiency/denominators.json",
            ),
            _job("context", "compare_context", *panel, "--out", out / "leaderboards/context"),
        ],
        "runtime": [
            _job("throughput", "throughput", *controls, "--output", out / "throughput.json"),
            _job("cpu", "runtime", "cpu", "streaming", *extra, "--out", out / "runtime"),
            _job(
                "coverage-cpu",
                "runtime",
                "cpu",
                "streaming",
                "--models",
                *PROFILES,
                *extra,
                "--out",
                out / "coverage",
            ),
            _job("default-cpu", "runtime", "cpu", "streaming", "--models", *CURRENT_PROFILES,
                 *extra, "--out", out / "default"),
            _job("fast-adapter", "fast_adapter", "--repeats", "5", "--output", out / "fast-speed.json"),
        ],
        "integration": _integration(out / "native-json", (*history, "--parallel-dir", parallel)),
        "quality": [
            _job("proxy-inputs", "proxy", *training, "--check-inputs"),
            _job("g4-audit", "g4", "--audit-only"),
        ],
        "research": _research(out / "research", external, heldout, parallel,
                              path("train", "data/local/train.jsonl"), inputs.get("g2", bakeoff / "corpus"),
                              path("emoji", "out/upgrade/unicode/emoji-test-16.0.txt")),
        "gpu": [
            _job("cuda", "runtime", "cuda", "project", "--out", gpu),
            _job(
                "coverage-projection",
                "runtime",
                "project",
                "--models",
                *PROFILES,
                "--cuda-json",
                gpu / "cuda.json",
                "--out",
                gpu / "coverage",
            ),
            _job("default-projection", "runtime", "project", "--models", *CURRENT_PROFILES,
                 "--cuda-json", gpu / "cuda.json", "--out", gpu / "default"),
            _job("proxy-matrix", "proxy", *training, "--matrix", "--out", matrix),
            _job(
                "proxy-coverage",
                "proxy",
                *training,
                "--models",
                *PROFILES,
                RELEASE,
                "quota-both",
                "--compose",
                "--out",
                coverage,
            ),
            _job(
                "proxy-replay",
                "proxy_replay",
                "--matrix",
                matrix,
                "--coverage",
                coverage,
                "--output",
                gpu / "replay.csv",
            ),
            _job(
                "coverage-report",
                "coverage_report",
                "--quality",
                coverage,
                *training,
                "--output",
                gpu / "coverage",
            ),
            _job("proxy-regional", "proxy", *training, "--models", RELEASE, REGIONAL, "--compose",
                 "--out", gpu / "regional-proxy"),
            _job("rai-context", "rai_context", "--checkpoint", model, "--output", gpu / "rai-context.json"),
            prepare("transfer-inputs", gpu / "proxy"),
            _job(
                "transfer",
                "training/domain_pilot.py",
                "--model",
                model,
                "--data",
                gpu / "proxy",
                "--save",
                gpu / "adapted",
                "--output",
                gpu / "rai150m.json",
            ),
            _job("g4", "g4", "--model", model, "--adapted", gpu / "adapted", "--output", gpu / "g4"),
            _job("scratch-fit", "training.selection", "--out", gpu / "refit", "--recipes", "balanced"),
            _job("scratch", "training.scratch", "--config", model / "config.json", *training,
                 "--candidate", gpu / "refit/balanced", "--out", gpu / "scratch"),
            _job("scratch-report", "scratch", "--source", gpu / "scratch", *training,
                 "--candidate", gpu / "refit/balanced", "--out", gpu / "scratch-report"),
        ],
    }
    if inputs.get("parts") and inputs.get("capped"):
        groups["compression"].append(
            _job(
                "trace",
                "training.trace_sources",
                "--parts",
                inputs["parts"],
                "--capped",
                inputs["capped"],
                "--sample",
                sample,
                "--eval-dir",
                heldout,
                "--check",
            )
        )
    return groups

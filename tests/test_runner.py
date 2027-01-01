"""Exercise the CLI in an isolated workspace with deterministic, tiny measurement fixtures."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from benchmarks.common import ROOT, read
from benchmarks.runner import engine, replay, reports, review, store
from benchmarks.runner.__main__ import main
from rai_superbpe import DEFAULT, MODELS, REGIONAL, UNICODE, display_name


@pytest.fixture
def lab(tmp_path, monkeypatch):
    home = tmp_path / "bench"
    src = tmp_path / "fit"
    src.mkdir()
    (src / "tokenizer.json").write_text("one")
    # The adapter tests exercise real tokenizers. Keep cache and interruption tests fast.
    monkeypatch.setattr(store, "load_path", lambda p, *, repair_boundaries: object())
    monkeypatch.setattr(engine, "tokenizer", lambda name, path, *, repair_boundaries: object())
    from benchmarks.runner import panels, romanian, systems

    calls = []
    for suite in engine.MODULES:
        (tmp_path / suite).write_text("v1")
        module = {"romanian": romanian, "systems": systems, "panels": panels}[engine.MODULES[suite]]
        monkeypatch.setattr(module, "dependencies", lambda s, r, i: [tmp_path / s])

        def score(ctx, suite=suite):
            assert ctx.work.is_dir()
            calls.append(suite)
            label = reports.PRIMARY[suite]
            return {
                "metrics": {label: 1},
                "lower": [label],
                "details": {},
                "notes": [],
                "references": {display_name(REGIONAL): {label: 1}, display_name(UNICODE): {label: 2}, "Missing": {}},
            }

        monkeypatch.setattr(module, suite, score)

    def cli(*args):
        return main(["--home", str(home), *map(str, args)])

    assert cli("register", "fit", "--path", src, "--description", "mix") == 0
    return cli, home, calls


def test_registration_and_history(lab, tmp_path, capsys):
    cli, home, calls = lab
    assert cli("register", "FIT", "--path", tmp_path / "fit") == 1
    assert cli("register", "superBPE-unicode", "--path", tmp_path / "fit") == 1
    assert cli("register", "superBPE-regional", "--path", tmp_path / "fit") == 1
    assert cli("run", "fit", "--preset", "quick", "--dry-run") == 0
    assert not calls and not (home / "objects").exists()
    assert cli("run", "fit", "--preset", "quick") == 0
    assert cli("run", "fit", "--preset", "quick") == 0
    assert calls == list(engine.QUICK)
    assert cli("history", "fit") == 0
    assert cli("status") == 0
    assert "cached" in capsys.readouterr().out
    assert cli("compare", "fit", "--suite", "compression") == 0
    assert cli("compare", "fit", "--suite", "fallback") == 1
    assert cli("validate", "fit") == 1


@pytest.mark.parametrize(("alias", "model", "vocab"), [
    ("superBPE-unicode", UNICODE, 96_512),
    ("superBPE-regional", REGIONAL, 98_304),
])
def test_archived_aliases_load_distinct_checkpoints(tmp_path, alias, model, vocab):
    path = store.resolve(tmp_path, alias, remember=True)
    assert path == MODELS / model
    assert store.tokenizer(alias, path).get_vocab_size() == vocab
    assert read(store.folder(tmp_path, alias) / "fit.json") == {"name": alias, "bundled": model}


def test_release_compares_with_regional_and_preserves_unicode(lab, capsys):
    cli, home, _ = lab
    assert DEFAULT == REGIONAL and store.DEFAULT_ALIAS == "superBPE-regional"
    assert cli("run", "fit", "--preset", "release", "--device", "cpu") == 0
    assert cli("validate", "fit", "--release") == 0
    summary = (home / "experiments/fit/report/README.md").read_text(encoding="utf-8")
    assert "Archived SuperBPE B Unicode + regional" in summary
    chart = home / "experiments/fit/report/fallback.svg"
    assert display_name(REGIONAL) in [e.text for e in ET.parse(chart).iterfind(".//{*}text")]
    assert review.fmt(0.02197735) == "0.02197735"
    capsys.readouterr()
    for args, model, expected in (
        ([], REGIONAL, "| 1 | 1 | 0 |"),
        (["superBPE-regional"], REGIONAL, "| 1 | 1 | 0 |"),
        (["superBPE-unicode"], UNICODE, "| 1 | 2 | -1 |"),
    ):
        assert cli("compare", "fit", *args, "--suite", "compression", "fallback") == 0
        out = capsys.readouterr().out
        assert display_name(model) in out and out.count(expected) == 2


def test_missing_regional_reference_cannot_fall_back_to_unicode(lab, monkeypatch, capsys):
    from benchmarks.runner import romanian

    cli, _, _ = lab
    measure = romanian.compression

    def historical(ctx):
        result = measure(ctx)
        del result["references"][display_name(REGIONAL)]
        return result

    monkeypatch.setattr(romanian, "compression", historical)
    assert cli("run", "fit", "--preset", "standard") == 0
    assert cli("compare", "fit", "superBPE-unicode", "--suite", "compression") == 0
    assert cli("compare", "fit", "--suite", "compression") == 1
    assert cli("validate", "fit") == 1
    assert "missing SuperBPE B Unicode + regional reference" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["../test", "test\\fit", "bad*", "con.txt", "a.", "NUL", "."])
def test_name_safety(name):
    with pytest.raises(ValueError):
        store.valid(name)


def test_checkpoint_code_and_input_invalidation(lab, tmp_path):
    cli, home, calls = lab
    assert cli("run", "fit") == 0
    (tmp_path / "linguistic").write_text("v2")
    assert cli("run", "fit") == 0
    assert calls == [*engine.QUICK, "linguistic"]
    assert cli("register", "alias", "--path", tmp_path / "fit") == 0
    assert cli("run", "alias") == 0
    assert calls == [*engine.QUICK, "linguistic"]
    assert cli("compare", "alias", "fit", "--suite", "compression") == 0
    (tmp_path / "fit/tokenizer.json").write_text("two")
    assert cli("report", "fit", "--changed") == 1
    assert not (home / "experiments/fit/report/compression.md").exists()
    assert cli("run", "fit") == 0
    assert calls[-3:] == list(engine.QUICK)


def test_boundary_repair_identity_and_inheritance(lab, tmp_path, capsys):
    cli, home, calls = lab
    src = tmp_path / "fit"
    config = src / "tokenizer_config.json"
    archived = read(ROOT / "reports/default/runner-inputs.json")["checkpoints"]
    for model, fingerprint in archived.items():
        assert store.checkpoint(MODELS / model) == fingerprint
    ordinary = store.checkpoint(src)
    repaired = store.checkpoint(src, repair_boundaries=True)
    assert repaired != ordinary
    assert cli("register", "on", "--path", src, "--repair-boundaries") == 0
    assert cli("register", "off", "--path", src, "--no-repair-boundaries") == 0
    assert read(store.folder(home, "on") / "fit.json")["repair_boundaries"] is True
    assert read(store.folder(home, "off") / "fit.json")["repair_boundaries"] is False
    for name in ("fit", "on", "off"):
        assert cli("run", name, "--suite", "compression") == 0
    assert calls == ["compression", "compression"]
    assert cli("compare", "on", "off", "--suite", "compression") == 0
    assert engine.inspect(home, "fit", {})[0] == ordinary
    assert engine.inspect(home, "on", {})[0] == repaired

    # Existing registrations lacking an override follow the current saved mode.
    store.save(config, {"repair_boundaries": True})
    assert store.checkpoint(src) == repaired
    assert engine.inspect(home, "fit", {})[2] == {"compression": "stale checkpoint"}
    assert engine.inspect(home, "off", {})[0] == ordinary
    assert engine.inspect(home, "off", {})[2] == {"compression": "complete"}
    capsys.readouterr()
    assert cli("status", "fit") == 0
    assert "repair_boundaries=True" in capsys.readouterr().out
    assert cli("run", "fit", "--suite", "compression") == 0
    assert calls == ["compression", "compression"]
    assert read(store.folder(home, "fit") / "full/compression.json")["cached"]
    assert engine.inspect(home, "fit", {})[1]["compression"]["protocol"]["repair_boundaries"] is True
    assert cli("history", "fit") == 0
    out = capsys.readouterr().out
    assert "repair_boundaries=False" in out and "repair_boundaries=True" in out
    config.unlink()
    assert engine.inspect(home, "fit", {})[2] == {"compression": "stale checkpoint"}
    assert engine.inspect(home, "on", {})[2] == {"compression": "complete"}


def test_repair_change_mid_measurement_never_enters_cache(lab, tmp_path, monkeypatch):
    from benchmarks.runner import romanian

    cli, home, _ = lab
    measure = romanian.compression

    def change(ctx):
        store.save(tmp_path / "fit/tokenizer_config.json", {"repair_boundaries": True})
        return measure(ctx)

    monkeypatch.setattr(romanian, "compression", change)
    assert cli("run", "fit", "--suite", "compression") == 1
    marker = read(store.folder(home, "fit") / "full/compression.json")
    assert marker["status"] == "failed" and "Checkpoint changed" in marker["reason"]
    assert not (home / "objects").exists() and not (home / "cache").exists()


def test_invalid_repair_registration_does_not_create_a_fit(tmp_path, capsys):
    path = tmp_path / "checkpoint"
    path.mkdir()
    store.save(path / "tokenizer_config.json", {"repair_boundaries": "false"})
    assert main(["--home", str(tmp_path), "register", "bad", "--path", str(path)]) == 1
    assert "boolean" in capsys.readouterr().err
    assert main(["--home", str(tmp_path), "register", "bad", "--path", str(MODELS / UNICODE),
                 "--repair-boundaries"]) == 1
    assert "Boundary repair" in capsys.readouterr().err
    assert not store.names(tmp_path)


def test_cache_damage_force_and_smoke(lab):
    cli, home, calls = lab
    assert cli("run", "fit", "--suite", "compression") == 0
    (obj,) = (home / "objects").glob("*.json")
    obj.write_text("{}")
    assert cli("compare", "fit", "--suite", "compression") == 1
    assert cli("run", "fit", "--suite", "compression") == 0
    assert cli("run", "fit", "--preset", "smoke") == 0
    assert cli("run", "fit", "--suite", "compression", "--force") == 0
    assert calls.count("compression") == 4
    assert cli("run", "fit", "--preset", "smoke") == 0
    assert calls.count("compression") == 4


def test_failure_resume_and_changed_report(lab, tmp_path):
    cli, home, calls = lab
    target = tmp_path / "linguistic"
    target.unlink()
    assert cli("run", "fit") == 1
    assert calls == ["compression", "runtime"]
    card = home / "experiments/fit/report/compression.md"
    time = card.stat().st_mtime_ns
    target.write_text("available")
    assert cli("run", "fit") == 0
    assert calls == ["compression", "runtime", "linguistic"]
    assert cli("report", "--changed") == 0
    assert card.stat().st_mtime_ns == time
    assert "1 / 3" in card.read_text(encoding="utf-8")
    ET.parse(card.with_suffix(".svg"))
    assert str(tmp_path) not in card.with_suffix(".json").read_text(encoding="utf-8")


def test_mutation_and_failed_forced_run_block_validation(lab, monkeypatch, tmp_path):
    from benchmarks.runner import romanian

    cli, home, _ = lab
    assert cli("run", "fit", "--preset", "standard") == 0
    assert cli("validate", "fit") == 0
    assert cli("validate", "fit", "--release") == 1
    current = romanian.compression

    def change(ctx):
        (tmp_path / "compression").write_text("drift")
        return current(ctx)

    monkeypatch.setattr(romanian, "compression", change)
    assert cli("run", "fit", "--suite", "compression", "--force") == 1
    assert cli("validate", "fit") == 1
    assert "failed" in engine.inspect(home, "fit", {})[2]["compression"]


def test_promotion_gates_and_preserves_manual_edits(lab, tmp_path, monkeypatch):
    from benchmarks.runner import romanian

    cli, home, _ = lab
    current = romanian.fallback

    def regress(ctx):
        row = current(ctx)
        row["metrics"][review.FALLBACK] += 0.1
        return row

    monkeypatch.setattr(romanian, "fallback", regress)
    assert cli("run", "fit", "--preset", "standard") == 0
    assert cli("validate", "fit") == 1
    assert cli("validate", "fit", "--max-fallback-increase", "nan") == 1
    snapshot = review.validate(home, "fit", {}, fallback=0.1)
    root = tmp_path / "repo"
    for filename in ("README.md", "deployment/huggingface/model-card.md"):
        target = root / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        # Exercise the actual publication anchors even after a candidate has been promoted.
        original = (ROOT / filename).read_text(encoding="utf-8")
        before, section = original.split(reports.START)
        _, after = section.split(reports.END)
        target.write_text(before + reports.START + "\n" + reports.END + after, encoding="utf-8")
    reports.promote(root, snapshot)
    reports.promote(root, snapshot)
    assert "reports/candidates/fit/README.md" in (root / "README.md").read_text(encoding="utf-8")
    assert reports.LINK in target.read_text(encoding="utf-8")
    assert "| SuperBPE B Unicode + regional | 1 | 1% |" in target.read_text(encoding="utf-8")
    card = root / "reports/candidates/fit/fallback.md"
    assert card.is_file()
    assert read(root / "reports/candidates/index.json")["candidates"]["fit"]["fallback"] == 1.1
    card.write_text("reviewed by hand")
    with pytest.raises(ValueError, match="Preserving edits"):
        reports.promote(root, snapshot)
    assert card.read_text() == "reviewed by hand"


def test_replay_dry_run_and_resume(tmp_path, monkeypatch, capsys):
    args = ["--home", str(tmp_path), "replay", "--out", str(tmp_path / "scratch")]
    assert main([*args, "--dry-run"]) == 0
    assert capsys.readouterr().out.count("-m pytest") == 1
    assert not (tmp_path / "scratch").exists()
    seen = []

    def stub(cmd, **kwargs):
        seen.append(cmd)
        return replay.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(replay.subprocess, "run", stub)
    assert main([*args, "--from-job", "check-tests"]) == 0
    assert len(seen) == 1 and seen[0][-2:] == ["pytest", "-q"]
    summary = (tmp_path / "scratch/jobs/README.md").read_text(encoding="utf-8")
    assert "check-tests.json) | complete" in summary
    assert "`check-public` | pending" in summary
    assert main([*args, "--from-job", "wrong"]) == 1
    assert main([*args, "--mode", "render", "--suite", "gpu"]) == 1


def test_config_precedence_and_no_unknown_inputs(tmp_path):
    (tmp_path / "config.toml").write_text('[inputs]\nparallel = "archives"\ng2 = "bakeoff"\n')
    inputs = store.configure(tmp_path, ["g2=local"])
    assert inputs["parallel"] == tmp_path / "archives"
    assert inputs["g2"] == Path("local").resolve()
    custom = store.configure(tmp_path, ["bakeoff=other"])
    assert custom["g2"] == tmp_path / "bakeoff"
    assert custom["flores_plus"] == Path("other/artifacts/local.yaml").resolve()
    with pytest.raises(ValueError):
        store.configure(tmp_path, ["g3=missing"])


def test_check_result_rejects_bad_data():
    for value in (float("nan"), float("inf"), "123"):
        with pytest.raises(ValueError):
            engine.check_result({"metrics": {"x": value}, "lower": [], "references": {}})
    with pytest.raises(ValueError, match="lossy"):
        engine.check_result({"metrics": {"x": 1}, "lower": [], "references": {}, "errors": ["lossy"]})

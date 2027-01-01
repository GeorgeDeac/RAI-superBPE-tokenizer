"""Use real checkpoint encoders and compare fresh panel rows with independent archives."""

import csv
import json
from types import SimpleNamespace

import pytest

from benchmarks.common import ROOT, read
from benchmarks.compare_common import name
from benchmarks.runner import panels
from benchmarks.runner.store import locations
from rai_superbpe import DEFAULT, MODELS, load_path, raw_batch
from rai_superbpe.train import main

BOARDS = ROOT / "reports/leaderboards"


def _measure(ctx, suite):
    result = getattr(panels, suite)(ctx)
    assert not result["errors"]
    dumped = json.dumps(result, allow_nan=False)
    assert json.loads(dumped) == result
    for path in (ctx.path, ctx.work, *ctx.inputs.values()):
        assert json.dumps(str(path))[1:-1] not in dumped
    assert set(result["lower"]) <= result["metrics"].keys()
    assert all(row.keys() <= result["metrics"].keys() for row in result["references"].values())
    return result


@pytest.fixture(scope="module")
def default(tmp_path_factory):
    path = MODELS / DEFAULT
    return SimpleNamespace(
        root=ROOT,
        path=path,
        name="unregistered",
        tok=load_path(path),
        work=tmp_path_factory.mktemp("panel"),
        inputs=locations(),
        smoke=True,
    )


def _default(ctx, suite):
    result = _measure(ctx, suite)
    assert result["metrics"] == result["references"][name(DEFAULT)]
    return result


def test_sensitivity_replays_both_paired_panels_and_all_doses(default):
    pytest.importorskip("scipy")
    result = _default(default, "sensitivity")
    details = result["details"]
    archive = read(BOARDS / "features.json")
    for key, n in (("rewrites", 450), ("without_cedilla", 405)):
        row = details[key]
        assert row["pairs"] == row["shorter"] + row["same"] + row["longer"] == n
        assert all(row[k] == v for k, v in archive[key][DEFAULT].items())
    estimates = read(ROOT / "reports/sensitivity/statistics.json")["models"][DEFAULT]["estimates"]
    assert details["rewrites"]["intervals"] == estimates
    for row in details["tests"].values():
        assert row["friedman"]["n"] == 90
        assert row["wilcoxon"]["family"] == 2
        assert row["wilcoxon"]["p_adj"] == 1
    noise = details["perturbations"]
    saved = read(BOARDS / "noise.json")["models"][DEFAULT]
    assert noise["passages"] == 288 and len(noise["cases"]) == 26
    for fresh, old in zip(noise["cases"], saved["cases"], strict=True):
        assert all(fresh[k] == value for k, value in old.items())
    assert noise["family_degradation_pct"] == saved["family_degradation_pct"]
    for label, count, rank in (
        ("Rewrites · mean absolute change (tokens)", 68, 1),
        ("Rewrites · relative change (%)", 68, 23),
        ("Perturbations · edited tokens", 29, 1),
    ):
        values = [r[label] for r in result["references"].values() if label in r]
        assert len(values) == count
        assert 1 + sum(v < result["metrics"][label] for v in values) == rank


def test_rank_tests_group_duplicate_treatments():
    pytest.importorskip("scipy")
    import numpy as np

    columns = np.array([[1, 2, 1, 3], [4, 3, 4, 2], [1, 3, 1, 4]])
    result = panels._matched_tests({"test": columns}, "article")["test"]
    assert result["friedman"]["k"] == 3
    assert result["wilcoxon"]["fewer"] == 2


def test_context_replays_all_windows_appends_and_rewrites(default):
    result = _default(default, "context")
    assert len(result["references"]) == 29
    archive = read(BOARDS / "context.json")["models"][DEFAULT]
    details = result["details"]
    assert details["documents"] == 72
    assert details["audit"]["prompts"]["inputs"] == 72 * 4
    assert details["public"]["n"] == 2500
    assert details["branches"]["n"] == 900
    for width, v in archive["prompts"].items():
        assert details["prompts"][width]["total"] == v["total"]
        assert details["prompts"][width]["fit"] == v["fit"]
    for key in ("public", "branches", "groups", "rewrites", "edits"):
        assert details[key] == archive[key]
    assert "Longest prompts fitting 4,096 IDs (%)" not in result["lower"]


@pytest.mark.parametrize("kind", ["bpe", "superbpe"])
def test_uncatalogued_fit_uses_actual_checkpoint(tmp_path, kind):
    pytest.importorskip("scipy")
    from benchmarks.romanian_pairs_review import load_rows

    path = tmp_path / "custom"
    args = [
        kind,
        "-i",
        str(ROOT / "data/toy.txt"),
        "-o",
        str(path),
        "--variant",
        "both",
        "--vocab-size",
        "448",
    ]
    if kind == "superbpe":
        args += ["--cutoff", "424", "--min-documents", "2"]
    main(args)
    # Even a misleading display name must not select the archived row.
    ctx = SimpleNamespace(
        root=ROOT,
        path=path,
        name=DEFAULT,
        tok=load_path(path),
        work=tmp_path,
        inputs={},
        smoke=True,
    )
    result = _measure(ctx, "sensitivity")
    rows = [r for r in load_rows() if r["relation"] == "equivalent"]
    ids = raw_batch(ctx.tok, [r[s] for r in rows for s in ("standard", "variant")])
    assert result["details"]["rewrites"]["both"] == sum(map(len, ids))
    assert result["metrics"] != result["references"][name(DEFAULT)]


@pytest.mark.parametrize("suite", ["parallel", "domains", "multilingual"])
def test_full_local_inputs_when_available(default, suite):
    paths = panels.dependencies(suite, ROOT, default.inputs)
    if any(not p.is_file() for p in paths if p.suffix in (".jsonl", ".tgz")):
        pytest.skip(f"Optional {suite} inputs are absent")
    if suite == "parallel":
        pytest.importorskip("scipy")
    result = _default(default, suite)
    details = result["details"]
    if suite == "parallel":
        assert [details[k]["pairs"] for k in ("FLORES-200", "WMT16", "FLORES+")] == [2009, 1999, 1012]
        for label, n in (("FLORES-200", 68), ("WMT16", 68), ("FLORES+", 58)):
            assert sum(f"{label} Romanian tokens" in row for row in result["references"].values()) == n
        with (ROOT / "reports/flores-plus/extended.csv").open(encoding="utf-8", newline="") as src:
            row = next(r for r in csv.DictReader(src) if r["tokenizer"] == r["focus"])
        for k, values in details["FLORES+"]["rates"].items():
            assert values == [float(row[k + suffix]) for suffix in ("", "_lo", "_hi")]
    else:
        section = "heldout" if suite == "domains" else "flores"
        assert len(result["references"]) == (29 if suite == "domains" else 16)
        saved = read(BOARDS / "domains.json")[section]
        assert len(details["subsets"]) == (4 if suite == "domains" else 204)
        assert details["groups"] == {k: v[DEFAULT] for k, v in saved.items()}
        assert all(k.endswith("bytes/token") == (k not in result["lower"]) for k in result["metrics"])


def test_external_inputs_are_independent_and_locked(tmp_path):
    folder = tmp_path / "parallel"
    inputs = {"parallel": folder, "heldout": tmp_path}
    for suite, expected in {
        "context": set(),
        "sensitivity": set(),
        "parallel": {folder / "flores.tgz", folder / "wmt.tgz"},
        "multilingual": {folder / "flores.tgz"},
        "domains": {tmp_path / f"{key}.jsonl" for key in ("web", "en", "code", "maths")},
    }.items():
        paths = panels.dependencies(suite, ROOT, inputs)
        assert {p for p in paths if p.is_relative_to(tmp_path)} == expected
        assert all(p.is_file() for p in paths if p not in expected)
    with pytest.raises(FileNotFoundError):
        panels.domains(SimpleNamespace(inputs={}))
    (tmp_path / "web.jsonl").write_text("private text", encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch for web"):
        panels.domains(SimpleNamespace(inputs=inputs, root=ROOT))


def test_loss_is_flagged_without_saving_input_text():
    from tokenizers import Tokenizer, models

    ctx = SimpleNamespace(tok=Tokenizer(models.BPE(vocab={"<unk>": 0}, merges=[], unk_token="<unk>")))
    text = "sample-never-retained"
    reference = {
        "docs": 1,
        "input_bytes": len(text.encode()),
        "literal_fffd": 0,
        "tokens": 1,
        "bytes_per_token": len(text.encode()),
        "fallback_pct": 0,
    }
    archive = {
        "names": {DEFAULT: name(DEFAULT)},
        "heldout": {k: {DEFAULT: reference} for k in ("all", "test")},
    }
    result = panels._domain_panel(
        ctx, {"test": [text]}, {"test": ["test"]}, {"all": "All", "test": "Test"}, archive, "heldout"
    )
    assert result["details"]["groups"]["all"]["failures"] == 1
    assert any("decode mismatches" in err for err in result["errors"])
    assert any("unknown IDs" in err for err in result["errors"])
    assert text not in json.dumps(result)

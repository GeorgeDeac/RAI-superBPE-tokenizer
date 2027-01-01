"""Cross-study integrity, split discipline and reproducible displays."""
import csv
import gzip
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from benchmarks import interaction_report as report
from benchmarks import interactions as study
from benchmarks import repair_probe
from benchmarks.runner import catalog, store
from rai_superbpe import DEFAULT, load
from training import optimized_unicode
from training.bytespan import VARIANTS


def saved():
    return json.loads(gzip.decompress((study.REPORT / "evidence.json.gz").read_bytes()))


def test_training_exposure_filters_shared_and_repeated_prefixes():
    rows = ["arhivă nouă", "motan", "motiv", "pisică", "pisică"]
    assert list(study.exposure(rows, ["arhivă veche"], 3)) == ["motan", "pisică"]


def test_targeting_the_emoji_alphabet_and_repair_are_separate_effects():
    data = json.loads((repair_probe.DEST / "counts.json").read_bytes())
    assert len(set(data["inputs"].values())) == 4
    arms = data["models"]
    for sample in ("clean", *map(str, repair_probe.SEEDS)):
        for key in repair_probe.ARMS:
            before, after = arms[key][sample], arms[key + "-repair"][sample]
            assert before["tokens"] == after["tokens"]
            assert before["partial"] - after["partial"] == 22
        assert arms["forced-repair"][sample]["partial"] == 0
        assert (arms["release-repair"][sample]["partial"] == 0) == (sample == "clean")
    for name, body in repair_probe.render(data).items():
        assert (repair_probe.DEST / name).read_bytes() == body


def test_crossed_design_matches_fitting_roster():
    assert len(study.EXTENSIONS) == 6 and len(study.PAIRS) == 6
    assert {k: study.REFITS[k] for k in study.FIT_KEYS} == VARIANTS
    assert len(study.LABELS) == len(set(study.LABELS.values())) == 19
    assert set(study.PAIRS.values()) == study.EXTENSIONS.keys()


def test_replay_trains_and_uses_the_same_candidates(tmp_path):
    inputs = store.locations()
    jobs = dict(catalog.jobs(study.ROOT, inputs, tmp_path, "measure")["research"])
    unicode_fit = jobs["measure-optimized-unicode"]
    report_dir = unicode_fit[unicode_fit.index("--report-dir") + 1]
    assert Path(report_dir) == tmp_path / "research/optimized/report"
    for name in ("measure-repair-probe", "measure-interactions-build"):
        assert list(jobs).index("measure-optimized-unicode") < list(jobs).index(name)
        assert jobs[name][jobs[name].index("--optimized-report") + 1] == report_dir
    args = jobs["measure-bytespan"]
    fits = args[args.index("--work") + 1]
    build = jobs["measure-interactions-build"]
    work = build[build.index("--work") + 1]
    for part in ("text", "morphology", "quality"):
        command = jobs["measure-interactions-" + part]
        assert command[command.index("--part") + 1] == part
        assert command[command.index("--work") + 1] == work
        assert command[command.index("--fits") + 1] == fits
    assert jobs["measure-interactions"][-2] == "--out"
    assert not list(tmp_path.iterdir())


def test_replay_requires_its_own_unicode_training_and_rules(tmp_path):
    jobs = dict(catalog.jobs(study.ROOT, {}, tmp_path, "measure")["research"])
    probe = jobs["measure-repair-probe"][2:]
    build = jobs["measure-interactions-build"][2:]
    folder = tmp_path / "research/optimized/report"
    folder.mkdir(parents=True)
    with pytest.raises(FileNotFoundError) as error:
        repair_probe.main(probe)
    assert Path(error.value.filename) == folder / "training.json"

    # A resumed run must not silently pair a different fit with the archived training counts.
    (folder / "training.json").write_bytes((optimized_unicode.REPORT / "training.json").read_bytes())
    rules = json.loads((optimized_unicode.REPORT / "rules.json").read_bytes())
    rules["training_sha256"] = "0" * 64
    store.save(folder / "rules.json", rules)
    for main, args in ((repair_probe.main, probe), (study.main, build)):
        with pytest.raises(ValueError, match="do not match training.json"):
            main(args)
    assert not (tmp_path / "research/interactions/models").exists()
    assert not (tmp_path / "research/repair-probe").exists()


def test_pooled_evidence_and_frozen_decoder():
    rows = saved()
    metrics, frozen = report.summary(rows)
    assert metrics["release"]["public"] == 2_236_619
    assert (metrics["release"]["g2_partial"], metrics["release-repair"]["g2_partial"]) == (779, 675)
    assert len(frozen["by_seed"]) == 2
    assert all(metrics[k]["delta"] == 0 for k in ("release", "frequency"))
    for name in ("repair", "loss", "frozen"):
        svg = ET.parse(study.REPORT / f"{name}.svg").getroot()
        assert svg.get("role") == "img" and svg.find("{*}desc").text
    for path in ("README.md", "deployment/huggingface/model-card.md"):
        page = (study.ROOT / path).read_text(encoding="utf-8")
        section = page.split("## Tokenizer research\n", 1)[1].split("\n## ", 1)[0]
        for key in ("release", "optimized", "optimized-repair", "surprisal", "rai"):
            assert f"{metrics[key]['bpb']:.5f}" in section
        for figure in ("repair", "loss", "comparison", "coverage"):
            suffix = f"/{figure}.svg" if path == "README.md" else f"/research-{figure}.png"
            assert suffix in section
    assert frozen["exposure"]["release-repair"]["train"]["ids"] == 0
    assert frozen["exposure"]["optimized-repair"]["train"]["ids"] == 2
    assert frozen["pooled"]["delta_bpb"] == 0
    assert sum(max(pair) < 0 for pair in zip(*frozen["window_deltas"], strict=True)) == 16


def test_archived_replay_covers_every_seed_and_records_variation():
    with (study.ROOT / "reports/research-replay/proxy.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    assert len({(r["study"], r["model"], r["seed"]) for r in rows}) == len(rows) == 66
    for group, n, exact in (("experiment", 44, 42), ("coverage", 16, 14), ("default", 6, 5)):
        trials = [r for r in rows if r["study"] == group]
        assert len(trials) == n
        assert sum(r["saved_sha256"] == r["fresh_sha256"] for r in trials) == exact
    for r in rows:
        delta = float(r["fresh_bpb"]) - float(r["saved_bpb"])
        assert delta == pytest.approx(float(r["delta"]), abs=1e-14)
        assert (delta == 0) == (r["saved_sha256"] == r["fresh_sha256"])
    assert round(max(abs(float(r["delta"])) for r in rows), 6) == 0.004101


@pytest.mark.parametrize("damage", ["arm", "label", "bytes", "loss", "coverage", "g2", "length", "exposure"])
def test_audit_rejects_mismatched_comparisons(damage):
    rows = saved()
    key = "joint-repair"
    item = rows[key]
    if damage == "arm":
        del rows["frequency"]
    elif damage == "label":
        item["checkpoint"] = rows["shared"]["checkpoint"]
    elif damage == "bytes":
        item["quality"]["windows"][1][0][1] += 1
    elif damage == "loss":
        item["quality"]["runs"][0]["bpb"] *= 1.01
    elif damage == "coverage":
        item["morphology"]["representable"] += 1
    elif damage == "g2":
        item["text"]["domains"]["legal"]["partial"] += 1
    elif damage == "exposure":
        item["quality"]["repair_exposure"]["train"]["ids"] += 1
    else:
        item["text"]["panels"]["code"]["tokens"] += 1
    with pytest.raises(ValueError):
        report.verify(rows)


def test_frozen_evaluation_uses_the_same_weights_and_does_not_change_default():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from benchmarks.runner.systems import fit_proxy

    tok = load(DEFAULT)
    other = load(DEFAULT, repair_boundaries=True)
    inputs = {"train": list(study.proxy.SMOKE_TEXTS), "wiki": ["Ana", "Iași"], "wiki_plain": ["Ana", "Iasi"]}
    details, windows = fit_proxy(tok, inputs, study.proxy.SMOKE, "cpu", ["wiki"], [42], smoke=True,
                                 alternate=other, challenge=[" ⁄"])
    result = details["runs"][0]
    assert windows[0] == result["alternate_windows"]
    before, after = result["affected"]
    assert before[0][1] == after[0][1] == 4
    assert before != after and not tok.repair_boundaries
    counts = study.repair_exposure(tok, other, {
        "train": [" ⁄", "Iași"], **{domain: ["Ana"] for domain in (*study.common.PUBLIC, "web")}
    })
    assert counts == {"train": {"windows": 1, "ids": 2}, "eval": {"windows": 0, "ids": 0}}

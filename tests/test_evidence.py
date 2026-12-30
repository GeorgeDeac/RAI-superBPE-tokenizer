"""Audit packaged evidence without requiring third-party models or a GPU."""
import json
from hashlib import sha256
import re
from xml.etree import ElementTree

import pytest

from benchmarks.common import ROOT, read
from benchmarks.public import DOMAINS, candidate, check, corpus, paired, score
from benchmarks.supplement import prompts, count
from rai_superbpe import DEFAULT, EXTERNAL, MODELS, load

REPORTS = ROOT / "reports"


def test_public_inputs_and_scores():
    snapshot = read(REPORTS/"public.json")
    _, actual = corpus()
    assert actual == snapshot["corpus"]
    assert sum(r["docs"] for r in actual.values()) == 3126
    assert len(snapshot["models"]) == 56
    for name, row in snapshot["models"].items():
        assert sum(d["tokens"] for d in row["domains"].values()) == row["tokens"]
        assert sum(d["failures"] for d in row["domains"].values()) == row["failures"]
        for domain in DOMAINS:
            evidence = row["domains"][domain]
            assert len(evidence["counts"]) == actual[domain]["docs"]
            assert sum(evidence["counts"]) == evidence["tokens"]
            assert evidence["active"] <= row["active"] <= row["vocab"]
        if row["kind"] == "SuperBPE":
            assert row["failures"] == 0
            assert row["vocab"] == 96000
    assert snapshot["models"][DEFAULT]["triples"] == 1000
    assert snapshot["models"][DEFAULT]["tokens"] == 2241911
    assert snapshot["models"]["ro70-baseline"]["tokens"] == 2652516


def test_artifact_integrity():
    for key, digest in read(MODELS.parent/"checksums.json").items():
        assert sha256((MODELS/key).read_bytes()).hexdigest() == digest
    for name, digest in read(ROOT/"data/controls/checksums.json").items():
        assert sha256((ROOT/"data/controls"/name/"tokenizer.json").read_bytes()).hexdigest() == digest
    for info in EXTERNAL.values():
        assert info["url"].startswith("https://")
        assert re.fullmatch("[0-9a-f]{64}", info["sha256"])


def test_loader_refuses_wrong_external_bytes(tmp_path):
    path = tmp_path / next(iter(EXTERNAL))
    path.mkdir()
    (path/"tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        candidate(path.name, tmp_path)


def test_rai108():
    tok = load()
    actual = {name: count(tok, docs) for name, docs in prompts().items()}
    assert actual == read(REPORTS/"rai108.json")["models"][DEFAULT]


def test_literal_measurement_and_paired_direction():
    samples = {d: ["<|end_of_text|> de la școală.", "o carte  nouă", "123"] for d in DOMAINS}
    row = score(load("ro70-baseline"), samples)
    assert row["failures"] == 0
    assert paired(row, row, draws=20)["ci95"] == [0, 0]
    other = {"domains": {d: {"counts": [2*x for x in r["counts"]]} for d, r in row["domains"].items()}}
    assert paired(row, other, draws=20)["savings_pct"] == 50
    with pytest.raises(ValueError, match="changed"):
        check({"corpus": {}, "models": {"a": row}}, {"corpus": {}, "models": {"a": other}})


def test_proxy_links_and_means():
    models = read(REPORTS/"experiment/proxy.json")["models"]
    assert len(models) == 22
    for model in models.values():
        runs = model["runs"]
        assert [r["seed"] for r in runs] == [42, 73]
        assert sum(r["bpb"] for r in runs)/2 == pytest.approx(model["mean_bpb"])
        for run in runs:
            saved = read(REPORTS/"experiment"/run["file"])
            assert saved["sha256"] == run["sha256"]
            assert saved["parameters"] == 27_724_544


def test_offline_explorer_and_rendered_figures():
    html = (REPORTS/"index.html").read_text(encoding="utf-8")
    payload = html.split('<script type="application/json" id="evidence">')[1].split("</script>")[0]
    assert json.loads(payload) == read(REPORTS/"metrics.json")
    for path in (REPORTS/"figures").glob("*.svg"):
        assert ElementTree.parse(path).getroot().tag.endswith("svg")
    for path in [ROOT/"README.md", ROOT/"THIRD_PARTY.md",
                 *ROOT.glob("docs/*.md"), *REPORTS.rglob("*.md"), *ROOT.glob("data/*/README.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (path.parent / link.split("#", 1)[0]).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), (path, link)

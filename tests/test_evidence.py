"""Audit packaged evidence without requiring third-party models or a GPU."""
import json
from hashlib import sha256
import re
from xml.etree import ElementTree

import pytest

from benchmarks.common import ROOT, read
from benchmarks.public import DOMAINS, EXTRA, PATCH, candidate, check, corpus, paired, score
from benchmarks.supplement import prompts, count
from rai_superbpe import B96, DEFAULT, EXTERNAL, MODELS, available, load
from rai_superbpe.names import COVERAGE

REPORTS = ROOT / "reports"


def test_public_inputs_and_scores():
    snapshot = read(REPORTS/"public.json")
    _, actual = corpus()
    assert actual == snapshot["corpus"]
    assert sum(r["docs"] for r in actual.values()) == 3126
    assert len(available()) == 28
    assert len(snapshot["models"]) == 59
    assert set(snapshot["models"]) == set(available()) | set(EXTRA) | set(EXTERNAL) | {PATCH}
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
            expected = {DEFAULT: 98304, "quota-both-B-unicode": 96512}.get(name, 96000)
            assert row["vocab"] == expected == read(MODELS/name/"manifest.json")["vocab"]
    assert snapshot["models"][DEFAULT]["triples"] == 1000
    assert snapshot["models"][DEFAULT]["tokens"] == 2236619
    assert snapshot["models"]["ro70-baseline"]["tokens"] == 2652516


def test_coverage_public_counts_and_ordered_ids():
    models = read(REPORTS / "public.json")["models"]
    b, reuse, unicode = (models[n] for n in (B96, "quota-both-B-reuse", "quota-both-B-unicode"))
    assert (reuse["tokens"], unicode["tokens"]) == (2241911, 2240189)
    assert (reuse["collapsed"], unicode["collapsed"]) == (2202194, 2200474)
    assert all(models[n]["kind"] == "SuperBPE" and models[n]["triples"] == 1000 for n in COVERAGE)
    for domain, original in b["domains"].items():
        assert reuse["domains"][domain]["counts"] == original["counts"]
        counts = unicode["domains"][domain]["counts"]
        assert all(x <= y for x, y in zip(counts, original["counts"], strict=True))
    for row in (reuse, unicode):
        assert all(row["domains"][d]["ids_sha256"] != b["domains"][d]["ids_sha256"] for d in DOMAINS)
    comparison = (REPORTS / "comparison.md").read_text(encoding="utf-8")
    assert "| 96,512 | -1,335 | -96 | -291 | -1,722 | -1,720 | 199 | 0 |" in comparison


def test_throughput_matches_public_sample():
    public = read(REPORTS / "public.json")["models"]
    speed = read(REPORTS / "throughput.json")
    assert set(speed["models"]) == set(public)
    for name, row in speed["models"].items():
        expected = sum(sum(public[name]["domains"][d]["counts"][:n]) for d, n in speed["documents"].items())
        assert row["tokens"] == expected
        for direction in ("encode", "decode"):
            assert len(row["nanoseconds"][direction]) == speed["repeats"]
            assert row[direction + "_MBps"] > 0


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


@pytest.mark.parametrize("name", [B96, *COVERAGE, DEFAULT])
def test_rai108(name):
    tok = load(name)
    actual = {key: count(tok, docs) for key, docs in prompts().items()}
    assert actual == read(REPORTS/"rai108.json")["models"][name]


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
    assert "Explore 59 configurations" in html
    assert f'byId("candidate").value="{DEFAULT}"' in html
    for path in (REPORTS/"figures").glob("*.svg"):
        root = ElementTree.parse(path).getroot()
        assert root.tag.endswith("svg")
        if path.stem in {"public", "layout", "g2", "ud", "parallel", "paired-savings", "capacity"}:
            labels = {node.text for node in root.iterfind(".//{*}text")}
            if path.stem == "paired-savings":
                # The regional default is the candidate. A self-comparison would always be zero.
                assert any(t.startswith("SuperBPE B Unicode + regional ·") for t in labels if t)
                assert {"SuperBPE B", "SuperBPE B Reuse"} <= labels
                assert "SuperBPE B Unicode + regional" not in labels
                assert "SuperBPE B Unicode" in labels
            else:
                assert {"SuperBPE B Reuse", "SuperBPE B Unicode"} <= labels
    for path in [ROOT/"README.md", ROOT/"THIRD_PARTY.md",
                 *ROOT.glob("docs/*.md"), *REPORTS.rglob("*.md"), *ROOT.glob("data/*/README.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (path.parent / link.split("#", 1)[0]).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), (path, link)


def test_readme_and_hub_credit_the_same_sources():
    def credits(path):
        body = (ROOT / path).read_text(encoding="utf-8").split("## Credits and references\n", 1)[1]
        # The Hub links back to GitHub for reports and methods.
        body = body.replace("https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/", "")
        body = body.replace("https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/", "")
        return re.findall(r"\]\(([^)]+)\)", body.split("\n## ", 1)[0])

    readme = credits("README.md")
    assert readme and readme == credits("deployment/huggingface/model-card.md")
    bibliography = (ROOT / "docs/references.md").read_text(encoding="utf-8")
    for url in readme:
        if url.startswith("https://"):
            assert f"]({url})" in bibliography, url


def test_leaderboard_figures_are_embedded_in_topic_reports_and_both_cards():
    topics = {
        "reports/romanian-pairs/README.md": {"rewrites"},
        "reports/sensitivity/tables.md": {"rewrites-frontier"},
        "reports/sensitivity/noise.md": {"noise", "noise-curves", "noise-fallback"},
        "reports/sensitivity/merges.md": {"context-cache"},
        "reports/coverage/domains.md": {"domains", "domains-languages"},
        "reports/efficiency/README.md": {"context"},
        "reports/comparison.md": {"numbers", "rai108", "throughput"},
        "docs/domain.md": {"technical"},
    }
    figures = REPORTS / "leaderboards"
    expected = set().union(*topics.values())
    assert {p.stem for p in figures.glob("*.svg")} == expected

    def embedded(doc):
        body = doc.read_text(encoding="utf-8")
        return {(doc.parent / src).resolve() for src in re.findall(r"!\[[^\]]+\]\(([^)]+)\)", body)
                if not src.startswith(("http:", "https:"))}

    for path, names in {**topics, "README.md": expected}.items():
        assert {figures / f"{key}.svg" for key in names} <= embedded(ROOT / path), path
    card = ROOT / "deployment/huggingface/model-card.md"
    assert {card.parent / "assets" / f"compare-{key}.png" for key in expected} <= embedded(card)


def test_repeat_loss_records():
    import csv

    with (REPORTS / "experiment/replay.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    expected = {}
    for study in ("experiment", "coverage"):
        for name, result in read(REPORTS / study / "proxy.json")["models"].items():
            for run in result["runs"]:
                expected[study, name, run["seed"]] = run
    assert len(rows) == len(expected) == 60
    for row in rows:
        prior = expected.pop((row["study"], row["model"], int(row["seed"])))
        assert int(row["tokens"]) == prior["tokens"]
        assert float(row["archived_bpb"]) == prior["bpb"]
        assert float(row["replay_bpb"]) - prior["bpb"] == float(row["change"])
        assert re.fullmatch(r"[a-f0-9]{64}", row["replay_weights_sha256"])
    assert sum(float(r["change"]) == 0 for r in rows) == 54
    assert max(abs(float(r["change"])) for r in rows) < .00486

"""Guard the joins between X positions, matched runs and the flat tokenizer archive."""
from statistics import mean
from xml.etree import ElementTree as ET

import pytest

from benchmarks.common import ROOT, PUBLIC, read, sha
from benchmarks.report import REPORTS, matched_proxy
from benchmarks.xcomparison import DEST, with_aliases
from benchmarks.xvariants import X_KEYS, coverage_key
from rai_superbpe import DEFAULT, display_name


def test_matched_position_counts_and_speed():
    raw = read(DEST / "public.json")
    assert raw["corpus"] == read(REPORTS / "public.json")["corpus"]
    assert raw["aliases"] == {"x-parallel": "x-adaptive"}
    coverage = read(DEST / "coverage.json")["models"]
    metrics = read(REPORTS / "metrics.json")
    paired = read(REPORTS / "parallel/summary.json")["layout"]["models"]
    sample = read(DEST / "throughput.json")
    assert set(sample["models"]) == set(metrics)
    assert sum(sample["documents"].values()) == 90 and sample["source_bytes"] == 309695
    runtime = with_aliases(read(DEST / "runtime.json"))
    assert set(runtime) == {DEFAULT, *X_KEYS}
    assert runtime["x-parallel"] == runtime["x-adaptive"]
    for k, row in with_aliases(raw).items():
        source = coverage[coverage_key(k)]
        assert row["tokens"] == source["public"]["positions"] == paired[k]["original"] == metrics[k]["tokens"]
        assert row["collapsed"] == paired[k]["collapsed"] == metrics[k]["collapsed"]
        assert row["active"] <= row["vocab"] == 96512 and row["failures"] == 0
        assert metrics[k]["distinct"] == row["distinct_tuples"]
        assert metrics[k]["triples"] == 1000
        expected = 0
        for domain, d in row["domains"].items():
            assert len(d["counts"]) == raw["corpus"][domain]["docs"]
            assert sum(d["counts"]) == d["tokens"] == source["domains"][domain]["positions"]
            assert d["ids_sha256"] == source["domains"][domain]["ids_sha256"]
            expected += sum(d["counts"][:sample["documents"][domain]])
        assert sample["models"][k]["tokens"] == expected
        assert sample["models"][k]["roundtrip_failures"] == 0
        assert runtime[k]["stream"]["prompts"] == 512
    assert metrics[DEFAULT]["learned_vs_row"]["shorter"] == 3068
    assert metrics[DEFAULT]["learned_vs_row"]["longer"] == 0


def test_joint_loss_uses_all_matching_windows():
    merged = matched_proxy()
    matched = read(DEST / "proxy.json")
    assert len(merged) == 30 and set(matched["models"]) == set(X_KEYS)
    assert matched["inputs"]["train"]["n"] == 4096
    for key in X_KEYS:
        entry = merged[key]
        assert [r["seed"] for r in entry["runs"]] == [42, 73]
        for run in entry["runs"]:
            trial = read(DEST / run["file"])
            params = trial["params"]
            assert params["inputs"] == matched["inputs"] and not params["smoke"]
            assert params["name"] == key and params["seed"] == run["seed"]
            assert trial["sha256"] == run["sha256"] and trial["parameters"] == 27873058
            training = read(DEST / "mixed/proxy.json")["source"]
            assert params["code"] == {
                **{name: training[name] for name in ("xmodel.py", "xcodec.py")},
                **{name: sha(ROOT / "benchmarks" / name) for name in ("xproxy.py", "proxy_model.py")},
            }
            for group, metric in (("", "bpb"), ("_plain", "plain")):
                windows = [w for d in (*PUBLIC, "web") for w in trial["metrics"][d + group]["rows"]]
                assert len(windows) == 256
                assert run[metric] == pytest.approx(sum(w["bits"] for w in windows) / sum(w["nbytes"] for w in windows))
        assert entry["mean_bpb"] == mean(r["bpb"] for r in entry["runs"])
        assert entry["vs_default"]["delta_bpb"] == pytest.approx(entry["mean_bpb"] - merged[DEFAULT]["mean_bpb"])


def test_checkpoint_replay_matches_archived_losses():
    replay = read(DEST / "replay.json")
    assert replay["normalization"] == "romanian"
    assert replay["x_windows_with_different_base_ids"] == 0
    expected = {}
    for suite in ("proxy", "large", "proxy-fixed", "x-proxy"):
        source = DEST / ("proxy.json" if suite == "x-proxy" else f"mixed/{suite}.json")
        for mode, model in read(source)["models"].items():
            for record in model["runs"]:
                if suite == "x-proxy":
                    row = read(DEST / record["file"])
                    loss = {k: v["bpb"] for k, v in row["metrics"].items()}
                    digest = record["sha256"]
                else:
                    loss, digest = record["bpb"], record["checkpoint"]
                expected[suite, mode, record["seed"]] = digest, loss
    assert len(expected) == len(replay["runs"]) == 38
    for run in replay["runs"]:
        digest, loss = expected.pop((run["suite"], run["mode"], run["seed"]))
        assert run["sha256"] == digest
        assert run["bpb"] == loss and run["max_abs_delta_bpb"] == 0


def test_x_variants_displayed_in_comparisons():
    for filename in ("segmentation", "g2", "ud", "public", "layout", "quality", "runtime"):
        chart = ET.parse(REPORTS / "figures" / f"{filename}.svg")
        assert set(map(display_name, X_KEYS)) <= {t.text for t in chart.findall(".//{*}text")}
    for filename in ("comparison.md", "experiments.md"):
        contents = (REPORTS / filename).read_text("utf8")
        for key in X_KEYS:
            assert display_name(key) in contents
    page = (ROOT / "README.md").read_text("utf8")
    assert page.index("What X costs") < page.index("## Romanian leaderboard")
    assert "X parallel" in page and "23.17%" in page

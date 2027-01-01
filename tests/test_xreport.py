"""Verify published X evidence and generated tables offline, including live engine traces."""
from statistics import mean, median
from xml.etree import ElementTree as ET

import pytest

from benchmarks.common import ROOT, read, report_name, sha
from benchmarks.runtime import token_rates
from rai_superbpe import MODELS
from experiments.plus import xreport as report

HERE = report.HERE
SOURCES = ("wiki", "books", "legal", "web", "en", "code", "maths")


def test_report_and_plots():
    outputs = report.archived()
    assert set(outputs) == {HERE / name for name in ("README.md", "savings.svg", "loss.svg")}
    for path, content in outputs.items():
        assert path.read_text("utf-8") == content
        if path.suffix == ".svg":
            doc = ET.fromstring(content)
            assert doc.find("{*}title").text and doc.find("{*}desc").text
            assert set(report.LABEL.values()) <= {el.text for el in doc.findall(".//{*}text")}


def test_root_report():
    root = ROOT / "README.md"
    for path, content in report.files().items():
        assert path.read_text("utf-8") == content
        if path.parent == report.MIXED and path.suffix == ".svg":
            assert set(report.UNICODE_LABELS.values()) <= {el.text for el in ET.fromstring(content).findall(".//{*}text")}
    text = root.read_text("utf-8")
    assert "B Unicode" in text
    assert "| 47,976 | 45,998 |" in text
    assert "| 43,205 | 42,006 |" in text


@pytest.mark.parametrize("tag", report.SUITES)
@pytest.mark.parametrize("folder", (HERE, report.MIXED))
def test_checkpoint_lineage_and_scores(tag, folder):
    suite = read(folder / f"{tag}.json")
    runtime = read(folder / "runtime.json")
    assert runtime["prompt"] == sha(ROOT / "data/toy.txt")
    assert suite["data_sha256"] == sha(HERE / "data.json")
    if folder == HERE:
        # Source from the 96k archive at 86030cf.
        assert suite["source"] == {'xtrain.py': '10a48f405fac92e6df28f94f588cd0464485aec5c17a5063b16e1af51f137891', 'xmodel.py': '7d1ca3055b254b0e6357e7f19791d17ad13c08cc3bdfac49593c80bb442a70e4', 'xcodec.py': '3b395dfaa57929c2e65aa213a8e73aec6e990fd2e3b7a0d8f905899dbec6ce2b'}
    else:
        assert suite["base_name"] == report.DEFAULT
        assert suite["decoder"]["vocab_size"] == 96512
        # d4171f1 trained these weights before normalization became configurable.
        assert suite["source"] == {
            "xtrain.py": "9d448ad7fd9a31b25c32c6d242e9a645ac82fbc9f31349cc46ca1de22030c6ed",
            "xmodel.py": "44c4f5ec9b8c8f33c2aca5f562ee7d06c3ca57376d4da2b102fc9d3de39fce68",
            "xcodec.py": "7e3dd81d6d0e866a598be6d7822c749db224f5a7fa537cd4acc76c067b647cdb",
        }
    models = suite["models"]
    assert set(models) == set(report.LABEL) == set(runtime["suites"][tag])
    assert models["parallel"]["train"] == models["adaptive"]["train"]
    for key, model in models.items():
        train = model["train"]
        if tag.endswith("fixed"):
            assert (train["positions"], train["padded"]) == (259194 if folder == HERE else 259164, 393216)
        else:
            assert train["bytes"] == 1556480
        assert [r["seed"] for r in model["runs"]] == [42, 73]
        for domain, score in model["mean_bpb"].items():
            assert score == pytest.approx(mean(r["bpb"][domain] for r in model["runs"]))
            if key != "B":
                delta = model["vs_B"][domain]
                assert delta["delta_bpb"] == pytest.approx(score - models["B"]["mean_bpb"][domain])
                lo, hi = delta["paired_windows_ci95"]
                assert lo <= delta["delta_bpb"] <= hi
        for r, timed in zip(model["runs"], runtime["suites"][tag][key], strict=True):
            assert (r["checkpoint"], r["seed"]) == (timed["checkpoint"], timed["seed"])
            assert set(timed["probes"]) == {"copy", "addition"}
            assert all(p["examples"] == 64 for p in timed["probes"].values())
            if r["seed"] == 42 and not tag.endswith("fixed"):
                timing = timed["timing"]
                for k in ("first", "step"):
                    values = timing[k + "_ms"]
                    assert len(values) == 5 and min(values) > 0
                    assert timing["median_" + k] == median(values)
    for a,b in zip(models["learned"]["runs"],models["B"]["runs"],strict=True):
        assert a["bpb"]["all"] < b["bpb"]["all"]
        if folder == HERE:
            assert all(a["bpb"][k] < b["bpb"][k] for k in SOURCES)


def test_historical_replay():
    history = read(HERE / "historical.json")
    evaluation = read(HERE / "data.json")["evaluation"]
    assert all(v == evaluation[k] for k,v in {**history["additional"], **history["inputs"]}.items())
    assert {k: len(v) for k, v in history["suites"].items()} == {
        "replay-proxy": 44, "x-proxy": 4, "x-proxy-large": 4,
    }
    for name, rows in history["suites"].items():
        models = read(ROOT / "reports/plus" / f"{name}.json")["models"]
        assert {(r["model"], r["seed"], r["checkpoint"]) for r in rows} == {
            (mode, r["seed"], r.get("checkpoint_sha256", r.get("sha256")))
            for mode, model in models.items() for r in model["runs"]}
        if name != "replay-proxy":
            assert set(models) == {"B", "X"}
            for row in rows:
                assert set(row["additional_bpb"]) == set(history["additional"]) == {"en", "code", "maths"}
                assert min(row["additional_bpb"].values()) > 0
        assert all(0 <= r["max_abs_bpb_delta"] < 1e-5 for r in rows)


def test_checkpoint_verification_without_scoring(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.plus import xreplay

    # A local fixture is enough to verify drift checks before loading any model.
    weight = tmp_path / "x-small" / "X-42.safetensors"
    weight.parent.mkdir()
    weight.write_bytes(b"fixture")
    run = dict(seed=42, checkpoint_sha256=sha(weight))
    inputs = {"wiki": {"n": 64}}
    monkeypatch.setattr(xreplay, "SUITES", {"x-proxy": "x-small"})
    monkeypatch.setattr(xreplay.c, "read", lambda _: dict(inputs=inputs, models={"X": {"runs": [run]}}))
    saved, = xreplay.checkpoints(tmp_path, inputs)
    assert saved[:4] == ("x-proxy", "X", run, weight)
    with pytest.raises(ValueError, match="evaluation drift"):
        list(xreplay.checkpoints(tmp_path, {"wiki": {"n": 63}}))
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="X-42"):
        list(xreplay.checkpoints(tmp_path, inputs))


@pytest.mark.parametrize("variant", ["learned","parallel","fixture"])
def test_engine_output_and_checkpoint_identity(variant):
    runs = [read(HERE / f"{engine}-{variant}.json") for engine in ("vllm","sglang")]
    for field in ("weights_sha256","config_sha256","requests"):
        assert runs[0][field] == runs[1][field]
    for result in runs:
        assert result["steps"] == 8
        assert result["matches"] == len(result["requests"]) == (3 if variant == "fixture" else 7)
        for q in result["requests"]:
            assert q["matches"] and q["reference"] == q["positions"]
            assert len(q["positions"]) == 8 and "".join(q["fragments"]) == q["text"]
        if variant != "fixture":
            r = read(HERE/"proxy.json")["models"][variant]["runs"][0]
            assert result["weights_sha256"] == r["checkpoint"]
            assert result["config_sha256"] == r["config"]
        else:
            assert all(all(pos[1:]) for q in result["requests"] for pos in q["positions"])


@pytest.mark.parametrize("mode,variant", [
    ("romanian", "learned"), ("romanian", "parallel"), ("romanian", "fixture"),
    ("literal", "learned"), ("literal", "parallel"),
])
def test_unicode_engine_traces(mode, variant):
    from benchmarks.xvariants import load_x

    directory = report.MIXED.parent / "serving"
    runs = [read(directory / f"{engine}-{mode}-{variant}.json") for engine in ("vllm", "sglang")]
    assert runs[0]["engine"] == "vllm" and runs[1]["engine"] == "sglang"
    for field in ("weights_sha256", "config_sha256", "requests"):
        assert runs[0][field] == runs[1][field]
    fixture = variant == "fixture"
    tok = load_x("x-fixed" if fixture else f"x-{variant}", normalization=mode)
    for result in runs:
        assert result["base_name"] == tok.base_name == report.DEFAULT
        assert result["normalization"] == mode and result["tokenizer"] == tok.mode
        assert result["controlled"] == fixture and result["parallel"] == (variant == "parallel")
        assert result["steps"] == 8
        assert result["matches"] == len(result["requests"]) == (3 if fixture else 7)
        if not fixture:
            run = read(report.MIXED / "proxy.json")["models"][variant]["runs"][0]
            assert result["weights_sha256"] == run["checkpoint"]
            assert result["config_sha256"] == run["config"]
        for q in result["requests"]:
            assert q["encoded"] == [list(p) for p in tok.encode(q["prompt"])]
            assert q["matches"] and q["reference"] == q["positions"]
            assert len(q["positions"]) == 8 and "".join(q["fragments"]) == q["text"]
            if fixture:
                assert all(all(pos[1:]) for pos in q["positions"])


@pytest.mark.parametrize("directory", [HERE, report.MIXED])
def test_cpu_cache_timings(directory):
    for name,tag in (("X","serial"),("parallel","parallel")):
        recorded = read(directory / f"cache-{tag}.json")
        if directory == report.MIXED:
            assert recorded["normalization"] == "romanian" and recorded["base_name"] == report.DEFAULT
        assert recorded["identical"] and recorded["steps"] == 32
        assert recorded["checkpoint_sha256"] == read(directory/"proxy.json")["models"][name]["runs"][0]["checkpoint"]
        assert recorded["speedup"] == pytest.approx(median(recorded["seconds"]["full"])
                                                    / median(recorded["seconds"]["cached"]))


def test_base_replay_counts_and_timing_inputs():
    replay = HERE / "replay"
    throughput = read(replay / "throughput.json")
    old = read(ROOT / "reports/throughput.json")
    assert len(throughput["models"]) == 56
    for key, row in throughput["models"].items():
        assert row["tokens"] == old["models"][key]["tokens"]
    gpu = replay / "cuda.json"
    rates = token_rates(read(gpu))  # Validates all nine distinct shape/seed pairs.
    inputs = read(replay / "projection-inputs.json")
    assert inputs["cuda_sha256"] == sha(gpu)
    projection = read(replay / "projection.json")
    for size, data in projection.items():
        assert data["median_tokens_per_second"] == rates[size]
        for key, ratios in inputs["tokens_per_word"].items():
            for domain, ratio in ratios.items():
                assert data["projected_words_per_second"][key][domain] == pytest.approx(
                    {metric: rate / ratio for metric, rate in rates[size].items()})
    controls = {"ro70-baseline", "quota-baseline-C", "quota-both-A", "quota-both-B"}
    for kind in ("speed", "project"):
        assert {p.name for p in replay.glob(f"{kind}-*.json")} == {f"{kind}-{k}.json" for k in controls}
    for key in controls:
        record = read(replay / f"project-{key}.json")
        speed = read(replay / f"speed-{key}.json")
        assert record["model"] == speed["model"] == key
        assert record["cuda_sha256"] == inputs["cuda_sha256"]
        assert record["tokens_per_word"] == inputs["tokens_per_word"][report_name(key)]
        assert speed["weights"] == record["weights"]
        for filename, digest in record["weights"].items():
            assert sha(MODELS / key / filename) == digest
        assert speed["mixed"]["tokens"] == throughput["models"][key]["tokens"]
        assert record["projected_words_per_second"] == {
            size: data["projected_words_per_second"][report_name(key)] for size, data in projection.items()}

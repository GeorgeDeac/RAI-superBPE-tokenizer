"""Check benchmark invariants without running a full GPU trial or training matrix."""
import random
from statistics import median

import pytest

from benchmarks import cuda, proxy, runtime
from benchmarks.common import EXPERIMENT, MATRIX, PUBLIC, ROOT, domains, output_dir, read, report_name, sha
from rai_superbpe import B96, DEFAULT
from rai_superbpe.names import COVERAGE


def test_cpu_and_streaming_smoke(tmp_path):
    runtime.main(["cpu", "streaming", "--smoke", "--out", str(tmp_path)])
    cpu = read(tmp_path / "cpu.json")
    timings = read(tmp_path / "runtime.json")["runs"]
    assert cpu.keys() == timings.keys() == {"quota-both-BPE", DEFAULT}
    row = timings[DEFAULT]
    assert row["encode_MBps"].keys() == {"original", "portable", "normalized", "current"}
    assert row["decode_MBps"].keys() == {"original", "current"}
    for domain, sample in cpu[DEFAULT].items():
        assert sample["bytes"] == cpu["quota-both-BPE"][domain]["bytes"]
        assert sample["encode_s"] == row["domains"][domain]["encode"]["current"]
        assert sample["encode_MBps"] > 0 and sample["decode_MBps"] > 0
    stream = read(tmp_path / "streaming.json")[DEFAULT]
    assert 0 < stream["reused"] <= stream["previous"]
    assert stream["prompts"] == 2 and stream["speedup"] > 0
    assert len(stream["seconds"]["full"]) == len(stream["seconds"]["append"]) == 1


def test_default_profile_runtime_matches_pinned_inputs_and_raw_traces():
    folder = ROOT / "reports/default"
    cpu = read(folder / "cpu.json")
    timings = read(folder / "runtime.json")
    streaming = read(folder / "streaming.json")
    assert cpu.keys() == timings["runs"].keys() == streaming.keys() == {B96, *COVERAGE, DEFAULT}
    old = read(ROOT / "reports/coverage/runtime.json")
    assert timings["samples_sha256"] == old["samples_sha256"]
    assert len(timings["samples_sha256"]) == 8 and not timings["smoke"]
    prompt_hash = read(ROOT / "reports/coverage/streaming.json")[B96]["samples_sha256"]
    for name, row in timings["runs"].items():
        samples = row["domains"]
        assert samples.keys() == cpu[name].keys() == timings["samples_sha256"].keys()
        mb = sum(s["bytes"] for s in samples.values()) / 1e6
        for task in ("encode", "decode"):
            for method, rate in row[task + "_MBps"].items():
                traces = [s[task][method] for s in samples.values()]
                assert all(len(times) == 5 and min(times) > 0 for times in traces)
                assert rate == pytest.approx(mb / sum(map(median, traces)))
            for domain, sample in samples.items():
                assert cpu[name][domain][task + "_s"] == sample[task]["current"]
        stream = streaming[name]
        assert stream["prompts"] == 512 and stream["samples_sha256"] == prompt_hash
        assert 0 < stream["reused"] <= stream["previous"]
        times = stream["seconds"]
        assert all(len(v) == 5 and min(v) > 0 for v in times.values())
        assert stream["speedup"] == pytest.approx(median(times["full"]) / median(times["append"]))


def test_public_samples_and_historical_windows():
    corpus = domains()
    counts = read(EXPERIMENT / "cpu.json")["ro70-baseline-BPE"]
    for key, docs in runtime.samples_by_domain(corpus).items():
        assert len(docs) == counts[key]["docs"]
        assert sum(len(t.encode()) for t in docs) == counts[key]["bytes"]
    _, meta = proxy.sample_inputs(corpus, ["ș" * 300], proxy.Protocol(steps=1, batch_size=1))
    historical = read(EXPERIMENT / "proxy.json")["inputs"]
    for key in PUBLIC:
        assert meta[key] == historical[key]
        assert meta[key + "_plain"] == historical[key + "_plain"]
    assert proxy.window("așță", random.Random(1), 4) == "aș"


def test_window_exclusions_and_output_guard():
    protocol = proxy.Protocol(width=8, min_bytes=4, steps=1, batch_size=2, examples=1)
    corpus = {"wiki": ["șapte"]}
    train = ["șapte", "sapte", "sc", "prima", "prima", "ultima"]
    data, _ = proxy.sample_inputs(corpus, train, protocol)
    assert data["train"] == ["prima", "ultima"]
    with pytest.raises(ValueError, match="usable training"):
        proxy.sample_inputs(corpus, train[:-1], protocol)
    with pytest.raises(ValueError, match="outside"):
        output_dir(EXPERIMENT, False)


def test_projection_protocol():
    data = read(EXPERIMENT / "cuda.json")
    projection = read(EXPERIMENT / "projection.json")
    rates = runtime.token_rates(data)
    for shape in cuda.ADR0005_SHAPES:
        name = shape["name"]
        assert rates[name] == projection[name]["median_tokens_per_second"]
        trial = next(row for row in data["trials"] if row["shape"] == name)
        assert cuda.estimate_adr0005_params(shape, cuda.PADDED_VOCAB) == trial["params"]
    data["trials"][0]["train"]["status"] = "oom"
    with pytest.raises(ValueError, match="unsuccessful"):
        runtime.token_rates(data)
    data["trials"][0] = data["trials"][1]
    with pytest.raises(ValueError, match="distinct"):
        runtime.token_rates(data)


def test_matrix_and_byte_weighted_pairing():
    models = {report_name(name) + ("-composed" if compose else "")
              for name, compose in proxy.variants(MATRIX, True, False)}
    assert models == read(EXPERIMENT / "proxy.json")["models"].keys()
    # Average the paired bit differences over seeds, then divide by pooled bytes.
    candidate = [[(6, 2), (20, 10)], [(2, 2), (10, 10)]]
    reference = [[(2, 2), (10, 10)], [(2, 2), (10, 10)]]
    delta = proxy.paired_delta(candidate, reference)
    assert delta["delta_bpb"] == pytest.approx(7 / 12)
    assert delta["paired_windows_ci95"] == [0.5, 1.]
    reference[1][0] = (2, 3)
    with pytest.raises(ValueError, match="byte lengths"):
        proxy.paired_delta(candidate, reference)


def test_proxy_smoke_and_checkpoint_integrity(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    args = ["--smoke", "--compose", "--out", str(tmp_path)]
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        proxy.main(args)
    finally:
        torch.set_num_threads(previous_threads)
    report = read(tmp_path / "proxy.json")
    assert report["smoke"] and not report["matches_historical_inputs"]
    models = report["models"]
    composed = models[DEFAULT + "-composed"]
    assert composed["vs_uncomposed"]["reference"] == DEFAULT
    assert composed["vs_improved"]["reference"] == "quota-both-BPE"
    run = composed["runs"][0]
    assert run["tokens"] == models[DEFAULT]["runs"][0]["tokens"]
    summary = tmp_path / run["file"]
    saved = read(summary)
    assert saved["params"]["inputs"] == report["inputs"]
    assert saved["metrics"]["public"]["nbytes"] == sum(report["inputs"][k]["nbytes"] for k in PUBLIC)
    assert saved["params"]["composed"] and len(saved["loss_curve"]) == 1
    path = summary.parent / "model.safetensors"
    assert sha(path) == run["sha256"]
    path.write_bytes(b"damaged")
    with pytest.raises(SystemExit) as exc:
        proxy.main(args)
    assert exc.value.code == 2

"""Check benchmark invariants without running a full GPU trial or training matrix."""
import random

import pytest

from benchmarks import cuda, proxy, runtime
from benchmarks.common import EXPERIMENT, MATRIX, PUBLIC, domains, output_dir, read, report_name, sha


def test_cpu_and_streaming_smoke(tmp_path):
    runtime.main(["cpu", "streaming", "--smoke", "--out", str(tmp_path)])
    cpu = read(tmp_path / "cpu.json")
    timings = read(tmp_path / "runtime.json")["runs"]
    assert cpu.keys() == timings.keys() == {"quota-both-BPE", "quota-both-B"}
    row = timings["quota-both-B"]
    assert row["encode_MBps"].keys() == {"original", "portable", "normalized", "current"}
    assert row["decode_MBps"].keys() == {"original", "current"}
    for domain, sample in cpu["quota-both-B"].items():
        assert sample["bytes"] == cpu["quota-both-BPE"][domain]["bytes"]
        assert sample["encode_s"] == row["domains"][domain]["encode"]["current"]
        assert sample["encode_MBps"] > 0 and sample["decode_MBps"] > 0
    stream = read(tmp_path / "streaming.json")["quota-both-B"]
    assert 0 < stream["reused"] <= stream["previous"]
    assert stream["prompts"] == 2 and stream["speedup"] > 0
    assert len(stream["seconds"]["full"]) == len(stream["seconds"]["append"]) == 1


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
    composed = models["quota-both-B-composed"]
    assert composed["vs_uncomposed"]["reference"] == "quota-both-B"
    assert composed["vs_improved"]["reference"] == "quota-both-BPE"
    run = composed["runs"][0]
    assert run["tokens"] == models["quota-both-B"]["runs"][0]["tokens"]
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

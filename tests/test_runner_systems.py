"""Exercise the actual tokenizer, Transformers and torch paths without a GPU or private data."""
import json
import math
from types import SimpleNamespace

import pytest

from benchmarks import cuda, proxy, runtime
from benchmarks.common import ROOT, read, write
from benchmarks.runner import engine, store, systems
from benchmarks.runner.__main__ import main as bench
from rai_superbpe import DEFAULT, MODELS, REGIONAL, UNICODE, SuperBPE, display_name, load_path
from rai_superbpe.names import RELEASE
from rai_superbpe.train import main


@pytest.fixture(scope="module", params=[DEFAULT, "superbpe", "bpe"])
def fit(request, tmp_path_factory):
    kind = request.param
    if kind == DEFAULT:
        path = MODELS / DEFAULT
    else:
        path = tmp_path_factory.mktemp("checkpoint") / "fresh"
        args = [kind, "-i", str(ROOT / "data/toy.txt"), "-o", str(path),
                "--variant", "both", "--vocab-size", "448"]
        if kind == "superbpe":
            args.extend(["--cutoff", "424", "--min-documents", "2"])
        main(args)
    return path, load_path(path)


@pytest.fixture
def ctx(fit, tmp_path):
    path, tok = fit
    return SimpleNamespace(tok=tok, path=path, name="local-name-outside-catalog", root=ROOT,
                           work=tmp_path, inputs={}, smoke=True, device="cpu")


def _check(ctx, result):
    dumped = json.dumps(result, allow_nan=False)
    for path in (ctx.path, ctx.work):
        assert json.dumps(str(path))[1:-1] not in dumped
    assert not result.get("errors")
    assert result["metrics"] and set(result["lower"]) <= result["metrics"].keys()
    for row in [result["metrics"], *result["references"].values()]:
        assert all(math.isfinite(x) for x in row.values())
    return result["details"]


def test_cpu_and_streaming(ctx):
    ctx.smoke = isinstance(ctx.tok, SuperBPE)
    result = systems.runtime(ctx)
    details = _check(ctx, result)
    assert details["cpu"]["tokens"] > 0 and not details["cpu"]["roundtrip_failures"]
    assert result["metrics"]["CPU encode MB/s"] > 0
    assert result["metrics"]["CPU decode MB/s"] > 0
    if isinstance(ctx.tok, SuperBPE):
        stream = details["streaming"]
        assert stream["prompts"] == 2 and 0 < stream["reused"] <= stream["previous"]
        assert stream["speedup"] > 0
        assert not result["references"]
    else:
        assert "streaming" not in details
        archive = read(ROOT / "reports/throughput.json")
        assert details["documents"] == archive["documents"]
        assert len(result["references"]) == len(archive["models"])


def test_offline_export_and_parity(ctx):
    pytest.importorskip("transformers")
    details = _check(ctx, systems.integration(ctx))
    row = details["engines"]["Transformers"]
    assert details["vocab"] == ctx.tok.get_vocab_size()
    assert row["documents"] >= 4 and row["tokens"] > 0
    assert row["id_failures"] == row["decode_failures"] == row["alignment_failures"] == 0
    assert not list(ctx.work.iterdir())


def test_runner_repaired_hf_inheritance_and_export(tmp_path, monkeypatch):
    pytest.importorskip("transformers", minversion="5.27.1")
    from rai_superbpe.export_hf import export_tokenizer

    home = tmp_path / "bench"
    saved = tmp_path / "saved"
    export_tokenizer(saved, fast=True, repair_boundaries=True)
    monkeypatch.setattr(systems.common, "domains", lambda: {"probes": [" ⁄", " 🌈\n"]})
    measured = []
    integrate = systems.integration

    def check(ctx):
        measured.append(ctx.tok.encode(" ⁄").ids)
        return integrate(ctx)

    monkeypatch.setattr(systems, "integration", check)
    args = ["--home", str(home)]
    for name, path, flags, repaired, cached in (
        ("saved", saved, [], True, False),
        ("ordinary", saved, ["--no-repair-boundaries"], False, False),
        ("raw", MODELS / REGIONAL, ["--repair-boundaries"], True, True),
    ):
        assert bench([*args, "register", name, "--path", str(path), *flags]) == 0
        assert bench([*args, "run", name, "--suite", "integration"]) == 0
        marker = read(store.folder(home, name) / "full/integration.json")
        assert marker["cached"] is cached
        result = engine.inspect(home, name, {})[1]["integration"]
        assert result["protocol"]["repair_boundaries"] is repaired
        assert result["result"]["metrics"]["Transformers ID parity (%)"] == 100
        assert result["result"]["metrics"]["Transformers alignment parity (%)"] == 100
    assert measured == [[348, 96324], [96626, 354]]
    # Force a raw checkpoint through export as well. It has no saved setting to inherit.
    assert bench([*args, "run", "raw", "--suite", "integration", "--force"]) == 0
    assert measured[-1] == [348, 96324]
    config = saved / "tokenizer_config.json"
    write(config, {**read(config), "bundle_sha256": {}})
    assert bench([*args, "run", "saved", "--suite", "integration"]) == 1
    assert bench([*args, "history", "saved"]) == 0


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        yield torch
    finally:
        torch.set_num_threads(previous)


def test_proxy_trains_on_registered_ids(ctx, torch_cpu):
    before = torch_cpu.get_rng_state()
    result = systems.quality(ctx)
    details = _check(ctx, result)
    run, = details["runs"]
    assert torch_cpu.equal(before, torch_cpu.get_rng_state())
    assert details["config"]["vocab_size"] == ctx.tok.get_vocab_size()
    assert run["seed"] == 42 and run["loss_curve"][0]["step"] == 1
    assert run["loss_curve"][0]["ce"] > 0 and details["tokens"] > 0
    assert run["bpb"] == result["metrics"]["Proxy bits/byte"] > 0
    assert set(run["probes"]) == {"copy", "addition"}
    assert "completion" not in json.dumps(result)
    assert not result["references"] and not list(ctx.work.iterdir())


def test_proxy_supplied_inputs_and_unmatched_references(tmp_path, monkeypatch, torch_cpu):
    path = tmp_path / "custom"
    main(["bpe", "-i", str(ROOT / "data/toy.txt"), "-o", str(path), "--vocab-size", "448"])
    ctx = SimpleNamespace(tok=load_path(path), path=path, root=ROOT, work=tmp_path,
                          inputs={}, smoke=False, device="cpu")
    with pytest.raises(FileNotFoundError, match="train"):
        systems.quality(ctx)
    # Keep both real seed runs and external sampling. Shrink the window budget for this CPU test.
    monkeypatch.setattr(proxy, "Protocol", lambda: proxy.SMOKE)
    ctx.inputs = {"train": tmp_path / "train.jsonl", "heldout": tmp_path}
    for name in ("train", "web"):
        rows = [json.dumps({"t": f"private-{name}-{n} " * 4}) for n in range(2)]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(rows), encoding="utf-8")
    result = systems.quality(ctx)
    details = _check(ctx, result)
    assert [r["seed"] for r in details["runs"]] == [42, 73]
    assert details["inputs"]["web"]["n"] == details["inputs"]["train"]["n"] == 2
    assert details["pool"] == "public_web" and not result["references"]
    assert "private-" not in json.dumps(result)
    assert not list(tmp_path.rglob("*.safetensors"))


def test_proxy_pairing_replays_archived_interval():
    folder = ROOT / "reports/experiment"
    archive = read(folder / "proxy.json")
    candidate = archive["models"]["ro70-both-BPE"]
    keys = ("wiki", "books", "legal", "web")
    windows = [systems._windows(read(folder / run["file"])["metrics"], keys) for run in candidate["runs"]]
    refs, paired = systems._proxy_references(ROOT, archive["inputs"], keys, windows)
    assert paired["reference"] == display_name(RELEASE) and paired["reference"] in refs
    archive = read(ROOT / "reports/selection/counts.json")["models"]
    for model, arm in ((REGIONAL, "append"), (UNICODE, "superBPE-unicode")):
        assert refs[display_name(model)] == archive[arm]["extended"]["proxy_metrics"]
    for key in ("delta_bpb", "paired_windows_ci95"):
        assert paired[key] == pytest.approx(candidate["vs_released"][key])
    assert systems._proxy_references(ROOT, {}, keys, windows) == ({}, None)


def test_full_gpu_projections_match_only_the_selected_trials(tmp_path):
    path = MODELS / REGIONAL
    ctx = SimpleNamespace(tok=load_path(path), path=path, root=ROOT, work=tmp_path, smoke=False,
                          device="cpu", inputs={"cuda": ROOT / "reports/default/cuda.json"})
    result = systems.gpu(ctx)
    details = _check(ctx, result)
    assert details["archived"] and details["vocab"] == 98_304
    refs = result["references"]
    assert set(refs) == {display_name(REGIONAL), display_name(UNICODE)}
    assert refs[display_name(REGIONAL)] == result["metrics"]
    assert refs[display_name(UNICODE)]["GPU public tokens/word"] > result["metrics"]["GPU public tokens/word"]
    ctx.inputs["cuda"] = ROOT / "reports/coverage/cuda.json"
    assert not systems.gpu(ctx)["references"]


def test_archived_cuda_counts_only_the_candidate(ctx):
    ctx.inputs["cuda"] = ROOT / "reports/coverage/cuda.json"
    result = systems.gpu(ctx)
    details = _check(ctx, result)
    assert details["archived"] and details["trials"] == 9
    ratio = round(runtime.fertility(ctx.tok, list(cuda.RO_FERTILITY_CORPUS)), 4)
    assert details["tokens_per_word"] == {"lab": ratio}
    rates = runtime.token_rates(read(ctx.inputs["cuda"]))
    assert result["metrics"]["150M train projected lab words/s"] == rates["150M"]["train"] / ratio
    assert not result["references"] and not list(ctx.work.iterdir())


def test_cuda_requires_hardware_or_suitable_trials(tmp_path):
    ctx = SimpleNamespace(tok=SimpleNamespace(get_vocab_size=lambda: cuda.PADDED_VOCAB + 1),
                          device="cpu", inputs={}, smoke=False)
    with pytest.raises(ValueError, match="98,304"):
        systems.gpu(ctx)
    ctx.tok = SimpleNamespace(get_vocab_size=lambda: 448, get_vocab=lambda: {"a": 447})
    with pytest.raises(FileNotFoundError, match="cuda"):
        systems.gpu(ctx)
    data = read(ROOT / "reports/experiment/cuda.json")
    data["trials"][0]["train"]["status"] = "oom"
    ctx.inputs["cuda"] = tmp_path / "cuda.json"
    write(ctx.inputs["cuda"], data)
    with pytest.raises(ValueError, match="unsuccessful"):
        systems.gpu(ctx)


def test_dependencies_are_suite_specific(tmp_path):
    inputs = {"heldout": tmp_path, "train": tmp_path / "train.jsonl", "cuda": tmp_path / "cuda.json"}
    private = {tmp_path / "web.jsonl", inputs["train"]}
    for suite in ("runtime", "integration", "quality", "gpu"):
        paths = set(systems.dependencies(suite, ROOT, inputs))
        assert paths >= {ROOT / "benchmarks/runner/systems.py", ROOT / "data/public/wiki.jsonl"}
        assert paths >= {ROOT / "reports/default/runner-inputs.json", ROOT / "reports/selection/counts.json"}
        assert {p for p in paths if not p.is_file()} == (
            private if suite == "quality" else {inputs["cuda"]} if suite == "gpu" else set()
        )
        assert (ROOT / "benchmarks/proxy_model.py" in paths) == (suite == "quality")
        assert (ROOT / "src/rai_superbpe/tokenization_rai_fast.py" in paths) == (suite == "integration")

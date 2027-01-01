"""Re-score the original X checkpoints after an input policy change, without fitting."""
import argparse
from pathlib import Path

import torch

from benchmarks import common as c, proxy, proxy_model
from . import xdata, xtrain
from .compositional import _x_batches
from .xmodel import load_checkpoint

REPORT = c.ROOT / "reports/structured"


def verify(path, digest):
    if c.sha(path) != digest:
        raise ValueError(f"Unexpected checkpoint file {path}")


def check_inputs(tok, samples):
    """Compare the active policy to the historical literal X path on each fold."""
    for fold, docs in samples.items():
        for i in range(0, len(docs), 64):
            batch = docs[i:i+64]
            if tok.b.raw_batch(batch) != tok.b.raw_batch(batch, normalized=True):
                raise ValueError(f"Different B IDs in {fold} at batch {i}")


@torch.inference_mode()
def replay(source, cache, train, extra):
    xtrain.configure_device("cuda")
    torch.set_num_threads(2)
    protocol = proxy.Protocol()
    _, mixed, hashes = xdata.evaluation(extra)
    spec = c.read(xdata.HERE / "data.json")
    rows = c.read(cache / "windows.json")
    if hashes != spec["evaluation"] or xdata.describe(rows) != spec["folds"]["training"]:
        raise ValueError("Mixed inputs differ from training")
    mixed["train"] = [s for _, s in rows]
    romanian, meta = proxy.sample_inputs(c.domains(extra, proxy=True), c.texts(train), protocol)
    results = []
    for suite in ("proxy", "large", "proxy-fixed", "x-proxy"):
        ro = suite == "x-proxy"
        report = c.read(REPORT / ("proxy.json" if ro else f"mixed/{suite}.json"))
        if ro and report["inputs"] != meta:
            raise ValueError("Romanian windows differ from training")
        inputs = romanian if ro else mixed
        for mode, model in report["models"].items():
            for run in model["runs"]:
                folder = source / suite
                if ro:
                    folder = folder / "proxy"
                folder = folder / f"{mode}-{run['seed']}"
                ref = c.read(REPORT / run["file"]) if ro else run
                weights = ref["sha256" if ro else "checkpoint"]
                verify(folder / "model.safetensors", weights)
                verify(folder / "config.json", ref["config_sha256" if ro else "config"])
                net, tok = load_checkpoint(folder, "cuda")
                flat = mode == "B"
                if not flat:
                    check_inputs(tok, inputs)
                data = {k:v for k,v in inputs.items() if k != "train"}
                groups = (proxy_model.batches if flat else _x_batches)(tok, data, protocol, "cuda")
                if ro:
                    metrics = proxy_model.evaluate(net, groups, "cuda", structured=True)
                    expected = {k:v["bpb"] for k,v in ref["metrics"].items()}
                    measured = {k:v["bpb"] for k,v in metrics.items()}
                else:
                    expected = ref["bpb"]
                    measured = {k:xtrain.bpb(v) for k,v in xtrain.score(net, groups, "cuda").items()}
                if measured.keys() != expected.keys():
                    raise ValueError("Unexpected evaluation domains")
                delta = max(abs(measured[k]-v) for k,v in expected.items())
                if not delta < 1e-6:
                    raise ValueError(f"BPB drift {delta} in {folder}")
                results.append(dict(suite=suite, mode=mode, seed=run["seed"], sha256=weights,
                                    max_abs_delta_bpb=delta, bpb=measured))
                print(suite, mode, run["seed"], delta, flush=True)
                del net, tok, groups
    return dict(normalization="romanian", device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                windows={k:{fold:len(docs) for fold,docs in inputs.items()}
                         for k,inputs in (("mixed",mixed),("romanian",romanian))},
                x_windows_with_different_base_ids=0, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=xtrain.OUT)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--extra", type=Path, default=xdata.DEFAULT_EXTRA)
    parser.add_argument("--output", type=Path, default=c.ROOT / "out/replay.json")
    args = parser.parse_args()
    c.write(args.output, replay(args.source, args.cache, args.train, args.extra))

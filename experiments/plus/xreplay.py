"""Rescore earlier checkpoints on the original evaluation text without refitting them."""
import argparse
from dataclasses import replace
from pathlib import Path
import math

import torch
from safetensors.torch import load_file, load_model

from benchmarks import common as c, proxy, proxy_model
from benchmarks.model import ModelConfig, RAILanguageModel
from rai_superbpe import B96, load
from . import compositional as x
from .lm import configure_device
from .xdata import DEFAULT_EXTRA, DOMAINS, HERE, evaluation

SUITES = {"replay-proxy": "original", "x-proxy": "x-small", "x-proxy-large": "x-large"}


@torch.inference_mode()
def x_scores(net, groups):
    result = {}
    for key, group in groups.items():
        total = count = 0
        for a, b, _, sizes in group:
            with proxy_model.precision("cuda"):
                losses = torch.cat([x._losses(net, u, v).double().sum(-1) / math.log(2)
                                    for u, v in zip(a.split(4), b.split(4), strict=True)])
            total += sum(losses.tolist())
            count += sum(sizes)
        result[key] = total / count
    return result


def compare(run, mode, metrics, reference):
    diffs = {k: abs(reference[k] - v) for k, v in metrics.items()}
    if not all(v < 1e-5 for v in diffs.values()):
        raise ValueError(f"{mode} seed {run['seed']} BPB mismatch {diffs}")
    return dict(model=mode, seed=run["seed"], max_abs_bpb_delta=max(diffs.values()),
                checkpoint=run.get("checkpoint_sha256", run.get("sha256")))


def checkpoints(source, inputs):
    """Check weight hashes and match the original evaluation windows before scoring."""
    for suite, folder in SUITES.items():
        report = c.read(c.ROOT / "reports/plus" / f"{suite}.json")
        if any(report["inputs"][k] != v for k, v in inputs.items()):
            raise ValueError(f"{suite} evaluation drift")
        for mode, model in report["models"].items():
            for run in model["runs"]:
                if suite == "replay-proxy":
                    summary = source / folder / run["file"]
                    old = c.read(summary)
                    path = summary.with_name("model.safetensors")
                    if (old["sha256"] != run["sha256"] or old["params"]["inputs"] != report["inputs"]
                            or old["params"]["seed"] != run["seed"]):
                        raise ValueError(summary)
                    digest = run["sha256"]
                else:
                    path = source / folder / f"{mode}-{run['seed']}.safetensors"
                    digest = run["checkpoint_sha256"]
                    old = report
                if c.sha(path) != digest:
                    raise ValueError(path)
                yield suite, mode, run, path, old


def replay(source, extra, *, verify_only=False):
    _, docs, provenance = evaluation(extra)
    original = [key for domain in DOMAINS[:4] for key in (domain, domain + "_plain")]
    extra_domains = DOMAINS[4:]
    meta = {k: provenance[k] for k in original}
    samples = {k: docs[k] for k in original}
    additional = {k: provenance[k] for k in extra_domains}
    if provenance != c.read(HERE / "data.json")["evaluation"]:
        raise ValueError("Mixed evaluation drift")
    saved = checkpoints(source, meta)
    if verify_only:
        print("Verified", sum(1 for _ in saved), "checkpoints and the evaluation inputs.")
        return

    configure_device("cuda")
    torch.set_num_threads(2)
    protocol = replace(proxy.Protocol(), steps=0)
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), inputs=meta,
                  additional=additional, suites={})
    cached = {}
    tok = x.CompositionalTokenizer(base_name=B96)
    mixed = {k: docs[k] for k in (*original, *extra_domains)}
    for suite, mode, run, path, old in saved:
        print(suite, mode, run["seed"], flush=True)
        rows = result["suites"].setdefault(suite, [])
        if suite == "replay-proxy":
            name = old["params"]["name"]
            if name not in cached:
                cached[name] = proxy_model.batches(load(name), samples, protocol, "cuda")
            net = RAILanguageModel(ModelConfig(**old["params"]["config"]))
            weights = load_file(str(path))
            weights["lm_head.weight"] = weights["tok_emb.weight"]
            net.load_state_dict(weights)
            del weights
            metrics = proxy_model.evaluate(net.cuda().eval(), cached[name], "cuda")
            rows.append(compare(run, mode, {k: metrics[k]["bpb"] for k in samples},
                                {k: old["metrics"][k]["bpb"] for k in samples}))
        else:
            cfg = ModelConfig(**old["config"])
            if mode not in cached:
                cached[mode] = (x._x_batches(tok, mixed, protocol, "cuda") if mode == "X"
                                else proxy_model.batches(tok.b, mixed, protocol, "cuda"))
            net = x.CompositionalLM(cfg, tok) if mode == "X" else RAILanguageModel(cfg)
            load_model(net, str(path))
            measured = x_scores(net.cuda().eval(), cached[mode])
            rows.append(dict(compare(run, mode, {k: measured[k] for k in samples}, run["bpb"]),
                             additional_bpb={k: measured[k] for k in extra_domains}))
        del net
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=c.ROOT / "out/plus")
    p.add_argument("--extra", type=Path, default=DEFAULT_EXTRA)
    p.add_argument("--output", type=Path, default=HERE / "historical.json")
    p.add_argument("--verify-only", action="store_true", help="Check inputs and weights on CPU without scoring")
    args = p.parse_args()
    result = replay(args.source, args.extra, verify_only=args.verify_only)
    if result is not None:
        c.write(args.output, result)

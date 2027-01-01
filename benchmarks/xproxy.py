"""Train X under the 22 historical Romanian runs' equal-byte, full-batch protocol."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from rai_superbpe import DEFAULT

from experiments.plus.compositional import _x_batches
from experiments.plus.xmodel import XModel, load_checkpoint, save_checkpoint
from experiments.plus.xbench import probes
from . import proxy, proxy_model
from .common import EXPERIMENT, PUBLIC, ROOT, domains, read, require_cuda, sha, texts, write
from .model import ModelConfig
from .xvariants import X_KEYS, load_x


def run(key, seed, tok, batches, protocol, meta, out, device, smoke):
    cfg = ModelConfig(seq_len=protocol.width, n_layer=1, n_embd=32, n_head=2, n_kv_head=1,
                      ffn_hidden=96, vocab_size=len(tok.pieces)) if smoke else ModelConfig(vocab_size=len(tok.pieces))
    folder = out/"proxy"/f"{key}-{seed}"
    path = folder/"summary.json"
    weights = folder/"model.safetensors"
    params = dict(name=key, seed=seed, backend=tok.b.backend, inputs=meta,
                  config=asdict(cfg), protocol=asdict(protocol), smoke=smoke,
                  device=device, torch=str(torch.__version__), spec=tok.spec,
                  gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                  code={p.name:sha(p) for p in (Path(__file__),Path(proxy_model.__file__),
                        ROOT/"experiments/plus/xmodel.py",ROOT/"experiments/plus/xcodec.py")})
    if path.exists():
        r = read(path)
        if r["params"] != params or r["sha256"] != sha(weights) or r["config_sha256"] != sha(folder/"config.json"):
            raise ValueError(f"Different run in {folder}, use a new --out")
        return r
    torch.manual_seed(seed)
    net = XModel(cfg, tok, parallel=key=="x-parallel").to(device)
    train = batches["train"]
    curve, elapsed = proxy_model.train(net, train, device, structured=True)
    save_checkpoint(folder,net)
    del net
    net, restored = load_checkpoint(folder,device)
    if restored.spec != tok.spec:
        raise ValueError("Mismatched tokenizer after reload")
    metrics = proxy_model.evaluate(net,batches,device,structured=True)
    with torch.inference_mode(), proxy_model.precision(device):
        checks = probes(net,restored) if not smoke else {}
    row = dict(params=params, train_s=elapsed, parameters=net.param_count(), sha256=sha(weights),
               config_sha256=sha(folder/"config.json"), file=path.relative_to(out).as_posix(),
               loss_curve=curve, metrics=metrics, probes=checks,
               tokens=sum(sum(b[2]) for b in train),padded_positions=sum(b[0].numel()//4 for b in train))
    write(path,row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path)
    parser.add_argument("--extra-domains",type=Path)
    parser.add_argument("--coverage", type=Path, help="Directory with full Unicode control runs")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    smoke = args.smoke
    if not smoke and (not args.train or not args.extra_domains):
        parser.error("Pass --train and --extra-domains to reproduce the historical inputs")
    torch.set_num_threads(2)
    out = args.out or ROOT/"out"/("x-proxy-smoke" if smoke else "x-proxy")
    corpus = domains(None if smoke else args.extra_domains,proxy=True)
    protocol = proxy.SMOKE if smoke else proxy.Protocol()
    train = proxy.SMOKE_TEXTS if smoke else texts(args.train)
    samples, meta = proxy.sample_inputs(corpus,train,protocol)
    control = read(EXPERIMENT/"proxy.json")
    results = {}
    seeds = [42] if smoke else [42,73]
    device = "cpu" if smoke else "cuda"
    if not smoke:
        if meta != control["inputs"]:
            raise ValueError("The original training and evaluation windows must match exactly")
        require_cuda()
        for key in ("ro70-baseline-BPE","quota-both-B"):
            results[key] = [dict(read(EXPERIMENT/r["file"]), file=r["file"])
                            for r in control["models"][key]["runs"]]
        if args.coverage is None:
            parser.error("Pass --coverage with the matching B Unicode proxy runs")
        source = read(args.coverage/"proxy.json")
        published = read(ROOT/"reports/coverage/proxy.json")
        if source["inputs"] != meta:
            raise ValueError("Mismatched control windows")
        results[DEFAULT] = []
        for r, ref in zip(source["models"][DEFAULT]["runs"], published["models"][DEFAULT]["runs"], strict=True):
            trial = read(args.coverage/r["file"])
            if trial["sha256"] != ref["sha256"] or trial["metrics"]["public_web"]["bpb"] != ref["bpb"]:
                raise ValueError("Different Unicode control")
            results[DEFAULT].append(dict(trial, file=r["file"]))
    for key in X_KEYS:
        print("Preparing",key,flush=True)
        tok = load_x(key)
        batches = _x_batches(tok,samples,protocol,device)
        results[key] = []
        for seed in seeds:
            row = run(key,seed,tok,batches,protocol,meta,out,device,smoke)
            results[key].append(row)
            print(key,seed,row["metrics"]["public" if smoke else "public_web"]["bpb"],flush=True)
        del batches
    combined = proxy.summarize(results,meta,list(corpus),seeds)
    combined["models"] = {key:combined["models"][key] for key in X_KEYS}
    if not smoke:
        for key in X_KEYS:
            def windows(name):
                return [[(w["bits"], w["nbytes"]) for d in (*PUBLIC,"web") for w in r["metrics"][d]["rows"]]
                        for r in results[name]]
            combined["models"][key]["vs_default"] = dict(reference=DEFAULT, **proxy.paired_delta(windows(key),windows(DEFAULT)))
    write(out/"proxy.json",combined)


if __name__ == "__main__":
    main()

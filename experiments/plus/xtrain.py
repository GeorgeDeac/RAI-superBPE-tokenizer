"""Matched multilingual X ablations. The pinned sample is needed only for xdata."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from benchmarks import common as c, proxy, proxy_model
from benchmarks.model import RAILanguageModel
from rai_superbpe import DEFAULT, load
from .compositional import BASE_VOCABS, _x_batches, _losses, resolve_base
from .lm import model_config, configure_device
from .xcodec import XTokenizer
from .xdata import evaluation, describe, DOMAINS, DEFAULT_EXTRA, HERE
from .xmodel import XModel, save_checkpoint, load_checkpoint

NAMES = ("B", "X", "learned", "adaptive", "parallel")
ORDER = ("parallel", "B", "X", "learned", "adaptive")
OUT = c.ROOT / "out/x2"
BUDGET = 96


def tokenizer(mode, specs, *, base_name=DEFAULT):
    if mode == "B":
        return load(resolve_base(base_name), backend="portable")
    if mode not in NAMES:
        raise ValueError(mode)
    key = "adaptive" if mode == "parallel" else mode
    return XTokenizer(None if mode == "X" else c.read(specs/f"{key}.json"), base_name=base_name)


def fixed_lengths(texts, specs, *, base_name=DEFAULT):
    """Use one common target count per paired window, even on very repetitive text."""
    limits = [BUDGET]*len(texts)
    for name in NAMES[:-1]:
        tok = tokenizer(name, specs, base_name=base_name)
        for start in range(0,len(texts),64):
            batch = texts[start:start+64]
            rows = tok.raw_batch(batch) if name == "B" else tok.encode_batch(batch)
            for i, ids in enumerate(rows, start):
                limits[i] = min(limits[i], len(ids))
    return limits


def fix_training(batches, limits, tok):
    """Prefix truncate after segmentation, pad to 96, and record actual consumed bytes."""
    start = nbytes = 0
    result = []
    for x, y, lengths, _ in batches:
        sizes = limits[start:start+len(x)]
        start += len(x)
        shape = (len(x),BUDGET,*x.shape[2:])
        new_x, new_y = x.new_zeros(shape), y.new_full(shape,-100)
        new_x[...,0].fill_(2) if x.ndim == 3 else new_x.fill_(2)
        consumed = []
        for i,(n,available) in enumerate(zip(sizes,lengths,strict=True)):
            if not 0 < n <= min(BUDGET,available):
                raise ValueError("Invalid matched target count")
            new_x[i,:n] = x[i,:n]
            new_y[i,:n] = y[i,:n]
            ids = y[i,:n].tolist()
            used = sum(len(tok.piece(p)) for p in ids) if x.ndim == 3 else sum(len(tok._pieces[j]) for j in ids)
            consumed.append(used)
            nbytes += used
        result.append((new_x,new_y,sizes,consumed))
    if start != len(limits):
        raise ValueError("Target length mismatch")
    return result, nbytes


def optimize(net, batches, lr, device):
    opt = torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.95),weight_decay=.1,fused=device=="cuda")
    curve = []
    for step, (x,y,lengths,_) in enumerate(batches,1):
        rate = lr * min(step/20, 1., .1+.9*(len(batches)-step)/64)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.
        # Keep the vocabulary projection bounded. Same normalization across microbatches.
        chunk = max(1,2048//x.shape[1])
        for a,b in zip(x.split(chunk),y.split(chunk),strict=True):
            with proxy_model.precision(device):
                loss = _losses(net,a,b).sum()/sum(lengths)
            loss.backward()
            loss_sum = loss_sum+loss.detach()
            del loss
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step == 1 or step % 16 == 0 or step == len(batches):
            curve.append([step,rate,loss_sum.item()])
            if not math.isfinite(curve[-1][-1]):
                raise ValueError("Nonfinite loss")
    return curve


@torch.inference_mode()
def score(net, groups, device):
    windows = {}
    for domain, batches in groups.items():
        if domain == "train":
            continue
        rows = windows[domain] = []
        for x,y,_,sizes in batches:
            with proxy_model.precision(device):
                bits = torch.cat([_losses(net,a,b).double().sum(-1)/math.log(2)
                                  for a,b in zip(x.split(4),y.split(4),strict=True)]).tolist()
            rows.extend(zip(bits,sizes,strict=True))
    for label,domains in {"ro":DOMAINS[:4],"other":DOMAINS[4:],"all":DOMAINS}.items():
        windows[label] = [row for d in domains for row in windows[d]]
    return windows


def bpb(rows):
    return sum(bits for bits,_ in rows)/sum(n for _,n in rows)


def training_run(folder, name, seed, cfg, tok, groups, lr, settings, device):
    base_name = resolve_base(getattr(tok, "base_name", None), cfg.vocab_size)
    if name == "B":
        resolve_base(base_name, tok.get_vocab_size())
    report = folder/"summary.json"
    weights, config = folder/"model.safetensors", folder/"config.json"
    if report.exists():
        saved = c.read(report)
        if (saved["settings"] != settings or saved["checkpoint"] != c.sha(weights)
                or saved["config"] != c.sha(config)):
            raise ValueError(f"{folder} differs, use a fresh --out")
        print(name,seed,"verified",flush=True)
        return saved
    torch.manual_seed(seed)
    net = RAILanguageModel(cfg) if name=="B" else XModel(cfg,tok,parallel=name=="parallel")
    net.to(device)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    curve = optimize(net, groups["train"],lr,device)
    elapsed = perf_counter()-start
    peak = torch.cuda.max_memory_reserved() if device=="cuda" else None
    size = net.param_count()
    save_checkpoint(folder,net,compact=True)
    del net
    net, restored = load_checkpoint(folder,device)
    if (getattr(restored,"spec",None) != getattr(tok,"spec",None)
            or getattr(restored, "base_name", base_name) != base_name):
        raise ValueError("Reloaded tokenizer differs")
    windows = score(net,groups,device)
    values = {k:bpb(v) for k,v in windows.items()}
    row = dict(settings=settings,seed=seed,parameters=size,seconds=elapsed,peak_reserved=peak,
               train_curve=curve,windows=windows,bpb=values,config=c.sha(config),checkpoint=c.sha(weights))
    c.write(report,row)
    print(name,seed,round(elapsed,2),"s", {k:round(values[k],4) for k in ("ro","en","code","maths")},flush=True)
    return row


def summarize(results, meta):
    models = {}
    for name in NAMES:
        rows = results[name]
        model = models[name] = dict(
            mean_bpb={k:mean(r["bpb"][k] for r in rows) for k in rows[0]["bpb"]},
            runs=[{k:v for k,v in r.items() if k not in ("windows","settings")} for r in rows],
            train=rows[0]["settings"]["train"])
        for ref in dict.fromkeys(["B","X",*(["adaptive"] if name=="parallel" else [])]):
            if ref == name:
                continue
            model["vs_"+ref] = {k:proxy.paired_delta([r["windows"][k] for r in rows],
                                      [r["windows"][k] for r in results[ref]]) for k in rows[0]["windows"]}
    return dict(**meta,models=models)


def run(size, fixed, out, specs, extra, cache, report, smoke=False, *, base_name=DEFAULT):
    device = "cpu" if smoke else "cuda"
    configure_device(device)
    torch.set_num_threads(2)
    protocol = proxy.SMOKE if smoke else proxy.Protocol()
    cfg = model_config("smoke" if smoke else size, protocol, base_name=base_name)
    rate = .001 if size == "large" else .002
    seeds = [42] if smoke else [42,73]
    data_spec = c.read(specs/"data.json")
    if smoke:
        rows = [("ro_web",t) for t in proxy.SMOKE_TEXTS[:2]]
        samples = {d:["Cărților!", "Cuvinte și cifre."] for d in DOMAINS}
    else:
        rows = c.read(cache/"windows.json")
        _, samples, hashes = evaluation(extra)
        if hashes != data_spec["evaluation"] or describe(rows)!=data_spec["folds"]["training"]:
            raise ValueError("Data do not match the recorded folds")
    samples["train"] = [s for _,s in rows]
    limits = fixed_lengths(samples["train"], specs, base_name=base_name) if fixed else None
    meta = dict(size=size,base_name=base_name,decoder=asdict(cfg),seeds=seeds,peak_lr=rate,protocol=asdict(protocol),
                budget="matched_targets" if fixed else "matched_bytes", compact="FP16 checkpoint, BF16 autocast on GPU",
                data_sha256=c.sha(specs/"data.json"),source={p.name:c.sha(p) for p in (
                    Path(__file__),Path(__file__).with_name("xmodel.py"),Path(__file__).with_name("xcodec.py"))},
                device=torch.cuda.get_device_name() if device=="cuda" else device,torch=str(torch.__version__))
    results = {}
    for name in ORDER:
        print(name,"preparing",flush=True)
        tok = tokenizer(name, specs, base_name=base_name)
        groups = (proxy_model.batches if name=="B" else _x_batches)(tok,samples,protocol,device)
        total_bytes = sum(len(s.encode()) for s in samples["train"])
        if limits is not None:
            groups["train"], total_bytes = fix_training(groups["train"],limits,tok)
        train = dict(positions=sum(sum(item[2]) for item in groups["train"]),bytes=total_bytes,
                     padded=sum(len(x)*x.shape[1] for x,*_ in groups["train"]))
        settings = dict(meta=meta,train=train,spec=getattr(tok,"spec",None),mode=name)
        results[name] = [training_run(out/f"{name}-{seed}",name,seed,cfg,tok,groups,rate,
                                     dict(settings,seed=seed),device) for seed in seeds]
        del groups, tok
    c.write(report,summarize(results,meta))
    print("Saved",report,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", choices=tuple(BASE_VOCABS), default=DEFAULT)
    p.add_argument("--size",choices=["proxy","large"],default="proxy")
    p.add_argument("--fixed",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--specs",type=Path,default=HERE)
    p.add_argument("--cache",type=Path,default=OUT)
    p.add_argument("--extra",type=Path,default=DEFAULT_EXTRA)
    args = p.parse_args()
    if args.smoke and args.fixed:
        p.error("Smoke mode uses short examples")
    tag = "smoke" if args.smoke else args.size+("-fixed" if args.fixed else "")
    # The published x2 reports and weights use the legacy 96k ID layout.
    default_root = OUT if args.smoke else c.ROOT / "out" / ("x-unicode" if args.base == DEFAULT else "x-96k")
    target = args.out or default_root/tag
    run(args.size,args.fixed,target,args.specs,args.extra,args.cache,
        target/"results.json",args.smoke,
        base_name=args.base)

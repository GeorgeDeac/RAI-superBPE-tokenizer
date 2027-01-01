"""Greedy probes and actual single-stream decoder timings for multilingual X checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import torch

from benchmarks import common as c
from .xcodec import Position, XTokenizer
from .xmodel import load_checkpoint
from .xstream import cached_hidden, greedy_batch
from .xtrain import NAMES


class Flat:
    """Expose the tied SuperBPE B model to the identical GQA cache implementation."""
    def __init__(self, net, complete):
        self.net = net
        self.complete = complete

    def __getattr__(self, name):
        return getattr(self.net, name)

    def embed(self, x):
        return self.net.tok_emb(x[..., 0])

    def next_position(self, h):
        ids = self.net.lm_head(h).masked_fill(~self.complete, -torch.inf).argmax(-1)
        return torch.nn.functional.pad(ids.unsqueeze(-1), (0,3))


def encode(tok, texts):
    if isinstance(tok, XTokenizer):
        return tok.encode_batch(texts)
    return [[Position(i) for i in row] for row in tok.raw_batch(texts)]


def decode(tok, row):
    if isinstance(tok, XTokenizer):
        return tok.decode(row)
    return tok.decode([pos.base for pos in row],False)


def items():
    rng = random.Random(801)
    for label in ("copy","addition"):
        rows = []
        for _ in range(64):
            a,b = rng.randrange(10,100),rng.randrange(10,100)
            if label == "copy":
                rows.append((f"Cod: 3141. Copie: 3141\nCod: {a}{b}. Copie:", f"{a}{b}"))
            else:
                rows.append((f"12 + 30 = 42\n{a} + {b} =", str(a+b)))
        yield label, rows


def probes(net,tok):
    result = {}
    for label, rows in items():
        ids = encode(tok,[s for s,_ in rows])
        generated = list(zip(*greedy_batch(net,ids,6), strict=True))
        exact = digits = correct = 0
        for seq,(_,answer) in zip(generated,rows,strict=True):
            match = re.match(r"\s*([0-9]+)",decode(tok,seq))
            guess = match[1] if match else ""
            digits += len(answer)
            correct += sum(a==b for a,b in zip(answer,guess))
            exact += guess==answer
        result[label] = dict(examples=len(rows),exact=exact,digits=digits,correct_digits=correct)
    return result


def sync():
    torch.cuda.synchronize()


def measure(net,tok,text,steps=32,repeats=5):
    prompt = [Position(0),*encode(tok,[text])[0]]
    if len(prompt)+steps > net.cfg.seq_len:
        raise ValueError("Timing would exceed context")
    x = torch.tensor([prompt],device="cuda")
    prefill, decode_ms = [], []
    expected = None
    for i in range(repeats+1):
        sync()
        start = perf_counter()
        h,cache = cached_hidden(net,x)
        first = net.next_position(h[:,-1])
        sync()
        middle = perf_counter()
        emitted = [first]
        for _ in range(steps-1):
            h,cache = cached_hidden(net,emitted[-1][:,None],cache)
            emitted.append(net.next_position(h[:,-1]))
        sync()
        end = perf_counter()
        row = [Position(*v) for v in torch.cat(emitted).tolist()]
        if i:
            if row != expected:
                raise ValueError("Timing run changed generated sequence")
            prefill.append(1000*(middle-start))
            decode_ms.append(1000*(end-middle)/(steps-1))
        expected = row
    return dict(prompt=len(prompt),generated=steps,generated_bytes=len(decode(tok,expected).encode()),
                first_ms=prefill,step_ms=decode_ms,median_first=median(prefill),median_step=median(decode_ms))


@torch.inference_mode()
def run(source, reports, suites):
    c.require_cuda()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.29)
    masks = {}
    prompt = c.ROOT / "data/toy.txt"
    result = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),prompt=c.sha(prompt),
                  precision="FP32 weights, BF16 autocast",suites={})
    for suite in suites:
        records = c.read(reports/f"{suite}.json" if reports else source/suite/"results.json")["models"]
        groups = result["suites"][suite] = {}
        for name in NAMES:
            rows = groups[name] = []
            for run in records[name]["runs"]:
                seed = run["seed"]
                folder = source/suite/f"{name}-{seed}"
                if c.sha(folder/"model.safetensors") != run["checkpoint"] or c.sha(folder/"config.json") != run["config"]:
                    raise ValueError("Model or tokenizer changed")
                net,tok = load_checkpoint(folder,device="cuda")
                if name=="B":
                    from .compositional import resolve_base
                    base = resolve_base(None, tok.get_vocab_size())
                    if base not in masks:
                        masks[base] = torch.tensor(XTokenizer(base_name=base).complete, device="cuda")
                    net = Flat(net, masks[base])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    timing = measure(net,tok,prompt.read_text(encoding="utf-8")) if seed==42 and suite!="proxy-fixed" else None
                    tests = probes(net,tok)
                rows.append(dict(seed=seed,timing=timing,probes=tests,checkpoint=run["checkpoint"]))
                print(suite,name,seed, round(timing["median_step"],3) if timing else "-",flush=True)
                del net,tok
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=c.ROOT/"out/x-unicode")
    p.add_argument("--reports",type=Path, help="Optional directory of archived suite JSON files")
    p.add_argument("--output",type=Path)
    p.add_argument("--suites",nargs="+",default=["proxy","large","proxy-fixed"])
    args = p.parse_args()
    c.write(args.output or args.source/"runtime.json",run(args.source,args.reports,args.suites))

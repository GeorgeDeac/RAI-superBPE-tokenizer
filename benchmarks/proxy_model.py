"""Optional PyTorch implementation of the equal-byte training and scoring protocol."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import math
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import tokenizers
import torch
from torch.nn.functional import cross_entropy

from rai_superbpe import display_name, MODELS, SuperBPE, raw_batch, runtime

from . import common, model
from .common import read, report_name, sha, write
from .model import ModelConfig, RAILanguageModel


def batches(tok, samples, protocol, device):
    groups = {}
    for domain, rows in samples.items():
        group = groups[domain] = []
        for i in range(0, len(rows), protocol.batch_size):
            docs = rows[i:i + protocol.batch_size]
            ids = raw_batch(tok, docs)
            for seq, doc in zip(ids, docs, strict=True):
                if not seq or min(seq) < 128 or tok.decode(seq, False) != doc:
                    raise ValueError(f"{domain} contains a control ID or failed to round-trip")
            lengths = list(map(len, ids))
            width = 8 * math.ceil(max(lengths) / 8)
            if width > protocol.width:
                raise ValueError(f"{domain} exceeds the model context")
            # BOS predicts token 1. Score every content token, excluding EOS and padding.
            x = np.full((len(ids), width), 2, dtype=np.int64)
            y = np.full_like(x, -100)
            x[:, 0] = 0
            for j, seq in enumerate(ids):
                x[j, 1:len(seq)] = seq[:-1]
                y[j, :len(seq)] = seq
            group.append((torch.tensor(x, device=device), torch.tensor(y, device=device),
                          lengths, [len(doc.encode()) for doc in docs]))
    return groups


def precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def train(net, group, device, *, structured=False):
    opt = torch.optim.AdamW(net.parameters(), lr=.002, betas=(.9, .95), weight_decay=.1, fused=device == "cuda")
    curve = []
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    for step, (x, y, lengths, _) in enumerate(group, 1):
        lr = .002 * min(step / 20, 1., .1 + .9 * (len(group) - step) / 64)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with precision(device):
            if structured:
                # X returns one joint negative log likelihood per position.
                loss = net(x, y).sum() / sum(lengths)
            else:
                logits = net(x)
                loss = cross_entropy(logits.flatten(0, 1), y.flatten())
                del logits
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step == 1 or step % 16 == 0:
            curve.append(dict(step=step, lr=lr, ce=loss.item()))
            if not math.isfinite(curve[-1]["ce"]):
                raise ValueError(f"Nonfinite loss at step {step}")
        del loss
    if device == "cuda":
        torch.cuda.synchronize()
    return curve, perf_counter() - start


def pooled(rows):
    n = sum(r["nbytes"] for r in rows)
    return dict(bpb=sum(r["bits"] for r in rows) / n, nbytes=n)


@torch.inference_mode()
def evaluate(net, groups, device, *, structured=False):
    out = {}
    for domain, group in groups.items():
        if domain == "train":
            continue
        scores = []
        for x, y, lengths, nbytes in group:
            with precision(device):
                if structured:
                    losses = net(x, y)
                else:
                    logits = net(x)
                    losses = cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
                    del logits
            bits = (losses.double().sum(dim=1) / math.log(2)).tolist()
            scores.extend(dict(bits=b, nbytes=n, tokens=l) for b, n, l in zip(bits, nbytes, lengths, strict=True))
            del losses
        out[domain] = dict(**pooled(scores), rows=scores)
    keys = [k for k in out if not k.endswith("_plain")]
    pool = "public_web" if "web" in keys else "public"
    for label, suffix in ((pool, ""), ("plain", "_plain")):
        out[label] = pooled([r for k in keys for r in out[k + suffix]["rows"]])
    return out


@torch.inference_mode()
def probes(net, tok, examples, device):
    """Unconstrained greedy continuations. Compare the first digit string."""
    rng = random.Random(801)
    cases = {}
    for label in ("copy", "addition"):
        items = []
        for _ in range(examples):
            a, b = rng.randrange(10, 100), rng.randrange(10, 100)
            if label == "copy":
                items.append((f"Cod: 3141. Copie: 3141\nCod: {a}{b}. Copie:", f"{a}{b}"))
            else:
                items.append((f"12 + 30 = 42\n{a} + {b} =", str(a + b)))
        prompts = raw_batch(tok, [prompt for prompt, _ in items])
        seqs = [[0] + row for row in prompts]
        for _ in range(6):
            width = max(map(len, seqs))
            batch = torch.tensor([v + [2] * (width - len(v)) for v in seqs], device=device)
            with precision(device):
                logits = net(batch)
                next_ids = logits[range(len(seqs)), [len(v) - 1 for v in seqs]].argmax(1).tolist()
                del logits
            for seq, idx in zip(seqs, next_ids, strict=True):
                seq.append(idx)
        preds = []
        for seq, context, (_, answer) in zip(seqs, prompts, items, strict=True):
            raw = tok.decode(seq[1 + len(context):], False)
            match = re.match(r"\s*([0-9]+)", raw)
            preds.append(dict(expected=answer, guess=match.group(1) if match else "", completion=raw))
        cases[label] = dict(
            rows=preds, exact=sum(r["guess"] == r["expected"] for r in preds),
            correct_digits=sum(sum(a == b for a, b in zip(r["guess"], r["expected"])) for r in preds),
            digits=sum(len(r["expected"]) for r in preds),
        )
    return cases


def run(out, name, tok, seed, compose, samples, meta, protocol, device, smoke):
    config = (ModelConfig(seq_len=protocol.width, n_layer=1, n_embd=32, n_head=2, n_kv_head=1, ffn_hidden=96)
              if smoke else ModelConfig())
    if tok.get_vocab_size() != config.vocab_size:
        raise ValueError("Proxy requires a 96000-token vocabulary")
    tag = f"{report_name(name)}-{seed}" + ("-composed" if compose else "")
    run_label = f"{display_name(name)} · {'composed' if compose else 'random'} embeddings · seed {seed}"
    target = out / "proxy" / tag
    target.mkdir(exist_ok=True, parents=True)
    save = target / "model.safetensors"
    result = target / "summary.json"
    sources = [Path(m.__file__) for m in (runtime, model, common)] + [Path(__file__), Path(__file__).with_name("proxy.py")]
    if getattr(tok, "backend", None) == "cython":
        from rai_superbpe._native import _merge

        sources.append(Path(_merge.__file__))
    params = dict(
        name=name, seed=seed, composed=compose, inputs=meta, smoke=smoke, device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        torch=torch.__version__, tokenizers=tokenizers.__version__, backend=getattr(tok, "backend", "BPE"),
        config=asdict(config), protocol=asdict(protocol), code_sha256={p.name: sha(p) for p in sources},
        fit=tok.manifest if isinstance(tok, SuperBPE) else sha(MODELS / name / "tokenizer.json"),
    )
    if result.exists() and save.exists():
        cached = read(result)
        if cached["params"] != params or cached["sha256"] != sha(save):
            raise ValueError(f"Checkpoint or settings changed for {tag}. Choose a new --out directory")
        print(run_label, "verified", flush=True)
        return cached
    print(run_label, "preparing", flush=True)
    groups = batches(tok, samples, protocol, device)
    torch.manual_seed(seed)
    net = RAILanguageModel(config).to(device)
    if compose:
        tok.initialize_embeddings(net.tok_emb.weight)
    curve, elapsed = train(net, groups["train"], device)
    save_file({k: t for k, t in net.state_dict().items() if k != "lm_head.weight"}, str(save))
    del net
    state = load_file(str(save))
    state["lm_head.weight"] = state["tok_emb.weight"]
    net = RAILanguageModel(config).to(device)
    net.load_state_dict(state, strict=True)
    del state
    net.eval()
    metrics = evaluate(net, groups, device)
    extra = probes(net, tok, protocol.examples, device)
    summary = dict(
        params=params, train_s=elapsed, parameters=net.param_count(), sha256=sha(save),
        tokens=sum(sum(b[2]) for b in groups["train"]), padded_positions=sum(b[0].numel() for b in groups["train"]),
        file=result.relative_to(out).as_posix(), loss_curve=curve, metrics=metrics, probes=extra,
    )
    write(result, summary)
    pool = "public_web" if "web" in samples else "public"
    print(run_label, round(elapsed, 2), "s", pool, metrics[pool]["bpb"], "BPB", flush=True)
    return summary

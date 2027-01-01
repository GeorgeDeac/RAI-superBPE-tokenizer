"""Train fresh Rai-150M decoders on the pinned equal-byte proxy windows."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import tokenizers
import torch
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM

from rai_superbpe import DEFAULT, MODELS, load, load_path
from rai_superbpe.names import RELEASE
from benchmarks import g4, proxy, proxy_model
from benchmarks.common import EXPERIMENT, ROOT, domains, read, require_cuda, sha, texts
from benchmarks.parallel import save
from benchmarks.rai_context import CHECKSUMS, REVISION

CAPACITY = 96512
ARMS = ("rai", "unicode", "balanced")
SEEDS = (42, 73)
PEAK = 4e-4
WARMUP = 16
DECAY = 64


def fingerprint(model):
    """Hash each distinct parameter once. No temporary checkpoints."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def fresh(config, seed, active):
    if not 128 < active <= config.vocab_size:
        raise ValueError("Invalid active vocabulary")
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config)
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("Rai requires tied embeddings")
    if model.dtype != torch.float32:
        raise ValueError("Expected FP32 master parameters")

    def mask_tail(module, inputs, output):
        # Also applies to G4 decoding, where unused IDs must never be sampled.
        output[..., active:] = -torch.inf

    if active < config.vocab_size:
        model.lm_head.register_forward_hook(mask_tail)
    return model


def rate(step, total):
    return PEAK * min(step / WARMUP, 1., .05 + .95 * (total - step) / DECAY)


def train(model, batches):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK, betas=(.9, .95), weight_decay=.1, fused=True)
    curve = []
    torch.cuda.synchronize()
    start = perf_counter()
    for step, (x, y, lengths, sizes) in enumerate(batches, 1):
        lr = optimizer.param_groups[0]["lr"] = rate(step, len(batches))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        curve.append(dict(step=step, lr=lr, ce=loss.item(), tokens=sum(lengths),
                          nbytes=sum(sizes), positions=x.numel()))
        if step == 1 or step % 32 == 0:
            print(step, round(curve[-1]["ce"], 4), round(perf_counter() - start, 2), "s", flush=True)
        del loss, logits
    torch.cuda.synchronize()
    return curve, perf_counter() - start


def tokenizer(arm, candidate):
    if arm == "balanced":
        tok = load_path(candidate, normalization="literal")
        folder = candidate
    else:
        name = RELEASE if arm == "rai" else DEFAULT
        tok = load(name, normalization="literal")
        folder = MODELS / name
    digest = sha(folder / ("tokenizer.json" if arm == "rai" else "manifest.json"))
    if arm == "rai" and digest != CHECKSUMS["tokenizer.json"]:
        raise ValueError("Expected the released RAI BPE")
    if tok.get_vocab_size() != (96000 if arm == "rai" else CAPACITY):
        raise ValueError("Unexpected tokenizer size")
    return tok, digest


def run(config_path, seed, arm, tok, groups, prompts, meta):
    config = Qwen3Config.from_json_file(str(config_path))
    config.vocab_size = CAPACITY
    config._attn_implementation = "sdpa"
    model = fresh(config, seed, tok.get_vocab_size())
    initial = fingerprint(model)
    model.cuda()
    torch.cuda.reset_peak_memory_stats()
    curve, seconds = train(model, groups["train"])
    peak = torch.cuda.max_memory_allocated()
    model.eval()
    metrics = proxy_model.evaluate(lambda x: model(input_ids=x, use_cache=False).logits, groups, "cuda")
    print(arm, seed, metrics["public_web"]["bpb"], "BPB. Evaluating G4", flush=True)
    trained = fingerprint(model)
    with torch.inference_mode():
        answers = g4.generate(model.bfloat16(), tok, prompts)
    print(arm, seed, sum(r["correct"] for r in answers), "/", len(answers), "G4 accepted", flush=True)
    return dict(arm=arm, seed=seed, protocol=meta, initial_sha256=initial, trained_sha256=trained,
                parameters=sum(p.numel() for p in model.parameters()), active_rows=tok.get_vocab_size(),
                train_seconds=seconds, peak_train_bytes=peak, curve=curve, metrics=metrics, answers=answers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Pinned Rai-150M config.json only")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--extra-domains", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "out/upgrade/scratch")
    parser.add_argument("--candidate", type=Path, default=ROOT / "out/upgrade/refit/balanced")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args(argv)
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    torch.set_num_threads(4)
    require_cuda()
    if sha(args.config) != CHECKSUMS["config.json"]:
        parser.error("Expected pinned Rai-150M configuration")
    protocol = proxy.Protocol()
    samples, inputs = proxy.sample_inputs(domains(args.extra_domains, proxy=True), texts(args.train), protocol)
    if inputs != read(EXPERIMENT / "proxy.json")["inputs"]:
        parser.error("Training or held-out windows differ from the historical proxy")
    prompts = list(g4.questions())
    meta = dict(inputs=inputs, windows=asdict(protocol), revision=REVISION, config_sha256=sha(args.config),
                capacity=CAPACITY, optimizer="AdamW fused", peak_lr=PEAK, warmup=WARMUP, decay=DECAY,
                betas=[.9, .95], weight_decay=.1, clip=1., precision="FP32 master, BF16 autocast, BF16 G4",
                g4_sha256=sha(g4.QUESTIONS), g4_limit=g4.LIMIT,
                prompts_sha256=hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
                sources={p.name: sha(p) for p in (Path(__file__), Path(proxy.__file__),
                                                   Path(proxy_model.__file__), Path(g4.__file__))},
                torch=str(torch.__version__), transformers=transformers.__version__,
                tokenizers=tokenizers.__version__, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    for arm in args.arms:
        tok, digest = tokenizer(arm, args.candidate)
        groups = proxy_model.batches(tok, samples, protocol, "cuda")
        for seed in SEEDS:
            path = args.out / f"{arm}-{seed}.json.gz"
            if path.exists():
                parser.error(f"Refusing to overwrite {path}")
            print(arm, seed, "initializing from scratch", flush=True)
            result = run(args.config, seed, arm, tok, groups, prompts, meta)
            result.update(tokenizer_sha256=digest, backend=getattr(tok, "backend", "BPE"))
            save(path, result)


if __name__ == "__main__":
    main()

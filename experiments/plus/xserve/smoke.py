"""Live greedy X checks against PyTorch. Use a trained checkpoint or a controlled fixture."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmarks.common import sha, write
from ..xmodel import ModelConfig, XModel, XTokenizer, load_checkpoint, save_checkpoint
from .runner import open_engine


def fixture(directory, parallel):
    """Make all three nonzero decisions robust to FP16 and kernel rounding."""
    torch.manual_seed(73)
    tok = XTokenizer()
    cfg = ModelConfig(vocab_size=len(tok.pieces), seq_len=128, n_layer=1,
                      n_embd=128, n_head=2, n_kv_head=1, ffn_hidden=384)
    net = XModel(cfg, tok, parallel=parallel)
    with torch.no_grad():
        biases = (net.parallel_head.bias.split(tok.sizes) if parallel
                  else [head.bias for head in net.heads])
        for bias, value in zip(biases, (1, 2, 1), strict=True):
            bias[value] = 100
        base = tok.lexicon["copil"]
        net.tok_emb.weight[base].mul_(25)
        net.tok_emb.weight[0].copy_(net.tok_emb.weight[base])
    save_checkpoint(directory, net)


def check(engine, checkpoint, controlled, memory_fraction, *, normalization="romanian"):
    net, tok = load_checkpoint(checkpoint, normalization=normalization)
    prompts = (["Hello, copil", "", "Hello, copil"] if controlled else
               ["Cărților! În România", "", "🍃 s\u0326 Ş i", "Hello, copil", "Acest lucru este",
                "Capitala României este", "Cărților! În România"])
    steps = 8
    rows = []
    for prompt in prompts:
        positions = tok.encode(prompt)
        ref = net.generate(positions, steps)[len(positions):]
        if controlled and not all(all(p[1:]) for p in ref):
            raise RuntimeError("The fixture failed to exercise all modifiers")
        rows.append(dict(prompt=prompt, encoded=positions, reference=ref))
    report = dict(
        engine=engine, controlled=controlled, parallel=net.parallel, tokenizer=tok.mode, base_name=tok.base_name,
        normalization=tok.normalization,
        versions={k: version(k) for k in (engine, "torch", "tokenizers", "transformers")},
        weights_sha256=sha(checkpoint / "model.safetensors"), config_sha256=sha(checkpoint / "config.json"),
        steps=steps, memory_fraction=memory_fraction, requests=rows,
    )
    del net
    with open_engine(engine, checkpoint, memory_fraction=memory_fraction, normalization=normalization) as session:
        for row in rows:
            output, fragments = [], []
            for p in session.generate(row["prompt"], steps):
                output.append(p)
                fragments.append(session.tok.decode([p]))
            expected = [list(p) for p in row["encoded"]]
            if session.table[1:1 + len(expected)].tolist() != expected:
                raise RuntimeError("Engine and PyTorch encoded different prompt positions")
            text = tok.decode(output)
            if "".join(fragments) != text:
                raise RuntimeError("Stream did not round-trip")
            row.update(positions=output, fragments=fragments, text=text, matches=output == row["reference"])
    report["matches"] = sum(row["matches"] for row in rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("vllm", "sglang"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--fixture", choices=("serial", "parallel"))
    parser.add_argument("--memory-fraction", type=float, default=.18)
    parser.add_argument("--normalization", choices=("romanian", "literal"), default="romanian")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="xserve-smoke-") as directory:
        checkpoint = args.checkpoint or Path(directory)
        if args.fixture:
            fixture(checkpoint, args.fixture == "parallel")
        report = check(args.engine, checkpoint, bool(args.fixture), args.memory_fraction,
                       normalization=args.normalization)
    if args.out:
        write(args.out, report)
    print(json.dumps(report, ensure_ascii=False))
    if report["matches"] != len(report["requests"]):
        raise SystemExit("Engine and PyTorch continuations differ")


if __name__ == "__main__":
    main()

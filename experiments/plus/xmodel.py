"""Structured SuperBPE+ decoder with serial or fused, base-conditioned heads."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_model, save_model

from benchmarks import common as c
from benchmarks.model import ModelConfig, RAILanguageModel
from rai_superbpe import load
from .compositional import CompositionalLM, resolve_base
from .xcodec import XTokenizer


class XModel(CompositionalLM):
    def __init__(self, cfg, tok, parallel=True):
        if cfg.vocab_size != len(tok.pieces):
            raise ValueError("The decoder needs the complete SuperBPE B vocabulary")
        # Match the B control's RNG sequence for the shared decoder, and the
        # original X model's RNG sequence for serial heads of the same size.
        RAILanguageModel.__init__(self, cfg)
        self.base_name = resolve_base(tok.base_name, cfg.vocab_size)
        self.register_buffer("allowed", torch.tensor(tok.allowed), persistent=False)
        self.register_buffer("complete", torch.tensor(tok.complete), persistent=False)
        self.parallel = parallel
        self.sizes = tuple(tok.sizes)
        self.spec = tok.spec
        self.features, self.heads = nn.ModuleList(), nn.ModuleList()
        for size in self.sizes:
            emb = nn.Embedding(size, cfg.n_embd, padding_idx=0)
            nn.init.normal_(emb.weight[1:], std=.02)
            self.features.append(emb)
            self.heads.append(nn.Linear(cfg.n_embd, size))
        if parallel:
            # Initialize from identical per-head weights. The only ablation is
            # whether the ending and shape can influence subsequent logits.
            self.parallel_head = nn.Linear(cfg.n_embd, sum(self.sizes))
            with torch.no_grad():
                for field in ("weight", "bias"):
                    getattr(self.parallel_head, field).copy_(torch.cat([getattr(h,field) for h in self.heads]))
            self.heads = nn.ModuleList()

    def modifiers(self, h, base, targets=None):
        if not self.parallel:
            yield from super().modifiers(h, base, targets)
            return
        prefix = self.tok_emb(base)
        logits = self.parallel_head(h + F.layer_norm(prefix, (self.cfg.n_embd,)))
        allowed = self.allowed[base]
        for i, block in enumerate(logits.split(self.sizes, dim=-1)):
            # split() returns views. Never mutate a view needed for autograd.
            valid = allowed[..., i, None]
            scores = torch.cat((block[..., :1], block[..., 1:].masked_fill(~valid, -torch.inf)), dim=-1)
            yield scores, scores.argmax(-1) if targets is None else targets[..., i].clamp_min(0)

    def next_position(self, h):
        """One greedy content step, including all modifier decisions."""
        base = self.lm_head(h).masked_fill(~self.complete, -torch.inf).argmax(-1)
        return torch.stack([base, *(v for _, v in self.modifiers(h, base))], dim=-1)


def save_checkpoint(directory, net, *, compact=False):
    """Persist the tokenizer policy and tied weights. Compact mode stores FP16."""
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    base_name = resolve_base(getattr(net, "base_name", None), net.cfg.vocab_size)
    spec = dict(model=asdict(net.cfg), base_name=base_name, tokenizer=getattr(net, "spec", None),
                parallel=getattr(net, "parallel", False), dtype="float16" if compact else "float32")
    tmp = dest / "model.tmp"
    if compact:
        from safetensors.torch import save_file
        save_file({k: p.detach().half().cpu().contiguous() for k, p in net.named_parameters()}, tmp)
    else:
        save_model(net, str(tmp))
    tmp.replace(dest/"model.safetensors")
    c.write(dest/"config.json", spec)


def load_checkpoint(directory, device="cpu", *, normalization="romanian"):
    directory = Path(directory)
    spec = c.read(directory/"config.json")
    cfg = ModelConfig(**spec["model"])
    base_name = resolve_base(spec.get("base_name"), cfg.vocab_size)
    if spec["tokenizer"] is None:
        tok = load(base_name, backend="portable", normalization=normalization)
        resolve_base(base_name, tok.get_vocab_size())
        net = RAILanguageModel(cfg)
    else:
        tok = XTokenizer(spec["tokenizer"], base_name=base_name, normalization=normalization)
        net = XModel(cfg, tok, spec["parallel"])
    load_model(net, str(directory/"model.safetensors"))
    return net.to(device).eval(), tok

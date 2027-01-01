"""Paired full-parameter Rai continuation on the hash-verified proxy split."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import tokenizers
import torch
import torch.nn.functional as F
import transformers
from tokenizers import AddedToken, Tokenizer
from transformers import AutoModelForCausalLM

from rai_superbpe.domain import load_domain
from rai_superbpe.runtime import _byte_map

if __package__:
    from .domain_prepare import HASHES, ROOT, TERMS
else:
    from domain_prepare import HASHES, ROOT, TERMS

GENERAL = ("books", "forums", "legal", "news", "wiki")
CAPACITY = 96519


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_split(path):
    for name, expected in HASHES.items():
        if digest(path / name) != expected:
            raise ValueError(f"Unverified proxy split: {name}")
    train, test = ([json.loads(line) for line in (path / name).read_bytes().splitlines()]
                   for name in ("train.jsonl", "eval.jsonl"))
    extra = json.loads((ROOT / "data/domain/holdout.json").read_bytes())
    for domain, texts in extra.items():
        test.extend({"domain": domain, "text": text} for text in texts)
    if {r["text"] for r in train} & {r["text"] for r in test}:
        raise ValueError("Train/eval overlap")
    return train, test


def original(path):
    base = Tokenizer.from_file(str(path / "tokenizer.json"))
    base.normalizer = None  # Data already prepared. Require literal byte equality.
    base.encode_special_tokens = True
    expanded = Tokenizer.from_str(base.to_str())
    expanded.encode_special_tokens = True
    if expanded.add_tokens([AddedToken(w, single_word=True, normalized=False) for w in TERMS]) != 7:
        raise ValueError("Expected seven new rows")
    if any(expanded.encode(w).ids != [96000 + i] for i, w in enumerate(TERMS)):
        raise ValueError("Wrong new IDs")
    return base, expanded


def transfer_map(source, target):
    """Map all new IDs by exact byte spelling, including incomplete UTF-8 fragments."""
    byte = _byte_map()
    old = {bytes(map(byte.__getitem__, t)): i for t, i in source.get_vocab().items() if i >= 128}
    old.update({source.id_to_token(i).encode(): i for i in range(128)})
    if any(old[target._pieces[i]] != i for i in range(128)):
        raise ValueError("Different control layout")
    mapping = []
    counts = dict(copied=0, retokenized=0, byte_fallback=0)
    inverse = {i: piece for piece, i in old.items()}
    for i in range(target.get_vocab_size()):
        raw = target._pieces[i]
        if raw in old:
            ids = [old[raw]]
            counts["copied"] += 1
        else:
            try:
                ids = source.encode(raw.decode("utf-8"), add_special_tokens=False).ids
                counts["retokenized"] += 1
            except UnicodeDecodeError:
                ids = [old[bytes([b])] for b in raw]
                counts["byte_fallback"] += 1
        if b"".join(inverse[j] for j in ids) != raw:
            raise ValueError(f"Unrepresentable B Unicode ID {i}")
        mapping.append(ids)
    counts["mapping_sha256"] = hashlib.sha256(json.dumps(mapping).encode()).hexdigest()
    return mapping, counts


@torch.no_grad()
def transfer(weights, mapping):
    # Gather from a frozen copy so remapping an early row cannot corrupt a later one.
    source = weights[:96000].clone()
    for width in sorted(set(map(len, mapping))):
        indexes = [i for i, ids in enumerate(mapping) if len(ids) == width]
        for start in range(0, len(indexes), 2048):
            batch = indexes[start:start + 2048]
            old = torch.tensor([mapping[i] for i in batch], device=weights.device)
            weights[batch] = source[old].mean(1)


def pack(tok, rows, width):
    x = torch.zeros((len(rows), width), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, item in enumerate(tok.encode_batch([r["text"] for r in rows], add_special_tokens=False)):
        ids = item.ids
        if not 0 < len(ids) <= width or tok.decode(ids) != rows[i]["text"] or min(ids) < 128:
            raise ValueError(f"Unusable row {i}, length {len(ids)}")
        x[i, :len(ids)] = torch.tensor([0, *ids[:-1]])
        y[i, :len(ids)] = torch.tensor(ids)
    return x.cuda(), y.cuda()


def losses(model, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x, use_cache=False).logits
        # All arms run the same dense matrix multiplies. Exclude inactive IDs from softmax.
        if logits.size(-1) > model.active_rows:
            logits[..., model.active_rows:] = -torch.inf
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)


@torch.inference_mode()
def evaluate(model, packed, test, batch):
    model.eval()
    x, y = packed
    nll = torch.cat([losses(model, a, b).sum(1) for a, b in zip(x.split(batch), y.split(batch))]).tolist()
    counts = (y >= 0).sum(1).tolist()
    metrics = {}
    for domain in (*GENERAL, "general", "technical", "new_context", "other_technical"):
        groups = GENERAL if domain == "general" else (domain,)
        ix = [i for i, r in enumerate(test) if r["domain"] in groups]
        size = sum(len(test[i]["text"].encode()) for i in ix)
        nats = sum(nll[i] for i in ix)
        metrics[domain] = dict(rows=len(ix), bytes=size, tokens=sum(counts[i] for i in ix),
                               nll_nats=nats, bpb=nats / (math.log(2) * size))
    return metrics


def schedule(seed, steps, batch, train):
    rng = random.Random(seed)
    groups = [rng.sample(range(len(train)), batch) for _ in range(steps)]
    size = sum(len(train[i]["text"].encode()) for ix in groups for i in ix)
    return groups, size


def run(args):
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    train, test = read_split(args.data)
    base, extended = original(args.model)
    domain = load_domain()
    unicode = domain.base
    unicode.encode_special_tokens = True
    mapping, counts = transfer_map(base, unicode)
    pairs = [("rai", base), ("plus7", extended), ("unicode", unicode), ("domain", domain)]
    data = {k: (pack(t, train, args.context), pack(t, test, args.context)) for k, t in pairs}
    pieces = [base.encode(w, add_special_tokens=False).ids for w in TERMS]
    report = dict(torch=torch.__version__, transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                  device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  hashes={**HASHES, "holdout.json": digest(ROOT / "data/domain/holdout.json"),
                          **{k: digest(args.model / k) for k in ("model.safetensors", "tokenizer.json", "config.json")}},
                  config=dict(steps=args.steps, batch=args.batch, context=args.context, lr=args.lr,
                              seeds=args.seeds, dtype="bf16 autocast / fp32 master", optimizer="AdamW fused",
                              loss="sum nll / padded positions", weight_decay=0.01, clip_norm=1.0),
                  composition=dict(zip(TERMS, pieces)), transfer=counts, capacity=CAPACITY,
                  domain_composition=dict(zip(TERMS, domain.components)), runs=[])
    for seed in args.seeds:
        groups, size = schedule(seed, args.steps, args.batch, train)
        indexes = torch.tensor(groups, device="cuda")
        for arm, tok in pairs:
            start = time.monotonic()
            torch.manual_seed(seed)
            model = AutoModelForCausalLM.from_pretrained(
                args.model, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False
            ).cuda()
            (x, y), heldout = data[arm]
            if model.config.vocab_size != 96000 or model.config.bos_token_id != 0:
                raise ValueError("Unexpected checkpoint")
            model.active_rows = 96000
            if seed == args.seeds[0] and arm == "rai":
                report["untouched"] = evaluate(model, heldout, test, args.batch)
            model.resize_token_embeddings(CAPACITY, mean_resizing=False)
            model.active_rows = tok.get_vocab_size()
            weight = model.get_input_embeddings().weight
            if weight is not model.get_output_embeddings().weight:
                raise ValueError("Expected tied vocabulary")
            with torch.no_grad():
                if arm in ("unicode", "domain"):
                    transfer(weight, mapping)
                    domain.initialize_embeddings(weight)
                else:
                    for j, ids in enumerate(pieces):
                        weight[96000 + j].copy_(weight[ids].mean(0))
            before = evaluate(model, heldout, test, args.batch)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
            steps = []
            for step, ix in enumerate(indexes, 1):
                opt.zero_grad(set_to_none=True)
                loss = losses(model, x[ix], y[ix]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                steps.append(loss.detach())
                if step % 40 == 0:
                    print(seed, arm, step, round(loss.item(), 5), round(time.monotonic()-start, 1), flush=True)
            after = evaluate(model, heldout, test, args.batch)
            result = dict(seed=seed, arm=arm, active_rows=model.active_rows,
                          parameters=sum(p.numel() for p in model.parameters()),
                          train_bytes=size, train_tokens=(y[indexes] >= 0).sum().item(),
                          padded_positions=indexes.numel() * args.context, train_rows=indexes.numel(),
                          order_sha256=hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
                          train_bpb=torch.stack(steps).double().sum().item() * args.batch * args.context
                          / (math.log(2) * size), before=before, after=after,
                          elapsed_seconds=round(time.monotonic() - start, 2))
            print(seed, arm, {k: v["bpb"] for k, v in after.items()}, flush=True)
            if args.save and arm != "plus7":
                model.resize_token_embeddings(model.active_rows, mean_resizing=False)
                model.to(device="cpu", dtype=torch.bfloat16)
                model.save_pretrained(args.save / f"{arm}-{seed}")
            report["runs"].append(result)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            del weight, model, opt, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("../upstream/rai-150m-base"))
    parser.add_argument("--data", type=Path, default=Path("out/domain/proxy"))
    parser.add_argument("--output", type=Path, default=Path("reports/domain/rai150m.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[12, 42])
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--save", type=Path, help="Optional directory for unpadded BF16 scratch checkpoints")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    run(parser.parse_args())

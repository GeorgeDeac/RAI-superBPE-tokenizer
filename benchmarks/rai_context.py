"""Paired continuation experiment with the unmodified Rai-150M-Base model and its own BPE."""

import argparse
import hashlib
import math
from pathlib import Path

from rai_superbpe import MODELS, load, raw_batch
from rai_superbpe.names import RELEASE

from .common import ROOT, read, sha, write
from .public import DOMAINS, corpus

REVISION = "9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a"
CHECKSUMS = {
    "model.safetensors": "c945b45443bcb005807c3696cd3a5eb93f6bf4ecaa54282ad9cee8dfd35dde7e",
    "config.json": "37c6352de9a953c356489ca520b4bbd946952a2eec2b4b0269fe234164587404",
    "tokenizer.json": "ff8c655d120cee11d2414599a857ce5b5d1ec8c0736a1dadccde7e72114d7d1a",
}
WIDTHS = (256, 1024, 2048, 3968)
TARGET = 64
PER_DOMAIN = 24
BATCH = 4


def windows():
    """Choose one target per document by hash, independent of the model's predictions."""
    docs, meta = corpus()
    saved = read(ROOT / "reports/public.json")
    if meta != saved["corpus"] or sha(MODELS / RELEASE / "tokenizer.json") != CHECKSUMS["tokenizer.json"]:
        raise ValueError("Unexpected evaluation data or vocabulary")
    tok = load(RELEASE)
    samples = []
    for domain in DOMAINS:
        lengths = saved["models"][RELEASE]["domains"][domain]["counts"]
        candidates = sorted(
            (hashlib.sha256(text.encode()).hexdigest(), i)
            for i, text in enumerate(docs[domain])
            if lengths[i] >= max(WIDTHS) + TARGET
        )
        accepted = 0
        for digest, i in candidates:
            ids = raw_batch(tok, [docs[domain][i]])[0]
            if len(ids) != lengths[i] or min(ids) < 128 or tok.decode(ids, False) != docs[domain][i]:
                raise ValueError("Document or encoding changed")
            # Use a common endpoint. Skip the rare cuts inside a multi-byte code point.
            stop = max(WIDTHS) + int(digest[:16], 16) % (len(ids) - max(WIDTHS) - TARGET + 1)
            truth = ids[stop : stop + TARGET]
            if any("\ufffd" in tok.decode(ids[stop - w : stop], False) for w in WIDTHS):
                continue
            target = tok.decode(truth, False)
            if "\ufffd" in target:
                continue
            samples.append(
                (
                    {"domain": domain, "index": i, "sha256": digest, "stop": stop, "nbytes": len(target.encode())},
                    ids[stop - max(WIDTHS) : stop],
                    truth,
                )
            )
            accepted += 1
            if accepted == PER_DOMAIN:
                break
        if accepted != PER_DOMAIN:
            raise ValueError(f"Too few long documents in {domain}")
    return samples


def completion_metrics(pred, truth, eos):
    """Stop at EOS and count repeated and matching token 4-grams with multiplicity."""
    from collections import Counter

    def grams(ids):
        return Counter(tuple(ids[i : i + 4]) for i in range(len(ids) - 3))

    ended = eos in pred
    if ended:
        pred = pred[: pred.index(eos)]
    a, b = grams(pred), grams(truth)
    return {
        "generated": len(pred),
        "eos": ended,
        "exact": pred == truth,
        "grams": a.total(),
        "repeated": a.total() - len(a),
        "overlap": (a & b).total(),
    }


def evaluate(checkpoint, device):
    import torch
    import transformers
    from transformers import GenerationConfig, Qwen3ForCausalLM

    for filename, digest in CHECKSUMS.items():
        if sha(checkpoint / filename) != digest:
            raise ValueError(f"Expected Rai-150M-Base at {REVISION}, changed {filename}")
    samples = windows()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = (
        Qwen3ForCausalLM.from_pretrained(
            checkpoint, use_safetensors=True, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        )
        .eval()
        .to(device)
    )
    if max(WIDTHS) + TARGET > model.config.max_position_embeddings:
        raise ValueError("Context limit exceeded")
    eos = model.config.eos_token_id
    config = GenerationConfig(
        max_new_tokens=TARGET, do_sample=False, num_beams=1, use_cache=True, eos_token_id=eos, pad_token_id=eos
    )
    results = {
        "revision": REVISION,
        "files": CHECKSUMS,
        "widths": list(WIDTHS),
        "target": TARGET,
        "batch": BATCH,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "documents": [dict(**meta, runs={}) for meta, _, _ in samples],
    }
    with torch.inference_mode():
        for width in WIDTHS:
            for start in range(0, len(samples), BATCH):
                batch = samples[start : start + BATCH]
                prompts = torch.tensor([prompt[-width:] for _, prompt, _ in batch], device=device)
                gold = torch.tensor([truth for _, _, truth in batch], device=device)
                # The last prompt token predicts target 0. No BOS, EOS or padding enters the score.
                x = torch.cat((prompts, gold[:, :-1]), dim=1)
                logits = model(x, use_cache=False, logits_to_keep=TARGET).logits.float()
                loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), gold, reduction="none")
                bits = (loss.double().sum(1) / math.log(2)).tolist()
                correct = (logits.argmax(-1) == gold).sum(1).tolist()
                del logits, loss
                generated = model.generate(
                    prompts, attention_mask=torch.ones_like(prompts), generation_config=config
                )[:, width:].tolist()
                for j, (_, _, truth) in enumerate(batch):
                    results["documents"][start + j]["runs"][str(width)] = dict(
                        bits=bits[j], correct=correct[j], **completion_metrics(generated[j], truth, eos)
                    )
            print(f"{width} tokens, {len(samples)} predictions and continuations", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "out/rai-context.json")
    args = parser.parse_args()
    write(args.output, evaluate(args.checkpoint, args.device))

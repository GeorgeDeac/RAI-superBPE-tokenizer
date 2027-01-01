"""G4 grammatical preference, short answers and controlled retrieval on Rai-150M."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
import re
from urllib.request import urlopen

from rai_superbpe import DEFAULT, load, normalize, raw_batch
from rai_superbpe.names import RELEASE
from .common import ROOT, read, sha, write
from .g2 import PLAIN
from .parallel import save
from .rai_context import CHECKSUMS, REVISION

PILOT = "38b1b219a0c71af22c77c3246b84fad24f87e3ef"
REFERENCE = "ccf947de46cdfbc50d872d25f0799f29a307ede6"
G4 = "https://raw.githubusercontent.com/Romanian-AI-Initiative/evaluation/"
FILES = {
    "pairs.jsonl": (PILOT + "/minimal_pairs/pairs.jsonl",
                    "1ac9f579274f56227d91d1febb1d49fbae8ff9af7b638e742b00707302ea6a4a"),
    "config.json": (REFERENCE + "/diacritics/results/pilot10/config.json",
                    "edf620c7ad46eb9f5b81e99aeeef189419441cb2c992116dbc9fe53a8cf2b408"),
    "scores.jsonl": (REFERENCE + "/diacritics/results/pilot10/scores.jsonl",
                     "e9629ea50c92a7350c5b066ace223130d953c0e0a95f49f1d7dfcd3c33f741c9"),
}
QUESTION_HASH = "d945eb1c43aba1546bcde8a557f3de2492928dfc08aec82cee4979c3741512d0"
QUESTIONS = ROOT / "out/romanian-pairs/pairs.jsonl"
REPORT = ROOT / "reports/g4"
SCRATCH = ROOT / "out/g4"
ARMS = ("rai", "unicode", "domain")
SEEDS = (12, 42)
RUNS = ("released", *(f"{arm}-{seed}" for seed in SEEDS for arm in ARMS))
PREFIX = ("Întrebare: Anca a luat un caiet. Ce a luat Anca?\nRăspuns: caiet\n"
          "Întrebare: Meciul s-a încheiat ieri. A fost azi?\nRăspuns: nu\n"
          "Întrebare: La ghișeu sunt 31 de oameni. Câți sunt?\nRăspuns: 31\n"
          "Întrebare: Lidia vine din Sibiu. De unde vine?\nRăspuns: Sibiu\n")
LIMIT = 16
WIDTHS = (128, 512, 1024, 2048, 3968)
N_KEYS = 16


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines() if row.strip()]


def inputs(folder, download=False):
    for name, (source, digest) in FILES.items():
        path = folder / name
        if not path.exists() and download:
            data = urlopen(G4 + source, timeout=60).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"G4 upstream bytes changed for {name}")
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or different {name}. Use --download in a new input directory.")
    return lines(folder / "pairs.jsonl")


def form(pair, condition):
    """Exclude unresolved pairs, retain unchanged examples only as stability controls."""
    if condition not in ("original", "stripped") or pair["correct"] not in ("a", "b"):
        raise ValueError("Invalid pair or condition")
    a, b = [normalize(pair[k]) for k in ("a", "b")]
    stripped = (a.translate(PLAIN), b.translate(PLAIN))
    unchanged = stripped == (a, b)
    if condition == "stripped":
        a, b = stripped
    status = pair["review"][condition]
    if a == b:
        status = "collision"
    elif not (a and b):
        status = "invalid"
    return (a, b) if pair["correct"] == "a" else (b, a), unchanged, status


def margin(correct, incorrect):
    def score(row):
        if row["bytes_utf8"] <= 0 or row["tokens"] <= 0 or not math.isfinite(row["logp_sum"]):
            raise ValueError("Bad likelihood record")
        return row["logp_sum"], row["logp_sum"] / row["bytes_utf8"]

    def winner(delta):
        return "correct" if delta > 0 else "incorrect" if delta < 0 else "tie"

    a, b = score(correct), score(incorrect)
    raw, per_byte = a[0] - b[0], a[1] - b[1]
    return dict(delta_tokens=correct["tokens"] - incorrect["tokens"],
                delta_bytes=correct["bytes_utf8"] - incorrect["bytes_utf8"],
                margin=raw, margin_per_byte=per_byte,
                preference_sum=winner(raw), preference_per_byte=winner(per_byte))


def replay_reference(folder, pairs):
    """Check all published token-level traces independently, without model inference."""
    runs, records = read(folder / "config.json"), lines(folder / "scores.jsonl")
    lookup = {p["id"]: p for p in pairs}
    seen, audit = set(), {}
    for row in records:
        run, key, side = row["run"], row["pair_id"], row["condition"]
        if (run, key, side) in seen or runs[run]["input_sha256"] != FILES["pairs.jsonl"][1]:
            raise ValueError("Duplicate or incompatible G4 result")
        seen.add((run, key, side))
        texts, _, status = form(lookup[key], side)
        if status != "valid":
            raise ValueError("Score without a reviewed input")
        for text, which in zip(texts, ("correct", "incorrect")):
            item = row[which]
            if (len(text.encode()) != item["bytes_utf8"] or item["tokens"] != len(item["logp"])
                    or not math.isclose(math.fsum(item["logp"]), item["logp_sum"], abs_tol=1e-7)):
                raise ValueError(f"Invalid score for {key}")
        result = margin(row["correct"], row["incorrect"])
        if any(abs(result[k] - row[k]) > 1e-7 for k in ("margin", "margin_per_byte")):
            raise ValueError(f"Margin mismatch for {key}")
        scores = audit.setdefault(run, {}).setdefault(side, {})
        scores[key] = [result["preference_sum"], result["preference_per_byte"]]
    if len(seen) != 82 or set(audit) != set(runs):
        raise ValueError("Incomplete G4 archive")
    for model in ("qwen", "neurograf"):
        if audit["cpu-bf16-" + model] != audit["t4-bf16-" + model]:
            raise ValueError("CPU and T4 verdicts differ")
    return audit


def numeric(value):
    """One Romanian number, with a consistent optional thousands separator."""
    value = value.replace("\u00a0", " ").replace("\u202f", " ").replace("−", "-")
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}([. ])[0-9]{3}(?:\1[0-9]{3})*)(?:,[0-9]+)?", value):
        return None
    return Decimal(value.replace(".", "").replace(" ", "").replace(",", "."))


def grade(raw, expected, locale="", case_sensitive=False):
    line = normalize(raw.partition("\n")[0].strip())
    ref = normalize(expected.strip())
    if not ref:
        raise ValueError("A scorable prompt needs a reference")
    answer = line.removesuffix(".").strip()
    if locale == "ro-RO":
        target = numeric(ref)
        if target is None:
            raise ValueError("Malformed numeric reference")
        ok = numeric(answer) == target
    elif locale:
        raise ValueError(f"Unknown locale {locale}")
    else:
        ok = answer == ref if case_sensitive else answer.casefold() == ref.casefold()
    return dict(answer=line, strict=line == ref, correct=ok or line == ref)


def questions():
    if not QUESTIONS.is_file() or sha(QUESTIONS) != QUESTION_HASH:
        raise ValueError("Rebuild the pinned prompts with python -m benchmarks.romanian_pairs build --download")
    rows = lines(QUESTIONS)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate QA id")
    for r in rows:
        if r["relation"] in ("collision", "ambiguous"):
            if r["expected"] or r["variant_expected"]:
                raise ValueError("Ambiguous prompt has an answer key")
            continue
        if (r["relation"] not in ("contrast", "equivalent") or
                (r["expected"] == r["variant_expected"]) != (r["relation"] == "equivalent")):
            raise ValueError("Inconsistent answer keys")
        for key, field in (("standard", "expected"), ("variant", "variant_expected")):
            yield dict(pair_id=r["id"], side=key, expected=r[field], family=r["family"],
                       group="pr4" if r["origin"] == "pr4" else r["relation"],
                       phenomenon=r["phenomenon"], locale=r["locale"],
                       text=PREFIX + "Întrebare: " + r[key] + "\nRăspuns:")


def retrieval():
    """Grow a list of unrelated entries after one key. All models see identical strings."""
    rng = random.Random(127)
    ref = load(RELEASE)
    for i in range(N_KEYS):
        keys = rng.sample(range(100, 550), 440)
        values = rng.sample(range(550, 1000), 440)
        records = [f"Dosar {k} · camera {v}.\n" for k, v in zip(keys, values)]
        ask = f"În ce cameră se află dosarul {keys[0]}?\nRăspuns:"
        sizes = [len(seq) for seq in raw_batch(ref, records)]
        for width in WIDTHS:
            n, size = 0, len(raw_batch(ref, [ask])[0]) + 1
            while n < len(records) and size + sizes[n] <= width:
                size += sizes[n]
                n += 1
            if not 1 <= n < len(records):
                raise ValueError("Context generator could not fill requested budget")
            yield dict(pair_id=f"key-{i:02}", side=str(width), expected=str(values[0]),
                       group="retrieval", family="directory", locale="ro-RO", items=n,
                       text="".join(records[:n]) + ask)


def encode(tok, texts):
    rows = (tok.raw_batch(texts) if hasattr(tok, "raw_batch") else raw_batch(tok, texts))
    for ids, text in zip(rows, texts, strict=True):
        if not ids or min(ids) < 128 or tok.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Text was lost or a control ID entered the payload")
    return rows


def grammar(model, tok, pairs):
    import torch

    records = []
    for pair in pairs:
        for condition in ("original", "stripped"):
            texts, unchanged, status = form(pair, condition)
            row = dict(pair_id=pair["id"], family=pair["family"], condition=condition,
                       unchanged_without_diacritics=unchanged, status=status,
                       correct_column=pair["correct"])
            records.append(row)
            if status != "valid":
                continue
            for key, text, ids in zip(("correct", "incorrect"), texts, encode(tok, texts), strict=True):
                # BOS is a separate control. Predict all text tokens including the first.
                x = torch.tensor([[0] + ids[:-1]], device=model.device)
                logits = model(x, use_cache=False).logits[0].float()
                token_logp = -torch.nn.functional.cross_entropy(
                    logits, torch.tensor(ids, device=model.device), reduction="none")
                values = token_logp.tolist()
                row[key] = dict(tokens=len(ids), bytes_utf8=len(text.encode()),
                                logp_sum=math.fsum(values), logp=values)
            row.update(margin(row["correct"], row["incorrect"]))
    return records


def generate(model, tok, cases):
    import torch
    from transformers import GenerationConfig

    texts = [normalize(q["text"]) for q in cases]
    rows = encode(tok, texts)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    results = [None] * len(order)
    cfg = GenerationConfig(max_new_tokens=LIMIT, do_sample=False, use_cache=True, num_beams=1,
                           bos_token_id=0, eos_token_id=1, pad_token_id=2,
                           suppress_tokens=[0, *range(2, 128)])
    pos = 0
    while pos < len(order):
        # Left pad prompts and always gather from the final content position.
        group = order[pos:pos + (4 if len(rows[order[pos]]) > 300 else 32)]
        pos += len(group)
        width = 1 + max(len(rows[i]) for i in group)
        if width + LIMIT > model.config.max_position_embeddings:
            raise ValueError("Prompt plus completion would exceed the context limit")
        batch = torch.tensor([[2] * (width - 1 - len(rows[i])) + [0] + rows[i] for i in group],
                             device=model.device)
        output = model.generate(input_ids=batch, attention_mask=batch.ne(2).long(),
                                generation_config=cfg, logits_to_keep=1)[:, width:].tolist()
        for i, ids in zip(group, output, strict=True):
            c = cases[i]
            eos = 1 in ids
            if eos:
                ids = ids[:ids.index(1)]
            raw = tok.decode(ids, skip_special_tokens=False)
            result = grade(raw, c["expected"], c["locale"], c["family"] == "mix-case")
            results[i] = dict(pair_id=c["pair_id"], group=c["group"], side=c["side"],
                              items=c.get("items"), expected=c["expected"], raw=raw, eos=eos,
                              input_tokens=len(rows[i]) + 1, prompt_bytes=len(texts[i].encode()),
                              output_tokens=len(ids) + int(eos), **result)
    return results


def evaluate(name, checkpoint, pairs, prompts, device):
    import torch
    import transformers
    from transformers import Qwen3ForCausalLM
    from rai_superbpe.domain import load_domain

    arm = name.split("-")[0]
    if name == "released" and any(sha(checkpoint / p) != d for p, d in CHECKSUMS.items()):
        raise ValueError(f"Expected untouched Rai-150M revision {REVISION}")
    tok = (load_domain() if arm == "domain"
           else load(DEFAULT if arm == "unicode" else RELEASE, normalization="literal"))
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen3ForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, use_kernels=False,
        dtype=dtype, attn_implementation="sdpa").eval().to(device)
    if (model.config.vocab_size != tok.get_vocab_size() or model.config.bos_token_id != 0
            or model.config.eos_token_id != 1):
        raise ValueError("Wrong embedding table or controls")
    with torch.inference_mode():
        scores = grammar(model, tok, pairs)
        answers = generate(model, tok, prompts)
    return dict(name=name, source_revision=REVISION, weights=sha(checkpoint / "model.safetensors"),
                config=sha(checkpoint / "config.json"), rows=tok.get_vocab_size(), torch=str(torch.__version__),
                transformers=transformers.__version__, dtype=str(dtype),
                device=torch.cuda.get_device_name() if device == "cuda" else device,
                grammar=scores, answers=answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=SCRATCH / "inputs")
    parser.add_argument("--download", action="store_true", help="Download the three pinned public G4 files")
    parser.add_argument("--model", type=Path, default=ROOT / "out/rai-150m-base")
    parser.add_argument("--adapted", type=Path, default=ROOT / "out/domain")
    parser.add_argument("--output", type=Path, default=SCRATCH)
    parser.add_argument("--runs", choices=RUNS, nargs="+", default=RUNS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    pairs = inputs(args.inputs, args.download)
    audit = replay_reference(args.inputs, pairs)
    print("Validated the 82 archived G4 scoring traces.")
    if args.audit_only:
        return
    prompts = [*questions(), *retrieval()]
    meta = dict(upstream={k: v[1] for k, v in FILES.items()}, reference_audit=audit,
                questions_sha256=sha(QUESTIONS), max_new_tokens=LIMIT,
                prompt_sha256=hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest())
    write(args.output / "inputs.json", meta)
    for name in args.runs:
        print(f"Running {name} on {len(pairs)} reviewed pairs and {len(prompts)} prompts", flush=True)
        path = args.model if name == "released" else args.adapted / name
        results = evaluate(name, path, pairs, prompts, args.device)
        results.update(prompt_sha256=meta["prompt_sha256"])
        save(args.output / (name + ".json.gz"), results)
        print(name, sum(r["correct"] for r in results["answers"]), "answers accepted", flush=True)


if __name__ == "__main__":
    main()

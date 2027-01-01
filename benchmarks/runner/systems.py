"""Checkpoint-level CPU, Transformers, equal-byte LM and CUDA measurements."""

from __future__ import annotations

import hashlib
import math
import os
import random
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from rai_superbpe import SuperBPE, display_name, raw_batch
from rai_superbpe.names import REGIONAL, RELEASE, UNICODE

from .. import common, cuda
from .. import runtime as timing
from .store import checkpoint, checkpoint_files, digest

_SEEDS = (42, 73)
_PAIRED_LM = common.report_name(RELEASE)
# The selection study's "regional" arm has 97,024 IDs. The packaged fit is "append".
_SELECTION = {REGIONAL: "append", UNICODE: "superBPE-unicode"}


def _released_run(root, seed):
    return root / f"reports/experiment/proxy/{_PAIRED_LM}-{seed}/summary.json"


def _selection(root):
    """Match the two published checkpoints to the full runs in the selection study."""
    inputs = common.read(root / "reports/default/runner-inputs.json")
    if {key: common.sha(root / f"data/public/{key}.jsonl") for key in common.PUBLIC} != inputs["public_sha256"]:
        return inputs, {}
    models = common.read(root / "reports/selection/counts.json")["models"]
    references = {}
    for model, arm in _SELECTION.items():
        path = root / "src/rai_superbpe/models" / model
        manifest = common.read(path / "manifest.json")
        row = models[arm]
        if checkpoint(path) != inputs["checkpoints"][model] or any(
            row[k] != manifest[k] for k in ("vocab", "rules_sha256")
        ):
            raise ValueError(f"Selection checkpoint mismatch for {model}")
        references[display_name(model)] = row["extended"]
    return inputs, references


def _web(path):
    return path if path.is_file() else path / "web.jsonl"


def dependencies(suite, root, inputs) -> list[Path]:
    """Files actually used by the protocols. The runner fingerprints the candidate separately."""
    src = root / "src/rai_superbpe"
    bench = root / "benchmarks"
    files = [bench / "runner/systems.py", bench / "common.py"]
    files.extend(
        src / f
        for f in (
            "__init__.py",
            "names.py",
            "runtime.py",
            "stream.py",
            "text.py",
            "external.json",
            "checksums.json",
        )
    )
    native = find_spec("rai_superbpe._native._merge")
    if native and native.origin:
        files.append(Path(native.origin))
    files.extend(root / f"data/public/{key}.jsonl" for key in common.PUBLIC)
    files.extend((root / "reports/default/runner-inputs.json", root / "reports/selection/counts.json"))
    for model in _SELECTION:
        files.extend(checkpoint_files(src / "models" / model))
    if suite in ("runtime", "gpu", "integration"):
        files.append(bench / "runtime.py")
    files.append(bench / "cuda.py")
    if suite == "runtime":
        files.extend(
            (
                bench / "throughput.py",
                bench / "public.py",
                root / "data/controls/checksums.json",
                root / "reports/public.json",
                root / "reports/throughput.json",
            )
        )
    elif suite == "integration":
        files.extend(
            src / f
            for f in (
                "tokenization_rai.py",
                "tokenization_rai_fast.py",
                "registration.py",
                "export_hf.py",
                "rai_chat.py",
                "chat_template.jinja",
            )
        )
        files.extend((root / "LICENSE", root / "NOTICE", bench / "serve_loader.py"))
    elif suite == "quality":
        files.extend(bench / f for f in ("proxy.py", "proxy_model.py", "model.py"))
        files.extend(
            (
                src / "train_bpe.py",
                root / "reports/experiment/proxy.json",
                root / "reports/coverage/proxy.json",
            )
        )
        files.extend(_released_run(root, seed) for seed in _SEEDS)
        if "train" in inputs:
            files.append(inputs["train"])
        if "heldout" in inputs:
            files.append(_web(inputs["heldout"]))
    elif suite == "gpu":
        if "cuda" in inputs:
            files.append(inputs["cuda"])
    else:
        raise ValueError(f"Unknown systems suite {suite}")
    return files


def _cpu_metrics(row):
    return {
        "CPU encode MB/s": row["encode_MBps"],
        "CPU decode MB/s": row["decode_MBps"],
        "CPU round-trip failures": row["roundtrip_failures"],
    }


def runtime(ctx):
    """Match the public throughput leaderboard and verify each timed SuperBPE append."""
    # The standalone timing CLI sets a process-wide worker default on import.
    # Preserve the runner's worker setting and cache signature.
    workers = os.environ.get("RAYON_NUM_THREADS")
    try:
        from .. import throughput
    finally:
        if workers is None:
            os.environ.pop("RAYON_NUM_THREADS", None)

    corpus, meta = throughput.corpus()
    samples = timing.samples_by_domain(corpus, 1024 if ctx.smoke else 100_000)
    docs = [text for group in samples.values() for text in group]
    counts = {key: len(rows) for key, rows in samples.items()}
    nbytes = sum(len(text.encode()) for text in docs)
    repeats = 1 if ctx.smoke else 5
    row = throughput.measure(ctx.tok, docs, nbytes, repeats)
    metrics = _cpu_metrics(row)
    errors = ["CPU decoding changed normalized text"] if row["roundtrip_failures"] else []
    details = {
        "documents": counts,
        "source_bytes": nbytes,
        "repeats": repeats,
        "cpu": row,
        "workers": workers,
    }
    notes, references = [], {}
    if not ctx.smoke:
        archive = common.read(ctx.root / "reports/throughput.json")
        if (
            counts == archive["documents"]
            and nbytes == archive["source_bytes"]
            and repeats == archive["repeats"]
            and meta == common.read(ctx.root / "reports/public.json")["corpus"]
        ):
            references = {display_name(k): _cpu_metrics(v) for k, v in archive["models"].items()}
            notes.append(
                "Archived CPU rates use the same documents. Hardware, worker count and backend affect speed."
            )
        else:
            notes.append("Public samples differ from the CPU archive. Reference timings omitted.")
    if isinstance(ctx.tok, SuperBPE):
        pool = [doc for key in common.PUBLIC for doc in corpus[key] if len(doc) >= 4176]
        random.Random(232).shuffle(pool)
        prompts = [doc[:4176] for doc in pool[: 2 if ctx.smoke else 512]]
        if not prompts:
            raise ValueError("No public documents with 4,176 characters for streaming")
        stream = timing.time_stream(ctx.tok, prompts, repeats)
        stream["samples_sha256"] = hashlib.sha256("\0".join(prompts).encode()).hexdigest()
        details["streaming"] = stream
        metrics["Streaming speedup (×)"] = stream["speedup"]
        metrics["Streaming prefix reuse (%)"] = 100 * stream["reused"] / stream["previous"]
        if not ctx.smoke:
            inputs, rows = _selection(ctx.root)
            if stream["samples_sha256"] == inputs["streaming_samples_sha256"]:
                for label, saved in rows.items():
                    # The 90-document CPU leaderboard and the streaming trials have different samples.
                    references.setdefault(label, {}).update(
                        {k: v for k, v in saved["runtime"].items() if k.startswith("Streaming ")}
                    )
        notes.append("Prefix and appended IDs matched full encoding for every timed prompt.")
    else:
        notes.append("The incremental streaming API applies only to SuperBPE.")
    return {
        "metrics": metrics,
        "lower": ["CPU round-trip failures"],
        "references": references,
        "details": details,
        "notes": notes,
        "errors": errors,
    }


def _literal_offsets(tok, batch):
    if isinstance(tok, SuperBPE):
        return tok.encode_batch(batch, literal=True)
    previous = tok.encode_special_tokens
    try:
        tok.encode_special_tokens = True
        return tok.encode_batch(batch, add_special_tokens=False)
    finally:
        tok.encode_special_tokens = previous


def _parity(tok, loaded, docs, *, offsets):
    """Compare ordered IDs, decoded text and native fast encodings without retaining text."""
    ids_bad = text_bad = spans_bad = tokens = 0
    for start in range(0, len(docs), 32):
        batch = docs[start : start + 32]
        expected = raw_batch(tok, batch)
        tokens += sum(map(len, expected))
        encoded = loaded(
            batch, add_special_tokens=False, return_attention_mask=False, return_offsets_mapping=offsets
        )
        rows = encoded.input_ids
        ids_bad += sum(a != b for a, b in zip(rows, expected, strict=True))
        decoded = loaded.batch_decode(rows, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        text_bad += sum(a != b for a, b in zip(decoded, batch, strict=True))
        if offsets:
            native = _literal_offsets(tok, batch)
            for ids, spans, enc, ref in zip(
                rows, encoded.offset_mapping, encoded.encodings, native, strict=True
            ):
                spans_bad += enc.ids != ids or enc.offsets != spans or spans != ref.offsets
    return {
        "documents": len(docs),
        "tokens": tokens,
        "id_failures": ids_bad,
        "decode_failures": text_bad,
        "alignment_failures": spans_bad if offsets else None,
        "tokenizer_class": type(loaded).__name__,
    }


def integration(ctx):
    """Export a new local snapshot and resolve it through the real Transformers loader."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast, __version__

    from rai_superbpe import register_transformers
    from rai_superbpe.export_hf import export_tokenizer

    from ..serve_loader import load_engine_tokenizer

    corpus = common.domains()
    if ctx.smoke:
        corpus = timing.samples_by_domain(corpus, 1024)
    docs = [doc for group in corpus.values() for doc in group]
    docs.append("Și-a scris <|end_of_text|> și <think> în 2026. 🦊")
    superbpe = isinstance(ctx.tok, SuperBPE)
    results, notes = {}, []
    with TemporaryDirectory(dir=ctx.work) as temp:
        export = Path(temp) / "tokenizer"
        if superbpe:
            export_tokenizer(
                export,
                source=ctx.path,
                fast=True,
                normalization=ctx.tok.normalization,
                repair_boundaries=ctx.tok.repair_boundaries,
                aligned=any(i != j for i, j in enumerate(ctx.tok.perm)),
            )
            register_transformers()
        else:
            adapter = PreTrainedTokenizerFast(
                tokenizer_object=ctx.tok, split_special_tokens=True, clean_up_tokenization_spaces=False
            )
            adapter.save_pretrained(export)
        loaded = AutoTokenizer.from_pretrained(export, local_files_only=True, trust_remote_code=False)
        if not loaded.is_fast or loaded.get_vocab() != ctx.tok.get_vocab():
            raise ValueError("Transformers reload changed the tokenizer backend or vocabulary")
        if superbpe and loaded.engine.repair_boundaries != ctx.tok.repair_boundaries:
            raise ValueError("Transformers reload changed the boundary repair setting")
        results["Transformers"] = _parity(ctx.tok, loaded, docs, offsets=True)
        if superbpe:
            for engine in ("vllm", "sglang"):
                if find_spec(engine) is None:
                    notes.append(f"{engine} is unavailable. Its loader was skipped.")
                    continue
                loaded = load_engine_tokenizer(engine, export)
                results[engine] = _parity(ctx.tok, loaded, docs, offsets=False)
    metrics, errors = {}, []
    for engine, row in results.items():
        for key, label in (("id", "ID"), ("decode", "decode"), ("alignment", "alignment")):
            count = row[f"{key}_failures"]
            if count is not None:
                metrics[f"{engine} {label} parity (%)"] = 100 * (len(docs) - count) / len(docs)
                if count:
                    errors.append(f"{engine} {label} mismatch on {count} documents")
    references = {}
    if not ctx.smoke:
        inputs, rows = _selection(ctx.root)
        if inputs["integration"] == {"documents": len(docs), "transformers": __version__}:
            references = {label: row["integration"] for label, row in rows.items()}
        else:
            notes.append("Transformers version or sample differs from the archive. Reference parity omitted.")
    return {
        "metrics": metrics,
        "lower": [],
        "references": references,
        "notes": notes,
        "errors": errors,
        "details": {"transformers": __version__, "vocab": ctx.tok.get_vocab_size(), "engines": results},
    }


def _require_cuda():
    try:
        return common.require_cuda()
    except ValueError as exc:
        raise ImportError(str(exc)) from exc


def _quality_metrics(runs):
    result = {
        "Proxy bits/byte": mean(r["bpb"] for r in runs),
        "Proxy plain bits/byte": mean(r["plain"] for r in runs),
    }
    for task in ("copy", "addition"):
        counts = [r["probes"][task] for r in runs]
        result[f"Proxy {task} digits correct (%)"] = (
            100 * sum(c["correct_digits"] for c in counts) / sum(c["digits"] for c in counts)
        )
    return result


def _windows(scores, domains):
    return [(r["bits"], r["nbytes"]) for key in domains for r in scores[key]["rows"]]


def _proxy_references(root, meta, domains, windows):
    """Compare only identical windows. Prefer the original runs for overlapping archive keys."""
    from ..proxy import Protocol, paired_delta

    references, paired = {}, None
    for folder in ("experiment", "coverage"):
        archive = common.read(root / "reports" / folder / "proxy.json")
        if archive["inputs"] != meta:
            continue
        for key, row in archive["models"].items():
            if not key.endswith("-composed") and tuple(r["seed"] for r in row["runs"]) == _SEEDS:
                references.setdefault(display_name(key), _quality_metrics(row["runs"]))
        if folder == "experiment":
            baseline = []
            for seed in _SEEDS:
                saved = common.read(_released_run(root, seed))
                if saved["params"]["inputs"] != meta or saved["params"]["seed"] != seed:
                    raise ValueError("Archived proxy seed or window hashes differ")
                baseline.append(_windows(saved["metrics"], domains))
            paired = dict(reference=display_name(_PAIRED_LM), **paired_delta(windows, baseline))
    # The selection archive has aggregate losses only. Paired windows still come from released BPE.
    inputs, rows = _selection(root)
    if asdict(Protocol()) == inputs["proxy_protocol"]:
        for label, row in rows.items():
            if row["proxy_inputs"] == digest(meta) and tuple(run["seed"] for run in row["proxy"]) == _SEEDS:
                references.setdefault(label, row["proxy_metrics"])
    return references, paired


def fit_proxy(tok, samples, protocol, device, corpus, seeds, *, smoke=False, alternate=None, challenge=None):
    """Fit on supplied windows and retain paired scores, optionally re-encoding with frozen weights."""
    import torch

    from rai_superbpe.train_bpe import check_vocab

    from .. import proxy_model as lm

    # batches() uses the RAI control IDs for BOS and padding and forbids them in content.
    check_vocab(tok)
    groups = lm.batches(tok, samples, protocol, device)
    if alternate is not None:
        if alternate.get_vocab_size() != tok.get_vocab_size():
            raise ValueError("A frozen decoder needs the same ID space")
        other = lm.batches(alternate, {k: v for k, v in samples.items() if k != "train"}, protocol, device)
        if challenge:
            probe = {"affected": challenge,
                     "affected_plain": [s.translate(cuda.STRIP_DIACRITICS) for s in challenge]}
            before = lm.batches(tok, probe, protocol, device)
            after = lm.batches(alternate, probe, protocol, device)
    tiny = {"n_layer": 1, "n_embd": 32, "n_head": 2, "n_kv_head": 1, "ffn_hidden": 96}
    config = lm.ModelConfig(
        vocab_size=tok.get_vocab_size(), seq_len=protocol.width, **(tiny if smoke else {})
    )
    pool = "public_web" if "web" in corpus else "public"
    runs, windows = [], []
    for seed in seeds:
        # Initialize on the CPU exactly as in proxy_model.run, without altering the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            net = lm.RAILanguageModel(config).to(device)
        curve, seconds = lm.train(net, groups["train"], device)
        net.eval()
        scores = lm.evaluate(net, groups, device)
        probes = lm.probes(net, tok, protocol.examples, device)
        for item in probes.values():
            del item["rows"]
        if not all(math.isfinite(row["bpb"]) for row in scores.values()):
            raise ValueError("Nonfinite held-out proxy loss")
        windows.append(_windows(scores, corpus))
        runs.append(
            {
                "seed": seed,
                "parameters": net.param_count(),
                "train_s": seconds,
                "loss_curve": curve,
                "bpb": scores[pool]["bpb"],
                "plain": scores["plain"]["bpb"],
                "domains": {key: scores[key]["bpb"] for key in corpus},
                "probes": probes,
            }
        )
        if alternate is not None:
            swapped = lm.evaluate(net, other, device)
            runs[-1]["alternate_windows"] = _windows(swapped, corpus)
            if challenge:
                runs[-1]["affected"] = [
                    _windows(lm.evaluate(net, group, device), ("affected",)) for group in (before, after)
                ]
        del net

    details = {
        "config": asdict(config),
        "protocol": asdict(protocol),
        "pool": pool,
        "device": device,
        "torch": torch.__version__,
        "runs": runs,
        "tokens": sum(sum(b[2]) for b in groups["train"]),
        "padded_positions": sum(b[0].numel() for b in groups["train"]),
    }
    return details, windows


def quality(ctx):
    """Train the repository's tied decoder from scratch, keeping no model files or completions."""
    from .. import proxy

    if not ctx.smoke and ("train" not in ctx.inputs or not ctx.inputs["train"].is_file()):
        raise FileNotFoundError("Full proxy training needs an independent train JSONL file")
    if ctx.device == "cuda":
        _require_cuda()
    corpus = common.domains()
    if not ctx.smoke and "heldout" in ctx.inputs:
        corpus["web"] = list(common.texts(_web(ctx.inputs["heldout"])))
    protocol = proxy.SMOKE if ctx.smoke else proxy.Protocol()
    training = proxy.SMOKE_TEXTS if ctx.smoke else common.texts(ctx.inputs["train"])
    samples, meta = proxy.sample_inputs(corpus, training, protocol)
    seeds = _SEEDS[:1] if ctx.smoke else _SEEDS
    details, windows = fit_proxy(ctx.tok, samples, protocol, ctx.device, corpus, seeds, smoke=ctx.smoke)
    references, paired, notes = {}, None, []
    if ctx.smoke:
        notes.append(
            "One tiny optimizer step checks the pipeline. Smoke losses do not measure model quality."
        )
    else:
        references, paired = _proxy_references(ctx.root, meta, corpus, windows)
        if not references:
            notes.append("Training or evaluation windows differ from the archive. Reference losses omitted.")
        notes.append(
            "Random initialization with tied embeddings. Parameter count depends on vocabulary size."
        )
    details.update(inputs=meta, paired_delta=paired)
    return {
        "metrics": _quality_metrics(details["runs"]),
        "lower": ["Proxy bits/byte", "Proxy plain bits/byte"],
        "references": references,
        "details": details,
        "notes": notes,
    }


def gpu(ctx):
    """Time random-ID shapes or use explicit archived trials, then count the candidate's words."""
    vocab = ctx.tok.get_vocab_size()
    if vocab > cuda.PADDED_VOCAB or max(ctx.tok.get_vocab().values()) >= cuda.PADDED_VOCAB:
        raise ValueError(f"Candidate does not fit the CUDA protocol's {cuda.PADDED_VOCAB:,} padded rows")
    source = ctx.inputs.get("cuda")
    archived = source is not None
    if archived:
        notes = ["Token rates come from the supplied CUDA archive. No new GPU timings were taken."]
    else:
        if ctx.device != "cuda":
            raise FileNotFoundError("GPU measurements require device=cuda or an archived cuda.json")
        _require_cuda()
        timing.run_cuda(ctx.work, ctx.smoke)
        source = ctx.work / "cuda.json"
        notes = ["CUDA rates measure synthetic training and KV-cache decode with random IDs."]
    data = common.read(source)
    if ctx.smoke and not archived:
        # A tiny shape tests execution only. Never pass it off as an ADR 0005 projection.
        (trial,) = data["trials"]
        if trial["train"]["status"] != "ok":
            raise ValueError("CUDA smoke training failed")
        tiny = {k: v["decode_tok_per_sec"] for k, v in trial["decode"].items()}
        tiny["train"] = trial["train"]["train_tok_per_sec"]
        rates = {"smoke": tiny}
    else:
        rates = timing.token_rates(data)
    if any(not math.isfinite(v) or v <= 0 for shape in rates.values() for v in shape.values()):
        raise ValueError("CUDA token rates must be finite and positive")

    ratios = {"lab": round(timing.fertility(ctx.tok, list(cuda.RO_FERTILITY_CORPUS)), 4)}
    if not ctx.smoke:
        docs = [doc for group in common.domains().values() for doc in group]
        ratios["public"] = timing.fertility(ctx.tok, docs)
    if min(ratios.values()) <= 0:
        raise ValueError("Cannot project from an empty token count")
    details = {
        "archived": archived,
        "gpu": data["gpu"],
        "torch": data["torch"],
        "cuda_sha256": common.sha(source),
        "padded_vocab": data["padded_vocab"],
        "vocab": vocab,
        "trials": len(data["trials"]),
        "median_tokens_per_second": rates,
        "tokens_per_word": ratios,
    }
    if not archived:
        # The runner removes its work directory after each measurement.
        details["cuda"] = data
    metrics = {f"GPU {key} tokens/word": value for key, value in ratios.items()}
    lower = list(metrics)
    for shape, speeds in rates.items():
        for key in ("train", "c1", "c4", "c16"):
            label = f"{shape} {'train' if key == 'train' else 'decode ' + key}"
            metrics[f"{label} tokens/s"] = speeds[key]
            if shape != "smoke":
                for domain, ratio in ratios.items():
                    metrics[f"{label} projected {domain} words/s"] = speeds[key] / ratio
    if "smoke" in rates:
        notes.append("The tiny smoke shape has no full-scale throughput projection.")
    else:
        notes.append(
            "Projected words/s divide median tokens/s by candidate tokens per word, excluding tokenizer time."
        )
    references = {}
    if not ctx.smoke:
        _, rows = _selection(ctx.root)
        references = {
            label: row["gpu"] for label, row in rows.items()
            if row["cuda"]["cuda_sha256"] == details["cuda_sha256"]
        }
        if not references:
            notes.append("The trials differ from the selection archive. Reference projections omitted.")
    return {"metrics": metrics, "lower": lower, "references": references, "details": details, "notes": notes}

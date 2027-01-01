"""Cross-tokenizer cost of the same nested edits used in the Romanian sensitivity study."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from rai_superbpe import DEFAULT, normalize

from . import sensitivity_noise as study
from .common import ROOT, read
from .compare_common import (
    DEST,
    ROSTER,
    decode,
    encode,
    get_tokenizer,
    name,
    unknown_ids,
)
from .parallel import read_counts, save

COUNTS = "noise-counts.json.gz"
SCRATCH = ROOT / "out/leaderboards/noise"
N = study.N_DOMAINS * study.PER_DOMAIN
GRID = [("clean", 0), *((f, d) for f in study.FAMILIES for d in study.DOSES)]


def score(tok, texts, fragments, unknown):
    """Count partial tokens by occurrence. The cache belongs to one codec only."""
    rows = (
        tok.encode_ordinary_batch(texts, num_threads=2)
        if hasattr(tok, "encode_ordinary_batch")
        else encode(tok, texts)
    )
    if len(rows) != len(texts) or not rows or not all(rows):
        raise ValueError("Missing or empty token sequence")
    # ByteLevel, ByteFallback and tiktoken signal an incomplete scalar with U+FFFD
    # when decoding one ID. A literal replacement character would be ambiguous.
    if any("\ufffd" in text for text in texts):
        raise ValueError("Cannot classify a literal U+FFFD")
    for number in {i for ids in rows for i in ids}.difference(fragments):
        fragments[number] = number not in unknown and "\ufffd" in decode(tok, [number])
    partial = []
    changed = failures = unks = missing_space = 0
    for ids, text in zip(rows, texts, strict=True):
        recovered = decode(tok, ids)
        if recovered != text:
            changed += 1
            failures += normalize(recovered) != normalize(text)
            missing_space += text == " " + recovered
        if unknown:
            unks += sum(map(unknown.__contains__, ids))
        partial.append(sum(map(fragments.__getitem__, ids)))
    return {
        "tokens": list(map(len, rows)),
        "partial": partial,
        "changed": changed,
        "failures": failures,
        "missing_space": missing_space,
        "unk": unks,
    }


def measure(external_dir, inputs):
    docs, sources = study.sample()
    batches = list(study.conditions(docs))
    data = {
        "sources": sources,
        "conditions": [meta for meta, _ in batches],
        "models": {},
        "versions": {pkg: version(pkg) for pkg in ("tokenizers", "tiktoken")},
    }
    for index, key in enumerate(ROSTER, 1):
        tok = get_tokenizer(key, external_dir=external_dir, inputs=inputs)
        fragments, unknown = {}, unknown_ids(tok)
        rows = [score(tok, batch, fragments, unknown) for _, batch in batches]
        data["models"][key] = rows
        print(
            f"{index}/{len(ROSTER)} {name(key)}  clean {sum(rows[0]['tokens']):,}  "
            f"normalized failures {sum(r['failures'] for r in rows):,}  UNK {sum(r['unk'] for r in rows):,}",
            flush=True,
        )
        del tok
    return data


def validate(data):
    """Require the same inputs and the same paired counts as the sensitivity study."""
    reference = read(study.REPORT / "noise.json")
    inputs = [{k: v for k, v in row.items() if k != "models"} for row in reference["conditions"]]
    if (
        data["sources"] != reference["sources"]
        or data["conditions"] != inputs
        or [(r["family"], r["dose_pct"]) for r in inputs] != GRID
    ):
        raise ValueError("Inputs differ from the original noise study")
    if set(data["models"]) != set(ROSTER):
        raise ValueError("Unexpected noise roster")
    for key, rows in data["models"].items():
        for row, case in zip(rows, reference["conditions"], strict=True):
            counts = np.asarray([row["tokens"], row["partial"]])
            if (
                counts.shape != (2, N)
                or counts.dtype.kind != "i"
                or np.any(counts[0] <= 0)
                or np.any(counts[1] < 0)
                or np.any(counts[1] > counts[0])
                or not 0 <= row["missing_space"] <= row["failures"] <= row["changed"] <= N
                or not 0 <= row["unk"] <= sum(row["tokens"])
            ):
                raise ValueError(f"Invalid noise counts for {key}")
            if key in study.LABELS:
                old = case["models"][key]
                digest = hashlib.sha256(counts.T.astype("<u4").tobytes()).hexdigest()
                if (
                    digest != old["document_counts_sha256"]
                    or row["failures"]
                    or row["unk"]
                    or row["changed"] != old["normalized_docs"]
                ):
                    raise ValueError(f"Original document counts differ for {key}")


def areas(curves, doses=study.DOSES):
    """Trapezoid areas on [0, 1]. Each change curve starts at zero on clean text."""
    widths = np.diff([0, *doses])
    if not len(doses) or len(doses) != curves.shape[-1] or doses[-1] != 100 or min(widths) <= 0:
        raise ValueError("Expected strictly increasing doses ending at 100%")
    # Integrate integer counts before dividing to keep ties exact.
    return (curves @ (widths + np.r_[widths[1:], 0])) / 200


def growth(counts, weights, doses=study.DOSES):
    """Rows are conditions (clean first), columns are paired passages."""
    delta = counts[1:] - counts[0]
    clean = weights @ counts[0]
    larger = np.maximum(delta, 0)
    smaller = np.maximum(-delta, 0)

    def auc(changes):
        totals = weights @ changes.T
        curves = totals.reshape(len(weights), -1, len(doses))
        return 100 * areas(curves, doses) / clean[:, None]

    increase = auc(larger)
    decrease = auc(smaller)
    return {
        "net_pct": 100 * (weights @ delta.sum(0)) / (len(delta) * clean),
        "degradation_pct": increase.mean(axis=1),
        "reduction_pct": decrease.mean(axis=1),
        "family_pct": increase,
        "extra": int(larger.sum()),
        "saved": int(smaller.sum()),
    }


def summarize(data):
    validate(data)
    weights = study.weights().astype(float)
    models, series = {}, {}
    for key in ROSTER:
        rows = data["models"][key]
        counts = np.asarray([r["tokens"] for r in rows])
        result = growth(counts, weights)
        family = result.pop("family_pct")
        tokens = (weights @ counts.T).T
        partial = (weights @ np.asarray([r["partial"] for r in rows]).T).T
        rate = 100 * partial / tokens
        cases = []
        for i, row in enumerate(rows):
            cases.append(
                {
                    "tokens": int(tokens[i, 0]),
                    "partial": int(partial[i, 0]),
                    "fallback_pct": round(float(rate[i, 0]), 6),
                    "token_change_pct": study.interval(100 * (tokens[i] / tokens[0] - 1)),
                    "fallback_change_pp": study.interval(rate[i] - rate[0]),
                    "changed": row["changed"],
                    "failures": row["failures"],
                    "missing_space": row["missing_space"],
                    "unk": row["unk"],
                }
            )
        models[key] = {
            "label": name(key),
            "clean": cases[0]["tokens"],
            "edited": int(counts[1:].sum()),
            "extra": result.pop("extra"),
            "saved": result.pop("saved"),
            "family_degradation_pct": {
                f: study.interval(col) for f, col in zip(study.FAMILIES, family.T, strict=True)
            },
            "cases": cases,
        }
        series[key] = result
    for key, metrics in series.items():
        for metric, values in metrics.items():
            models[key][metric] = study.interval(values)
            models[key][metric + "_vs_default_pp"] = study.interval(values - series[DEFAULT][metric])
    # Descriptive paired contrasts of the two smallest point estimates. The
    # order is fixed for the bootstrap draws, not re-selected on each draw.
    leaders = {}
    for metric in ("net_pct", "degradation_pct"):
        first, second = sorted(series, key=lambda key: series[key][metric][0])[:2]
        leaders[metric] = {
            "first": first,
            "second": second,
            "gap_pp": study.interval(series[second][metric] - series[first][metric]),
        }
    return {
        "leaders": leaders,
        "per_domain": study.PER_DOMAIN,
        "width": study.WIDTH,
        "sample_seed": study.SAMPLE_SEED,
        "edit_seed": study.EDIT_SEED,
        "sources": data["sources"],
        "conditions": data["conditions"],
        "models": models,
        "versions": data["versions"],
        "draws": study.DRAWS,
        "resample_seed": study.RESAMPLE_SEED,
        "paired_reference": DEFAULT,
        "intervals": ["estimate", "p2.5", "p97.5"],
        "counts_sha256": hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def render(data):
    from .compare_noise_report import curves, figure, markdown

    summary = summarize(data)
    models = summary["models"]
    return {
        "noise.json": json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        "noise.md": markdown(summary),
        "noise.svg": figure(models),
        "noise-curves.svg": curves(models),
        "noise-fallback.svg": figure(models, fallback=True),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check tracked reports offline from the saved counts")
    mode.add_argument("--from-counts", type=Path, help="Render an existing noise-counts.json.gz")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "external")
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    parser.add_argument("--output", type=Path, default=SCRATCH)
    args = parser.parse_args(argv)
    if args.check:
        data = read_counts(DEST / COUNTS)
        for file, body in render(data).items():
            if (DEST / file).read_bytes() != body.encode():
                raise ValueError(f"{file} differs from the saved counts")
        print("Matched the sensitivity study and all noise leaderboards.")
        return
    data = read_counts(args.from_counts) if args.from_counts else measure(args.external_dir, args.inputs)
    artifacts = render(data)
    save(args.output / COUNTS, data)
    for file, body in artifacts.items():
        (args.output / file).write_bytes(body.encode())
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

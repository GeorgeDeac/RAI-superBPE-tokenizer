"""Descriptive ranks and paired uncertainty for the full tokenizer panel."""

from statistics import median

import numpy as np

from rai_superbpe import DEFAULT

from .common import ROOT, read
from .compare_features import GROUPS
from .romanian_pairs_data import SIDES
from .romanian_pairs_stats import family_matrix, interval, resample
from .sensitivity_stats import pareto


def rank(table, metric, highest=False):
    """Standard competition ranks. Break display ties by model ID only."""
    ordered = sorted(sorted(table), key=lambda k: table[k][metric], reverse=highest)
    ranks = {}
    seen = {}
    for i, key in enumerate(ordered, 1):
        ranks[key] = seen.setdefault(table[key][metric], i)
    return ranks


def paired(a, b):
    """Rows are intact pairs. The relative denominator is the original token count."""
    d = b - a
    return {
        "before": int(a.sum()),
        "after": int(b.sum()),
        "both": int(a.sum() + b.sum()),
        "net": float(d.mean()),
        "absolute": float(abs(d).mean()),
        "relative": float(100 * abs(d).sum() / a.sum()),
        "growth": float(100 * d.sum() / a.sum()),
        "p95": int(np.quantile(abs(d), 0.95, method="inverted_cdf")),
    }


def rewrites(models, rows, exclude_cedilla=False):
    idx = [i for i, r in enumerate(rows) if not exclude_cedilla or r["phenomenon"] != "cedilla"]
    family, topics = family_matrix(rows, idx)
    weights = resample(topics)
    keys = sorted(models)
    a, b = [np.array([models[k][side]["counts"] for k in keys]).T[idx] for side in SIDES]
    total = weights @ (family @ (a + b))
    absolute = weights @ (family @ abs(a - b))
    relative = 100 * absolute / (weights @ (family @ a))
    absolute = absolute / (weights @ family.sum(axis=1, keepdims=True))
    default = keys.index(DEFAULT)
    base = abs(a[:, default] - b[:, default]).mean()
    result = {}
    for i, key in enumerate(keys):
        row = paired(a[:, i], b[:, i])
        for item, draws in (("absolute", absolute), ("relative", relative)):
            row[f"{item}_ci"] = interval(row[item], draws[:, i])[1:]
        row["default_diff_ci"] = interval(row["absolute"] - base, absolute[:, i] - absolute[:, default])
        for field in ("changed", "loss", "unk"):
            row[field] = sum(len(set(idx).intersection(models[key][s][field])) for s in SIDES)
        result[key] = row
    # Lossy counts remain visible but cannot establish a compression frontier.
    valid = [i for i, k in enumerate(keys) if not result[k]["loss"] and not result[k]["unk"]]
    costs = np.stack((total[:, valid], absolute[:, valid]), axis=-1)
    front = pareto([[result[keys[i]]["both"], result[keys[i]]["absolute"]] for i in valid])
    frequency = sum(pareto(block).sum(axis=0) for block in np.array_split(costs, 50)) / len(weights)
    for i, edge, freq in zip(valid, front, frequency, strict=True):
        result[keys[i]].update(front=bool(edge), frequency=float(freq))
    return result


def short_probes(models):
    prompts, digits, technical = {}, {}, {}
    for key, row in models.items():
        left, right = (row[k] for k in ("rai108", "rai108_plain"))
        prompts[key] = paired(np.array(left["counts"]), np.array(right["counts"]))
        prompts[key]["changed"] = len(left["changed"]) + len(right["changed"])
        counts = row["triples"]["counts"]
        digits[key] = {"single": counts.count(1), "tokens": sum(counts), "longest": max(counts)}
        technical[key] = {k: sum(row[k]["counts"]) for k in GROUPS}
        technical[key]["total"] = sum(technical[key].values())
        for group in ("rai108", "rai108_plain", *GROUPS, "triples"):
            if row[group]["changed"] or row[group]["unk"]:
                raise ValueError(f"{key} lost content on {group}")
    return prompts, digits, technical


def throughput():
    timing = read(ROOT / "reports/throughput.json")
    public = read(ROOT / "reports/public.json")["models"]
    if set(timing["models"]) != set(public):
        raise ValueError("Missing CPU timings")
    for key, row in timing["models"].items():
        domains = public[key]["domains"]
        if row["tokens"] != sum(sum(domains[k]["counts"][:n]) for k, n in timing["documents"].items()):
            raise ValueError(f"{key} timed on different inputs")
        for task in ("encode", "decode"):
            times = row["nanoseconds"][task]
            if (
                len(times) != timing["repeats"]
                or min(times) <= 0
                or timing["source_bytes"] * 1000 / median(times) != row[task + "_MBps"]
            ):
                raise ValueError(f"{key} invalid {task} timing")
    return timing

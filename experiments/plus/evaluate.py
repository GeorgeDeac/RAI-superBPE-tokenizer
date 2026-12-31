"""Paired length statistics and frozen SuperBPE B reference vectors for X."""
import numpy as np

from benchmarks.common import EXPERIMENT, PUBLIC, read, report_name, sha

EXTRA = ("web", "en", "code", "maths")
SEED, DRAWS = 42, 1000


def paired(counts, references):
    """Same paired whole-document draws as benchmarks.public, shared across controls."""
    matrix = np.column_stack([counts, *references.values()])
    if not len(matrix) or np.any(matrix <= 0):
        raise ValueError("Expected matched positive token counts")
    rng = np.random.default_rng(SEED)
    estimates = []
    for start in range(0, DRAWS, 100):
        sample = rng.integers(len(matrix), size=(min(100, DRAWS - start), len(matrix)))
        totals = matrix[sample].sum(axis=1)
        estimates.append(100 * (1 - totals[:, :1] / totals[:, 1:]))
    limits = np.percentile(np.concatenate(estimates), [2.5, 97.5], axis=0)
    a = matrix[:, 0]
    return {
        name: dict(savings_pct=float(100 * (1 - a.sum() / b.sum())), ci95=ci.tolist(),
                   shorter=int((a < b).sum()), same=int((a == b).sum()), longer=int((a > b).sum()))
        for name, b, ci in zip(references, matrix[:, 1:].T, limits.T, strict=True)
    }


def control_counts(name):
    """Use only the archived length vectors, never the examples from the old reports."""
    key = report_name(name)
    summary = read(EXPERIMENT / "summary.json")[key]
    parent = key.removesuffix("-" + summary["label"])
    source = EXPERIMENT / parent / str(summary["cut"]) / "scores.json"
    domains = read(source)["domains"]
    rows = {k: domains[k]["tokens_by_doc"] for k in (*PUBLIC, *EXTRA, "rai108", "rai108_plain")}
    return rows, sha(source)

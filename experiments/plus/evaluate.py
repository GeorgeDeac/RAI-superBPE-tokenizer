"""Paired length statistics and frozen SuperBPE B reference vectors for X."""
import csv

import numpy as np

from benchmarks import coverage_domains
from benchmarks.common import ROOT, read
from rai_superbpe import normalize

EXTRA = tuple(coverage_domains.HELDOUT)
REPORTS = ROOT / "reports"
HELDOUT = REPORTS / "coverage/domains.csv"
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
    """Use the flat Unicode vectors recorded for the public and RAI108 documents."""
    public = read(REPORTS / "public.json")["models"][name]["domains"]
    rai108 = read(REPORTS / "rai108.json")["models"][name]
    return {k: row["counts"] for k, row in {**public, **rai108}.items()}


def heldout_counts(name, tok, docs):
    """Rebuild the four unpublished vectors and check their ordered count-pair digests."""
    with HELDOUT.open(encoding="utf-8", newline="") as source:
        expected = {r["domain"]: r for r in csv.DictReader(source) if r["model"] == name}
    tables = coverage_domains.piece_tables(tok)
    counts = {}
    for domain in EXTRA:
        texts = [normalize(t) for t in docs[domain]]
        row, pairs = coverage_domains.score(tok, tables, texts, domain)
        if row["document_counts_sha256"] != expected[domain]["document_counts_sha256"]:
            raise ValueError(f"{name} heldout counts changed on {domain}")
        counts[domain] = pairs[:, 0].tolist()
    return counts

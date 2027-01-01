"""Ratios of pooled counts and paired uncertainty by template family."""

from collections import defaultdict
from math import comb

import numpy as np

from rai_superbpe import DEFAULT

from .romanian_pairs import BYTE, COLUMNS
from .romanian_pairs_data import SIDES

DRAWS = 5000
SEED = 20270101


def slices(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        for topic in ("all", row["phenomenon"]):
            groups[row["origin"], row["relation"], topic].append(i)
    return groups


def family_matrix(rows, indices):
    """Rows are intact template families, columns are positions within the slice."""
    lookup = {}
    topics = []
    m = np.zeros((len(indices), len(indices)), dtype=np.int64)
    for j, i in enumerate(indices):
        row = rows[i]
        position = lookup.setdefault(row["family"], len(lookup))
        if position == len(topics):
            topics.append(row["phenomenon"])
        if topics[position] != row["phenomenon"]:
            raise ValueError("A family spans multiple bootstrap strata")
        m[position, j] = 1
    return m[: len(topics)], topics


def resample(topics, draws=DRAWS):
    """One row of weights per draw. Keep sample size fixed within each phenomenon."""
    rng = np.random.default_rng(SEED)
    strata = defaultdict(list)
    for i, topic in enumerate(topics):
        strata[topic].append(i)
    weights = np.zeros((draws, len(topics)), dtype=np.int64)
    for group in strata.values():
        n = len(group)
        weights[:, group] = rng.multinomial(n, [1 / n] * n, size=draws)
    return weights


def sign_test(differences, comparisons):
    """Exact two-sided binomial test of paired family totals. Ignore ties."""
    wins = int((differences < 0).sum())
    losses = int((differences > 0).sum())
    n = wins + losses
    p = min(1.0, sum(comb(n, k) for k in range(min(wins, losses) + 1)) * 2 / 2**n)
    return {
        "shorter": wins,
        "same": len(differences) - n,
        "longer": losses,
        "p": float(f"{p:.10g}"),
        "comparisons": comparisons,
        "p_adj": float(f"{min(1.0, p * comparisons):.10g}"),
    }


def ratios(a, b):
    """Inputs have columns tokens, partial, unknown, changed, lossy, chars, words, bytes."""
    ta, tb = a[..., 0], b[..., 0]
    fa, fb = ta / a[..., 6], tb / b[..., 6]
    return {
        "standard_cr": a[..., 5] / ta,
        "variant_cr": b[..., 5] / tb,
        "standard_fr": fa,
        "variant_fr": fb,
        "standard_fallback_pct": 100 * a[..., 1] / ta,
        "variant_fallback_pct": 100 * b[..., 1] / tb,
        "raw_change_pct": 100 * (tb / ta - 1),
        "to_pct": 100 * (fb / fa - 1),
    }


def contrast(a, b, ref_a, ref_b):
    """How much the reference saves relative to the row tokenizer."""
    tx, ty, x, y = a[..., 0], b[..., 0], ref_a[..., 0], ref_b[..., 0]
    return {
        "unicode_saved_standard_pct": 100 * (1 - x / tx),
        "unicode_saved_variant_pct": 100 * (1 - y / ty),
        "unicode_saved_both_pct": 100 * (1 - (x + y) / (tx + ty)),
        "unicode_minus_row_to_pp": ratios(ref_a, ref_b)["to_pct"] - ratios(a, b)["to_pct"],
    }


def interval(point, sample):
    lo, hi = np.percentile(sample, [2.5, 97.5])
    return [round(float(v), 7) for v in (point, lo, hi)]


def analyse(data, rows, draws=DRAWS):
    models = data["models"]
    unmodified = sorted(k for k in models if not k.endswith("-literal") and k != BYTE)
    all_counts = {
        name: [np.column_stack((record[s], data["inputs"][s])) for s in SIDES]
        for name, record in models.items()
    }
    summary, intervals, tests = [], [], []
    for (origin, relation, topic), ix in slices(rows).items():
        family, topics = family_matrix(rows, ix)
        # Intervals only on the meaning-preserving task. Other slices are diagnostics.
        weights = resample(topics, draws) if relation == "equivalent" else None
        ref = [family @ mat[ix] for mat in all_counts[DEFAULT]]
        if weights is not None:
            ref_samples = [weights @ f for f in ref]
        for name in sorted(models):
            head = {
                "origin": origin,
                "relation": relation,
                "phenomenon": topic,
                "pairs": len(ix),
                "families": len(family),
                "tokenizer": name,
            }
            model = models[name]
            originals = [mat[ix] for mat in all_counts[name]]
            fam = [family @ m for m in originals]
            a, b = [m.sum(0) for m in fam]
            record = dict(head, vocab=model["vocab"], same_ids=sum(model["same_ids"][i] for i in ix))
            for side, counts in zip(SIDES, (a, b), strict=True):
                for key, count in zip((*COLUMNS, "chars", "words", "bytes"), counts, strict=True):
                    record[f"{side}_{key}"] = int(count)
            delta = originals[1][:, 0] - originals[0][:, 0]
            record.update(
                shorter=int((delta < 0).sum()), same=int((delta == 0).sum()), longer=int((delta > 0).sum())
            )
            point = {**ratios(a, b), **contrast(a, b, *(m.sum(0) for m in ref))}
            summary.append({**record, **{k: round(float(v), 7) for k, v in point.items()}})
            if weights is None:
                continue
            x, y = [weights @ m for m in fam]
            samples = {**ratios(x, y), **contrast(x, y, *ref_samples)}
            limits = dict(head)
            for k, v in point.items():
                for suffix, number in zip(("", "_lo95", "_hi95"), interval(v, samples[k]), strict=True):
                    limits[k + suffix] = number
            intervals.append(limits)
            if origin == "synthetic" and topic == "all" and name != DEFAULT and name in unmodified:
                differences = sum(m[:, 0] for m in ref) - sum(m[:, 0] for m in fam)
                tests.append(
                    dict(reference=name, candidate=DEFAULT, **sign_test(differences, len(unmodified) - 1))
                )
    return summary, intervals, tests

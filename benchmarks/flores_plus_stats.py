"""Offline FLORES+ estimates, PR replay and article-level matched tests."""

import hashlib
import json
from itertools import combinations
from math import comb

import numpy as np

from .efficiency_stats import omnibus, signed_rank
from .flores_plus import (
    LANGS,
    PROFILES,
    REGIONAL,
    REUSE,
    UNICODE,
    B,
    archive_path,
    reference,
)
from .parallel import read_counts
from .parallel_stats import DRAWS, SEED, draws, estimate

PAIR_DRAWS, PAIR_SEED = 1_000, 20260101
# Hash the contents to allow gzip implementations and compression levels to differ.
ARCHIVES = {
    "frozen": "aa534d089c05a79ffe6276b2a44fb4d4810bcd0e2b1716c641d498b9de84a6d4",
    "additions": "b929cad18049537edbda31e0378a8e8233988671f2f498f2e68fb62ca162b6d8",
    "regional": "1d22e37775c523955014db5b1e707dce16eda388afdbbd35be80df8305f27302",
}


def archived(part):
    data = read_counts(archive_path(part))
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != ARCHIVES[part]:
        raise ValueError(f"{part} pair counts or metadata changed")
    return data


def inputs_for(extended):
    manifest, published = reference()
    data = archived("frozen")
    inputs, models = data["inputs"], data["models"]
    if (
        inputs["pairs_sha256"] != manifest["pairs_sha256"]
        or models.keys() != published.keys()
        or inputs["ids"] != list(map(str, range(manifest["pairs"])))
        or len(inputs["article"]) != manifest["pairs"]
        or set(inputs["article"]) != set(range(281))
        or any(models["utf8-bytes"][s] != inputs[s]["utf8_bytes"] for s in LANGS)
    ):
        raise ValueError("Frozen FLORES+ sample or roster mismatch")
    if extended:
        for part, expected in (("additions", {REUSE, UNICODE}), ("regional", {REGIONAL})):
            more = archived(part)
            if more["pairs_sha256"] != inputs["pairs_sha256"] or more["models"].keys() != expected:
                raise ValueError("Extended FLORES+ sample or roster mismatch")
            for name, row in more["models"].items():
                if row["source"] != "local-profile" or row["files"]["manifest.json"] != PROFILES[name][1]:
                    raise ValueError(f"{name} profile identity changed")
            models.update(more["models"])
    return inputs, models, published


def article_sums(values, groups):
    """Preserve both translations and all tokenizer columns in every block."""
    _, inverse = np.unique(groups, return_inverse=True)
    result = np.zeros((int(inverse.max()) + 1, values.shape[1]))
    np.add.at(result, inverse, values)
    return result


def rates(matrix):
    """Input columns are RO/EN word and character counts, then alternating RO/EN tokens."""
    ro, en = matrix[:, 4::2], matrix[:, 5::2]
    ro_fr, en_fr = ro / matrix[:, 0:1], en / matrix[:, 1:2]
    # Form the ratio first so equal RO/EN fractions stay tied after word adjustment.
    ratio = ro / en
    word_factor = matrix[:, 1:2] / matrix[:, 0:1]
    return {
        "ro_fr": ro_fr,
        "en_fr": en_fr,
        "ro_cr": matrix[:, 2:3] / ro,
        "en_cr": matrix[:, 3:4] / en,
        "gap_pct": 100 * (ratio - 1),
        "to_pct": 100 * (ratio * word_factor - 1),
    }


def pair_ratios(matrix):
    """Reproduce bakeoff.bootstrap.Bootstrap on one stratum, using only NumPy."""
    n = len(matrix)
    rng = np.random.default_rng(PAIR_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=PAIR_DRAWS).astype(float)
    values = np.vstack([matrix.sum(axis=0), weights @ matrix])
    return values[:, 4::2] / values[:, 5::2]


def verify_pr(published, rows):
    for name, ref in published.items():
        row = rows[name]
        if (
            row["ro_tokens"] != int(ref["ro_tokens"])
            or row["en_tokens"] != int(ref["en_tokens"])
            or row["pair_ro_en"] != [float(ref[k]) for k in ("ro_en", "ci95_low", "ci95_high")]
        ):
            raise ValueError(f"{name} disagrees with PR #5")


def matched(names, articles):
    """Distinct Bonferroni families for omnibus, post hoc and within-tokenizer tests."""
    x = rates(articles)
    k = len(names)
    family = len(x) * comb(k, 2)
    global_tests, contrasts, languages = {}, {}, {}
    for key, values in x.items():
        global_tests[key] = omnibus(values, len(x))
        contrasts[key] = [
            dict(first=names[i], second=names[j], **signed_rank(values[:, i] - values[:, j], family))
            for i, j in combinations(range(k), 2)
        ]
    for key, diff in (("tokens", articles[:, 4::2] - articles[:, 5::2]), ("fr", x["ro_fr"] - x["en_fr"])):
        languages[key] = {name: signed_rank(diff[:, i], 2 * k) for i, name in enumerate(names)}
    return global_tests, contrasts, languages


def rank(rows):
    """Count strictly better rows before rounding. Ties share the lowest position."""
    for side in ("ro", "en", "both"):
        totals = [v[side + "_tokens"] for v in rows.values()]
        for row in rows.values():
            row[side + "_rank"] = 1 + sum(t < row[side + "_tokens"] for t in totals)


def study(extended):
    inputs, models, published = inputs_for(extended)
    names = sorted(models)
    groups = inputs["article"]
    focus = REGIONAL if extended else B
    idx = names.index(focus)
    matrix = np.column_stack(
        [inputs[s][field] for field in ("words", "chars") for s in LANGS]
        + [models[n][s] for n in names for s in LANGS]
    )
    if len(matrix) != len(groups) or np.any(matrix <= 0):
        raise ValueError("Expected complete, positive counts")
    ratios = pair_ratios(matrix)
    # Row zero contains the original means. Each other row is one matched article draw.
    boot = draws(matrix, groups, n=DRAWS)
    measures = rates(boot)
    rows = {}
    for i, name in enumerate(names):
        model = models[name]
        row = rows[name] = {
            "source": model["source"],
            "vocab_size": model["vocab_size"],
            "pair_ro_en": estimate(ratios[:, i]),
        }
        for metric, samples in measures.items():
            row[metric] = estimate(samples[:, i])
        for offset, lang in enumerate(LANGS):
            tokens = boot[:, 4 + offset :: 2]
            row[lang + "_tokens"] = sum(model[lang])
            row[lang + "_mean"] = estimate(tokens[:, i])
            row[lang + "_saved_pct"] = estimate(100 * (1 - tokens[:, idx] / tokens[:, i]))
            delta = matrix[:, 4 + 2 * idx + offset] - matrix[:, 4 + 2 * i + offset]
            row[lang + "_fewer"] = int((delta < 0).sum())
            row[lang + "_more"] = int((delta > 0).sum())
        row["both_tokens"] = row["ro_tokens"] + row["en_tokens"]
    rank(rows)
    verify_pr(published, rows)
    global_tests, contrasts, languages = matched(names, article_sums(matrix, groups))
    summary = {
        "pairs": len(groups),
        "articles": len(set(groups)),
        "verified": len(published),
        "focus": focus,
        "pair_bootstrap": {"draws": PAIR_DRAWS, "seed": PAIR_SEED},
        "article_bootstrap": {"draws": DRAWS, "seed": SEED},
        "totals": {s: {k: sum(v) for k, v in inputs[s].items()} for s in LANGS},
        "models": rows,
        "friedman": global_tests,
        "languages": languages,
    }
    return summary, contrasts

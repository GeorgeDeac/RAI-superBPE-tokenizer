"""Sensitivity to Romanian rewrites, using paired observations and whole template families."""

from itertools import combinations

import numpy as np
from scipy import stats

from rai_superbpe import B96, DEFAULT
from rai_superbpe.names import COVERAGE, RELEASE

from .common import PARENTS, ROOT, read, sha
from .efficiency_stats import omnibus, signed_rank
from .parallel import read_counts
from .romanian_pairs import CONTROLS, LOCAL, REPORT, offline_rows
from .romanian_pairs_stats import DRAWS, SEED, family_matrix, interval, resample, slices

MODELS = (*LOCAL, *CONTROLS)
CORE = tuple(f"{p}-{letter}" for p in PARENTS for letter in "ABC")
# Identical sequences across the whole archive are one treatment in paired tests.
DISTINCT = tuple(k for k in MODELS if k not in (B96, COVERAGE[0]))
METRICS = ("net", "absolute")
MARGINS = (0.05, 0.10, 0.25)


def holm(p):
    """Step-down adjusted probabilities in the original comparison order."""
    values = np.asarray(p, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid probabilities")
    order = values.argsort()
    result = np.empty_like(values)
    result[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(p), 0, -1)))
    return result.tolist()


def pareto(costs):
    """Minimize each metric on the last axis. Keep ties and support batches of draws."""
    x = np.asarray(costs)
    if x.ndim < 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite candidate costs")
    other, candidate = x[..., :, None, :], x[..., None, :, :]
    dominates = (other <= candidate).all(axis=-1) & (other < candidate).any(axis=-1)
    return ~dominates.any(axis=-2)


def tost(values, topics, margins=MARGINS):
    """Equivalence of a paired mean with fixed stratum weights. Satterthwaite df."""
    values = np.asarray(values, dtype=float)
    if values.shape != (len(topics),) or not np.isfinite(values).all():
        raise ValueError("One paired difference per family required")
    parts = [values[np.array(topics) == t] for t in sorted(set(topics))]
    if not parts or min(map(len, parts)) < 2:
        raise ValueError("Variance needs at least two families per stratum")
    terms = [len(g) * g.var(ddof=1) / len(values) ** 2 for g in parts]
    variance = sum(terms)
    point = float(values.mean())
    if not variance:
        return {"mean": point, "df": None, "tests": [], "reason": "No within-topic variation"}
    df = variance**2 / sum(v**2 / (len(g) - 1) for v, g in zip(terms, parts, strict=True))
    se = np.sqrt(variance)
    half = stats.t.ppf(0.95, df) * se
    tests = []
    for m in margins:
        if not np.isfinite(m) or m <= 0:
            raise ValueError("The equivalence margin must be positive")
        lower = stats.t.sf((point + m) / se, df)
        upper = stats.t.cdf((point - m) / se, df)
        tests.append(
            {
                "margin": m,
                "p_lower": lower,
                "p_upper": upper,
                "p": max(lower, upper),
                "equivalent": bool(max(lower, upper) < 0.05),
            }
        )
    return {"mean": point, "se": se, "df": df, "ci90": [point - half, point + half], "tests": tests}


def random_intercept(y, topics):
    """Balanced random-intercept regression with saturated topic × tokenizer fixed cells.

    For REML, project the family means and orthogonal within-family contrasts
    away from the topic means. If the unconstrained intercept variance is
    negative, the constrained optimum pools the two residual sums of squares.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape[0] != len(topics) or y.shape[1] < 2 or not np.isfinite(y).all():
        raise ValueError("Expected a complete family × tokenizer design")
    unique, ix = np.unique(topics, return_inverse=True)
    n, k = y.shape
    df = n - len(unique)
    if df <= 0:
        raise ValueError("No residual degrees of freedom")
    cells = np.stack([y[ix == i].mean(axis=0) for i in range(len(unique))])
    residuals = y - cells[ix]
    mean = residuals.mean(axis=1, keepdims=True)
    within = ((residuals - mean) ** 2).sum() / (df * (k - 1))
    between = k * (mean**2).sum() / df
    intercept = max(0.0, (between - within) / k)
    if between < within:
        within = ((k - 1) * within + between) / k
    topic = cells[ix].mean(axis=1, keepdims=True)
    model = y.mean(axis=0)
    interaction = cells[ix] - topic - model + y.mean()
    components = {
        "topic": topic.var(),
        "tokenizer": model.var(),
        "interaction": (interaction**2).mean(),
        "family": intercept,
        "residual": within,
    }
    total = sum(components.values())
    return {
        "fixed_cells": dict(zip(unique.tolist(), cells.tolist(), strict=True)),
        "components": components,
        "shares": {k: v / total if total else 0.0 for k, v in components.items()},
    }


def paired_inference(family_scores, topics):
    """Rank tests concern family-level differences. TOST concerns the paired mean."""
    posthoc, tests, equivalent = [], {}, {}
    idx = [MODELS.index(k) for k in DISTINCT]
    for metric in METRICS:
        x = family_scores[metric]
        tests[metric] = omnibus(x[:, idx], len(METRICS))
        for k in DISTINCT:
            if k == DEFAULT:
                continue
            delta = x[:, MODELS.index(DEFAULT)] - x[:, MODELS.index(k)]
            result = signed_rank(delta, 1)
            for field in ("p_adj", "family", "significant"):
                del result[field]
            posthoc.append(dict(metric=metric, reference=k, **result))
            if k == RELEASE:
                equivalent[metric] = tost(delta, topics)
    for row, p in zip(posthoc, holm([r["p"] for r in posthoc]), strict=True):
        row["p_holm"] = p
    return {"friedman": tests, "wilcoxon": posthoc, "equivalence": equivalent}


def matched_design(family_scores, topics, weights):
    """Complete 2 × 2 × 3 crossing of training recipe, splitting and stage-two budget."""
    factors = {
        "recipe": ["quota", "ro70"],
        "split": ["both", "baseline"],
        "allocation": list("ABC"),
    }
    # Order is taken from each ID, not the package catalog order.
    cells = np.array(
        [
            MODELS.index(f"{m}-{s}-{a}")
            for m in factors["recipe"]
            for s in factors["split"]
            for a in factors["allocation"]
        ]
    ).reshape(2, 2, 3)
    design = {}
    for metric in METRICS:
        y = family_scores[metric]
        contrasts = []
        for axis, (factor, levels) in enumerate(factors.items()):
            # Equal weight for each matched configuration and each family.
            estimates = np.stack([y[:, ids.flatten()].mean(axis=1) for ids in np.moveaxis(cells, axis, 0)])
            for i, j in combinations(range(len(levels)), 2):
                delta = estimates[i] - estimates[j]
                contrasts.append(
                    {
                        "factor": factor,
                        "first": levels[i],
                        "second": levels[j],
                        "delta": interval(delta.mean(), weights @ delta / len(topics)),
                    }
                )
        design[metric] = dict(
            models=list(CORE),
            contrasts=contrasts,
            **random_intercept(y[:, [MODELS.index(k) for k in CORE]], topics),
        )
    return design


def quantities(a, b, words, family, weights):
    """The first row is observed. Other rows are identical paired draws for all models."""
    n = len(a)
    totals = np.vstack([np.ones(len(family), dtype=int), weights])

    def pooled(x):
        return totals @ (family @ x)

    count = pooled(np.ones((n, 1), dtype=int))
    standard, variant = pooled(a), pooled(b)
    word_totals = pooled(words)
    growth = variant / standard
    return {
        "standard": standard,
        "variant": variant,
        "both": standard + variant,
        "net": (variant - standard) / count,
        "absolute": pooled(abs(b - a)) / count,
        "longer_pct": 100 * pooled((b > a).astype(int)) / count,
        "raw_pct": 100 * (growth - 1),
        "overhead_pp": 100 * (growth * word_totals[:, :1] / word_totals[:, 1:] - 1),
    }


def contrast(series):
    return interval(series[0], series[1:])


def summarise(q, a, b):
    default = MODELS.index(DEFAULT)
    rows = {}
    for i, name in enumerate(MODELS):
        d = b[:, i] - a[:, i]
        diff = {
            k: contrast(v[:, default] - v[:, i]) for k, v in q.items() if k not in ("standard", "variant", "both")
        }
        clean, changed = [100 * (1 - q[s][:, default] / q[s][:, i]) for s in ("standard", "variant")]
        rows[name] = {
            "standard": int(a[:, i].sum()),
            "variant": int(b[:, i].sum()),
            "shorter": int((d < 0).sum()),
            "same": int((d == 0).sum()),
            "longer": int((d > 0).sum()),
            "p95_abs": int(np.quantile(abs(d), 0.95, method="inverted_cdf")),
            "estimates": {k: contrast(v[:, i]) for k, v in q.items()},
            "default_minus_row": diff,
            "default_savings_standard": contrast(clean),
            "default_savings_variant": contrast(changed),
            "savings_lost_pp": contrast(clean - changed),
        }
    return rows


def frontier(q):
    """Frequency of non-domination over paired family draws, retaining overlapping points."""
    front = pareto(np.stack((q["both"], q["absolute"]), axis=-1))
    return {
        name: {"front": bool(front[0, i]), "frequency": float(front[1:, i].mean())} for i, name in enumerate(MODELS)
    }


def scenario(keys, costs):
    """Common positive scaling leaves ranks and relative savings unchanged."""
    costs = np.asarray(costs)
    i = keys.index(DEFAULT)
    j = keys.index(RELEASE)
    return {
        "winners": [k for k, v in zip(keys, costs, strict=True) if v == costs.min()],
        "default_rank": 1 + int((costs < costs[i]).sum()),
        "default_saved_pct": 100 * (1 - costs[i] / costs[j]),
    }


def composition(a, b, topics):
    """Stress the evaluation mix without combining noncomparable corpora."""
    tests = {}
    for t in sorted(set(topics)):
        keep = np.array(topics) != t
        net = (b[keep] - a[keep]).mean(axis=0)
        tests[t] = dict(
            **scenario(MODELS, (a[keep] + b[keep]).sum(axis=0)),
            extra_net=net[MODELS.index(DEFAULT)] - net[MODELS.index(RELEASE)],
        )
    public = read(ROOT / "reports/public.json")
    domains = list(public["corpus"])
    counts = np.asarray([[public["models"][k]["domains"][s]["tokens"] for k in MODELS] for s in domains])
    sizes = np.asarray([public["corpus"][s]["chars"] for s in domains])
    scenarios = {
        "pooled": scenario(MODELS, counts.sum(axis=0)),
        "equal_characters": scenario(MODELS, (counts / sizes[:, None]).mean(axis=0)),
    }
    for i, d in enumerate(domains):
        scenarios[f"without_{d}"] = scenario(MODELS, counts.sum(axis=0) - counts[i])
    return {"without_topic": tests, "documents": scenarios}


def analyse(data):
    rows = offline_rows(data)
    if DEFAULT not in data["models"]:
        raise ValueError(f"Missing tokenizer {DEFAULT}")
    for key in MODELS:
        if key not in data["models"]:
            raise ValueError(f"Missing tokenizer {key}")
        model = data["models"][key]
        for side in ("standard", "variant"):
            table = np.asarray(model[side])
            if (
                table.shape != (len(rows), len(data["columns"]))
                or table.dtype.kind not in "iu"
                or (table[:, 0] <= 0).any()
            ):
                raise ValueError(f"Invalid count matrix for {key}")
            ref = data["models"][DEFAULT]
            if key in (B96, COVERAGE[0]) and (
                model[side + "_sha256"] != ref[side + "_sha256"] or model[side] != ref[side]
            ):
                raise ValueError("Revisit alias grouping because the token sequences differ")
    groups = slices(rows)
    report = {"draws": DRAWS, "seed": SEED, "reference": DEFAULT, "tests_use": DISTINCT}
    for (origin, relation, topic), ix in groups.items():
        if relation != "equivalent" or (origin == "pr4" and topic != "all"):
            continue
        a, b = [
            np.column_stack([np.asarray(data["models"][k][s])[ix, 0] for k in MODELS])
            for s in ("standard", "variant")
        ]
        words = np.column_stack([np.asarray(data["inputs"][s])[ix, 1] for s in ("standard", "variant")])
        family, topics = family_matrix(rows, ix)
        weights = resample(topics)
        q = quantities(a, b, words, family, weights)
        by_model = summarise(q, a, b)
        if origin == "pr4":
            report["pilot26"] = by_model
        elif topic == "all":
            if len(ix) != 450 or len(family) != 90 or not np.all(family.sum(axis=1) == 5):
                raise ValueError("Revisit balanced-family inference for the new design")
            scores = {k: family @ v / 5 for k, v in (("net", b - a), ("absolute", abs(b - a)))}
            report.update(
                models=by_model,
                frontier=frontier(q),
                inference=paired_inference(scores, topics),
                design=matched_design(scores, topics, weights),
                composition=composition(a, b, [rows[i]["phenomenon"] for i in ix]),
            )
        else:
            report.setdefault("topics", {})[topic] = {"families": len(topics), "n": len(ix), "models": by_model}
    return report


def run():
    counts = REPORT / "counts.json.gz"
    return dict(
        sources={p.name: sha(p) for p in (counts, ROOT / "reports/public.json")}, **analyse(read_counts(counts))
    )

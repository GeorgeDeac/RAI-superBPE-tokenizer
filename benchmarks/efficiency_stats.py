"""Paired inference on archived G2 and public lengths. No tokenizers fitted or downloaded."""

import argparse
import csv
from itertools import combinations, permutations
from math import comb, erfc, sqrt
from pathlib import Path

import numpy as np
from scipy import stats

from .common import EXPERIMENT, ROOT, read, write
from .efficiency_inputs import REPORT
from .g2_audit import MANIFEST, REGISTRY
from .parallel import FLAT, DEST, read_counts, save
from .public import corpus
from .rai_context import CHECKSUMS, PER_DOMAIN, REVISION, TARGET, WIDTHS

G2 = ROOT / "reports/g2-bakeoff"
SPELLINGS = ("normalised", "stripped", "cedilla")
METRICS = ("fr", "cr")


def probability(p):
    # A finite upper bound is more honest than a floating point zero in the tails.
    return "<1e-300" if p < 1e-300 else float(f"{p:.10g}")


def signed_rank(delta, family):
    """Two-sided Wilcoxon. Drop zeros and average absolute-rank ties."""
    delta = np.round(np.asarray(delta, dtype=float), 12)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all() or family < 1:
        raise ValueError("Invalid paired differences or family size")
    nz = delta[delta != 0]
    n = len(nz)
    ranks = stats.rankdata(abs(nz))
    plus = float(ranks[nz > 0].sum())
    minus = float(ranks[nz < 0].sum())
    if not n:
        p, method = 1.0, "identical"
    elif n <= 50:
        # Exact conditional sign flips, including half-ranks. Only the smaller tail is needed.
        limit = int(2 * min(plus, minus))
        ways = np.zeros(limit + 1, dtype=np.int64)
        ways[0] = 1
        for weight in (2 * ranks).astype(int):
            if weight <= limit:
                ways[weight:] += ways[:-weight]
        p, method = min(1.0, 2 * int(ways.sum()) / 2**n), "exact"
    else:
        # Under independent sign flips Var(W+ - W-) = sum of squared midranks.
        z = abs(plus - minus) / sqrt(float(ranks @ ranks))
        p, method = erfc(z / sqrt(2)), "asymptotic"
    corrected = min(1.0, p * family)
    return {
        "n": len(delta),
        "fewer": int((nz < 0).sum()),
        "equal": len(delta) - n,
        "more": int((nz > 0).sum()),
        "median_delta": round(float(np.median(delta)), 9),
        "w_plus": plus,
        "w_minus": minus,
        "rank_biserial": round((plus - minus) / (plus + minus), 9) if n else None,
        "method": method,
        "p": probability(p),
        "family": family,
        "p_adj": probability(corrected),
        "significant": corrected < 0.05,
    }


def omnibus(matrix, family):
    """Rows are matched observations, columns are conditions."""
    n, k = matrix.shape
    if n == 0 or k < 3 or not np.isfinite(matrix).all():
        raise ValueError("Invalid repeated-measures matrix")
    informative = int(np.count_nonzero(np.ptp(matrix, axis=1)))
    if informative:
        q, p = stats.friedmanchisquare(*matrix.T)
    else:
        q, p = 0.0, 1.0
    return {
        "n": n,
        "informative": informative,
        "k": k,
        "df": k - 1,
        "chi2": round(float(q), 7),
        "kendall_w": round(float(q / (n * (k - 1))), 9) if informative else None,
        "p": probability(p),
        "family": family,
        "p_adj": probability(min(1.0, p * family)),
    }


def paired_tests(names, tokens, words, chars, groups=1):
    """Control the family over both metrics, all pairs, and all spelling studies if applicable."""
    lengths = np.asarray(tokens, dtype=float)
    words, chars = (np.asarray(v, dtype=float)[:, None] for v in (words, chars))
    if (
        lengths.shape != (len(words), len(names))
        or len(chars) != len(words)
        or len(set(names)) != len(names)
        or not all((v > 0).all() for v in (lengths, words, chars))
    ):
        raise ValueError("Expected paired positive document counts with unique columns")
    results, comparisons = {}, []
    family = groups * len(METRICS) * comb(len(names), 2)
    for metric, x in (("fr", lengths / words), ("cr", chars / lengths)):
        results[metric] = omnibus(x, groups * len(METRICS))
        for i, j in combinations(range(len(names)), 2):
            comparisons.append(
                dict(first=names[i], second=names[j], metric=metric, **signed_rank(x[:, i] - x[:, j], family))
            )
    return results, comparisons


def studies():
    docs, meta = corpus()
    public = read_counts(DEST / "spacing.json.gz")
    if meta != public["inputs"] or set(public["models"]) != set(FLAT):
        raise ValueError("Public corpus changed")
    texts = [s for rows in docs.values() for s in rows]
    names = sorted(public["models"])
    public_tests, public_pairs = paired_tests(
        names,
        np.column_stack([public["models"][k]["before"] for k in names]),
        [len(s.split()) for s in texts],
        list(map(len, texts)),
    )
    data = read_counts(G2 / "paired-counts.json.gz")
    with (G2 / "summary.csv").open(encoding="utf-8") as f:
        rows = {r["tokenizer"]: r for r in csv.DictReader(f)}
    if data["corpus"] != MANIFEST or data["registry"] != REGISTRY or data["models"].keys() != rows.keys():
        raise ValueError("G2 inputs differ")
    with (G2 / "domains.csv").open(encoding="utf-8") as f:
        domains = {(r["tokenizer"], r["domain"]): r for r in csv.DictReader(f)}
    by_domain = {d: np.flatnonzero(np.asarray(data["domains"]) == d) for d in set(data["domains"])}
    for key, counts in data["models"].items():
        if any(sum(counts[v]) != int(rows[key][v]) for v in SPELLINGS):
            raise ValueError(f"{key} G2 token totals differ")
        for field, values in {**counts, "characters": data["chars"], "words": data["words"]}.items():
            lengths = np.asarray(values)
            for domain, ids in by_domain.items():
                if lengths[ids].sum() != int(domains[key, domain][field]):
                    raise ValueError(f"{key} G2 {domain} {field} totals differ")
    names = sorted(rows)
    g2, g2_pairs = paired_tests(
        names, np.column_stack([data["models"][k]["normalised"] for k in names]), data["words"], data["chars"]
    )
    spell, spell_pairs = {}, []
    for key in names:
        counts = data["models"][key]
        spell[key], pairs = paired_tests(
            SPELLINGS,
            np.column_stack([counts[v] for v in SPELLINGS]),
            data["words"],
            data["chars"],
            groups=len(names),
        )
        spell_pairs.extend(dict(tokenizer=key, **r) for r in pairs)
    return (
        {"public": public_tests, "g2": g2, "spelling": spell},
        {"public": public_pairs, "g2": g2_pairs, "spelling": spell_pairs},
    )


def association(x, y, blocks):
    """Conditional permutation of model scores inside each matched training recipe."""
    a, b = [stats.rankdata(v) - (len(v) + 1) / 2 for v in (x, y)]
    if not np.any(a) or not np.any(b):
        return {"rho": None, "p": None, "permutations": 0}
    observed = float(a @ b)
    totals = np.array([0.0])
    if sorted(i for group in blocks for i in group) != list(range(len(x))):
        raise ValueError("Blocks must partition all models")
    for group in blocks:
        values = np.asarray(list(permutations(b[group]))) @ a[group]
        totals = (totals[:, None] + values).ravel()
    return {
        "rho": round(observed / sqrt(float((a @ a) * (b @ b))), 8),
        "p": round(float(np.mean(abs(totals) >= abs(observed))), 9),
        "permutations": len(totals),
    }


def correlations():
    inputs = read(REPORT / "denominators.json")["proxy"]
    out = {}
    for study, path in (
        ("historical", EXPERIMENT / "proxy.json"),
        ("superbpe", EXPERIMENT / "proxy.json"),
        ("coverage", ROOT / "reports/coverage/proxy.json"),
    ):
        archive = read(path)
        if any(archive["inputs"][k] != v for k, v in inputs["inputs"].items()):
            raise ValueError("Proxy text or sample order changed")
        models, blocks = {}, {}
        for key, model in archive["models"].items():
            if key.endswith("-composed") or (study == "superbpe" and key.endswith("-BPE")):
                continue
            group = key.rsplit("-", 1)[0] if study != "coverage" else "all"
            blocks.setdefault(group, []).append(len(models))
            n = inputs["tokens"][key]
            seeds = {str(r["seed"]): r["bpb"] for r in model["runs"]}
            models[key] = dict(
                cr=inputs["characters"] / n, fr=n / inputs["words"], tokens=n, mean=model["mean_bpb"], **seeds
            )
        if [len(g) for g in blocks.values()] != {"historical": [4] * 4, "superbpe": [3] * 4, "coverage": [5]}[
            study
        ]:
            raise ValueError("Unexpected proxy roster")
        cr = [r["cr"] for r in models.values()]
        scores = {
            target: association(cr, [r[target] for r in models.values()], list(blocks.values()))
            for target in ("mean", "42", "73")
        }
        out[study] = {"models": models, "scores": scores}
    return out


def context_scores(exclude_repeats=False):
    data = read(REPORT / "rai-context.json")
    docs = data["documents"]
    if (
        data["files"] != CHECKSUMS
        or data["revision"] != REVISION
        or data["target"] != TARGET
        or tuple(data["widths"]) != WIDTHS
        or len(docs) != 3 * PER_DOMAIN
        or len({d["sha256"] for d in docs}) != 3 * PER_DOMAIN
    ):
        raise ValueError("Unexpected Rai-150M-Base experiment")
    repeated = read(REPORT / "denominators.json")["prompts"]["target_in_prompt"]
    if exclude_repeats:
        # Exclude the same documents at every width, including where the reference is absent.
        omit = set().union(*repeated.values())
        docs = [d for i, d in enumerate(docs) if i not in omit]
    labels = np.asarray([d["domain"] for d in docs])
    rng = np.random.default_rng(42)
    indices = []
    for domain in ("wiki", "books", "legal"):
        ids = np.flatnonzero(labels == domain)
        if not len(ids) or (not exclude_repeats and len(ids) != PER_DOMAIN):
            raise ValueError("Unequal domain sizes")
        indices.append(rng.choice(ids, (10000, len(ids))))
    draws = np.column_stack(indices)
    results, base = {}, None
    for width in WIDTHS:

        def col(key, width=width):
            return np.array([d["runs"][str(width)][key] for d in docs])

        def rates(idx):
            def total(key):
                return col(key)[idx].sum(-1)

            truth = np.asarray([d["nbytes"] for d in docs])[idx].sum(-1)
            grams = total("grams")
            return {
                "bpb": total("bits") / truth,
                "accuracy": 100 * total("correct") / (TARGET * idx.shape[-1]),
                "repeated": 100 * total("repeated") / grams,
                "overlap": 100 * total("overlap") / grams,
            }

        observed = rates(np.arange(len(docs)))
        boot = rates(draws)
        if base is None:
            base = observed, boot
        row = {
            "n": len(docs),
            "eos": int(col("eos").sum()),
            "exact": int(col("exact").sum()),
            "generated": int(col("generated").sum()),
            "domains": {d: round(float(rates(np.flatnonzero(labels == d))["bpb"]), 7) for d in sorted(set(labels))},
        }
        for name, value in observed.items():
            row[name] = round(float(value), 7)
            lo, hi = np.percentile(boot[name] - base[1][name], [2.5, 97.5])
            row[name + "_delta"] = [round(float(x), 7) for x in (value - base[0][name], lo, hi)]
        results[str(width)] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    summary, pairs = studies()
    summary.update(correlations=correlations(), context=context_scores(), without_repeats=context_scores(True))
    for name, data in (("statistics.json", summary), ("pairs.json.gz", pairs)):
        path = args.output / name
        if args.check:
            existing = (read_counts if name.endswith(".gz") else read)(path)
            if data != existing:
                raise ValueError(f"Stale {path}")
        else:
            (save if name.endswith(".gz") else write)(path, data)
        print(path)


if __name__ == "__main__":
    main()

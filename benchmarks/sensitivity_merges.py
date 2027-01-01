"""Replay stage-two decisions, aligned context changes and prefix reuse on synthetic pairs."""

import argparse
import json
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import numpy as np
from tokenizers import __version__

from rai_superbpe import MODELS, TokenStream, display_name, load, normalize, raw_batch
from rai_superbpe.runtime import _data_folder

from .common import ROOT, sha
from .romanian_pairs import SUPER, WORDS
from .romanian_pairs_data import DATA, SIDES
from .romanian_pairs_review import load_rows
from .romanian_pairs_stats import DRAWS, SEED, family_matrix, interval, resample

REPORT = ROOT / "reports/sensitivity"


def prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def distances(a, b):
    """Suffix Levenshtein distances. Unit insert, delete and substitute costs."""
    m, n = len(a), len(b)
    cost = [[0] * n + [m - i] for i in range(m + 1)]
    cost[m] = list(range(n, -1, -1))
    for i in reversed(range(m)):
        for j in reversed(range(n)):
            cost[i][j] = (
                cost[i + 1][j + 1] if a[i] == b[j] else 1 + min(cost[i + 1][j + 1], cost[i + 1][j], cost[i][j + 1])
            )
    return cost


def align(a, b):
    """Return old character -> new character. Prefer match, substitute, delete, insert."""
    cost = distances(a, b)
    mapped = [None] * len(a)
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            mapped[i] = j
        elif cost[i][j] == 1 + cost[i + 1][j + 1]:
            pass
        elif cost[i][j] == 1 + cost[i + 1][j]:
            i += 1
            continue
        else:
            j += 1
            continue
        i += 1
        j += 1
    return mapped, cost[0][0]


def offsets(text):
    return list(accumulate((len(c.encode()) for c in text), initial=0))


def project(mapping, start, end):
    """An insertion inside the span also disqualifies it, even with both endpoints matched."""
    target = mapping[start]
    if target is not None and all(mapping[k] == target + k - start for k in range(start, end)):
        return target, target + end - start
    return None


def word_spans(text, cuts):
    return [(cuts[w.start()], cuts[w.end()]) for w in WORDS.finditer(text)]


@dataclass
class Pair:
    standard: str
    variant: str

    def __post_init__(self):
        a, b = self.standard, self.variant
        mapping, self.edits = align(a, b)
        x, y = offsets(a), offsets(b)
        self.common = a[: prefix(a, b)]
        self.forward = [None] * x[-1]
        self.reverse = [None] * y[-1]
        for i, j in enumerate(mapping):
            if j is not None:
                self.forward[x[i] : x[i + 1]] = range(y[j], y[j + 1])
                self.reverse[y[j] : y[j + 1]] = range(x[i], x[i + 1])
        self.old_words = word_spans(a, x)
        self.new_words = word_spans(b, y)
        self.intact = [w for w in self.old_words if project(self.forward, *w) in self.new_words]
        # Within each equal run, count characters to the nearer edit (including the
        # character in question). A document edge alone is never an edit.
        self.reach = [0] * x[-1]
        for i, j in enumerate(mapping):
            if j is None:
                continue
            left = right = i
            while left and mapping[left - 1] == j + left - i - 1:
                left -= 1
            while right + 1 < len(a) and mapping[right + 1] == j + right - i + 1:
                right += 1
            d = []
            if left or mapping[left]:
                d.append(i - left + 1)
            if right + 1 < len(a) or mapping[right] + 1 < len(b):
                d.append(right - i + 1)
            self.reach[x[i] : x[i + 1]] = [min(d, default=0)] * (x[i + 1] - x[i])


def spans(tok, ids, text):
    """Use exact byte boundaries even when ByteLevel splits one code point."""
    pieces = [tok._pieces[i] for i in ids]
    if b"".join(pieces) != text.encode():
        raise ValueError("Encoding disagrees with normalized input")
    cuts = list(accumulate(map(len, pieces), initial=0))
    return list(zip(cuts[:-1], cuts[1:], ids, strict=True))


def applications(tok, final):
    """Recover every binary rule, including children hidden by later merges."""
    pending = final.copy()
    while pending:
        start, end, token = pending.pop()
        if tok.cutoff <= token:
            yield start, end, token
            left, right = tok.rules[token - tok.cutoff]
            mid = start + len(tok._pieces[left])
            pending.extend(((start, mid, left), (mid, end, right)))


def learned(tok, final, limit):
    """Only applications from the original fitted prefix count toward survival."""
    return {node for node in applications(tok, final) if node[2] < limit}


def compare(old, new, mapping):
    """Partition old occurrences into survivors, context losses and edit intersections."""
    target = set(new)
    kept, lost, edited = set(), set(), set()
    for item in old:
        x, y, token = item
        mapped = project(mapping, x, y)
        if mapped is None:
            edited.add(item)
        elif (*mapped, token) in target:
            kept.add(item)
        else:
            lost.add(item)
    return kept, lost, edited


def occurrences(pair, old, new):
    kept, lost, edited = compare(old, new, pair.forward)
    added = sum(project(pair.reverse, x, y) is None for x, y, _ in new)
    return {
        "standard": len(old),
        "variant": len(new),
        "survived": len(kept),
        "lost_context": len(lost),
        "lost_edit": len(edited),
        "gained_context": len(new) - added - len(kept),
        "gained_edit": added,
    }


def multiword(roots, words):
    return {r for r in roots if sum(x < r[1] and y > r[0] for x, y in words) >= 2}


def context(pair, old, new):
    """Actual old IDs evicted by a full-history prefix cache vs minimal and local changes."""
    kept, lost, edited = compare(old, new, pair.forward)
    changed = {i for x, y, _ in lost | edited for i in range(x, y)}
    affected = {w for w in pair.intact if any(i in changed for i in range(*w))}
    a, b = [[t for _, _, t in seq] for seq in (old, new)]
    k = prefix(a, b)
    common_bytes = prefix(pair.standard.encode(), pair.variant.encode())
    retained = old[k - 1][1] if k else 0
    tail = set(old[k:])
    return {
        "standard": len(a),
        "variant": len(b),
        "id_edits": distances(a, b)[0][0],
        "old_context_changed": len(lost),
        "old_edit_overlap": len(edited),
        "words_changed": len(affected),
        "pairs_word_change": int(bool(affected)),
        "reach_chars": max((pair.reach[i] for i in changed), default=0),
        "prefix_ids": k,
        "prefix_bytes": retained,
        "rollback_bytes": common_bytes - retained,
        "invalidated": len(tail),
        "prefill": len(b) - k,
        "invalidated_edit": len(tail & edited),
        "invalidated_context": len(tail & lost),
        "invalidated_stable": len(tail & kept),
    }, affected


def measure(pair, tok, limit, first, final):
    out = {
        "pairs": 1,
        "normalized_equal": int(not pair.edits),
        "char_edits": pair.edits,
        "common_bytes": prefix(pair.standard.encode(), pair.variant.encode()),
        "intact_words": len(pair.intact),
        "standard_words": len(pair.old_words),
        "variant_words": len(pair.new_words),
    }
    changed = []
    for label, seq in (("first", first), ("final", final)):
        metrics, words = context(pair, *seq)
        changed.append(words)
        out.update((f"{label}_{key}", value) for key, value in metrics.items())
    out["words_newly_changed"] = len(changed[1] - changed[0])
    out["words_restabilized"] = len(changed[0] - changed[1])
    trees = [set(applications(tok, seq)) for seq in final]
    nodes = [{node for node in tree if node[2] < limit} for tree in trees]
    roots = [set(seq) & tree for seq, tree in zip(final, nodes, strict=True)]
    multi = [multiword(roots[0], pair.old_words), multiword(roots[1], pair.new_words)]
    for label, events in (("rules", nodes), ("roots", roots), ("multi", multi)):
        metrics = occurrences(pair, *events)
        out.update((f"{label}_{key}", value) for key, value in metrics.items())
    for side, base, result, tree in zip(SIDES, first, final, trees, strict=True):
        extra = sum(t >= limit for _, _, t in tree)
        repairs = [i for i, (x, y, t) in enumerate(result) if t < tok.cutoff and (x, y, t) not in base]
        if len(repairs) % 2 or (repairs and tok.coverage != "reuse"):
            raise ValueError("Unexpected ordinary token change")
        if len(base) - len(result) != len(tree):
            raise ValueError("Savings disagree with applied rules and coverage")
        out[f"coverage_savings_{side}"] = extra
        out[f"coverage_rewrites_{side}"] = len(repairs) // 2
    delta = len(nodes[1]) - len(nodes[0])
    out.update(
        savings_down=int(delta < 0),
        savings_up=int(delta > 0),
        savings_same=int(delta == 0),
        gross_lost=max(-delta, 0),
        gross_gained=max(delta, 0),
    )
    return out


def streaming(tok, pairs, texts, first, final, records):
    """Stream each branch from the common normalized character prefix and verify every delta."""
    starts = [p.common for p in pairs] * 2
    streams = [tok.stream() for _ in texts]
    TokenStream.append_batch(streams, starts)
    before = [s.ids for s in streams]
    deltas = TokenStream.append_batch(streams, [t[len(s) :] for t, s in zip(texts, starts, strict=True)])
    base = raw_batch(tok.base, starts)
    for j, state in enumerate(streams):
        old = before[j]
        expected = prefix(old, final[j])
        delta = deltas[j]
        crop, added = state.cache_update(delta, len(old))
        if crop != expected or old[:crop] + added != final[j] or state.ids != final[j]:
            raise ValueError("Inconsistent append delta")
        row = records[j % len(pairs)]
        for stage, count, removed in (
            ("first", len(base[j]), len(base[j]) - prefix(base[j], first[j])),
            ("final", len(old), delta.removed),
        ):
            for key, value in (("prefix", count), ("removed", removed), ("rollbacks", int(removed > 0))):
                key = f"{stage}_append_{key}"
                row[key] = row.get(key, 0) + value


def model_rows(name, pairs):
    tok = load(name, backend="portable", aligned=False)
    # The regional bundle materializes appended rules in the same TSV as the fitted prefix.
    path = _data_folder(MODELS / name) / "rules.tsv"
    rules = [tuple(map(int, line.split()[:2])) for line in path.read_bytes().splitlines()]
    if tok.rules[: len(rules)] != rules or tok.perm != list(range(len(tok.perm))):
        raise ValueError("Expected unpermuted learned rule IDs")
    limit = tok.manifest.get("unicode_upgrade", {}).get("zero_counts_from_id", tok.cutoff + len(rules))
    texts = [getattr(p, side) for side in SIDES for p in pairs]
    first, final = raw_batch(tok.base, texts), raw_batch(tok, texts)
    if [tok.expand(ids) for ids in final] != first:
        raise ValueError("Final tokens do not expand to the paired first stage")

    def branch(seq, i):
        return [spans(tok, seq[j], texts[j]) for j in (i, i + len(pairs))]

    records = [measure(pair, tok, limit, branch(first, i), branch(final, i)) for i, pair in enumerate(pairs)]
    streaming(tok, pairs, texts, first, final, records)
    return {
        "label": display_name(name),
        "cutoff": tok.cutoff,
        "learned_rules": limit - tok.cutoff,
        "manifest_sha256": sha(MODELS / name / "manifest.json"),
    }, records


def estimates(x):
    """Ratios of pooled totals. Use the same family draws for both stages and both sides."""
    return {
        "rules_survival_pct": 100 * x["rules_survived"] / x["rules_standard"],
        "roots_survival_pct": 100 * x["roots_survived"] / x["roots_standard"],
        "multi_survival_pct": 100 * x["multi_survived"] / x["multi_standard"],
        "context_survival_pct": 100 * x["rules_survived"] / (x["rules_standard"] - x["rules_lost_edit"]),
        "learned_savings_change_per_pair": (x["rules_variant"] - x["rules_standard"]) / x["pairs"],
        "first_length_change": (x["first_variant"] - x["first_standard"]) / x["pairs"],
        "final_length_change": (x["final_variant"] - x["final_standard"]) / x["pairs"],
        "first_words_pct": 100 * x["first_words_changed"] / x["intact_words"],
        "final_words_pct": 100 * x["final_words_changed"] / x["intact_words"],
        "words_change_pp": 100 * (x["final_words_changed"] - x["first_words_changed"]) / x["intact_words"],
        "invalidated_change": (x["final_invalidated"] - x["first_invalidated"]) / x["pairs"],
        "rollback_change": (x["final_rollback_bytes"] - x["first_rollback_bytes"]) / x["pairs"],
        "append_removed_change": (x["final_append_removed"] - x["first_append_removed"]) / (2 * x["pairs"]),
    }


def aggregate(records, family, weights, groups):
    keys = list(records[0])
    matrix = np.array([[r[k] for k in keys] for r in records], dtype=np.int64)
    totals = dict(zip(keys, matrix.sum(0).tolist(), strict=True))
    samples = dict(zip(keys, (weights @ (family @ matrix)).T, strict=True))
    points, draws = estimates(totals), estimates(samples)
    tails = {}
    for stage in ("first", "final"):
        for metric in ("reach_chars", "rollback_bytes", "invalidated", "id_edits"):
            key = f"{stage}_{metric}"
            values = matrix[:, keys.index(key)]
            tails[key] = {"p95": int(np.percentile(values, 95, method="higher")), "maximum": int(max(values))}
    return {
        "totals": totals,
        "tails": tails,
        "intervals": {key: interval(value, draws[key]) for key, value in points.items()},
        "by_phenomenon": {
            topic: dict(zip(keys, matrix[ix].sum(0).tolist(), strict=True)) for topic, ix in groups.items()
        },
    }


def benchmark():
    rows = [r for r in load_rows() if r["origin"] == "synthetic" and r["relation"] == "equivalent"]
    family, topics = family_matrix(rows, range(len(rows)))
    if (len(rows), len(family), len(SUPER)) != (450, 90, 15):
        raise ValueError("Unexpected experiment size")
    weights = resample(topics)
    groups = {topic: [i for i, r in enumerate(rows) if r["phenomenon"] == topic] for topic in sorted(set(topics))}
    pairs = [Pair(*(normalize(r[s]) for s in SIDES)) for r in rows]
    data = {
        "synthetic_sha256": sha(DATA / "pairs.jsonl"),
        "tokenizers": __version__,
        "families": len(family),
        "seed": SEED,
        "draws": DRAWS,
        "models": {},
    }
    for name in SUPER:
        info, records = model_rows(name, pairs)
        data["models"][name] = {**info, **aggregate(records, family, weights, groups)}
        print(info["label"], flush=True)
    return data


def main(argv=None):
    from .sensitivity_merges_report import figure, markdown

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--check", action="store_true", help="Remeasure and verify all three files without writing")
    args = parser.parse_args(argv)
    data = benchmark()
    files = {
        "json": json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2),
        "md": markdown(data),
        "svg": figure(data),
    }
    for ext, text in files.items():
        path = args.out / f"merges.{ext}"
        payload = (text.rstrip() + "\n").encode()
        if args.check:
            if not path.is_file() or path.read_bytes() != payload:
                parser.error(f"Missing or changed {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)


if __name__ == "__main__":
    main()

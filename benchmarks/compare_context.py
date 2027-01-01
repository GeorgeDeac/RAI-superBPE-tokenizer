"""Re-encode the Romanian context windows, rewrite pairs and append probes on CPU."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path

import numpy as np
from tokenizers import decoders

from rai_superbpe import DEFAULT, SuperBPE, load, normalize
from rai_superbpe.names import RELEASE
from rai_superbpe.runtime import _byte_map

from .common import PUBLIC, ROOT, domains, read, sha
from .compare_common import (
    DEST,
    ROSTER,
    decode,
    encode,
    get_tokenizer,
    name,
    unknown_ids,
)
from .compare_context_report import cache_chart, long_chart, markdown
from .parallel import read_counts, save
from .rai_context import PER_DOMAIN, WIDTHS, windows
from .robustness import prompt_pairs
from .romanian_pairs_data import DATA, SIDES
from .romanian_pairs_review import load_rows
from .romanian_pairs_stats import family_matrix, interval, resample
from .sensitivity_merges import Pair, context, prefix

COUNTS = "context-counts.json.gz"
GROUPS = ("word", "inside", "sentence", "colon", "newline")
CACHE = ["before", "after", "prefix_ids"]
EDITS = [
    "standard",
    "variant",
    "prefix_ids",
    "words_changed",
    "rollback_bytes",
    "id_edits",
    "old_context_changed",
    "old_edit_overlap",
    "flips",
]
EFFICIENCY = ROOT / "reports/efficiency"
N = len(PUBLIC) * PER_DOMAIN


def digest(obj):
    body = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def synthetic():
    rows = [r for r in load_rows() if r["origin"] == "synthetic" and r["relation"] == "equivalent"]
    pairs = [Pair(*(normalize(r[k]) for k in SIDES)) for r in rows]
    return rows, pairs


def gaps(pair):
    """Only gaps between adjacent bytes aligned contiguously on both sides."""
    for i, j in enumerate(pair.forward[1:], 1):
        if j is not None and pair.forward[i - 1] == j - 1:
            yield i, j


def prompts():
    samples = windows()
    archived = read(EFFICIENCY / "rai-context.json")["documents"]
    for (meta, _, _), other in zip(samples, archived, strict=True):
        if any(other[k] != v for k, v in meta.items()):
            raise ValueError("RAI context window changed")
    native = load(RELEASE)
    return [native.decode(ids[-w:], False) for w in WIDTHS for _, ids, _ in samples]


def span_reader(tok):
    """Recover exact byte offsets even when an ID splits a code point."""
    alphabet = _byte_map()

    def piece(i):
        if isinstance(tok, SuperBPE):
            return tok._pieces[i]
        if hasattr(tok, "decode_single_token_bytes"):
            return tok.decode_single_token_bytes(i)
        surface = tok.id_to_token(i)
        if isinstance(tok.decoder, decoders.ByteLevel):
            return bytes(map(alphabet.__getitem__, surface))
        if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", surface):
            return bytes([int(surface[3:5], 16)])
        return surface.replace("▁", " ").encode()

    def spans(text, ids):
        pieces = [piece(i) for i in ids]
        blob = b"".join(pieces)
        # Some SentencePiece decoders strip a synthetic leading space.
        if blob == b" " + text.encode() and pieces[0].startswith(b" "):
            pieces[0] = pieces[0][1:]
        if b"".join(pieces) != text.encode():
            raise ValueError("Unverified byte spans on a rewrite")
        cuts = list(accumulate(map(len, pieces), initial=0))
        return list(zip(cuts[:-1], cuts[1:], ids, strict=True))

    return spans


def rewrite(pair, old, new):
    row, _ = context(pair, old, new)
    left, right = ({end for _, end, _ in seq} for seq in (old, new))
    row["flips"] = sum((x in left) != (y in right) for x, y in gaps(pair))
    return [row[k] for k in EDITS]


def cache(old, new):
    return [len(old), len(new), prefix(old, new)]


def measure(tok, texts, pairs, appends):
    unknown = unknown_ids(tok)
    audit = {}

    def batch(label, inputs):
        # Bound tiktoken's worker pool separately from the Rayon pool.
        if hasattr(tok, "encode_ordinary_batch"):
            ids = tok.encode_ordinary_batch(inputs, num_threads=2)
        else:
            ids = encode(tok, inputs)
        changed = []
        leading = lossy = unk = 0
        for i, (text, seq) in enumerate(zip(inputs, ids, strict=True)):
            if text and not seq:
                raise ValueError("Nonempty input produced no IDs")
            unk += sum(t in unknown for t in seq)
            back = decode(tok, seq)
            if back != text:
                changed.append(i)
                leading += text == " " + back
                lossy += normalize(back) != normalize(text)
        audit[label] = {
            "inputs": len(inputs),
            "changed": len(changed),
            "lossy": lossy,
            "unknown": unk,
            "removed_leading_space": leading,
            "changed_indices": changed,
        }
        return ids

    lengths = list(map(len, batch("prompts", texts)))
    sides = batch("synthetic", [s for p in pairs for s in (p.standard, p.variant, p.common)])
    if audit["synthetic"]["changed"]:
        raise ValueError("Rewrite alignment requires exact text")
    spans = span_reader(tok)
    edits, branches = [], []
    for p, a, b, common in zip(pairs, sides[::3], sides[1::3], sides[2::3], strict=True):
        edits.append(rewrite(p, spans(p.standard, a), spans(p.variant, b)))
        branches.extend([cache(common, a), cache(common, b)])
    public = batch("public", [s for pair in appends for s in pair])
    updates = [cache(a, b) for a, b in zip(public[::2], public[1::2], strict=True)]
    return {"prompts": lengths, "rewrites": edits, "branches": branches, "public": updates, "audit": audit}


def benchmark(external_dir, inputs):
    texts = prompts()
    rows, pairs = synthetic()
    groups = prompt_pairs(domains())
    if any(len(groups[k]) != 500 for k in GROUPS):
        raise ValueError("Unexpected append probe count")
    appends = [item for k in GROUPS for item in groups[k]]
    data = {
        "widths": list(WIDTHS),
        "groups": list(GROUPS),
        "edits": EDITS,
        "cache": CACHE,
        "versions": {k: version(k) for k in ("tokenizers", "tiktoken")},
        "synthetic_sha256": sha(DATA / "pairs.jsonl"),
        "ids": [r["id"] for r in rows],
        "prompts_sha256": digest(texts),
        "public_sha256": digest(appends),
        "prompt_bytes": [len(t.encode()) for t in texts],
        "models": {},
    }
    for i, key in enumerate(ROSTER, 1):
        tok = get_tokenizer(key, external_dir, inputs)
        row = data["models"][key] = measure(tok, texts, pairs, appends)
        print(f"{i}/{len(ROSTER)} {name(key)}  {sum(row['prompts'][-N:]):,} IDs at {WIDTHS[-1]:,}", flush=True)
        del tok
    return data


def cache_totals(records):
    old, new, kept = np.asarray(records)[:, :3].T
    if np.any(kept < 0) or np.any(kept > np.minimum(old, new)):
        raise ValueError("Invalid cache prefix length")
    removed = old - kept
    return {
        "n": len(records),
        "previous_ids": int(old.sum()),
        "changed": int(np.count_nonzero(removed)),
        "rolled_back_ids": int(removed.sum()),
        "max_rollback": int(removed.max()),
        "p95": int(np.percentile(removed, 95, method="higher")),
        "prefix_ids": int(kept.sum()),
        "prefill": int((new - kept).sum()),
    }


def validate(data, rows, pairs):
    """Anchor new counts to independent, previously published experiments."""
    if (
        data["models"].keys() != set(ROSTER)
        or data["edits"] != EDITS
        or data["cache"] != CACHE
        or data["groups"] != list(GROUPS)
        or data["widths"] != list(WIDTHS)
        or data["synthetic_sha256"] != sha(DATA / "pairs.jsonl")
        or len(rows) != 450
        or data["ids"] != [r["id"] for r in rows]
        or len(data["prompt_bytes"]) != N * len(WIDTHS)
    ):
        raise ValueError("Changed inputs or measurement schema")
    previous = read(EFFICIENCY / "denominators.json")["prompts"]["models"]
    diagnostics = read(ROOT / "reports/linguistic/diagnostics.json")["models"]
    merges = read(ROOT / "reports/sensitivity/merges.json")["models"]
    gap_counts = [sum(1 for _ in gaps(pair)) for pair in pairs]
    for key, row in data["models"].items():
        if len(row["prompts"]) != len(data["prompt_bytes"]) or min(row["prompts"]) <= 0:
            raise ValueError(f"{key} invalid prompt lengths")
        if key in previous and row["prompts"] != [v for w in WIDTHS for v in previous[key][str(w)]]:
            raise ValueError(f"{key} differs from prior context lengths")
        for field, count, columns in (("public", 2500, CACHE), ("branches", 900, CACHE), ("rewrites", 450, EDITS)):
            mat = np.asarray(row[field])
            if mat.shape != (count, len(columns)) or mat.dtype.kind != "i" or mat.min() < 0:
                raise ValueError(f"{key} invalid {field} counts")
        for task, n in (("prompts", N * len(WIDTHS)), ("synthetic", 1350), ("public", 5000)):
            a = row["audit"][task]
            indices = a["changed_indices"]
            if (
                a["inputs"] != n
                or not 0 <= a["lossy"] <= a["changed"] <= n
                or a["unknown"] < 0
                or indices != sorted(set(indices))
                or len(indices) != a["changed"]
                or not 0 <= a["removed_leading_space"] <= a["changed"]
                or any(i < 0 or i >= n for i in indices)
            ):
                raise ValueError(f"{key} invalid decode audit")
        if row["audit"]["synthetic"]["changed"]:
            raise ValueError("Cannot align inexact decodes")
        for i, pair in enumerate(pairs):
            old, new, _, words, _, _, _, _, flips = row["rewrites"][i]
            a, b = row["branches"][2 * i : 2 * i + 2]
            if a[0] != b[0] or [a[1], b[1]] != [old, new] or words > len(pair.intact) or flips > gap_counts[i]:
                raise ValueError(f"{key} inconsistent rewrite counts")
        if key in merges:
            target = merges[key]["totals"]
            sums = dict(zip(EDITS, np.sum(row["rewrites"], axis=0), strict=True))
            app = cache_totals(row["branches"])
            sums.update(
                append_prefix=app["previous_ids"],
                append_removed=app["rolled_back_ids"],
                append_rollbacks=app["changed"],
            )
            if any(target["final_" + k] != v for k, v in sums.items() if k != "flips"):
                raise ValueError(f"{key} differs from prior merge audit")
        if key in diagnostics:
            for j, group in enumerate(GROUPS):
                actual = cache_totals(row["public"][500 * j : 500 * (j + 1)])
                if any(actual[k] != v for k, v in diagnostics[key]["prompts"][group].items()):
                    raise ValueError(f"{key} differs from prior append probes")


def long_stats(data):
    """Paired document draws within each domain, preserving the four nested prompts."""
    rng = np.random.default_rng(42)
    draws = np.column_stack(
        [rng.choice(np.arange(i, i + PER_DOMAIN), (10000, PER_DOMAIN)) for i in range(0, N, PER_DOMAIN)]
    )
    counts = np.array([data["models"][k]["prompts"] for k in ROSTER]).reshape(len(ROSTER), len(WIDTHS), N)
    weights = np.zeros((len(draws), N), dtype=np.int64)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    totals = counts.sum(-1)
    samples = counts @ weights.T
    ref = ROSTER.index(DEFAULT)
    exact = np.ones(N * len(WIDTHS), dtype=bool)
    for row in data["models"].values():
        exact[row["audit"]["prompts"]["changed_indices"]] = False
    exact = exact.reshape(len(WIDTHS), N)
    results = {}
    for i, key in enumerate(ROSTER):
        results[key] = {}
        for j, width in enumerate(WIDTHS):
            values = counts[i, j]
            results[key][width] = {
                "total": int(totals[i, j]),
                "mean": round(float(values.mean()), 5),
                "exact_n": int(exact[j].sum()),
                "exact_total": int(values[exact[j]].sum()),
                "fit": int((values <= 4096).sum()),
                "shorter": int((values < counts[ref, j]).sum()),
                "saving": interval(
                    100 * (1 - totals[ref, j] / totals[i, j]), 100 * (1 - samples[ref, j] / samples[i, j])
                ),
            }
    return results


def paired_stats(models, rows, pairs):
    family, topics = family_matrix(rows, range(len(rows)))
    if len(family) != 90:
        raise ValueError("Unexpected template families")
    weights = resample(topics)
    words = family @ np.array([len(p.intact) for p in pairs])
    denominators = np.column_stack([words, family.sum(1), 2 * family.sum(1)])
    samples = weights @ denominators

    def metrics(record):
        _, new, kept, affected = np.asarray(record["rewrites"])[:, :4].T
        before, _, shared = np.asarray(record["branches"]).T
        removed = (before - shared).reshape(-1, 2).sum(1)
        return family @ np.column_stack([100 * affected, new - kept, removed])

    baseline = metrics(models[DEFAULT])
    out = {}
    for key in ROSTER:
        diff = metrics(models[key]) - baseline
        observed = diff.sum(0) / denominators.sum(0)
        draws = (weights @ diff) / samples
        out[key] = {
            k: interval(v, s)
            for k, v, s in zip(("words_pp", "prefill", "removed"), observed, draws.T, strict=True)
        }
    return out


def analyse(data):
    rows, pairs = synthetic()
    validate(data, rows, pairs)
    long = long_stats(data)
    paired = paired_stats(data["models"], rows, pairs)
    exclude = {i // 2 for row in data["models"].values() for i in row["audit"]["public"]["changed_indices"]}
    summary = {
        "sha256": digest(data),
        "models": {},
        "words": sum(len(p.intact) for p in pairs),
        "gaps": sum(1 for p in pairs for _ in gaps(p)),
        "equal": sum(not p.edits for p in pairs),
        "empty": sum(not p.common for p in pairs),
        "prompt_bytes": np.asarray(data["prompt_bytes"]).reshape(len(WIDTHS), N).sum(1).tolist(),
    }
    for key in ROSTER:
        row = data["models"][key]
        summary["models"][key] = {
            "label": name(key),
            "prompts": long[key],
            "paired": paired[key],
            "audit": {
                k: {m: v for m, v in sorted(a.items()) if m != "changed_indices"}
                for k, a in sorted(row["audit"].items())
            },
            "rewrites": cache_totals(row["rewrites"]),
            "branches": cache_totals(row["branches"]),
            "edits": dict(zip(EDITS, np.sum(row["rewrites"], axis=0).tolist(), strict=True)),
            "public": cache_totals(row["public"]),
            "exact_public": cache_totals([r for i, r in enumerate(row["public"]) if i not in exclude]),
            "groups": {g: cache_totals(row["public"][500 * i : 500 * (i + 1)]) for i, g in enumerate(GROUPS)},
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "external")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Verify reports offline from saved counts")
    modes.add_argument("--render", action="store_true", help="Rebuild reports from saved counts")
    args = parser.parse_args(argv)
    path = args.out / COUNTS
    fresh = not (args.check or args.render)
    data = benchmark(args.external_dir, args.inputs) if fresh else read_counts(path)
    summary = analyse(data)
    files = {
        "context.json": json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
        "context.md": markdown(summary),
        "context.svg": long_chart(summary),
        "context-cache.svg": cache_chart(summary),
    }
    if fresh:
        save(path, data)
    for filename, text in files.items():
        dest = args.out / filename
        payload = (text.rstrip() + "\n").encode()
        if args.check:
            if not dest.is_file() or dest.read_bytes() != payload:
                parser.error(f"Missing or changed {dest}")
        else:
            dest.write_bytes(payload)
    if args.check:
        print("Context reports match saved counts and prior RAI measurements.")


if __name__ == "__main__":
    main()

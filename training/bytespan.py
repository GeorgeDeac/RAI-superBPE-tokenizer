"""Fit information-guided SuperBPE tails. All language-model work ends at training."""

from __future__ import annotations

import hashlib
import heapq
import json
import shutil
from array import array
from collections import defaultdict
from itertools import islice

import numpy as np

from benchmarks.common import ROOT, sha, write
from rai_superbpe import B96, MODELS, load, load_path, normalize
from rai_superbpe.train_stage2 import EOS, allowed
from training.robust_pilot import FOLD, spans, transpose

RECOVERY = ROOT.parent / "results/audit/recovery"
OUT = ROOT / "out/research/bytespan"
PREFIX_SHA = "c0121691e3556fec328043121276b248d9e4c68784ac19ea4b10d49c43e7a2b5"
LM_DOCS, FIT_DOCS, LIMIT = 4096, 8192, 2048
CUTOFF, BUDGET, SUPPORT, SEEDS = 80_000, 16_000, 4, 2048
THRESHOLD, SEED_THRESHOLD = 3.0, 3.5
VARIANTS = {
    key: "SuperBPE B " + key.title() for key in ("frequency", "surprisal", "entropy", "combined", "seeded")
}


def partitions(recovery=RECOVERY):
    """Pin only the consumed prefix. Never consult evaluation data to fit a rule."""
    digest = hashlib.sha256()
    seen = set()
    splits = []
    with (recovery / "parts/ro.jsonl").open("rb") as stream:
        for size in (LM_DOCS, FIT_DOCS):
            rows = []
            for line in islice(stream, size):
                digest.update(line)
                text = normalize(json.loads(line)["t"])[:LIMIT]
                if text and text not in seen:
                    rows.append(text)
                    seen.add(text)
            splits.append(rows)
    if digest.hexdigest() != PREFIX_SHA:
        raise ValueError("Unexpected Romanian training prefix")
    return tuple(splits)


def fingerprint(rows):
    digest = hashlib.sha256()
    size = 0
    for row in rows:
        data = row.encode()
        size += len(data)
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return {"documents": len(rows), "bytes": size, "sha256": digest.hexdigest()}


def contexts(rows):
    """Pack up to three prior UTF-8 bytes, newest first in the low nine bits.

    Zero denotes padding, so even NUL is distinguishable from a document start.
    """
    chunks = [text.encode() for text in rows]
    target = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    starts = np.cumsum([0, *map(len, chunks)], dtype=np.int64)
    if not target.size or (np.diff(starts) == 0).any():
        raise ValueError("Expected nonempty documents")
    keys = np.zeros(len(target), dtype=np.int32)
    for distance in range(1, 4):
        keys[distance:] |= (target[:-distance].astype(np.int32) + 1) << (9 * (distance - 1))
        # Also works for consecutive one-byte documents.
        for offset in range(distance):
            positions = starts[:-1] + offset
            keys[positions[positions < len(keys)]] &= ~(511 << (9 * (distance - 1)))
    return keys, target, starts


class ByteLM:
    """A causal interpolated four-gram. Each table includes all 256 outcomes."""

    def __init__(self, rows):
        context, target, _ = contexts(rows)
        self.tables = []
        for order in range(4):
            mask = (1 << (9 * order)) - 1
            keys, ids = np.unique(context & mask, return_inverse=True)
            counts = np.bincount(ids * 256 + target, minlength=len(keys) * 256)
            probs = counts.reshape(-1, 256).astype(np.float64)
            if order:
                # Eight pseudo-observations distributed according to the suffix model.
                prior_keys, prior, _ = self.tables[-1]
                parent = np.searchsorted(prior_keys, keys & (mask >> 9))
                probs += 8 * prior[parent]
            else:
                probs += 0.5
            probs /= probs.sum(axis=1, keepdims=True)
            entropy = -(probs * np.log2(probs)).sum(axis=1)
            self.tables.append((keys, probs, entropy))

    def score(self, rows):
        context, target, starts = contexts(rows)
        surprise = np.empty(len(target), "<f4")
        entropy = np.empty_like(surprise)
        remaining = np.arange(len(target))
        for order in reversed(range(len(self.tables))):
            keys, probs, uncertainty = self.tables[order]
            codes = context[remaining] & ((1 << (9 * order)) - 1)
            indices = np.searchsorted(keys, codes).clip(max=len(keys) - 1)
            hit = keys[indices] == codes
            where, found = remaining[hit], indices[hit]
            surprise[where] = -np.log2(probs[found, target[where]])
            entropy[where] = uncertainty[found]
            remaining = remaining[~hit]
        return {"surprisal": surprise, "entropy": entropy, "offsets": starts}


def admission(signal, threshold=THRESHOLD):
    """ByteSpan's combined constraint. The first byte of a span is unconstrained."""
    return np.r_[False, (signal[1:] < threshold) | (signal[1:] < signal[:-1])]


def encode_training(model, rows):
    """Preserve byte positions and edit survival of aligned, frozen stage-one IDs."""
    ids, folded, swapped = array("I"), bytearray(), bytearray()
    encoder = model._raw
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        views = (batch, [t.translate(FOLD) for t in batch], [transpose(t) for t in batch])
        clean, plain, typos = [encoder.encode_batch(v, add_special_tokens=False) for v in views]
        for text, original, f, t in zip(batch, clean, plain, typos, strict=True):
            if b"".join(map(model._pieces.__getitem__, original.ids)) != text.encode():
                raise ValueError("Stage one changed training bytes")
            ids.extend(original.ids)
            ids.append(EOS)
            reference = spans(original)
            for flags, view in ((folded, f), (swapped, t)):
                edited = set(spans(view))
                flags.extend(item not in edited for item in reference)
                flags.append(0)
    return {"ids": np.asarray(ids), "folded": np.frombuffer(folded, "u1"), "swapped": np.frombuffer(swapped, "u1")}


def prepare(recovery=RECOVERY, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    training, rows = partitions(recovery)
    lm = ByteLM(training)
    print("Byte LM contexts by order", [len(t[0]) for t in lm.tables], flush=True)
    cache = lm.score(rows)
    np.savez(out / "signals.npz", **cache)
    model = load(B96, normalization="literal")
    encoded = encode_training(model, rows)
    np.savez(out / "stage1.npz", **encoded)
    evidence = {
        "prefix_sha256": PREFIX_SHA,
        "lm": fingerprint(training),
        "fit": fingerprint(rows),
        "stage1_sha256": model.manifest["stage1_sha256"],
        "contexts": [len(t[0]) for t in lm.tables],
        "signals": {
            key: {
                "sha256": hashlib.sha256(cache[key]).hexdigest(),
                "mean_bits": float(cache[key].mean(dtype=float)),
            }
            for key in ("surprisal", "entropy")
        },
        "stage1_tokens": len(encoded["ids"]) - len(rows),
    }
    write(out / "training.json", evidence)
    return evidence


def prefix_counts(flags):
    return np.r_[np.int32(0), np.cumsum(flags, dtype=np.int32)]


def fit_rules(variant, pieces, encoded, signals, *, budget=BUDGET, support=SUPPORT, seeds=SEEDS):
    """Greedy ranked merges with stale upper bounds, as in superbpe_train.rs.

    All weights are nonnegative, fixed functions of the raw interval. After
    creation a pair can only lose occurrences, so lazily recomputing its score
    on pop gives the same answer as rescanning after every merge.
    """
    if variant not in VARIANTS or support < 1 or budget < 1:
        raise ValueError("Invalid training recipe")
    if variant == "seeded" and not 0 < seeds < budget:
        raise ValueError("The seeded fit needs both predictable and frequency merges")
    pieces = list(pieces)
    eligible = [allowed(i, b.decode(errors="replace")) for i, b in enumerate(pieces)]
    known = set(pieces)
    original = encoded["ids"]
    ends = original == EOS
    if not ends[-1] or np.any((original < 128) & ~ends):
        raise ValueError("Expected untrusted text with one EOS per document")
    widths = np.array(list(map(len, pieces)), dtype=np.int32)
    widths[EOS] = 0
    offsets = prefix_counts(widths[original])
    if not np.array_equal(offsets[1:][ends], signals["offsets"][1:]):
        raise ValueError("Signals and stage-one byte offsets disagree")
    # Prefix sums give the number of admitted interior bytes in O(1), even
    # when either parent spans several other rules or crosses a word break.
    signal = signals["entropy" if variant == "entropy" else "surprisal"]
    if len(signal) != offsets[-1] or not np.isfinite(signal).all():
        raise ValueError("Invalid byte cache")
    accepted = prefix_counts(admission(signal, SEED_THRESHOLD if variant == "seeded" else THRESHOLD))
    after = array("i", accepted[offsets].tobytes())
    first = array("i", accepted[np.minimum(offsets + 1, len(signal))].tobytes())
    folded = array("i", prefix_counts(encoded["folded"]).tobytes())
    swapped = array("i", prefix_counts(encoded["swapped"]).tobytes())
    documents = array("i", np.cumsum(ends, dtype=np.int32).tobytes())
    ids = array("I", original.astype(np.uint32, copy=False).tobytes())
    prev = array("i", np.arange(-1, len(ids) - 1, dtype=np.int32).tobytes())
    nxt = array("i", np.arange(1, len(ids) + 1, dtype=np.int32).tobytes())
    rules, heap = [], []
    recipe = variant

    def enqueue(a, b, positions):
        if len(positions) < support:
            return
        width = len(pieces[a]) + len(pieces[b]) - 1
        if recipe == "frequency":
            score = len(positions)
        elif recipe == "seeded":
            # Only occurrences contained in one uninterrupted predictable
            # run vote for a seed. Once ranked, a rule applies everywhere.
            score = sum(after[nxt[nxt[i]]] - first[i] == width for i in positions)
            if score < support:
                return
        else:
            score = len(positions) + sum(after[nxt[nxt[i]]] - first[i] for i in positions) / width
            if recipe == "combined":
                score += sum(folded[i] == folded[nxt[nxt[i]]] for i in positions) / 2
                score += sum(swapped[i] == swapped[nxt[nxt[i]]] for i in positions) / 2
        heapq.heappush(heap, (-score, a, b, positions))

    def rebuild():
        # Stable grouping preserves the left-to-right order of overlapping pairs.
        heap.clear()
        current = np.frombuffer(ids, dtype=np.uint32)
        live = np.flatnonzero(current)
        ok = np.asarray(eligible)[current[live]]
        at = live[:-1][ok[:-1] & ok[1:]]
        keys = current[at].astype(np.int64) << 32 | current[np.frombuffer(nxt, np.int32)[at]]
        order = np.argsort(keys, kind="stable")
        at = at[order]
        keys = keys[order]
        cuts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1, len(keys)]
        for i in np.flatnonzero(np.diff(cuts) >= support):
            start, end = cuts[i : i + 2]
            key = int(keys[start])
            enqueue(key >> 32, key & 0xFFFFFFFF, at[start:end].tolist())

    rebuild()
    seed_votes = []
    while len(rules) < budget:
        if recipe == "seeded" and len(rules) == seeds:
            recipe = "frequency"
            rebuild()  # Include pairs with no predictable occurrences.
        if not heap:
            raise ValueError("Insufficient supported pairs")
        negative, a, b, positions = heapq.heappop(heap)
        live = [i for i in positions if ids[i] == a and ids[nxt[i]] == b]
        if len(live) != len(positions):
            enqueue(a, b, live)
            continue
        docs = len({documents[i] for i in live})
        piece = pieces[a] + pieces[b]
        if docs < support or piece in known:
            continue
        if recipe == "seeded":
            seed_votes.append(-negative)
        new = len(pieces)
        pieces.append(piece)
        eligible.append(True)
        known.add(piece)
        applied = []
        for i in live:
            if ids[i] != a:  # Consumed in an overlapping (a, a) pair.
                continue
            j = nxt[i]
            ids[i], ids[j] = new, 0
            nxt[i] = nxt[j]
            prev[nxt[i]] = i
            applied.append(i)
        rules.append((a, b, len(live), docs, len(applied)))
        around = defaultdict(list)
        for i in applied:
            left, right = ids[prev[i]], ids[nxt[i]]
            if eligible[left] and left != new:
                around[left, new].append(prev[i])
            if eligible[right]:
                around[new, right].append(i)
        for (left, right), locations in around.items():
            enqueue(left, right, locations)
    return rules, seed_votes


def fit(out=OUT, variants=VARIANTS):
    info = json.loads((out / "training.json").read_bytes())
    base = load(B96, normalization="literal")
    pieces = [base._pieces[i] for i in range(CUTOFF)]
    if info["stage1_sha256"] != base.manifest["stage1_sha256"] or base.cutoff != CUTOFF:
        raise ValueError("Wrong stage-one model")
    with np.load(out / "stage1.npz") as data, np.load(out / "signals.npz") as raw:
        encoded, signals = dict(data), dict(raw)
    for key, stats in info["signals"].items():
        if hashlib.sha256(signals[key]).hexdigest() != stats["sha256"]:
            raise ValueError(f"Damaged {key} cache")
    for variant in variants:
        name = VARIANTS[variant]
        rules, votes = fit_rules(variant, pieces, encoded, signals)
        folder = out / variant
        folder.mkdir(exist_ok=True)
        shutil.copyfile(MODELS / B96 / "stage1.json", folder / "stage1.json")
        table = folder / "rules.tsv"
        table.write_bytes("".join("\t".join(map(str, row)) + "\n" for row in rules).encode())
        manifest = {
            "name": name,
            "stage1_sha256": info["stage1_sha256"],
            "rules_sha256": sha(table),
            "cutoff": CUTOFF,
            "rules": BUDGET,
            "vocab": CUTOFF + BUDGET,
            "min_documents": SUPPORT,
            "documents": info["fit"]["documents"],
            "train_sha256": info["fit"]["sha256"],
            "replacements": sum(r[-1] for r in rules),
            "seed_rules": len(votes),
            "seed_votes": sum(votes),
            "min_seed_votes": min(votes, default=0),
        }
        write(folder / "manifest.json", manifest)
        model = load_path(folder, backend="portable")
        if model.rules != [r[:2] for r in rules]:
            raise ValueError("Incompatible checkpoint")
        print(name, manifest["replacements"], "replacements", flush=True)

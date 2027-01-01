"""Refit exactly 512 regional rules after a 1,280-ID SuperBPE B Unicode upgrade."""

import shutil
from collections import defaultdict
from fractions import Fraction
from heapq import heapify, heappop, heappush
from itertools import pairwise
from pathlib import Path

from benchmarks.common import read, sha
from rai_superbpe import load_path
from training.regional import BASE, VOCAB, _json, _sha
from training.regional_fit import interleave, ranked
from training.regional_prepare import CORPUS, LANGS, REPORT, samples

SIZE, BUDGET, FLOOR = 97_792, 512, 48
MODES = ("equal", "fragmentation", "savings", "minimum", "shared")


def training_sample(corpus=CORPUS, download=False):
    """Use exactly the original mixed articles, in the original order."""
    data = samples(corpus, download)["mixed"]
    spec = read(VOCAB)
    if spec["sources_sha256"] != sha(REPORT / "sources.json"):
        raise ValueError("Regional source lock changed")
    for lang in LANGS:
        if _sha(_json(data[lang])) != spec["training"]["mixed"][lang]["sha256"]:
            raise ValueError(f"Different regional articles for {lang}")
    return data


def _splits(text, ids, pieces):
    """Count token boundaries strictly inside letter runs, even inside a scalar."""
    boundaries = set()
    offset = 0
    for token in ids:
        offset += len(pieces[token])
        boundaries.add(offset)
    offset = letters = splits = 0
    previous = False
    for ch in text:
        end = offset + len(ch.encode())
        letter = ch.isalpha()
        if letter:
            letters += 1
            splits += previous and offset in boundaries
            splits += sum(i in boundaries for i in range(offset + 1, end))
        previous = letter
        offset = end
    return letters, splits


def _gains(positions, blocked, *, apply=False):
    """Each position consumes two source IDs. Earlier merges and leftmost ties win."""
    gains = [0] * len(LANGS)
    last = -2
    for language, i in positions:
        if i <= last or blocked[i] or blocked[i + 1]:
            continue
        last = i + 1
        gains[language] += 1
        if apply:
            blocked[i] = blocked[i + 1] = 1
    return gains


def _apportion(weights, budget=BUDGET):
    """Largest remainders with ties in the original rotation order."""
    total = sum(weights.values())
    if total <= 0 or min(weights.values()) < 0:
        raise ValueError("Expected nonnegative allocation weights with a positive sum")
    shares = {k: Fraction(w * budget, total) for k, w in weights.items()}
    slots = {k: int(x) for k, x in shares.items()}
    for k in sorted(weights, key=lambda k: slots[k] - shares[k])[:budget - sum(slots.values())]:
        slots[k] += 1
    return slots


def allocation(mode, signals):
    if mode == "fragmentation":
        return _apportion({k: Fraction(v["splits"], v["letters"]) for k, v in signals.items()})
    if mode == "savings":
        return _apportion({k: v["pilot_savings"] for k, v in signals.items()})
    if mode in ("minimum", "shared"):
        return dict.fromkeys(LANGS, FLOOR)
    if mode == "equal":
        return _apportion(dict.fromkeys(LANGS, 1))
    raise ValueError(f"Expected mode in {MODES}")


def _rotate(existing, queues, slots):
    """Skip used surfaces within each turn, stopping a language at its target."""
    limit = sum(slots.values())
    if slots == _apportion(dict.fromkeys(queues, 1), limit):
        rows = interleave(existing, {k: iter(q) for k, q in queues.items()}, limit)
        if [r[2] for r in rows] != (list(queues) * max(slots.values()))[:limit]:
            raise ValueError("Insufficient supported pairs to guarantee every turn")
        return rows
    seen, selected = set(existing), []
    pending = {k: iter(q) for k, q in queues.items()}
    for turn in range(max(slots.values())):
        for lang, queue in pending.items():
            if turn >= slots[lang]:
                continue
            for surface, a, b, docs, count in queue:
                if surface not in seen:
                    seen.add(surface)
                    selected.append([a, b, lang, docs, count])
                    break
            else:
                raise ValueError(f"Insufficient eligible pairs in {lang}")
    return selected


def _score(gains, reward):
    total = sum(gains)
    return total + (total - max(gains) if reward else 0)


def _fill(mode, rows, pieces, candidates, positions, length):
    """Greedy marginal savings. Blocked occurrences can only lower a heap key."""
    blocked = bytearray(length)
    used = set()
    for row in rows:
        a, b = row[:2]
        used.add(pieces[a] + pieces[b])
        row.append(_gains(positions[a, b], blocked, apply=True))
    if len(rows) == BUDGET:
        return rows
    reward = mode == "shared"
    heap = [(-_score(_gains(indices, blocked), reward), pair) for pair, indices in positions.items()]
    heapify(heap)
    while heap and len(rows) < BUDGET:
        bound, pair = heappop(heap)
        a, b = pair
        surface = pieces[a] + pieces[b]
        if surface in used:
            continue
        gains = _gains(positions[pair], blocked)
        score = _score(gains, reward)
        if not score:
            continue
        if -score != bound:
            heappush(heap, (-score, pair))
            continue
        # Attribute the nomination to the largest eligible contributor only.
        support = candidates[pair]
        lang = max(support, key=lambda k: gains[LANGS.index(k)])
        used.add(surface)
        rows.append([a, b, lang, *support[lang], _gains(positions[pair], blocked, apply=True)])
    if len(rows) != BUDGET:
        raise ValueError("Insufficient supported pairs")
    return rows


def fit(source, groups, modes=MODES):
    """Only training articles enter the rankings, signals and marginal gains."""
    tok = load_path(source, normalization="literal")
    if (tok.get_vocab_size() != SIZE or tok.coverage is not None
            or tok.manifest.get("unicode_upgrade", {}).get("extra") != 1280
            or tok.manifest["stage1_sha256"] != read(BASE / "manifest.json")["stage1_sha256"]):
        raise ValueError("Expected a 97,792-ID SuperBPE B Unicode upgrade")
    existing = set(tok._pieces.values())
    queues = {k: [r for r in ranked(tok, groups[k]) if r[0] not in existing] for k in LANGS}
    candidates = defaultdict(dict)
    for lang, queue in queues.items():
        for _, a, b, docs, count in queue:
            candidates[a, b][lang] = (docs, count)

    signals, positions = {}, defaultdict(list)
    offset = 0
    for index, lang in enumerate(LANGS):
        letters = splits = tokens = 0
        texts = [t for _, t in groups[lang]]
        for text, ids in zip(texts, tok.raw_batch(texts), strict=True):
            n, m = _splits(text, ids, tok._pieces)
            letters += n
            splits += m
            tokens += len(ids)
            for i, pair in enumerate(pairwise(ids), offset):
                if pair in candidates:
                    positions[pair].append((index, i))
            offset += len(ids) + 1  # Separate articles for overlap checks.
        signals[lang] = {"letters": letters, "splits": splits, "tokens": tokens}

    for index, lang in enumerate(LANGS):
        pilot = interleave(existing, {lang: iter(queues[lang])}, BUDGET // len(LANGS))
        blocked = bytearray(offset)
        signals[lang]["pilot_savings"] = sum(
            _gains(positions[a, b], blocked, apply=True)[index] for a, b, *_ in pilot
        )
    rules = {}
    for mode in modes:
        rows = _rotate(existing, queues, allocation(mode, signals))
        rules[mode] = _fill(mode, rows, tok._pieces, candidates, positions, offset)
    training = {
        lang: {"articles": len(rows), "characters": sum(len(t) for _, t in rows),
               "bytes": sum(len(t.encode()) for _, t in rows), "sha256": _sha(_json(rows))}
        for lang, rows in groups.items()
    }
    return {
        "source_manifest_sha256": sha(Path(source) / "manifest.json"),
        "source_rules_sha256": tok.manifest["rules_sha256"],
        "training": training, "signals": signals,
        "columns": ["left", "right", "language", "articles", "occurrences", "savings_by_language"],
        "languages": list(LANGS), "rules": rules,
    }


def tsv(rows):
    # Measured support is stored separately from the original learner's counts.
    return "".join(f"{a}\t{b}\t0\t0\t0\n" for a, b, *_ in rows).encode()


def write_checkpoint(source, destination, mode, spec):
    """Materialize an already fitted arm without mapping IDs between sources."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    meta = read(source / "manifest.json")
    rows = spec["rules"][mode]
    if (sha(source / "manifest.json") != spec["source_manifest_sha256"]
            or sha(source / "rules.tsv") != spec["source_rules_sha256"]
            or sha(source / "stage1.json") != meta["stage1_sha256"] or len(rows) != BUDGET):
        raise ValueError("Fit and source differ")
    rules = (source / "rules.tsv").read_bytes().rstrip(b"\n") + b"\n" + tsv(rows)
    meta["regional"] = {
        "source_manifest_sha256": spec["source_manifest_sha256"], "source_rules_sha256": meta["rules_sha256"],
        "source_vocab": SIZE, "extra": BUDGET, "arm": mode, "zero_counts_from_id": SIZE,
        "training_sha256": _sha(_json(spec["training"])), "vocab_sha256": _sha(_json(rows)),
    }
    meta.update(vocab=SIZE + BUDGET, rules=SIZE + BUDGET - meta["cutoff"], rules_sha256=_sha(rules),
                min_documents=0)
    alignment = source / "alignment.json"
    if alignment.exists() or (source / "fit_to_aligned.json").exists():
        perm = _json(load_path(source, aligned=True).perm + list(range(SIZE, SIZE + BUDGET)))
        info = _json({"rules_sha256": meta["rules_sha256"], "permutation_sha256": _sha(perm),
                      "source_alignment_sha256": sha(alignment)})
    destination.mkdir(parents=True)
    shutil.copyfile(source / "stage1.json", destination / "stage1.json")
    (destination / "rules.tsv").write_bytes(rules)
    if alignment.exists():
        (destination / "fit_to_aligned.json").write_bytes(perm)
        (destination / "alignment.json").write_bytes(info)
    (destination / "manifest.json").write_bytes(_json(meta))
    return destination


def extend_checkpoint(source: Path, destination: Path, mode="shared", *, corpus=CORPUS) -> Path:
    """Refit on the pinned Wikipedia excerpts for the supplied 97,792-ID checkpoint."""
    if mode not in MODES:
        raise ValueError(f"Expected mode in {MODES}")
    if Path(destination).exists():
        raise FileExistsError(destination)
    spec = fit(source, training_sample(corpus), (mode,))
    return write_checkpoint(source, destination, mode, spec)

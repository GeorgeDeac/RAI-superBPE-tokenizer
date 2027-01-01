"""Fit the optional 1,280-row Unicode tail on training-only fragment counts."""
from __future__ import annotations

import heapq
import json
import shutil
import unicodedata
from collections import Counter
from hashlib import sha256
from itertools import chain, islice
from pathlib import Path

from benchmarks.common import ROOT, read, sha, texts
from rai_superbpe import UNICODE, load_path, normalize
from rai_superbpe.runtime import _complete, _data_folder
from rai_superbpe.train_mix import Holdouts
from training.unicode_upgrade import BASE, SOURCE, _digest, _json, extension_rules

REPORT = ROOT / "reports/optimized-unicode"
CHECKPOINT = ROOT / "out/research/optimized-unicode"
EXTRA = 1280
DOCUMENTS = {"ro": 8192, "en_edu": 2048, "code": 2048, "maths": 2048}
WIDTH = 4096


def _offsets(path, expected):
    """Keep only lowest-hash line offsets, with a bounded reserve for exclusions."""
    queues = {k: [] for k in DOCUMENTS}
    digest = sha256()
    offset = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            source = "ro" if path.name == "ro.jsonl" else Path(json.loads(line)["s"]).parent.name
            queue = queues[source]
            key = (-int.from_bytes(sha256(b"unicode-v1\0" + line).digest(), "big"), -offset)
            if len(queue) < DOCUMENTS[source] * 2:
                heapq.heappush(queue, key)
            else:
                heapq.heappushpop(queue, key)
            offset += len(line)
    if digest.hexdigest() != expected:
        raise ValueError(f"Different training partition {path.name}")
    return {k: [-offset for _, offset in sorted(q, reverse=True)] for k, q in queues.items() if q}


def sample(parts, heldout):
    """The recovery parts exclude public, web and English holdouts. Screen the other two."""
    lock = read(ROOT / "data/training.json")
    extra = [heldout / f"{name}.jsonl" for name in ("code", "maths")]
    if any(sha(p) != lock["holdout_sha256"][p.name] for p in extra):
        raise ValueError("Different exclusion inputs")
    reject = Holdouts(chain.from_iterable(map(texts, extra)))
    rows, seen, sources = [], set(), {}
    for name in ("ro.jsonl", "other.jsonl"):
        path = parts / name
        offsets = _offsets(path, lock["parts_sha256"][name])
        with path.open("rb") as stream:
            for group, positions in offsets.items():
                docs = overlaps = duplicates = chars = 0
                digest = sha256()
                for pos in positions:
                    stream.seek(pos)
                    text = json.loads(stream.readline())["t"]
                    if reject(text):
                        overlaps += 1
                        continue
                    clip = normalize(text)[:WIDTH]
                    data = clip.encode()
                    key = sha256(data).digest()
                    if not clip or key in seen:
                        duplicates += 1
                        continue
                    seen.add(key)
                    rows.append(clip)
                    digest.update(len(data).to_bytes(8, "big") + data)
                    docs += 1
                    chars += len(clip)
                    if docs == DOCUMENTS[group]:
                        break
                sources[group] = {"docs": docs, "characters": chars, "excluded": overlaps,
                                      "duplicate_or_empty": duplicates, "sha256": digest.hexdigest()}
    if {s: r["docs"] for s, r in sources.items()} != DOCUMENTS:
        raise ValueError("Insufficient disjoint training documents")
    return rows, sources


def observations(tok, rows):
    """Count all literal UTF-8 prefix paths in the emitted IDs, once per start position."""
    pieces = tok._pieces
    partial = {i for i, p in pieces.items() if not _complete(p)}
    starts = {i for i in partial if i < tok.cutoff and pieces[i].removeprefix(b" ")[0] >= 0xC2}
    tails = {i for i in partial if i < tok.cutoff and all(0x80 <= b < 0xc0 for b in pieces[i])}
    counts, support = Counter(), Counter()
    tokens = fragments = 0
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        for text, ids in zip(batch, tok.raw_batch(batch, normalized=True), strict=True):
            if min(ids) < 128 or tok.decode(ids, False) != text:
                raise ValueError("Invalid training encoding")
            tokens += len(ids)
            seen = set()
            for j, first in enumerate(ids):
                if first not in partial:
                    continue
                fragments += 1
                if first not in starts:
                    continue
                for k in range(j + 1, min(len(ids), j + 4)):
                    if ids[k] not in tails:
                        break
                    path = tuple(ids[j:k + 1])
                    counts[path] += 1
                    seen.add(path)
            support.update(seen)
    return {"tokens": tokens, "partial": fragments,
                "paths": [[list(p), counts[p], support[p]] for p in sorted(counts)]}


def original(tok):
    """Translate the existing upgrade back to paths of frozen atoms."""
    paths = {}
    for i, (left, right, family) in enumerate(islice(extension_rules(tok), EXTRA), BASE):
        path = paths.get(left, (left,)) + (right,)
        paths[i] = path
        yield path, family


def _protected(family, form):
    # Keep whole old inventories, even when rare in the recovered training mix.
    code = ord(form[-1])
    return (family in {"emoji", "regional"}
            or family == "science" and 0x370 <= code <= 0x3ff
            or family == "scripts" and 0x590 <= code <= 0x97f)


def _chain(path):
    return [path[:i] for i in range(2, len(path) + 1)]


def _eligible(tok, stats):
    """Admit observed bare and space-prefixed forms that are reachable in isolation."""
    existing = set(tok._pieces.values())
    forms = {}
    for path in stats:
        parts = [tok._pieces[i] for i in path]
        data = b"".join(parts)
        if not _complete(data) or any(b"".join(parts[:k]) in existing for k in range(2, len(parts) + 1)):
            continue
        form = data.decode()
        ch = form.removeprefix(" ")
        if (len(ch) == 1 and ch != "\ufffd" and normalize(ch) == ch
                and (ch == "\u200d" or not unicodedata.category(ch).startswith("C"))):
            forms[path] = form
    for path, ids in zip(forms, tok.raw_batch(list(forms.values())), strict=True):
        if tuple(ids) == path:
            yield path


def _rank(stats, selected, candidates, budget):
    """Greedy marginal gain per paid ID. Prefix gains include all their descendants."""
    pending = {}
    for path in candidates:
        if path not in selected:
            pending[path] = [p for p in _chain(path) if p not in selected]

    def priority(path):
        unpaid = pending[path]
        # A partial output removes one fragment. A complete output removes two.
        benefit = sum((1 + (p == path)) * (stats[p][0] + 4 * stats[p][1]) for p in unpaid)
        frequency, docs = stats[path]
        # At most three new rows for a four-byte scalar. Six makes division exact.
        return -(6 * benefit // len(unpaid)), -docs, -frequency, len(unpaid), path

    while budget:
        best = min((p for p, cost in pending.items() if len(cost) <= budget), key=priority, default=None)
        if best is None:
            raise ValueError("Too few supported scalar paths for the fixed budget")
        chain = pending.pop(best)
        for path in chain:
            selected[path] = "ranked"
        budget -= len(chain)
        if len(chain) > 1:
            for path, cost in pending.items():
                pending[path] = [p for p in cost if p not in selected]


def allocate(tok, training, *, diagnostic=()):
    """Select original protections first. Only the diagnostic can force additional forms."""
    stats = {tuple(p): (n, d) for p, n, d in training["paths"]}
    selected = {}
    for path, family in original(tok):
        data = b"".join(map(tok._pieces.__getitem__, path))
        if _complete(data) and _protected(family, data.decode()):
            for prefix in _chain(path):
                selected.setdefault(prefix, family)
    if diagnostic:
        for ids in tok.raw_batch(diagnostic):
            if any(_complete(tok._pieces[i]) for i in ids):
                continue
            for prefix in _chain(tuple(ids)):
                selected.setdefault(prefix, "diagnostic")
    if len(selected) > EXTRA:
        raise ValueError("Protections exceed the upgrade budget")
    _rank(stats, selected, _eligible(tok, stats), EXTRA - len(selected))
    ids = {p: i for i, p in enumerate(selected, BASE)}
    return {"base": UNICODE, "manifest_sha256": sha(SOURCE / "manifest.json"),
                "training_sha256": _digest(_json(training)), "diagnostic": bool(diagnostic),
                "columns": ["left", "right", "selection"],
                "rules": [[ids.get(p[:-1], p[0]), p[-1], reason] for p, reason in selected.items()]}


def _validate(tok, spec):
    if (spec["base"] != UNICODE or spec["manifest_sha256"] != sha(SOURCE / "manifest.json")
            or len(spec["rules"]) != EXTRA):
        raise ValueError("Unexpected source or Unicode budget")
    parent = read(SOURCE / "manifest.json")
    if (tok.get_vocab_size() != BASE or tok.manifest["stage1_sha256"] != parent["stage1_sha256"]
            or tok.coverage != "unicode" or tok.manifest["coverage"]["pairs"] != parent["coverage"]["pairs"]):
        raise ValueError("Expected SuperBPE B Unicode with the frozen 512 pairs")
    pieces = tok._pieces.copy()
    existing = set(pieces.values())
    forms, paths = {}, {}
    for i, (a, b, _) in enumerate(spec["rules"], BASE):
        if not ((128 <= a < tok.cutoff or BASE <= a < i) and 128 <= b < tok.cutoff
                and not _complete(pieces[a]) and not _complete(pieces[b])):
            raise ValueError(f"Expected two partial pieces at ID {i}")
        data = pieces[a] + pieces[b]
        if data in existing:
            raise ValueError(f"Duplicate byte surface at ID {i}")
        existing.add(data)
        pieces[i] = data
        paths[i] = paths.get(a, [a]) + [b]
        if _complete(data):
            form = data.decode()
            if len(form.removeprefix(" ")) != 1 or normalize(form) != form:
                raise ValueError(f"Invalid scalar at ID {i}")
            forms[form] = paths[i]
    if tok.raw_batch(list(forms)) != list(forms.values()):
        raise ValueError("Unreachable complete scalar")
    used = {a for a, _, _ in spec["rules"]}
    if any(not _complete(pieces[i]) and i not in used for i in paths):
        raise ValueError("Unused prefix in optimized tail")


def _materialize(source, destination, spec):
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    tok = load_path(source, backend="portable")
    _validate(tok, spec)
    meta = tok.manifest.copy()
    coverage = meta.pop("coverage")
    folder = _data_folder(source)
    # As in the original upgrade, put all 512 frozen pairs before any new ranks.
    data = (folder / "rules.tsv").read_bytes()
    if not data.endswith(b"\n"):
        data += b"\n"
    pairs = coverage["pairs"] + [[a, b] for a, b, _ in spec["rules"]]
    data += "".join(f"{a}\t{b}\t0\t0\t0\n" for a, b in pairs).encode()
    meta["unicode_upgrade"] = {
        "source_manifest_sha256": sha(source / "manifest.json"), "source_rules_sha256": meta["rules_sha256"],
        "source_min_documents": meta["min_documents"], "source_coverage": coverage, "source_vocab": BASE,
        "extra": EXTRA, "zero_counts_from_id": BASE - len(coverage["pairs"]),
        "families": dict(Counter(reason for _, _, reason in spec["rules"])),
        "optimized_sha256": _digest(_json(spec)), "diagnostic": spec["diagnostic"],
    }
    meta.update(vocab=BASE + EXTRA, rules=len(tok.rules) + EXTRA, min_documents=0, rules_sha256=_digest(data))
    alignment = folder / "alignment.json"
    if alignment.exists() or (folder / "fit_to_aligned.json").exists():
        aligned = load_path(source, aligned=True)
        perm = _json(aligned.perm + list(range(BASE, BASE + EXTRA)))
        info = _json({"rules_sha256": meta["rules_sha256"], "permutation_sha256": _digest(perm),
                          "source_alignment_sha256": sha(alignment)})
    destination.mkdir(parents=True)
    shutil.copyfile(folder / "stage1.json", destination / "stage1.json")
    (destination / "rules.tsv").write_bytes(data)
    if alignment.exists():
        (destination / "fit_to_aligned.json").write_bytes(perm)
        (destination / "alignment.json").write_bytes(info)
    (destination / "manifest.json").write_bytes(_json(meta))
    return destination


def extend_checkpoint(source: Path, destination: Path, *, report_dir: Path = REPORT) -> Path:
    """Build the training-ranked candidate offline. Never load the probe allocation."""
    spec = read(report_dir / "rules.json")
    if spec["diagnostic"] or any(reason == "diagnostic" for _, _, reason in spec["rules"]):
        raise ValueError("Diagnostic rules cannot be used for the research checkpoint")
    if spec["training_sha256"] != sha(report_dir / "training.json"):
        raise ValueError("Unicode rules do not match training.json")
    return _materialize(source, destination, spec)

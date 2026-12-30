"""Rebuild the two training samples from prefiltered RAI document streams."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryFile

from .text import normalize

# These are character shares. The historical stream consumes "other" in file order.
SHARES = {"ro70": {"ro": 70, "other": 30},
          "quota": {"ro_web": 65, "en_edu": 20, "code": 10, "maths": 5}}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text).casefold())


class Holdouts:
    """Exclude any 13-word overlap, with stricter matching for short held-outs."""

    def __init__(self, texts: Iterable[str]):
        self.grams = set()
        self.short = defaultdict(set)
        self.exact = set()
        for text in texts:
            w = _words(text)
            if len(w) >= 13:
                self.grams.update(tuple(w[i:i + 13]) for i in range(len(w) - 12))
            elif len(w) >= 6:
                self.short[len(w)].add(tuple(w))
            elif w:
                self.exact.add(tuple(w))

    def __call__(self, text: str) -> bool:
        if not (self.grams or self.short or self.exact):
            return False
        w = _words(text)
        if len(w) < 6:
            return tuple(w) in self.exact
        if self.grams and any(tuple(w[i:i + 13]) in self.grams for i in range(len(w) - 12)):
            return True
        return any(tuple(w[i:i + n]) in grams for n, grams in self.short.items()
                   for i in range(len(w) - n + 1))


def _records(parts: Path, group: str) -> Iterator[tuple[str, str]]:
    filename = "ro.jsonl" if group in ("ro", "ro_web") else "other.jsonl"
    with (parts / filename).open("rb") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("t", row.get("text"))
            source = row.get("s", row.get("source"))
            if not isinstance(text, str) or not isinstance(source, str):
                raise ValueError(f"Bad document in {filename}")
            if group in ("code", "en_edu", "maths"):
                if source != group and Path(source).parent.name != group:
                    continue
            if text:
                yield source, text


def _ro70(stream, targets: dict, used: Counter, skips: Counter):
    def take(name):
        for source, text in stream(name):
            if used[name] + len(text) > targets[name]:
                skips[name] += 1
                continue
            used[name] += len(text)
            yield source, text
            if targets[name] - used[name] <= targets[name] * 0.001:
                return

    for pair in zip_longest(take("ro"), take("other")):
        yield from (row for row in pair if row is not None)


def _quota(stream, targets: dict, used: Counter, skips: Counter, duplicates: Counter, tmp: Path):
    """Rank by seeded hash on disk, then fill the largest proportional deficit."""
    seen = set()
    offsets = {}
    with TemporaryFile(dir=tmp) as cache:
        for name in sorted(targets):
            rows = []
            for _, text in stream(name):
                data = text.encode()
                key = hashlib.sha256(data).digest()
                if key in seen:
                    duplicates[name] += 1
                    continue
                seen.add(key)
                rank = hashlib.sha256(b"42\0" + key).digest()
                rows.append((rank, len(text), cache.tell(), len(data)))
                cache.write(data)
            rows.sort(reverse=True)
            offsets[name] = rows
        total = sum(targets.values())
        emitted = 0
        while active := [s for s in sorted(targets) if targets[s] - used[s] > targets[s] * 0.001]:
            name = max(active, key=lambda s: targets[s] * emitted - used[s] * total)
            while offsets[name]:
                _, chars, start, size = offsets[name].pop()
                if used[name] + chars <= targets[name]:
                    break
                skips[name] += 1
            else:
                raise ValueError(f"Insufficient {name} text. Reached {used[name]} of {targets[name]} characters")
            cache.seek(start)
            yield name, cache.read(size).decode()
            used[name] += chars
            emitted += chars


def mix(parts: Path, recipe: str, budget: int, heldout: Iterable[str], dest: Path) -> dict:
    """Write source-labelled JSONL. The caller stages output in a temporary directory."""
    targets = {k: budget * pct // 100 for k, pct in SHARES[recipe].items()}
    if min(targets.values()) <= 0 or sum(targets.values()) != budget:
        raise ValueError("Choose a positive character budget divisible by 20 for quota or 10 for ro70")
    exclude = Holdouts(heldout)
    used, skipped, dropped, duplicate = Counter(), Counter(), Counter(), Counter()

    def stream(group):
        for source, text in _records(parts, group):
            if exclude(text):
                dropped[group] += 1
            else:
                yield source, text

    if recipe == "ro70":
        rows = _ro70(stream, targets, used, skipped)
    else:
        rows = _quota(stream, targets, used, skipped, duplicate, dest.parent)
    framed, file_hash = hashlib.sha256(), hashlib.sha256()
    documents, by_source = Counter(), Counter()
    with dest.open("wb") as out:
        for source, text in rows:
            data = text.encode()
            framed.update(len(data).to_bytes(8, "big"))
            framed.update(data)
            line = (json.dumps({"source": source, "text": text}, ensure_ascii=False) + "\n").encode()
            out.write(line)
            file_hash.update(line)
            documents[source] += 1
            by_source[source] += len(text)
    for name, target in targets.items():
        if target - used[name] > target * 0.001:
            raise ValueError(f"Insufficient {name} text. Reached {used[name]} of {target} characters")
    return dict(recipe=recipe, target=targets, actual=used, documents=documents, chars_by_source=by_source,
                oversize_skipped=skipped, duplicate_skipped=duplicate, dropped_docs=dropped,
                sample_sha256=framed.hexdigest(), sha256=file_hash.hexdigest())

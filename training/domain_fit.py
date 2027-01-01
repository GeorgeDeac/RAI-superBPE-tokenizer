"""Fit append-only B Domain vocabularies from training records alone."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from rai_superbpe import load
from rai_superbpe.domain import BASE, words

SUFFIX = re.compile(r"(?:urilor|ului|elor|ilor|urile|iilor|iile|ația|iunea|ățile|ând|ind|ate|ul)$")
TECH = re.compile(r"(?:metru|măsur|electr|convertiz|vibra|calibr|senzor|traduct|termocupl|mentenan|excentric)")
CODE = re.compile(r"_|[a-z][A-Z]|[a-zA-Z]\d")
TRACKS = ("technical", "code", "morphology", "mixed")
CONTROL_BUDGET = 256


def label(word, sources):
    """Training provenance and surface heuristics, not a morphological analyzer."""
    if sources["synthetic"] or TECH.search(word.casefold()):
        return "technical"
    if sources["code"] * 2 >= sum(sources.values()) or CODE.search(word):
        return "code"
    if (sources["ro_web"] or sources["wiki"]) and SUFFIX.search(word.casefold()):
        return "morphology"
    return "mixed"


def training_records(sample, proxy, records, hashes):
    for path, limit in ((sample, records), (proxy, None)):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for line in islice(f, limit):
                h.update(line)
                row = json.loads(line)
                source = row["source"] if limit else row["id"].split("-")[0]
                yield source, row["text"]
        hashes[path.name] = h.hexdigest()


def candidates(base, records, stats):
    counts, docs, sources, provenance = Counter(), Counter(), Counter(), defaultdict(Counter)
    for source, text in records:
        sources[source] += 1
        found = Counter()
        for start, _, word in words(text):
            if not 4 <= len(word) <= 48 or not any(c.isalpha() for c in word):
                continue
            surface = (" " if start and text[start - 1] == " " else "") + word
            found[surface] += 1
        counts.update(found)
        docs.update(found.keys())
        for surface in found:
            provenance[surface][source] += 1
    stats["records"] = dict(sources)
    existing = set(base._pieces.values())
    pool = sorted(w for w, n in docs.items() if n >= 3 and w.encode() not in existing)
    for i in range(0, len(pool), 1024):
        batch = pool[i:i + 1024]
        for w, ids in zip(batch, base.raw_batch(batch), strict=True):
            if len(ids) < 2:
                continue
            yield w, label(w.lstrip(), provenance[w]), docs[w], counts[w], len(ids)


def rank(pool, budget):
    # Interleave tracks; exhausted tracks donate their slots to the remaining ones.
    order = sorted(pool, key=lambda a: (-a[2] * (a[4] - 1), -a[3], a[0]))
    tracks = {name: [r for r in order if r[1] == name] for name in TRACKS}
    ranked = [row for i in range(budget) for bucket in tracks.values() for row in bucket[i:i + 1]]
    if len(ranked) < budget:
        raise ValueError(f"Only {len(ranked)} candidates, supply more training records")
    return ranked[:budget]


def fit(base, records, budget):
    if not 256 <= budget <= 4096:
        raise ValueError("Choose 256 to 4096 terms")
    stats = {}
    pool = list(candidates(base, records, stats))
    stats["eligible"] = dict(Counter(r[1] for r in pool))
    ranked = rank(pool, budget)
    controls = {
        "frequency": sorted(pool, key=lambda a: (-a[3], a[0]))[:CONTROL_BUDGET],
        "random": random.Random(42).sample(pool, CONTROL_BUDGET),
        **{f"without_{track}": rank([r for r in pool if r[1] != track], CONTROL_BUDGET)
           for track in TRACKS[:3]},
    }
    return dict(base=BASE, base_size=base.get_vocab_size(), stats=stats,
                terms=[r[0] for r in ranked], support_fields=["track", "documents", "frequency", "pieces"],
                support=[r[1:] for r in ranked],
                controls={k: [r[0] for r in v] for k, v in controls.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="65%% training mix JSONL")
    parser.add_argument("--proxy", type=Path, default=Path("out/domain/proxy/train.jsonl"))
    parser.add_argument("--records", type=int, default=8192)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("reports/domain/vocab.json"))
    args = parser.parse_args()
    base = load(BASE, normalization="literal")
    hashes = {}
    spec = fit(base, training_records(args.sample, args.proxy, args.records, hashes), args.budget)
    spec["training_sha256"] = hashes
    print(spec["stats"], hashes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(spec, ensure_ascii=False, separators=(",", ":")) + "\n",
                           encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

"""Reproducible, source-stratified data for the structured X comparison."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import random

from benchmarks import common as c, proxy
from rai_superbpe import normalize
from rai_superbpe import B96
from .xcodec import XTokenizer, discover, fit_policy

HERE = c.ROOT / "reports/x2"
DEFAULT_MIX = c.ROOT.parent / "results/audit/quota/sample.jsonl"
DEFAULT_EXTRA = c.ROOT.parent / "results/audit/recovery/eval"
SHARES = {"ro_web": 65, "en_edu": 20, "code": 10, "maths": 5}
DOMAINS = (*c.PUBLIC, "web", "en", "code", "maths")


def evaluation(extra):
    hashes = c.read(c.EXPERIMENT / "input_hashes.json")
    for d in DOMAINS[3:]:
        if c.sha(extra / (d+".jsonl")) != hashes[d]:
            raise ValueError(f"{d} input drift")
    data = c.domains(extra)
    protocol = replace(proxy.Protocol(), steps=0)
    samples, meta = proxy.sample_inputs({d:data[d] for d in DOMAINS[:4]}, (), protocol)
    expected = c.read(c.EXPERIMENT / "proxy.json")["inputs"]
    if any(v != expected[k] for k,v in meta.items() if k != "train"):
        raise ValueError("Romanian evaluation windows differ")
    other, details = proxy.sample_inputs({d:data[d] for d in DOMAINS[4:]}, (), protocol)
    samples.update(other)
    meta.update(details)
    del samples["train"], meta["train"]
    return data, samples, meta


def lengths(total=4096, width=380):
    """Integer byte allocations, with at most a one-byte adjustment per window."""
    if any(total * width * v % 100 for v in SHARES.values()):
        raise ValueError("Choose an exactly divisible byte budget")
    counts = {k: round(total*v/100) for k,v in SHARES.items()}
    if sum(counts.values()) != total:
        raise ValueError("Source counts must sum to the window budget")
    answer = {}
    for key, n in counts.items():
        low, plus = divmod(total*width*SHARES[key]//100, n)
        answer[key] = [low]*(n-plus) + [low+1]*plus
    return answer


def select(mix, blocked, seed=127):
    """One exact UTF-8 window per accepted document. No overlap between folds."""
    rng = random.Random(seed)
    windows = lengths()
    for lens in windows.values():
        rng.shuffle(lens)
    folds = [[], [], []]
    remaining = [Counter({k:v*20 for k,v in SHARES.items()}) for _ in range(2)]
    seen = {sha256(s.encode()).digest() for s in blocked}
    seen_windows = set(seen)
    with mix.open("rb") as f:
        for line in f:
            record = json.loads(line)
            source = record["source"]
            fold = next((i for i in range(2) if remaining[i][source]), 2)
            if fold == 2 and not windows[source]:
                continue
            doc = normalize(record["text"]).encode()
            key = sha256(doc).digest()
            if key in seen:
                continue
            seen.add(key)
            if fold < 2:
                remaining[fold][source] -= 1
                folds[fold].append((source, doc[:4096].decode(errors="ignore")))
            else:
                size = windows[source][-1]
                if len(doc) < size:
                    continue
                start = rng.randrange(len(doc)-size+1)
                try:
                    text = doc[start:start+size].decode()
                except UnicodeDecodeError:
                    continue
                digest = sha256(text.encode()).digest()
                if digest in seen_windows:
                    continue
                windows[source].pop()
                seen_windows.add(digest)
                folds[fold].append((source, text))
                if not any(windows.values()) and not any(map(sum, (r.values() for r in remaining))):
                    break
    if list(map(len, folds)) != [2000,2000,4096]:
        raise ValueError("Missing complete training folds")
    rng.shuffle(folds[2])
    return folds


def describe(rows):
    by_domain, docs = Counter(), Counter()
    digest = sha256()
    for key, text in rows:
        b = text.encode()
        by_domain[key] += len(b)
        docs[key] += 1
        digest.update(key.encode()+b"\0"+len(b).to_bytes(4,"little")+b)
    return dict(n=len(rows), bytes=sum(by_domain.values()), source_bytes=dict(by_domain),
                documents=dict(docs), sha256=digest.hexdigest())


def prepare(mix, extra, output, cache):
    expected = c.read(c.ROOT / "reports/context/quota.json")["sha256"]
    if c.sha(mix) != expected:
        raise ValueError("Expected the pinned 65% mixture")
    data, samples, meta = evaluation(extra)
    folds = select(mix, (t for part in (data,samples) for texts in part.values() for t in texts))
    print("Selected", describe(folds[-1]), flush=True)
    # Freeze the two modifier policies across the B96 and Unicode comparisons.
    spec, ranked = discover(XTokenizer(base_name=B96), (text for _,text in folds[0]))
    adaptive, counts = fit_policy(XTokenizer(spec, base_name=B96), [s for _,s in folds[1]])
    c.write(output/"learned.json", spec)
    c.write(output/"adaptive.json", adaptive)
    c.write(output/"data.json", dict(source_sha256=expected, evaluation=meta,
            folds={k:describe(rows) for k,rows in zip(("discovery","routing","training"),folds,strict=True)},
            suffixes=ranked, policy_counts=counts))
    c.write(cache/"windows.json", folds[-1])
    print("Learned", spec["endings"], "routing rules", len(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mix", type=Path, default=DEFAULT_MIX)
    p.add_argument("--extra", type=Path, default=DEFAULT_EXTRA)
    p.add_argument("--output", type=Path, default=HERE)
    p.add_argument("--cache", type=Path, default=c.ROOT/"out/x2")
    prepare(**vars(p.parse_args()))

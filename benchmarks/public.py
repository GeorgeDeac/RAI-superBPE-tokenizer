"""Evaluate shipped and optional tokenizer JSONs on the same Romanian documents."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import __version__, normalizers

from rai_superbpe import DEFAULT, display_name, EXTERNAL, SuperBPE, available, load, load_path, normalize, raw_batch

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ROOT / "data/controls"
EXTRA = json.loads((CONTROLS / "checksums.json").read_bytes())
DOMAINS = ("wiki", "books", "legal")
PATCH = "neurograf-80k-mapped"
COLLAPSE = re.compile(r"[ \t\u00a0]{2,}")
TRIPLES = [f"{i:03d}" for i in range(1000)]


def roster(include_external):
    return [*available(), *EXTRA, *([*EXTERNAL, PATCH] if include_external else [])]


def extend(snapshot, previous, *, packaged=False):
    """Append measured rows only if the two deterministic runs form one complete panel."""
    if {**snapshot, "models": {}} != {**previous, "models": {}}:
        raise ValueError("Cannot extend a report with different inputs or protocol metadata")
    old, new = previous["models"], snapshot["models"]
    expected = set(available() if packaged else roster(True))
    if old.keys() & new.keys():
        raise ValueError("Cannot overwrite a previously measured row")
    if old.keys() | new.keys() != expected:
        raise ValueError("Extended report does not match the published roster")
    return {**snapshot, "models": old | new}


def corpus():
    datasets, metadata = {}, {}
    for domain in DOMAINS:
        raw = (ROOT / f"data/public/{domain}.jsonl").read_bytes()
        docs = [normalize(json.loads(line)["text"]) for line in raw.splitlines() if line.strip()]
        datasets[domain] = docs
        metadata[domain] = dict(docs=len(docs), chars=sum(map(len, docs)),
                                words=sum(len(t.split()) for t in docs),
                                bytes=sum(len(t.encode()) for t in docs),
                                sha256=hashlib.sha256(raw).hexdigest())
    return datasets, metadata


def candidate(name, external_dir=None):
    if name in EXTRA:
        file = CONTROLS / name / "tokenizer.json"
        if hashlib.sha256(file.read_bytes()).hexdigest() != EXTRA[name]:
            raise ValueError(f"Corrupt control {name}")
        return load_path(file)
    if name == PATCH:
        tok = load("neurograf-80k", external_dir=external_dir)
        tok.normalizer = normalizers.Sequence([normalizers.NFC()] + [
            normalizers.Replace(x, y) for x, y in zip("şŞţŢ", "șȘțȚ")])
        return tok
    return load(name, external_dir=external_dir)


def score(tok, datasets):
    active = set()
    domains = {}
    for domain, docs in datasets.items():
        seen, counts, digest = set(), [], hashlib.sha256()
        failures = collapsed = 0
        for start in range(0, len(docs), 64):
            batch = docs[start:start + 64]
            sequences = raw_batch(tok, batch)
            changed = []
            for text, ids in zip(batch, sequences, strict=True):
                counts.append(len(ids))
                failures += tok.decode(ids, skip_special_tokens=False) != text
                seen.update(ids)
                digest.update(len(ids).to_bytes(4, "little"))
                digest.update(np.asarray(ids, dtype="<u4").tobytes())
                flat = COLLAPSE.sub(" ", text)
                if text == flat:
                    collapsed += len(ids)
                else:
                    changed.append(flat)
            if changed:
                collapsed += sum(map(len, raw_batch(tok, changed)))
        active.update(seen)
        domains[domain] = dict(tokens=sum(counts), failures=failures, active=len(seen),
                               collapsed=collapsed, counts=counts, ids_sha256=digest.hexdigest())
    probes = ["școală", "Țară", "în Iași", "față", "Știință și cultură"]
    old = [t.translate(str.maketrans("șȘțȚ", "şŞţŢ")) for t in probes]
    return dict(vocab=tok.get_vocab_size(), active=len(active), domains=domains,
                tokens=sum(v["tokens"] for v in domains.values()),
                failures=sum(v["failures"] for v in domains.values()),
                collapsed=sum(v["collapsed"] for v in domains.values()),
                triples=sum(len(row) == 1 for row in raw_batch(tok, TRIPLES)),
                cedilla_equal=sum(a == b for a, b in zip(raw_batch(tok, probes), raw_batch(tok, old))),
                kind="SuperBPE" if isinstance(tok, SuperBPE) else type(tok.model).__name__)


def paired(row, reference, seed=42, draws=1000):
    """Resample paired whole documents. Positive percent means row is shorter."""
    def vector(r):
        return np.array([x for domain in DOMAINS for x in r["domains"][domain]["counts"]])
    a, b = vector(row), vector(reference)
    if a.shape != b.shape or not len(a) or not np.all(b > 0):
        raise ValueError("Expected matched, nonempty document counts")
    rng = np.random.default_rng(seed)
    estimates = []
    for i in range(0, draws, 100):
        sample = rng.integers(len(b), size=(min(100, draws-i), len(b)))
        estimates.extend(100 * (1 - a[sample].sum(1) / b[sample].sum(1)))
    return dict(savings_pct=100 * (1 - a.sum()/b.sum()), ci95=np.percentile(estimates, [2.5, 97.5]).tolist(),
                shorter=int((a < b).sum()), same=int((a == b).sum()), longer=int((a > b).sum()))


def check(snapshot, reference):
    if snapshot["corpus"] != reference["corpus"]:
        raise ValueError("Public corpus differs")
    if snapshot.get("tokenizers") != reference.get("tokenizers"):
        raise ValueError("Public tokenizer library version differs")
    for name, row in snapshot["models"].items():
        if row != reference["models"].get(name):
            raise ValueError(f"Counts, round trips, probes or ordered ID digest changed for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-dir", type=Path, help="Local verified <name>/tokenizer.json directories")
    parser.add_argument("--models", nargs="+", metavar="ID", help="Tokenizer IDs from docs/model-index.md")
    parser.add_argument("--extend", type=Path, help="Complete a previous public JSON with new --models rows")
    parser.add_argument("--path", type=Path, help="Score this new fit alongside the released BPE and package default")
    parser.add_argument("--output", type=Path, default=ROOT / "out/public.json")
    parser.add_argument("--check", action="store_true", help="Compare every selected model to the saved run")
    args = parser.parse_args()
    if args.path and args.check:
        parser.error("--check applies to published models only")
    if args.extend and (args.path or not args.models):
        parser.error("--extend requires --models and cannot be used with --path")
    datasets, metadata = corpus()
    if args.path and not args.models:
        args.models = ["ro70-baseline", DEFAULT]
    names = args.models or roster(args.external_dir)
    snapshot = dict(tokenizers=__version__, corpus=metadata, models={})
    for name in names:
        row = score(candidate(name, args.external_dir), datasets)
        snapshot["models"][name] = row
        print(f"{display_name(name):52} {row['tokens']:12,}   {row['failures']:4} failed round trips", flush=True)
    if args.path:
        new = score(load_path(args.path), datasets)
        snapshot["comparison"] = {name: paired(new, ref) for name, ref in snapshot["models"].items()}
        snapshot["models"]["local"] = new
        print(f"Local fit {new['tokens']:,} tokens, {new['failures']} failed round trips")
        for name, result in snapshot["comparison"].items():
            delta = result["savings_pct"]
            direction = "more" if delta < 0 else "fewer"
            print(f"  vs {display_name(name)}: {abs(delta):.2f}% {direction} tokens" if delta else f"  vs {display_name(name)}: same count")
    if args.extend:
        snapshot = extend(snapshot, json.loads(args.extend.read_bytes()))
    if args.check:
        check(snapshot, json.loads((ROOT / "reports/public.json").read_bytes()))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes((json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))+"\n").encode())
    print(f"Wrote {len(snapshot['models'])} entries")


if __name__ == "__main__":
    main()

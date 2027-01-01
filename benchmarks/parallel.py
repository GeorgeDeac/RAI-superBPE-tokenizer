"""Measure aligned Romanian and English sentences without loading any decoder."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from rai_superbpe import EXTERNAL, SuperBPE, available, normalize, raw_batch
from .common import ROOT, read
from .parallel_inputs import LOCK, REFS, corpora, reference, verified
from .public import COLLAPSE, EXTRA, PATCH, candidate, corpus
from .xvariants import X_KEYS, load_x

DEST = ROOT / "reports" / "parallel"
PARENT = "quota-both"
RAI128 = "bpe-128k-ro70"
LOCAL = (*available(), *EXTRA)
FLAT = (*LOCAL, *EXTERNAL, PATCH, *REFS)
ALL = (*FLAT, *X_KEYS)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
    with path.open("wb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as f:
        f.write(body.encode())


def read_counts(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def archived(filename, directory=DEST):
    """Keep the original controls byte-stable and join X only on identical inputs."""
    data = read_counts(directory / filename)
    extra = read_counts(directory / ("x-" + filename))
    models = extra.pop("models")
    if extra != {k: v for k, v in data.items() if k != "models"}:
        raise ValueError(f"Different X inputs for {filename}")
    if set(models) != set(X_KEYS) or models.keys() & data["models"].keys():
        raise ValueError(f"Unexpected X roster for {filename}")
    if models["x-parallel"] != models["x-adaptive"]:
        raise ValueError(f"Shared X encoder mismatch for {filename}")
    data["models"].update(models)
    return data


def identify(pairs):
    index = {doc: i for i, doc in enumerate(sorted(set(pairs.articles)))}
    result = dict(groups=[index[k] for k in pairs.articles], strata=pairs.strata)
    for lang in ("ro", "en"):
        texts = getattr(pairs, lang)
        blob = json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode()
        result[lang] = dict(chars=sum(map(len, texts)), utf8_bytes=sum(len(t.encode()) for t in texts),
                            sha256=hashlib.sha256(blob).hexdigest())
    return result


def encode(tok, batch):
    if isinstance(tok, (SuperBPE, Tokenizer)):
        return raw_batch(tok, batch)
    if hasattr(tok, "encode_ordinary_batch"):
        return tok.encode_ordinary_batch(batch, num_threads=4)
    return tok.encode_batch(batch)  # X uses the same input policy as its frozen B base.


def tokenizer(name, folder, external_dir, download):
    if name in X_KEYS:
        return load_x(name)
    return reference(name, folder, download) if name in REFS else candidate(name, external_dir)


def score_side(tok, texts):
    rows = encode(tok, texts)
    if len(rows) != len(texts) or not all(rows):
        raise ValueError("An input sentence was dropped or produced zero tokens")
    changed = failures = 0
    for text, ids in zip(texts, rows, strict=True):
        decoded = tok.decode(ids, skip_special_tokens=False) if isinstance(tok, (SuperBPE, Tokenizer)) else tok.decode(ids)
        if decoded != text:
            changed += 1
            failures += normalize(decoded) != normalize(text)
    return dict(counts=list(map(len, rows)), changed=changed, failures=failures)


def measure(sets, names, folder, external_dir=None, download=False):
    data = dict(inputs={k: identify(pairs) for k, pairs in sets.items()}, models={},
                archives={k: v["sha256"] for k, v in LOCK["archives"].items()})
    for i, name in enumerate(names, 1):
        tok = tokenizer(name, folder, external_dir, download)
        result = {k: {lang: score_side(tok, getattr(pairs, lang)) for lang in ("ro", "en")}
                  for k, pairs in sets.items()}
        data["models"][name] = result
        r, e = (sum(result["flores"][s]["counts"]) for s in ("ro", "en"))
        print(f"{i}/{len(names)} {name}  RO {r:,}  EN {e:,}  gap {100*(r/e-1):+.2f}%", flush=True)
        del tok
    return data


def check(data, expected):
    for item in data:
        if item == "models":
            for key, row in data[item].items():
                if row != expected[item].get(key):
                    raise ValueError(f"Different paired counts for {key}")
        elif data[item] != expected.get(item):
            raise ValueError(f"Different paired inputs or settings in {item}")


def spacing(names, folder, external_dir=None, download=False):
    """Reuse unchanged public counts and measure layout changes per document."""
    sets, meta = corpus()
    public = read(ROOT / "reports/public.json")
    if meta != public["corpus"]:
        raise ValueError("Unexpected public corpus")
    original = [text for rows in sets.values() for text in rows]
    flat = [COLLAPSE.sub(" ", t) for t in original]
    changed = [i for i, t in enumerate(original) if flat[i] != t]
    removed = {k: sum(len(t) - len(COLLAPSE.sub(" ", t)) for t in docs) for k, docs in sets.items()}
    result = dict(inputs=meta, removed=removed, models={})
    for i, name in enumerate(names, 1):
        tok = tokenizer(name, folder, external_dir, download)

        def sizes(rows):
            lengths = []
            for j in range(0, len(rows), 64):
                batch = rows[j:j+64]
                for text, ids in zip(batch, encode(tok, batch), strict=True):
                    if name in X_KEYS and tok.decode(ids) != tok.normalize(text):
                        raise ValueError(f"Layout round trip failed for {name}")
                    lengths.append(len(ids))
            return lengths

        saved = None if name in X_KEYS else public["models"].get(name)
        before = ([v for k in sets for v in saved["domains"][k]["counts"]] if saved else sizes(original))
        after = before.copy()
        for idx, n in zip(changed, sizes([flat[j] for j in changed]), strict=True):
            after[idx] = n
        if saved and (sum(after) != saved["collapsed"] or sum(before) != saved["tokens"]):
            raise ValueError(f"Whitespace counts differ for {name}")
        print(f"{i}/{len(names)} {name}  {sum(before)} to {sum(after)}", flush=True)
        result["models"][name] = dict(before=before, after=after)
        del tok
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "out" / "parallel-inputs")
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned archives and selected references")
    parser.add_argument("--external-dir", type=Path, help="Include the original external tokenizer files")
    parser.add_argument("--extended", action="store_true", help="Also include nine newer references, requires tiktoken")
    roster = parser.add_mutually_exclusive_group()
    roster.add_argument("--models", nargs="+", choices=ALL, help="Override the full-size comparison roster")
    roster.add_argument("--x-only", action="store_true", help="Reproduce just the four X configurations")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--spacing", action="store_true", help="Run the independent public whitespace control")
    mode.add_argument("--sweep", action="store_true", help="Run the independent WMT matched-vocabulary sweep")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "parallel")
    parser.add_argument("--check", action="store_true", help="Compare selected measurements with the archived counts")
    args = parser.parse_args(argv)
    if args.check and args.out.resolve().is_relative_to(DEST.resolve()):
        parser.error("Use a separate output directory for --check")
    if args.sweep and args.models:
        parser.error("The matched sweep uses a fixed roster")
    if args.x_only:
        names = X_KEYS
    elif args.sweep:
        names = ["neurograf-80k"] if args.external_dir else []
    else:
        names = args.models or [*LOCAL, *X_KEYS, *([*EXTERNAL, PATCH] if args.external_dir else []),
                                *(REFS if args.extended else [])]
    original = {"neurograf-80k" if n == PATCH else n for n in names} & EXTERNAL.keys()
    if original and not args.external_dir:
        parser.error("Supply --external-dir for external tokenizer JSONs")
    if args.download:
        for key in sorted(original):
            verified(args.external_dir / key / "tokenizer.json", EXTERNAL[key], True)
    sets = {} if args.spacing else corpora(args.inputs, args.download)
    parts = {}
    if args.sweep:
        from .pruning import sweep, x_sweep
        if not args.x_only:
            parts["sweep.json.gz"] = sweep(sets["wmt"], args.inputs, args.external_dir, args.extended, args.download)
        parts["x-sweep.json.gz"] = x_sweep(sets["wmt"])
    else:
        data = (spacing(names, args.inputs, args.external_dir, args.download) if args.spacing else
                measure(sets, names, args.inputs, args.external_dir, args.download))
        filename = "spacing.json.gz" if args.spacing else "counts.json.gz"
        for prefix in ("", "x-"):
            models = {k: v for k, v in data["models"].items() if (k in X_KEYS) == bool(prefix)}
            if models:
                parts[prefix + filename] = dict(data, models=models)
    for filename, part in parts.items():
        if args.check:
            check(part, read_counts(DEST / filename))
        save(args.out / filename, part)
    if args.check:
        print("Matched the saved measurements.")


if __name__ == "__main__":
    main()

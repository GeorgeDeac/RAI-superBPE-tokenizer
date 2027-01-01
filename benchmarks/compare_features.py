"""Measure short probes across the entire parallel roster and rebuild the ranked reports offline."""

import argparse
import hashlib
import struct
from importlib.metadata import version
from pathlib import Path

from rai_superbpe import UNICODE, normalize

from .common import ROOT, read, sha
from .compare_common import DEST, decode, encode, get_tokenizer, unknown_ids
from .parallel import ALL, read_counts, save
from .public import TRIPLES
from .romanian_pairs import CONTROLS, LOCAL, REPORT, SIDES, offline_rows
from .romanian_pairs_review import load_rows
from .supplement import prompts

COUNTS = "features-counts.json.gz"
GROUPS = ("technical", "new_context", "other_technical")


def examples():
    rows = [r for r in load_rows() if r["origin"] == "synthetic" and r["relation"] == "equivalent"]
    technical = read(ROOT / "data/domain/proxy.json")["technical_eval"]
    groups = {s: [r[s] for r in rows] for s in SIDES}
    groups.update(technical=technical, **read(ROOT / "data/domain/holdout.json"))
    groups.update(prompts(), triples=TRIPLES)
    if len(rows) != 450 or sum(r["phenomenon"] == "cedilla" for r in rows) != 45:
        raise ValueError("Unexpected Romanian rewrite panel")
    return rows, groups


def identify(groups):
    return {k: hashlib.sha256("\0".join(v).encode()).hexdigest() for k, v in groups.items()}


def score(tok, texts, unknown):
    digest = hashlib.sha256()
    counts, changed, loss, unk = [], [], [], []
    for i, (text, ids) in enumerate(zip(texts, encode(tok, texts), strict=True)):
        if not ids:
            raise ValueError("Empty content encoding")
        counts.append(len(ids))
        digest.update(struct.pack(f"<{1 + len(ids)}I", len(ids), *ids))
        back = decode(tok, ids)
        if back != text:
            changed.append(i)
            if normalize(back) != normalize(text):
                loss.append(i)
        if unknown.intersection(ids):
            unk.append(i)
    return {"counts": counts, "changed": changed, "loss": loss, "unk": unk, "sha256": digest.hexdigest()}


def measure(groups, external, inputs):
    results = {}
    for i, key in enumerate(ALL, 1):
        tok = get_tokenizer(key, external, inputs)
        unknown = unknown_ids(tok)
        results[key] = {k: score(tok, texts, unknown) for k, texts in groups.items()}
        print(f"{i}/{len(ALL)} {key}", flush=True)
        del tok
    return {
        "inputs": identify(groups),
        "models": results,
        "versions": {k: version(k) for k in ("tokenizers", "tiktoken")},
    }


def validate(data, rows, groups):
    """Match individual counts and round trips to the independent, smaller original panels."""
    models = data["models"]
    if set(models) != set(ALL) or data["inputs"] != identify(groups):
        raise ValueError("Missing tokenizer or stale probe text")
    for key, model in models.items():
        if set(model) != set(groups):
            raise ValueError(f"{key} missing probes")
        for group, row in model.items():
            n = len(groups[group])
            if (
                len(row["counts"]) != n
                or any(type(c) is not int or c < 1 for c in row["counts"])
                or not set(row["loss"]) <= set(row["changed"])
                or any(row[k] != sorted(set(row[k]) & set(range(n))) for k in ("loss", "changed", "unk"))
                or len(bytes.fromhex(row["sha256"])) != 32
            ):
                raise ValueError(f"{key} invalid {group} counts")
    pairs = read_counts(REPORT / "counts.json.gz")
    index = {r["id"]: i for i, r in enumerate(offline_rows(pairs))}
    selected = [index[r["id"]] for r in rows]
    for key in (*LOCAL, *CONTROLS):
        for side in SIDES:
            old = [pairs["models"][key][side][i] for i in selected]
            new = models[key][side]
            if new["counts"] != [v[0] for v in old] or any(
                new[label] != [i for i, v in enumerate(old) if v[col]]
                for label, col in (("unk", 2), ("changed", 3), ("loss", 4))
            ):
                raise ValueError(f"{key} disagrees with Romanian pairs on {side}")
    prior = read(ROOT / "reports/rai108.json")
    public = read(ROOT / "reports/public.json")["models"]
    if (
        prior["inputs"]["rai108"] != sha(ROOT / "data/rai108/test.jsonl")
        or prior["models"].keys() != public.keys()
    ):
        raise ValueError("Different prompt source or candidates")
    for key, row in prior["models"].items():
        for group, item in row.items():
            same = models[key][group]
            if same["counts"] != item["counts"] or len(same["changed"]) != item["failures"]:
                raise ValueError(f"{key} disagrees with {group}")
        if models[key]["triples"]["counts"].count(1) != public[key]["triples"]:
            raise ValueError(f"{key} disagrees on digit grouping")
    domain = read(ROOT / "reports/domain/compression.json")
    for k in GROUPS:
        if (
            domain["inputs"][k]["sha256_utf8_nul"] != data["inputs"][k]
            or domain["removed_exact_train_matches"][k]
            or any(normalize(t) != t for t in groups[k])
            or sum(models[UNICODE][k]["counts"]) != domain["results"]["unicode"][k]["tokens"]
        ):
            raise ValueError(f"Different technical holdout for {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help="Run the pinned encoders before rendering")
    parser.add_argument("--check", action="store_true", help="Verify saved counts and reports without writing")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "external")
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    rows, groups = examples()
    data = measure(groups, args.external_dir, args.inputs) if args.measure else read_counts(DEST / COUNTS)
    validate(data, rows, groups)
    if args.measure:
        if args.check:
            if data != read_counts(DEST / COUNTS):
                raise ValueError("Pinned measurements differ")
        else:
            save(args.output / COUNTS, data)

    from .compare_features_report import reports

    for filename, body in reports(data, rows).items():
        path = args.output / filename
        if args.check:
            if path.read_text(encoding="utf-8") != body:
                raise ValueError(f"Stale leaderboard {filename}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

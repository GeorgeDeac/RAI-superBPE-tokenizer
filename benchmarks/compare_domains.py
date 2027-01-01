"""Replay heldout documents and FLORES-200 across RAI and external tokenizer families."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

from rai_superbpe import DEFAULT, EXTERNAL, MODELS, normalize

from . import coverage_domains
from .common import EXPERIMENT, MATRIX, ROOT, read, report_name, sha, texts
from .compare_common import (
    CONTROL,
    DEST,
    ROSTER,
    decode,
    encode,
    get_tokenizer,
    name,
    unknown_ids,
)
from .coverage_domains import HELDOUT, PROBES, REPORT, SIZES, SPLITS, flores
from .parallel import DEST as PARALLEL
from .parallel import read_counts
from .parallel_inputs import LOCK, REFS
from .supplement import verify

SCRATCH = ROOT / "out/leaderboards/domains"
SIDES = {"ron_Latn": "ro", "eng_Latn": "en"}
MULTILINGUAL = (*SIZES, *CONTROL)
INPUT = ("docs", "input_bytes", "literal_fffd")
COUNTS = ("tokens", "partial", "unk", "changed", "failures")
DIGEST = "document_counts_sha256"
EVIDENCE = "domains.csv"


class Fragments(dict):
    """Decode each seen ID once per tokenizer. Count unknowns separately."""

    def __init__(self, tok):
        super().__init__()
        self.tok = tok
        self.unknown = unknown_ids(tok)

    def __missing__(self, key):
        self[key] = flag = key not in self.unknown and "\ufffd" in decode(self.tok, [key])
        return flag


def score(flags, docs):
    lengths, partial = [], []
    changed = failures = unk = 0
    for start in range(0, len(docs), 256):
        batch = docs[start : start + 256]
        for doc, ids in zip(batch, encode(flags.tok, batch), strict=True):
            if not ids:
                raise ValueError("Empty token sequence")
            recovered = decode(flags.tok, ids)
            if recovered != doc:
                changed += 1
                failures += normalize(recovered) != normalize(doc)
            if flags.unknown:
                unk += sum(map(flags.unknown.__contains__, ids))
            lengths.append(len(ids))
            partial.append(sum(map(flags.__getitem__, ids)))
    pairs = np.asarray([lengths, partial], dtype="<u4").T
    return {
        "tokens": sum(lengths),
        "partial": sum(partial),
        "changed": changed,
        "failures": failures,
        "unk": unk,
        "document_counts_sha256": hashlib.sha256(pairs.tobytes()).hexdigest(),
    }, lengths


def load_inputs(inputs, extra):
    data = flores(inputs / "flores.tgz")
    hashes = read(EXPERIMENT / "input_hashes.json")
    for key in HELDOUT:
        path = extra / (key + ".jsonl")
        if sha(path) != hashes[key]:
            raise ValueError(f"Different input for {key}")
        data[key] = list(texts(path))
    return data


def measure_one(key, data, external_dir, inputs, archived):
    flags = Fragments(get_tokenizer(key, external_dir=external_dir, inputs=inputs))
    if key in SIZES:
        original = original_rows()
        pieces = coverage_domains.piece_tables(flags.tok)
    rows, heldout = {}, {}
    for domain, docs in data.items():
        if key in SIZES and not any("\ufffd" in text for text in docs):
            continue  # Exact partial-byte flags are equivalent here. Reuse locked evidence.
        if key not in CONTROL and domain not in HELDOUT and key not in SIZES:
            continue
        row, counts = score(flags, docs)
        if key in SIZES:
            # Literal U+FFFD can change the proxy. Replay the original per-input
            # metric too, so different flag semantics cannot mask changed lengths.
            exact, pairs = coverage_domains.score(flags.tok, pieces, docs, domain)
            if exact[DIGEST] != original[domain, key][DIGEST] or counts != pairs[:, 0].tolist():
                raise ValueError(f"Original document counts differ for {domain} {key}")
        if domain in SIDES:
            expected = archived[key]["flores"][SIDES[domain]]
            if counts != expected["counts"] or any(row[k] != expected[k] for k in ("changed", "failures")):
                raise ValueError(f"Parallel counts differ for {domain} {key}")
        if domain in HELDOUT:
            heldout[domain] = {"counts": counts}
        rows[domain] = row
    verify(key, heldout, read(EXPERIMENT / "summary.json"))
    return rows


def original_rows():
    """The coverage study checked every normalized byte and rejected reserved IDs."""
    rows = {}
    with (REPORT / "domains.csv").open(encoding="utf-8", newline="") as file:
        for record in csv.DictReader(file):
            if record["domain"] in PROBES:
                continue
            key = record["domain"], record["model"]
            rows[key] = {
                "docs": int(record["docs"]),
                "normalized_bytes": int(record["utf8_bytes"]),
                "tokens": int(record["tokens"]),
                "partial": int(record["partial"]),
                "changed": int(record["normalized_docs"]),
                "failures": 0,
                "unk": 0,
                "document_counts_sha256": record[DIGEST],
            }
    return rows


def combine(data, measured):
    original = original_rows()
    rows = {}
    for domain, docs in data.items():
        meta = {
            "docs": len(docs),
            "input_bytes": sum(len(s.encode()) for s in docs),
            "literal_fffd": sum(s.count("\ufffd") for s in docs),
        }
        normalized = [normalize(s) for s in docs]
        old = original[domain, DEFAULT]
        if (
            old["docs"] != len(docs)
            or old["normalized_bytes"] != sum(len(s.encode()) for s in normalized)
            or old["changed"] != sum(a != b for a, b in zip(docs, normalized, strict=True))
        ):
            raise ValueError(f"Different normalized input for {domain}")
        for key in ROSTER if domain in HELDOUT else MULTILINGUAL:
            if key in SIZES and not meta["literal_fffd"]:
                row = {k: original[domain, key][k] for k in (*COUNTS, DIGEST)}
            else:
                row = measured[key][domain]
            rows[domain, key] = {**meta, **row}
    return rows


def measure(inputs, extra, external_dir):
    data = load_inputs(inputs, extra)
    archived = read_counts(PARALLEL / "counts.json.gz")["models"]
    measured = {}
    for i, key in enumerate(ROSTER, 1):
        print(f"{i}/{len(ROSTER)} {name(key)}", flush=True)
        measured[key] = measure_one(key, data, external_dir, inputs, archived)
    return combine(data, measured)


def validate(rows):
    coverage = read(REPORT / "domains.json")
    hashes = read(EXPERIMENT / "input_hashes.json")
    models = read(MODELS.parent / "checksums.json")
    if coverage["files_sha256"] != {k: v for k, v in models.items() if k.split("/")[0] in SIZES}:
        raise ValueError("Coverage tokenizer locks differ")
    if (
        coverage["inputs_sha256"]
        != {"flores": LOCK["archives"]["flores"]["sha256"], **{k: hashes[k] for k in HELDOUT}}
        or coverage["flores_splits"] != SPLITS
    ):
        raise ValueError("Coverage input locks differ")
    original = original_rows()
    parallel = read_counts(PARALLEL / "counts.json.gz")
    experiment = read(EXPERIMENT / "summary.json")
    languages = sorted({d for d, _ in original if d not in HELDOUT})
    expected = {(d, k) for d in languages for k in MULTILINGUAL} | {(d, k) for d in HELDOUT for k in ROSTER}
    if len(languages) != 204 or set(rows) != expected:
        raise ValueError("Incomplete domain or tokenizer roster")
    for (domain, key), row in rows.items():
        baseline = original[domain, DEFAULT]
        docs = baseline["docs"]
        if (
            any(type(row[k]) is not int or row[k] < 0 for k in (*INPUT, *COUNTS))
            or row["docs"] != docs
            or row["tokens"] < docs
            or row["input_bytes"] < docs
            or row["partial"] + row["unk"] > row["tokens"]
            or not row["failures"] <= row["changed"] <= docs
            or not re.fullmatch("[0-9a-f]{64}", row[DIGEST])
        ):
            raise ValueError(f"Invalid counts for {domain} {key}")
        if (
            any(row[k] != rows[domain, DEFAULT][k] for k in INPUT)
            or (not baseline["changed"] and row["input_bytes"] != baseline["normalized_bytes"])
            or (domain not in HELDOUT and docs != sum(SPLITS.values()))
            or row["literal_fffd"] != {"maths": 261, "mar_Deva": 2}.get(domain, 0)
        ):
            raise ValueError(f"Unmatched inputs for {domain} {key}")
        if key in SIZES:
            old = original[domain, key]
            # An intact replacement character can trigger the isolated-ID proxy.
            if (
                any(row[k] != old[k] for k in ("tokens", "changed", "failures", "unk"))
                or not 0 <= row["partial"] - old["partial"] <= row["literal_fffd"]
                or (row["partial"] == old["partial"] and row[DIGEST] != old[DIGEST])
            ):
                raise ValueError(f"Coverage counts differ for {domain} {key}")
        if domain in SIDES:
            side = SIDES[domain]
            ref = parallel["models"][key]["flores"][side]
            if (
                row["tokens"] != sum(ref["counts"])
                or row["input_bytes"] != parallel["inputs"]["flores"][side]["utf8_bytes"]
                or any(row[k] != ref[k] for k in ("changed", "failures"))
            ):
                raise ValueError(f"Parallel totals differ for {domain} {key}")
        if (
            key in MATRIX
            and domain in HELDOUT
            and row["tokens"] != experiment[report_name(key)]["domains"][domain]
        ):
            raise ValueError(f"Experiment totals differ for {domain} {key}")
    return languages


def read_evidence(path):
    rows = {}
    with path.open(encoding="utf-8", newline="") as file:
        for record in csv.DictReader(file):
            key = record["domain"], record["model"]
            if key in rows:
                raise ValueError(f"Duplicate evidence for {key}")
            rows[key] = {k: int(record[k]) for k in (*INPUT, *COUNTS)}
            rows[key][DIGEST] = record[DIGEST]
    return rows


def rates(row):
    return {
        "bytes_per_token": round(row["input_bytes"] / row["tokens"], 6),
        "fallback_pct": round(100 * row["partial"] / row["tokens"], 6),
    }


def evidence(rows):
    stream = io.StringIO()
    fields = ("domain", "model", *INPUT, *COUNTS, "bytes_per_token", "fallback_pct", DIGEST)
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for (domain, key), row in sorted(rows.items()):
        writer.writerow(dict(domain=domain, model=key, **row, **rates(row)))
    return stream.getvalue()


def groups(languages):
    """Keep Romanian and English separate from the rest of the Latin-script group."""
    groups = {k: [k] for k in SIDES}
    groups.update({k: [] for k in ("Latn", "Arab", "Cyrl", "Deva", "Other")})
    for code in languages:
        if code not in SIDES:
            script = code.split("_")[-1]
            groups[script if script in groups else "Other"].append(code)
    return groups


def pool(rows, domains, roster):
    aggregated = {}
    for key in roster:
        row = {k: sum(rows[d, key][k] for d in domains) for k in (*INPUT, *COUNTS)}
        aggregated[key] = {**row, **rates(row)}
    return aggregated


def summarize(rows, languages, digest):
    sets = groups(languages)
    original = original_rows()
    minima = {d: min(rows[d, k]["tokens"] for k in MULTILINGUAL) for d in languages}
    checksums = read(MODELS.parent / "checksums.json")
    return {
        "inputs_sha256": read(REPORT / "domains.json")["inputs_sha256"],
        "csv_sha256": digest,
        "models_sha256": {k: v for k, v in checksums.items() if k.split("/")[0] in ROSTER},
        "references_sha256": {k: (REFS if k in REFS else EXTERNAL)[k]["sha256"] for k in CONTROL},
        "names": {k: name(k) for k in ROSTER},
        "extra_flags_from_literal_fffd": {
            d: {k: rows[d, k]["partial"] - original[d, k]["partial"] for k in SIZES} for d in ("mar_Deva", "maths")
        },
        "shortest_subsets": {k: sum(rows[d, k]["tokens"] == minima[d] for d in languages) for k in MULTILINGUAL},
        "subsets": sets,
        "heldout": {**{d: pool(rows, [d], ROSTER) for d in HELDOUT}, "all": pool(rows, HELDOUT, ROSTER)},
        "flores": {
            **{d: pool(rows, v, MULTILINGUAL) for d, v in sets.items()},
            "all": pool(rows, languages, MULTILINGUAL),
        },
    }


def render(rows):
    from .compare_domains_report import figure, markdown

    languages = validate(rows)
    table = evidence(rows)
    summary = summarize(rows, languages, hashlib.sha256(table.encode()).hexdigest())
    return {
        EVIDENCE: table,
        "domains.json": json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        "domains.svg": figure(summary, "heldout"),
        "domains-languages.svg": figure(summary, "flores"),
        "domains.md": markdown(summary),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "external")
    parser.add_argument("--extra-domains", type=Path, help="Rescore with the four locked JSONL files and FLORES")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Compare with the published evidence without writing")
    mode.add_argument("--output", type=Path, default=SCRATCH)
    args = parser.parse_args(argv)
    rows = (
        measure(args.inputs, args.extra_domains, args.external_dir)
        if args.extra_domains
        else read_evidence(DEST / EVIDENCE)
    )
    for file, text in render(rows).items():
        if args.check:
            if (DEST / file).read_bytes() != text.encode():
                raise ValueError(f"{file} differs from the saved evidence")
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / file).write_bytes(text.encode())
    print("Matched the saved measurements." if args.check else f"Wrote {args.output}")


if __name__ == "__main__":
    main()

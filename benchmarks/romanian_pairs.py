"""Reproduce the paired Romanian tokenizer comparison on CPU, or export G4/Lab data."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

from tokenizers import __version__

from rai_superbpe import B96, EXTERNAL, REGIONAL, UNICODE, load, normalize, raw_batch
from rai_superbpe.names import COVERAGE, RELEASE

from .common import PARENTS, ROOT, sha
from .parallel import read_counts, save
from .parallel_inputs import verified
from .romanian_pairs_data import (
    DATA,
    JOINED_SHA,
    PILOT_SHA,
    PILOT_URL,
    SIDES,
    TSV,
    WORK,
    encode_rows,
    generate,
    pilot_index,
)
from .romanian_pairs_review import (
    REVIEW_FIELDS,
    check_review,
    export,
    load_rows,
    review_sheet,
    validate,
)

REPORT = ROOT / "reports/romanian-pairs"
PROFILES = (B96, *COVERAGE, REGIONAL)
SUPER = tuple(f"{parent}-{stage}" for parent in PARENTS for stage in "ABC") + (*COVERAGE, REGIONAL)
LOCAL = (*SUPER, RELEASE, "quota-both", "bpe-128k-ro70")
CONTROLS = ("rai-300m-bpe-32k", "neurograf-80k", "eurollm-9b", "qwen3-152k", "llama-3-8b", "gemma-2-256k")
LITERAL = (*PROFILES, RELEASE)
BYTE = "utf8-bytes"
# SHARED from Romanian-AI-Initiative/tokenizer-bakeoff, bakeoff/words.py (Apache-2.0).
WORDS = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*|\d+(?:[.,]\d+)*")
COLUMNS = ("tokens", "partial", "unknown", "changed", "lossy")


def profile(rows):
    return dict(
        pairs_sha256=hashlib.sha256(encode_rows(rows)).hexdigest(),
        synthetic_sha256=sha(DATA / "pairs.jsonl"),
        pilot_sha256=PILOT_SHA,
        ids=[r["id"] for r in rows],
        tokenizers=__version__,
        **{s: [[len(r[s]), len(WORDS.findall(r[s])), len(r[s].encode())] for r in rows] for s in SIDES},
    )


def offline_rows(data):
    """Rebuild the pooled tables without needing pilot text or a network connection."""
    local = load_rows()
    rows = [*pilot_index(), *local]
    saved = data["inputs"]
    expected = profile(local)
    if (
        saved["ids"] != [r["id"] for r in rows]
        or saved["pairs_sha256"] != JOINED_SHA
        or any(saved[k] != expected[k] for k in ("synthetic_sha256", "pilot_sha256", "tokenizers"))
        or any(saved[s][26:] != expected[s] for s in SIDES)
        or data["columns"] != list(COLUMNS)
    ):
        raise ValueError("Changed inputs or measurement schema")
    return rows


def measure(tok, rows):
    """Keep side counts and ordered IDs' digest. None denotes the UTF-8 byte reference."""
    texts = [r[s] for s in SIDES for r in rows]
    if tok is None:
        sequences = [list(t.encode()) for t in texts]
        unknown = set()
    else:
        sequences = raw_batch(tok, texts)
        model = getattr(tok, "base", tok).model
        unknown = {tok.token_to_id(u) for u in ("<unk>", "[UNK]", getattr(model, "unk_token", None)) if u}

    def decode(ids):
        if tok is None:
            return bytes(ids).decode(errors="replace")
        return tok.decode(ids, skip_special_tokens=False)

    if len(sequences) != len(texts) or not all(sequences):
        raise ValueError("An input was dropped or produced zero IDs")
    partial = {i for seq in sequences for i in seq}
    partial = {i for i in partial - unknown if "\ufffd" in decode([i])}
    result = {"vocab": 256 if tok is None else tok.get_vocab_size()}
    n = len(rows)
    for j, side in enumerate(SIDES):
        counts, digest = [], hashlib.sha256()
        for i in range(j * n, (j + 1) * n):
            ids, text = sequences[i], texts[i]
            back = decode(ids)
            counts.append(
                [
                    len(ids),
                    sum(idx in partial for idx in ids),
                    sum(idx in unknown for idx in ids),
                    int(back != text),
                    int(normalize(back) != normalize(text)),
                ]
            )
            digest.update(struct.pack(f"<{len(ids) + 1}I", len(ids), *ids))
        result[side] = counts
        result[side + "_sha256"] = digest.hexdigest()
    result["same_ids"] = [int(a == b) for a, b in zip(sequences[:n], sequences[n:], strict=True)]
    return result, sequences


def benchmark(rows, external=None, download=False):
    data = {"inputs": profile(rows), "columns": list(COLUMNS), "models": {}}
    # Keep the original 96,512-ID reference for exact comparisons across profiles.
    modern = (UNICODE, *(key for key in LOCAL if key != UNICODE), *(CONTROLS if external else ()), BYTE)
    for name in (*modern, *(key + "-literal" for key in LITERAL)):
        key = name.removesuffix("-literal")
        if key in CONTROLS:
            verified(external / key / "tokenizer.json", EXTERNAL[key], download)
        tok = (
            None
            if key == BYTE
            else load(key, external_dir=external, normalization="literal" if key != name else "romanian")
        )
        record, sequences = measure(tok, rows)
        if name == UNICODE:
            unicode_ids = sequences
        if name in PROFILES:
            record["same_as_unicode"] = [int(a == b) for a, b in zip(sequences, unicode_ids, strict=True)]
        if name not in CONTROLS:
            for side in SIDES:
                if any(
                    unk or loss or (change and (key != name or key == BYTE))
                    for _, _, unk, change, loss in record[side]
                ):
                    raise ValueError(f"Unexpected round trip or unknown ID for {name}")
        data["models"][name] = record
        print(name, *(sum(x[0] for x in record[s]) for s in SIDES), flush=True)
        del tok
    return data


def check_data(data, target):
    if data["inputs"] != target["inputs"] or data["columns"] != target["columns"]:
        raise ValueError("Changed inputs or measurement schema")
    for key, result in data["models"].items():
        if target["models"].get(key) != result:
            raise ValueError(f"Changed measurements or ordered ID digest for {key}")


def build(include_pilot, download=False):
    if include_pilot:
        verified(TSV, {"url": PILOT_URL, "sha256": PILOT_SHA}, download)
    rows = generate(include_pilot)
    validate(rows, include_pilot)
    folder = WORK if include_pilot else DATA
    path = folder / "review.jsonl"
    if path.exists():
        saved = (json.loads(line) for line in path.read_bytes().splitlines())
        if any(row.get(k) for row in saved for k in REVIEW_FIELDS):
            raise ValueError("Keep reviews in progress in a separate file")
    blob = encode_rows(rows)
    if include_pilot and hashlib.sha256(blob).hexdigest() != JOINED_SHA:
        raise ValueError("Changed joined dataset")
    for dest, content in ((folder / "pairs.jsonl", blob), (path, encode_rows(review_sheet(rows)))):
        if not dest.exists() or dest.read_bytes() != content:
            temp = dest.with_suffix(".tmp")
            temp.write_bytes(content)
            temp.replace(dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="Rebuild the JSONL and empty independent review sheet")
    make.add_argument("--download", action="store_true", help="Fetch the pinned pilot TSV and join under out/")
    check = commands.add_parser("validate", help="Verify inputs and exact regeneration")
    review = commands.add_parser("review", help="Check a completed copy of the review sheet")
    review.add_argument("sheet", type=Path)
    lab = commands.add_parser("export", help="Write both sides of each keyed item as custom Lab cases")
    lab.add_argument("folder", type=Path)
    lab.add_argument("--pilot-only", action="store_true", help="Use PR #4's original 14-pair export selection")
    for cmd in (make, check, review, lab):
        cmd.add_argument("--pilot", action="store_true", help="Use the local join with PR #4 under out/")
    run = commands.add_parser("run", help="Measure the bundled tokenizers and optional external files")
    run.add_argument("--external-dir", type=Path)
    run.add_argument(
        "--download", action="store_true", help="Fetch missing pilot TSV and selected pinned controls"
    )
    run.add_argument("--check", action="store_true", help="Compare selected models to archived measurements")
    report = commands.add_parser("report", help="Regenerate all tables and figures from counts")
    report.add_argument("--counts", type=Path, default=REPORT / "counts.json.gz")
    for cmd in (run, report):
        cmd.add_argument("--out", type=Path, default=WORK)
    args = parser.parse_args(argv)
    if args.command == "report":
        from .romanian_pairs_report import report

        data = read_counts(args.counts)
        report(data, offline_rows(data), args.out)
        return
    use_pilot = (
        args.command == "run"
        or args.pilot
        or getattr(args, "pilot_only", False)
        or getattr(args, "download", False)
    )
    if args.command == "build":
        build(use_pilot, args.download)
    if args.command == "run" and args.download:
        build(True, True)
    if use_pilot and not (WORK / "pairs.jsonl").exists():
        parser.error("Run python -m benchmarks.romanian_pairs build --download to opt in to PR #4")
    rows = load_rows(use_pilot)
    if args.command in ("build", "validate"):
        folder = WORK if use_pilot else DATA
        if (folder / "review.jsonl").read_bytes() != encode_rows(review_sheet(rows)):
            parser.error("Unexpected review queue")
        print(f"{len(rows)} pairs, {sum(bool(r['expected']) for r in rows)} keyed")
    elif args.command == "review":
        result = check_review(rows, [json.loads(line) for line in args.sheet.read_bytes().splitlines()])
        print(json.dumps(result, indent=2))
    elif args.command == "export":
        print(f"{export(rows, args.folder, args.pilot_only)} cases")
    elif args.command == "run":
        if args.out.resolve() == REPORT.resolve() and (args.check or not args.external_dir):
            parser.error("Only a full new run can replace archived counts")
        data = benchmark(rows, args.external_dir, args.download)
        if args.check:
            check_data(data, read_counts(REPORT / "counts.json.gz"))
            print("Matched archived measurements")
        save(args.out / "counts.json.gz", data)


if __name__ == "__main__":
    main()

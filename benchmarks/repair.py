"""Replay optional UTF-8 boundary repair on frozen CPU inputs or check the saved evidence."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from rai_superbpe import DEFAULT, MODELS, load
from rai_superbpe.runtime import _complete
from training.fit_coverage import reuse_rules

from .common import EXPERIMENT, ROOT, read, sha

REPORT = ROOT / "reports" / "repair"
COVERAGE = ROOT / "reports" / "coverage"
HELDOUT = ("web", "en", "code", "maths")
VARIANTS = ("normalised", "original", "cedilla", "stripped")
NOISE = ("clean", "emoji-5", "emoji-10", "emoji-25", "emoji-50", "emoji-100")
COMMON = ("docs", "normalized_docs", "utf8_bytes", "tokens")
METRICS = ("partial", "splits", "affected")
FIELDS = (*COMMON, *(f"{arm}_{key}" for arm in ("base", "repair") for key in METRICS),
          "changed_docs", "repairs")
DIGEST = "document_counts_sha256"


def rule_info(base, candidate):
    """Independently replay the historical fitter on the current byte dictionary."""
    pieces = base._pieces
    ids = {piece: i for i, piece in pieces.items() if i >= 128}
    partial = {i for piece, i in ids.items() if not _complete(piece)}
    expected = list(reuse_rules(pieces, ids, partial))
    actual = [[a, b, x, y] for a, table in candidate._repairs.items() for b, (x, y) in table.items()]
    if (expected != sorted(actual) or len(expected) != 550 or base.get_vocab() != candidate.get_vocab()
            or base.rules != candidate.rules or base._repairs):
        raise ValueError("Unexpected frozen vocabulary or repair table")
    return {
        "vocab": base.get_vocab_size(), "incomplete_ids": len(partial), "rules": len(expected),
        "rules_sha256": hashlib.sha256(json.dumps(expected, separators=(",", ":")).encode()).hexdigest(),
    }


def panels(flores, extra):
    """No downloads. The external G2 checkout is needed only for a fresh measurement."""
    from bakeoff import metrics, variants

    from . import coverage_domains as domains
    from . import sensitivity_noise as noise

    if metrics.corpus_key() != read(COVERAGE / "g2.json")["manifest_sha256"]:
        raise ValueError("G2 corpus manifest mismatch")
    docs = metrics.load_docs()
    for variant in VARIANTS:
        yield "g2", variant, [variants.make(d.text, variant) for d in docs]
    del docs
    for name, texts in domains.inputs(flores, extra).items():
        group = "heldout" if name in HELDOUT else "probes" if name in domains.PROBES else "flores"
        yield group, name, texts
    passages, _ = noise.sample()
    yield "noise", "clean", passages
    for dose, _, _, texts in noise.perturb(passages, "emoji"):
        yield "noise", f"emoji-{dose}", texts


def measure(base, candidate, flores, extra):
    """Score both runtime paths, checking decoded text and concatenated bytes on every row."""
    from .coverage_domains import piece_tables, score

    tables = piece_tables(base)
    if any(tables[1][i] == _complete(piece) for i, piece in base._pieces.items() if i >= 128):
        raise ValueError("Strict UTF-8 classification mismatch")
    rows = []
    for group, name, texts in panels(flores, extra):
        a, counts = score(base, tables, texts, name)
        b, trial = score(candidate, tables, texts, name)
        delta = counts - trial
        if (any(a[k] != b[k] for k in COMMON) or delta[:, 0].any()
                or (delta[:, 1] < 0).any() or (delta[:, 1] % 2).any()):
            raise ValueError(f"Unpaired repair counts for {group}/{name}")
        row = dict(group=group, subset=name, **{k: a[k] for k in COMMON})
        for arm, result in (("base", a), ("repair", b)):
            row.update({f"{arm}_{key}": result[key] for key in METRICS})
        row.update(changed_docs=int((delta[:, 1] > 0).sum()), repairs=int(delta[:, 1].sum() // 2),
                   base_sha256=a[DIGEST], repair_sha256=b[DIGEST])
        rows.append(row)
        if group != "flores" or len(rows) % 25 == 0:
            print(group, name, a["partial"], b["partial"], flush=True)
    return rows


def csv_bytes(rows):
    stream = io.StringIO()
    table = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    return stream.getvalue().encode()


def saved_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{k: int(v) if k in FIELDS else v for k, v in row.items()} for row in csv.DictReader(stream)]


def validate(rows):
    """Compare per-document count digests with earlier independent v1.4 replays."""
    with (COVERAGE / "domains.csv").open(encoding="utf-8", newline="") as stream:
        archived = {r["domain"]: r for r in csv.DictReader(stream) if r["model"] == DEFAULT}
    g2 = read(COVERAGE / "g2.json")
    model = g2["models"][DEFAULT]
    conditions = read(ROOT / "reports/sensitivity/noise.json")["conditions"]
    noise = {("clean" if r["family"] == "clean" else f"emoji-{r['dose_pct']}"): r
             for r in conditions if r["family"] in ("clean", "emoji")}
    groups = {"g2": set(VARIANTS), "noise": set(NOISE), "heldout": set(HELDOUT),
              "probes": {"emoji", "unicode", "literal", "stress", "numbers"}}
    groups["flores"] = set(archived) - groups["heldout"] - groups["probes"]
    expected = {(g, s) for g, names in groups.items() for s in names}
    if (len(groups["flores"]) != 204 or len(rows) != len(expected)
            or {(r["group"], r["subset"]) for r in rows} != expected):
        raise ValueError("Unexpected repair panel roster")
    for row in rows:
        group, name = row["group"], row["subset"]
        if group == "g2":
            ref = dict(model[name], docs=g2["documents"], normalized_docs=model[name]["inexact"])
            if name == "normalised":
                ref[DIGEST] = model[DIGEST]
        else:
            ref = noise[name]["models"][DEFAULT] if group == "noise" else archived[name]
        if (any(row[k] != int(ref[k]) for k in COMMON if k in ref)
                or any(row["base_" + k] != int(ref[k]) for k in METRICS)
                or (DIGEST in ref and row["base_sha256"] != ref[DIGEST])):
            raise ValueError(f"Frozen baseline differs for {group}/{name}")
        if (min(row[k] for k in FIELDS) < 0 or row["base_partial"] - row["repair_partial"] != 2 * row["repairs"]
                or row["base_splits"] - row["repair_splits"] != row["repairs"]
                or not 0 <= row["base_affected"] - row["repair_affected"] <= row["changed_docs"]
                or row["changed_docs"] > min(row["repairs"], row["base_affected"])
                or (row["base_sha256"] == row["repair_sha256"]) != (row["repairs"] == 0)):
            raise ValueError(f"Invalid paired counts for {group}/{name}")
    return {
        "flores": read(ROOT / "data/parallel.json")["archives"]["flores"]["sha256"],
        "g2_manifest": g2["manifest_sha256"],
        "heldout": {k: read(EXPERIMENT / "input_hashes.json")[k] for k in HELDOUT},
        "noise": {k: noise[k]["input_sha256"] for k in NOISE},
        "probes": read(COVERAGE / "domains.json")["probes_sha256"],
    }


def summary(rows, rules):
    import tokenizers

    sources = validate(rows)
    totals = {}
    for row in rows:
        group = row["group"]
        key = group if group in ("flores", "heldout") else f"{group}/{row['subset']}"
        total = totals.setdefault(key, dict.fromkeys(FIELDS, 0))
        for field in FIELDS:
            total[field] += row[field]
    return {
        "model": DEFAULT, "tokenizers": tokenizers.__version__,
        "manifest_sha256": sha(MODELS / DEFAULT / "manifest.json"),
        **rules, "inputs_sha256": sources, "counts_sha256": hashlib.sha256(csv_bytes(rows)).hexdigest(),
        "length_changes": 0, "byte_failures": 0, "decode_failures": 0,
        "flores_subsets_improved": sum(r["group"] == "flores" and r["repairs"] > 0 for r in rows),
        "totals": totals,
    }


def timing(base, candidate, repeat):
    """Alternate warm calls and report medians separately from deterministic evidence."""
    from .sensitivity_noise import perturb, sample

    docs, _ = sample()
    for name, texts in (("clean", docs), ("emoji-100", list(perturb(docs, "emoji"))[-1][-1])):
        for mode in ("raw_batch", "offsets"):
            def run(tok, mode=mode, texts=texts):
                if mode == "raw_batch":
                    return tok.raw_batch(texts)
                return [e.offsets for e in tok.encode_batch(texts, literal=True)]
            times = {base: [], candidate: []}
            for tok in times:
                run(tok)
            for i in range(repeat):
                for tok in (reversed(times) if i % 2 else times):
                    start = perf_counter()
                    run(tok)
                    times[tok].append(1000 * (perf_counter() - start))
            a, b = (median(t) for t in times.values())
            print(f"{base.backend} {name} {mode} {len(texts)} rows, {repeat} runs, medians "
                  f"{a:.2f} ms vs {b:.2f} ms ({100 * (b / a - 1):+.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--measure", action="store_true", help="Re-encode all pinned inputs")
    task.add_argument("--render", action="store_true", help="Regenerate reports from saved counts")
    task.add_argument("--time", action="store_true", help="Warm CPU timing only, never writes")
    parser.add_argument("--check", action="store_true", help="Compare without writing. Uses saved counts by default")
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--flores", type=Path, default=ROOT / "out/parallel-inputs/flores.tgz")
    parser.add_argument("--extra", type=Path, default=ROOT.parent / "results/audit/recovery/eval")
    parser.add_argument("--backend", choices=("auto", "cython", "portable"), default="auto")
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()
    if not (args.measure or args.render or args.time or args.check) or (args.time and args.check) or args.repeat < 1:
        parser.error("Choose --check, --render, --measure, or --time with a positive repeat count")
    base = load(DEFAULT, backend=args.backend)
    candidate = load(DEFAULT, backend=args.backend, repair_boundaries=True)
    rules = rule_info(base, candidate)
    if args.time:
        return timing(base, candidate, args.repeat)
    rows = (measure(base, candidate, args.flores, args.extra) if args.measure
            else saved_rows(args.output / "counts.csv"))
    data = summary(rows, rules)
    from .repair_report import figure, markdown
    files = {
        "counts.csv": csv_bytes(rows),
        "summary.json": (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode(),
        "repair.svg": figure(data).encode(), "README.md": markdown(rows, data).encode(),
    }
    for name, blob in files.items():
        path = args.output / name
        if args.check:
            if path.read_bytes() != blob:
                raise ValueError(f"Repair report differs for {name}")
        elif args.measure or name != "counts.csv":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
    print("Verified" if args.check else "Generated", len(rows), "paired panels and", rules["rules"], "rules")


if __name__ == "__main__":
    main()

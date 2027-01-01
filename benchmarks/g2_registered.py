"""Check the registered PR #6 measurements against the earlier 54 + 2 G2 run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .common import ROOT, sha
from .g2_audit import REGIONAL
from .g2_fallback import vectors
from .parallel import read_counts

REPORT = ROOT / "reports/g2-bakeoff"
REGISTRY = "74ae687a92f9ff6af9ebb9891b33dca9de0dc8fc6a4a1d0711e48193002dd0f8"
COMMIT = "6a4d4089b2a67a1258a07c8508a8f30b047a5c057bb46c29ceaf2839e8cc7abb"
HUB = "657b5142be022168fb9cb010163883ca323859c1"


def digest(row):
    # The cache key and source change when local entries move into the registry.
    # Preserve all measurements, including sparse partial-token and failure maps.
    omit = {"computed_at", "key", "provenance", "tokenizer", "versions"}
    payload = {k: v for k, v in row.items() if k not in omit}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify(results, registry, previous=None):
    if sha(registry) != REGISTRY:
        raise ValueError("Expected the pinned PR #6 tokenizers.yaml with LF endings")
    paired = read_counts(REPORT / "paired-counts.json.gz")
    with (REPORT / "summary.csv").open(encoding="utf8") as file:
        summary = {r["tokenizer"]: r for r in csv.DictReader(file)}
    if len(summary) != 57 or REGIONAL not in summary or set(summary) != set(paired["models"]):
        raise ValueError("G2 roster changed")
    hashes = {}
    # This pinned revision of PR #6 predates the regional addition. Check all 56 original adapters.
    for old in sorted(summary.keys() - {REGIONAL}):
        name = old.removeprefix("local-")
        row = read_counts(results / name / "counts.json.gz")
        if (row["tokenizer"] != name or row["docs"] != 3806 or row["corpus"] != paired["corpus"]
                or (name != old and row["provenance"]["revision"] != HUB)):
            raise ValueError(f"{name} has a different identity or corpus")
        measured = vectors(row)
        for form, counts in paired["models"][old].items():
            if measured[form] != counts:
                raise ValueError(f"{name} changed {form} counts")
        for form in ("normalised", "original"):
            partial = sum(row["partial_tokens"][form].values())
            if partial != int(summary[old]["partial_" + form]):
                raise ValueError(f"{name} changed the partial token count for {form}")
        hashes[name] = digest(row)
        if previous is not None and hashes[name] != digest(read_counts(previous / old / "counts.json.gz")):
            raise ValueError(f"{name} differs from the earlier G2 run")
    return {
        "commit": COMMIT, "registry": REGISTRY, "corpus": paired["corpus"], "documents": 3806,
        "coverage_revision": HUB, "measurement_hashes": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Original G2 combined run to verify before writing digests")
    args = parser.parse_args()
    evidence = verify(args.results, args.registry, args.previous)
    lock = REPORT / "registered.json"
    if args.previous:
        lock.write_bytes((json.dumps(evidence, indent=2) + "\n").encode())
    elif evidence != json.loads(lock.read_bytes()):
        raise ValueError("G2 measurement hashes differ from the matched runs")
    print("Verified 56 G2 adapters on 3,806 documents each.")


if __name__ == "__main__":
    main()

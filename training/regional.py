"""Append a frozen, training-only regional vocabulary to an unaligned B checkpoint."""

import json
import shutil
from hashlib import sha256
from pathlib import Path

from rai_superbpe import DEFAULT, MODELS, load, load_path
from rai_superbpe.runtime import _data_folder

VOCAB = Path(__file__).resolve().parents[1] / "reports/regional/vocab.json"
BASE = MODELS / DEFAULT
BUDGETS = (512, 1024)


def _json(obj):
    return (json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def _sha(data):
    return sha256(data).hexdigest()


def _pairs(tokenizer, extra, arm, spec):
    if type(extra) is not int or extra not in BUDGETS:
        raise ValueError(f"Expected a budget in {BUDGETS}")
    if arm not in ("mixed", "mono"):
        raise ValueError("Expected mixed or mono")
    if (spec["base"] != DEFAULT or spec["manifest_sha256"] != _sha((BASE / "manifest.json").read_bytes())
            or tokenizer.manifest["stage1_sha256"] != spec["stage1_sha256"]
            or tokenizer.coverage == "reuse" or tokenizer.perm != list(range(tokenizer.get_vocab_size()))):
        raise ValueError("Expected an unaligned B checkpoint without reuse repairs")
    # A robustness refit can change stage-two IDs. Resolve both sides by exact
    # bytes and backfill any missing pieces or duplicate outputs from the reserve.
    frozen = load(DEFAULT, normalization="literal")
    ids = {v: k for k, v in tokenizer._pieces.items() if k >= 128}
    pairs = []
    for left, right, *_ in spec[arm]:
        a, b = frozen._pieces[left], frozen._pieces[right]
        if a not in ids or b not in ids or a + b in ids:
            continue
        pairs.append((ids[a], ids[b]))
        if len(pairs) == extra:
            return pairs
    raise ValueError("Insufficient compatible pairs")


def regional_pairs(tokenizer, extra=1024, *, arm="mixed"):
    """Return pairs of existing IDs in merge order for an unaligned candidate."""
    return _pairs(tokenizer, extra, arm, json.loads(VOCAB.read_bytes()))


def extend_checkpoint(source, destination, extra=1024, *, arm="mixed", vocab=VOCAB):
    """Create an independent SuperBPE folder, preserving both original ID layouts."""
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    tok = load_path(source)
    table = Path(vocab).read_bytes()
    pairs = _pairs(tok, extra, arm, json.loads(table))
    folder = _data_folder(source)
    meta = tok.manifest.copy()
    coverage = meta.pop("coverage", {})
    size = tok.get_vocab_size()
    # Move the existing Unicode pairs into the TSV at the same ranks. Keep
    # support in the frozen fit table, never report it as fresh refit counts.
    rules = (folder / "rules.tsv").read_bytes()
    if rules and not rules.endswith(b"\n"):
        rules += b"\n"
    rules += "".join(f"{a}\t{b}\t0\t0\t0\n" for a, b in coverage.get("pairs", []) + pairs).encode()
    meta["regional"] = {
        "source_manifest_sha256": _sha((source / "manifest.json").read_bytes()),
        "source_rules_sha256": meta["rules_sha256"], "source_min_documents": meta["min_documents"],
        "source_coverage": coverage, "source_vocab": size, "arm": arm, "extra": extra,
        "vocab_sha256": _sha(table), "zero_counts_from_id": size - len(coverage.get("pairs", [])),
    }
    meta.update(vocab=size + extra, rules=len(tok.rules) + extra, rules_sha256=_sha(rules), min_documents=0)
    alignment = folder / "alignment.json"
    if alignment.exists() or (folder / "fit_to_aligned.json").exists():
        aligned = load_path(source, aligned=True)
        perm = _json(aligned.perm + list(range(size, size + extra)))
        # Source measurements no longer describe the extended encodings.
        info = _json({"rules_sha256": meta["rules_sha256"], "permutation_sha256": _sha(perm),
                      "source_alignment_sha256": _sha(alignment.read_bytes())})
    destination.mkdir(parents=True)
    shutil.copyfile(folder / "stage1.json", destination / "stage1.json")
    (destination / "rules.tsv").write_bytes(rules)
    if alignment.exists():
        (destination / "fit_to_aligned.json").write_bytes(perm)
        (destination / "alignment.json").write_bytes(info)
    (destination / "manifest.json").write_bytes(_json(meta))
    return destination

"""Verify exact byte recovery and token counts on the stock compiler's stress corpus."""
import argparse
from hashlib import sha256
from itertools import islice
from pathlib import Path

from rai_superbpe import B96, REGIONAL, load, normalize

from .common import COVERAGE, ROOT, read, write
from .json_stress import cases

PROFILES = (*COVERAGE, REGIONAL)


def verify(count, seed=742909):
    base = load(B96)
    engines = [(load(name, backend="cython"), load(name, backend="portable")) for name in PROFILES]
    stream = iter(cases([base.id_to_token(i) for i in range(128)], seed, count))
    digest = sha256()
    results = {name: {"checked": 0, "changed": 0, "saved": 0} for name in PROFILES}
    while batch := list(islice(stream, 256)):
        texts = [text for _, text in batch]
        for text in texts:
            digest.update(text.encode("utf-8") + b"\0")
        old = base.raw_batch(texts)
        first = base._raw.encode_batch_fast(texts, add_special_tokens=False)
        for name, (tok, portable) in zip(PROFILES, engines, strict=True):
            ids = tok.raw_batch(texts)
            if ids != portable.raw_batch(texts):
                raise ValueError(f"{name} Cython and portable ID mismatch")
            stats = results[name]
            for text, row, ref, initial in zip(texts, ids, old, first, strict=True):
                saved = len(ref) - len(row)
                if (saved < 0 or (tok.coverage == "reuse" and saved) or min(row, default=128) < 128
                        or tok.decode(row, False) != normalize(text) or tok.expand(row) != initial.ids):
                    raise ValueError(f"{name} failed on input {stats['checked']}")
                stats["checked"] += 1
                stats["changed"] += row != ref
                stats["saved"] += saved
    return {"seed": seed, "inputs_sha256": digest.hexdigest(), "models": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--output", type=Path, default=ROOT / "out/coverage/stress.json")
    args = parser.parse_args()
    original = read(ROOT / "reports/native-json/stress.json")
    report = verify(original["count"], original["seed"])
    if {report["inputs_sha256"]} != {r["sha256"] for r in original["models"].values()}:
        parser.error("Generated inputs differ from the original 12 fits")
    if args.check:
        if report != read(ROOT / "reports/coverage/stress.json"):
            parser.error("Stress results changed")
    else:
        write(args.output, report)
    print(report)

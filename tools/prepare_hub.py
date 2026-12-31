"""Build the runtime update for an existing Hub catalog without publishing it."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from rai_superbpe import DEFAULT, MODELS, RAISuperBPETokenizerFast


def prepare(catalog, output):
    fits = json.loads(catalog.read_bytes())
    expected = {p.parent.name for p in MODELS.glob("*/stage1.json")}
    variants = fits["variants"]
    if (fits["default"] != DEFAULT or {v["id"] for v in variants} != expected
            or len(variants) != len(expected)):
        raise ValueError("Catalog does not match the installed release")
    output.mkdir(parents=True, exist_ok=False)
    for variant in variants:
        name, relative = variant["id"], variant["subfolder"]
        target = (output / relative).resolve()
        if not target.is_relative_to(output.resolve()) or (not relative) != (name == DEFAULT):
            raise ValueError("Unexpected catalog path")
        tok = RAISuperBPETokenizerFast.from_rai(name, runtime_backend="portable")
        if tok._digests != variant["sha256"]:
            raise ValueError(f"{name} differs from the published catalog")
        with tempfile.TemporaryDirectory() as tmp:
            tok.save_pretrained(tmp)
            for filename, digest in tok._digests.items():
                if hashlib.sha256((Path(tmp) / filename).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"{name}: exported {filename} changed")
            target.mkdir(parents=True, exist_ok=True)
            # Upload only adapter files. Keep the existing fitted models, catalog,
            # model config, license, card assets, experimental specs and template.
            for src in Path(tmp).iterdir():
                if src.suffix == ".py" or src.name == "tokenizer_config.json":
                    (target / src.name).write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
        print("Verified", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.catalog, args.output)

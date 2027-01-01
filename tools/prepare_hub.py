"""Stage a Hub update offline. Do not upload or delete any remote files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from rai_superbpe import DEFAULT, MODELS, RAISuperBPETokenizerFast, display_name
from rai_superbpe.names import COVERAGE

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATHS = {name: "variants/ro65-digits-hyphens-b-" + name.rsplit("-", 1)[1] for name in COVERAGE}


def release_rows(fits, release):
    expected = {p.parent.name for p in MODELS.glob("*/stage1.json")}
    rows = list(fits["variants"])
    ids = {v["id"] for v in rows}
    if fits["default"] != DEFAULT or ids not in (expected, expected.union(COVERAGE)) or len(ids) != len(rows):
        raise ValueError("Catalog does not match the installed release")
    if release:
        for name in COVERAGE:
            if name in ids:
                continue
            meta = json.loads((MODELS / name / "manifest.json").read_bytes())
            rows.append(dict(name=display_name(name), id=name, subfolder=PROFILE_PATHS[name],
                             vocabulary=meta["vocab"], stage1=meta["cutoff"], stage2=meta["rules"],
                             coverage=meta["coverage"]["mode"]))
    seen = set()
    for row in rows:
        folder, name = row["subfolder"], row["id"]
        if (folder in seen or (folder == "") != (name == DEFAULT)
                or (folder and not re.fullmatch(r"variants/[a-z0-9-]+", folder))
                or (name in PROFILE_PATHS and folder != PROFILE_PATHS[name])):
            raise ValueError(f"Unexpected catalog path for {name}")
        seen.add(folder)
    return rows


def prepare(catalog, output, release=False):
    fits = json.loads(catalog.read_bytes())
    variants = release_rows(fits, release)
    published = {v["id"] for v in fits["variants"]}
    output.mkdir(parents=True, exist_ok=False)
    for variant in variants:
        name, relative = variant["id"], variant["subfolder"]
        target = (output / relative).resolve()
        if not target.is_relative_to(output.resolve()) or (not relative) != (name == DEFAULT):
            raise ValueError("Unexpected catalog path")
        tok = RAISuperBPETokenizerFast.from_rai(name, runtime_backend="portable")
        if name in published and tok._digests != variant["sha256"]:
            raise ValueError(f"{name} differs from the published catalog")
        if (variant["vocabulary"], variant["stage1"], variant["stage2"]) != (
                tok.vocab_size, tok.engine.cutoff, len(tok.engine.rules)):
            raise ValueError(f"{name} vocabulary differs from the catalog")
        variant["sha256"] = tok._digests
        with tempfile.TemporaryDirectory() as tmp:
            tok.save_pretrained(tmp)
            for filename, digest in tok._digests.items():
                if hashlib.sha256((Path(tmp) / filename).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"{name}: exported {filename} changed")
            target.mkdir(parents=True, exist_ok=True)
            for src in Path(tmp).iterdir():
                if release or src.suffix == ".py" or src.name == "tokenizer_config.json":
                    data = src.read_bytes()
                    if src.name not in tok._digests:
                        data = data.replace(b"\r\n", b"\n")
                    if src.name == "config.json":
                        # The Hub's tokenizer-only config names the shared class.
                        # tokenizer_config.json advertises both AutoTokenizer paths.
                        data = b'{"tokenizer_class": "RAISuperBPETokenizer"}\n'
                    (target / src.name).write_bytes(data)
        print("Verified", name, flush=True)
    if release:
        fits["variants"] = variants
        (output / "catalog.json").write_bytes((json.dumps(fits, ensure_ascii=False, indent=2) + "\n").encode())
        for name in ("NOTICE", "LICENSE"):
            shutil.copyfile(ROOT / name, output / name)
        shutil.copyfile(ROOT / "deployment/huggingface/model-card.md", output / "README.md")
        (output / "requirements.txt").write_bytes(b"transformers>=5.27.1,<6\ntokenizers==0.23.3\nnumpy>=1.26\njinja2>=3.1\n")
        render_assets(output / "assets")


def render_assets(dest):
    from resvg_py import svg_to_bytes

    dest.mkdir()
    for name, source in {
        "romanian-leaderboard": "figures/public",
        "flores-ro-en": "figures/parallel",
        "training-mix": "figures/training-mix",
        "segmentation": "figures/segmentation",
        "byte-coverage": "coverage/g2",
    }.items():
        svg = (ROOT / "reports" / (source + ".svg")).read_text(encoding="utf-8")
        (dest / (name + ".png")).write_bytes(svg_to_bytes(svg_string=svg, width=2080))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--release", action="store_true", help="Stage all 14 bundles, the catalog, model card and figures")
    args = parser.parse_args()
    prepare(args.catalog, args.output, args.release)

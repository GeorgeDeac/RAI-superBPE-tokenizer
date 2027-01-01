"""Stage a Hub update offline. Do not upload or delete any remote files."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from rai_superbpe import B96, DEFAULT, MODELS, RAISuperBPETokenizerFast, display_name
from rai_superbpe.names import COVERAGE, REGIONAL, UNICODE

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATHS = {name: "variants/ro65-digits-hyphens-b" + name.removeprefix(B96)
                 for name in (*COVERAGE, REGIONAL)}


def variant_path(name, root):
    if name == root:
        return ""
    if name in PROFILE_PATHS:
        return PROFILE_PATHS[name]
    mix, split, arm = name.lower().split("-")
    share = "ro65" if mix == "quota" else mix
    rule = {"both": "digits-hyphens", "baseline": "standard"}[split]
    return f"variants/{share}-{rule}-{arm}"


def release_rows(fits, release):
    # The regional bundle has its own stage1.json, unlike the two coverage profiles.
    expected = {p.parent.name for p in MODELS.glob("*/manifest.json")}
    previous = expected - {REGIONAL}
    rows = [dict(v) for v in fits["variants"]]
    ids = {v["id"] for v in rows}
    root = fits["default"]
    catalogs = ((B96, previous.difference(COVERAGE)), (B96, previous),
                (UNICODE, previous), (REGIONAL, expected))
    if (root, ids) not in catalogs or root not in ids or len(ids) != len(rows):
        raise ValueError("Catalog does not match the installed release")
    for row in rows:
        if row["subfolder"] != variant_path(row["id"], root):
            raise ValueError(f"Unexpected catalog path for {row['id']}")
    if release:
        for name in (*COVERAGE, REGIONAL):
            if name in ids:
                continue
            meta = json.loads((MODELS / name / "manifest.json").read_bytes())
            row = {"name": display_name(name), "id": name, "vocabulary": meta["vocab"],
                   "stage1": meta["cutoff"], "stage2": meta["rules"]}
            if name in COVERAGE:
                row["coverage"] = meta["coverage"]["mode"]
            rows.append(row)
        for row in rows:
            if row["id"] == REGIONAL:
                row["name"] = display_name(REGIONAL)
            row["subfolder"] = variant_path(row["id"], DEFAULT)
    return rows


def prepare(catalog, output, release=False):
    fits = json.loads(catalog.read_bytes())
    variants = release_rows(fits, release)
    if release:
        fits["default"] = DEFAULT
    published = {v["id"] for v in fits["variants"]}
    output.mkdir(parents=True, exist_ok=False)
    for variant in variants:
        name, relative = variant["id"], variant["subfolder"]
        target = (output / relative).resolve()
        if not target.is_relative_to(output.resolve()) or (not relative) != (name == fits["default"]):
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
                    if not relative and name in PROFILE_PATHS:
                        # Keep a named copy of the root, including on v1.3 runtime updates.
                        alias = output / PROFILE_PATHS[name]
                        alias.mkdir(parents=True, exist_ok=True)
                        (alias / src.name).write_bytes(data)
        print("Verified", display_name(name), flush=True)
    if release:
        fits["variants"] = variants
        (output / "catalog.json").write_bytes((json.dumps(fits, ensure_ascii=False, indent=2) + "\n").encode())
        for name in ("NOTICE", "LICENSE"):
            shutil.copyfile(ROOT / name, output / name)
        shutil.copyfile(ROOT / "deployment/huggingface/model-card.md", output / "README.md")
        (output / "requirements.txt").write_bytes(b"transformers>=5.27.1,<6\ntokenizers==0.23.3\nnumpy>=1.26\njinja2>=3.1\n")
        render_assets(output / "assets")


def asset_sources():
    return {
        "romanian-leaderboard": "figures/public",
        "flores-ro-en": "figures/parallel",
        "training-mix": "figures/training-mix",
        "segmentation": "figures/segmentation",
        **{name: "figures/" + name for name in (
            "g2-rates", "g2-paired", "translation-rates", "paired-savings", "vocabulary",
            "compression-loss", "prompt-savings", "rai-context"
        )},
        "byte-coverage": "coverage/g2",
        "flores-plus": "flores-plus/translation",
        "flores-overhead": "flores-plus/overhead",
        "romanian-pairs": "romanian-pairs/overhead",
        "romanian-savings": "romanian-pairs/savings",
        "rewrite-sensitivity": "sensitivity/paired",
        "research-repair": "interactions/repair",
        "research-comparison": "bytespan/comparison",
        "research-loss": "interactions/loss",
        "research-coverage": "unicode-explorer/coverage",
        **{"compare-" + key: "leaderboards/" + key for key in (
            "rewrites", "rewrites-frontier", "noise", "noise-curves", "noise-fallback",
            "domains", "domains-languages", "rai108", "numbers", "technical",
            "context", "context-cache", "throughput"
        )},
        "domain-bpb": "domain/bpb",
        "g4-answers": "g4/answers",
        **{"selection-" + key: "selection/" + key for key in ("coverage", "prefill", "scratch")},
        **{key: "figures/" + key for key in ("quality", "runtime")},
        **{"default-" + p.stem: "default/" + p.stem
           for p in sorted((ROOT / "reports/default").glob("*.svg")) if p.is_file()},
    }


def render_assets(dest):
    from resvg_py import svg_to_bytes

    dest.mkdir()
    for name, source in asset_sources().items():
        svg = (ROOT / "reports" / (source + ".svg")).read_text(encoding="utf-8")
        (dest / (name + ".png")).write_bytes(svg_to_bytes(svg_string=svg, width=2080))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--release", action="store_true", help="Stage all 15 bundles, the catalog, model card and figures")
    args = parser.parse_args()
    prepare(args.catalog, args.output, args.release)

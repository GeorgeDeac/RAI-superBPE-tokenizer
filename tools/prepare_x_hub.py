"""Assemble the Unicode X bundle locally. Never contact or modify the Hub."""
import argparse
import shutil
import tempfile
from pathlib import Path

from benchmarks.common import ROOT, read, sha, write
from experiments.plus.xreport import MIXED, UNICODE_SUITES
from rai_superbpe import DEFAULT

GITHUB = "https://github.com/GeorgeDeac/RAI-superBPE-tokenizer"
ARCHIVE = "bee8fbe9ea669d5565f4d86867dffacbac5e0d9c"


def catalog(source):
    entries = []
    for tag in UNICODE_SUITES:
        suite = read(MIXED / (tag + ".json"))
        if suite["base_name"] != DEFAULT or suite["decoder"]["vocab_size"] != 96512:
            raise ValueError(f"{tag} does not use B Unicode")
        for mode in ("learned", "X", "adaptive", "parallel"):
            runs = suite["models"][mode]["runs"]
            if [r["seed"] for r in runs] != [42, 73]:
                raise ValueError(f"Unmatched seeds for {tag}/{mode}")
            for run in runs:
                rel = f"{tag}/{mode}-{run['seed']}"
                folder = source / rel
                cfg = read(folder / "config.json")
                weights = folder / "model.safetensors"
                if (cfg["base_name"] != DEFAULT or cfg["model"] != suite["decoder"]
                        or cfg["parallel"] != (mode == "parallel")
                        or sha(weights) != run["checkpoint"] or sha(folder / "config.json") != run["config"]):
                    raise ValueError(f"Checkpoint drift for {rel}")
                entries.append(dict(folder=f"checkpoints/unicode/{rel}", variant=mode,
                                    protocol=suite["budget"], seed=run["seed"], parameters=run["parameters"],
                                    precision=cfg["dtype"], bytes=weights.stat().st_size,
                                    pooled_bpb=run["bpb"]["all"], romanian_bpb=run["bpb"]["ro"],
                                    weights_sha256=run["checkpoint"], config_sha256=run["config"]))
    return dict(github=GITHUB, base_tokenizer="XooR/RAI-superBPE-tokenizer", base_revision="v1.3.0",
                base_id=DEFAULT, base_vocab_size=96512, legacy_revision=ARCHIVE,
                native_format="Use load_native with the matching Unicode bundle.", checkpoints=entries)


def assemble(source, destination):
    from experiments.plus.xhf import export_checkpoint
    from experiments.plus.xhf.portable import export_portable
    import resvg_py

    data = catalog(source)
    with tempfile.TemporaryDirectory() as tmp:
        export_checkpoint(source / "large/learned-42", tmp)
        export_portable(tmp, destination)
    write(destination / "checkpoints.json", data)
    for row in data["checkpoints"]:
        relative = row["folder"]
        folder = destination / relative
        folder.mkdir(parents=True)
        for name in ("config.json", "model.safetensors"):
            shutil.copyfile(source / relative.removeprefix("checkpoints/unicode/") / name, folder / name)
    (destination / "assets").mkdir()
    figures = ROOT / "reports" / "figures"
    for name, folder in (("savings", MIXED), ("loss", MIXED), ("romanian-english", figures),
                         ("paired-savings", figures), ("vocabulary", figures)):
        source = "parallel" if name == "romanian-english" else name
        svg = (folder / (source + ".svg")).read_text("utf-8")
        (destination / "assets" / (name + ".png")).write_bytes(resvg_py.svg_to_bytes(svg_string=svg, width=2160))
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(ROOT / name, destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    assemble(args.source, args.destination)

"""Prepare an isolated, pinned Tokenizers tree and a complete reviewable patch."""

import argparse
import shutil
import subprocess
from pathlib import Path

SOURCE = "https://github.com/huggingface/tokenizers.git"
TAG = "v0.23.3"
REVISION = "301277072263fb3830eb66eec7e47adadf76f1dc"
NATIVE = Path(__file__).resolve().parents[1] / "native" / "hf"


def prepare(destination, source=SOURCE):
    dest = Path(destination).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new directory. {dest} already exists.")
    subprocess.run(
        [
            "git",
            "clone",
            "--no-hardlinks",
            "--single-branch",
            "--branch",
            TAG,
            "--depth=1",
            "--config",
            "core.autocrlf=false",
            "--",
            str(source),
            str(dest),
        ],
        check=True,
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(dest), *args])

    if git("rev-parse", "HEAD").decode().strip() != REVISION:
        raise ValueError(f"{TAG} must point to {REVISION}")
    patch = str(NATIVE / "integration.patch")
    git("apply", "--check", patch)
    git("apply", patch)
    model = "tokenizers/src/models/superbpe.rs"
    shutil.copyfile(NATIVE / "superbpe.rs", dest / model)
    test = "bindings/python/tests/bindings/test_superbpe.py"
    shutil.copyfile(NATIVE / "test_superbpe.py", dest / test)
    git("add", "--intent-to-add", model, test)
    git("diff", "--check")
    # Keep the distribution-specific local version out of the upstream change.
    (dest / "superbpe.patch").write_bytes(git("diff", "--binary"))
    prefix = 'name = "tokenizers-python"\nversion = "0.23.3'
    for name in ("Cargo.toml", "Cargo.lock"):
        path = dest / "bindings/python" / name
        data = path.read_text(encoding="utf-8")
        if data.count(prefix + '"') != 1:
            raise ValueError(f"Unexpected crate version in {path}")
        path.write_text(data.replace(prefix, prefix + "+superbpe.2"), encoding="utf-8", newline="\n")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", default=SOURCE, help="Local clone or Git URL with the pinned tag")
    args = parser.parse_args()
    print(prepare(args.destination, args.source))

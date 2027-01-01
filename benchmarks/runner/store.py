"""Local experiment registry, immutable measurement objects and atomic file writes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import tomllib
from contextlib import contextmanager
from pathlib import Path

from benchmarks.common import ROOT, read, sha
from rai_superbpe import DEFAULT, MODELS, REGIONAL, UNICODE, available, load, load_path
from rai_superbpe.runtime import _data_folder

# Aliases are persistent experiment names. The selection study uses the 96,512-ID control.
ALIASES = {"superBPE-unicode": UNICODE, "superBPE-regional": REGIONAL}
DEFAULT_ALIAS = next(alias for alias, model in ALIASES.items() if model == DEFAULT)
BUNDLED = {**{name: name for name in available()}, **ALIASES}


def locations(root=ROOT):
    audit = root.parent / "results/audit"
    upstream = root.parent / "upstream"
    bakeoff = upstream / "tokenizer-bakeoff"
    return {
        "external": root / "external",
        "parallel": root / "out/parallel-inputs",
        "heldout": audit / "recovery/eval",
        "train": audit / "recovery/parts/ro.jsonl",
        "sample": audit / "quota/sample.jsonl",
        "wiki": audit / "recovery/early_two_round/corpora/wikipedia/20231101.ro/train-00000-of-00002.parquet",
        "lab_wiki": root.parent / "results/lab_replay/clean.jsonl",
        "g2": bakeoff / "corpus",
        "bakeoff": bakeoff,
        "rai150m": upstream / "rai-150m-base",
        "g2_harness": root / "out/g2-harness",
        "flores_harness": bakeoff,
        "flores_plus": bakeoff / "artifacts/local.yaml",
        "hub_catalog": root / "out/norm/catalog.json",
    }


def configure(home, overrides, root=ROOT):
    paths = locations(root)
    config = home / "config.toml"
    settings = tomllib.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    if set(settings) - {"inputs"}:
        raise ValueError(f"{config} supports [inputs] only")
    explicit = set(settings.get("inputs", {}))
    for key, path in settings.get("inputs", {}).items():
        paths[key] = (config.parent / Path(path).expanduser()).resolve()
    for entry in overrides:
        key, sep, path = entry.partition("=")
        if not sep or not path:
            raise ValueError("Expected --input KEY=PATH")
        paths[key] = Path(path).expanduser().resolve()
        explicit.add(key)
    if "bakeoff" in explicit:
        for key, suffix in (
            ("g2", "corpus"),
            ("flores_harness", "."),
            ("flores_plus", "artifacts/local.yaml"),
        ):
            if key not in explicit:
                paths[key] = paths["bakeoff"] / suffix
    unknown = set(paths) - locations(root).keys() - {"cuda", "parts", "capped"}
    if unknown:
        raise ValueError(f"Unknown input keys: {sorted(unknown)}")
    return paths


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def save(path, data):
    """Replace a whole file, preserving unchanged files and their mtimes."""
    if isinstance(data, str):
        data = data.encode()
    elif not isinstance(data, bytes):
        data = encoded(data)
    if path.is_file() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


@contextmanager
def lock(folder):
    """An OS lock is released even when a run is killed midway."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Another process is writing {folder}") from exc
        yield


def valid(name):
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name)
        or name.endswith(".")
        or re.match(r"^(aux|con|prn|nul|com\d|lpt\d)(\.|$)", name, re.IGNORECASE)
    ):
        raise ValueError(f"Invalid experiment name {name!r}")
    return name


def folder(home, name):
    return home / "experiments" / valid(name)


def names(home):
    return sorted(p.parent.name for p in (home / "experiments").glob("*/fit.json"))


def register(home, name, path, description=""):
    path = path.expanduser().resolve(strict=True)
    if path.is_file() and path.name == "tokenizer.json":
        path = path.parent
    if not path.is_dir():
        raise ValueError("Pass a SuperBPE directory or a tokenizer.json file")
    load_path(path)
    with lock(home):
        if name.casefold() in {key.casefold() for key in [*BUNDLED, *names(home)]}:
            raise ValueError(f"Name already in use: {name}")
        save(folder(home, name) / "fit.json", {"name": name, "path": str(path), "description": description})


def resolve(home, name, remember=False):
    record = folder(home, name) / "fit.json"
    if name in BUNDLED:
        if remember:
            save(record, {"name": name, "bundled": BUNDLED[name]})
        return MODELS / BUNDLED[name]
    if not record.is_file() or read(record)["name"] != name:
        raise ValueError(f"Unknown experiment {name!r}. Register a checkpoint first.")
    return Path(read(record)["path"])


def checkpoint_files(path):
    data = _data_folder(path)
    if (data / "stage1.json").exists():
        return [path / "manifest.json", data / "stage1.json", data / "rules.tsv"]
    return [path / "tokenizer.json"]


def checkpoint(path):
    return digest({p.name: sha(p) for p in checkpoint_files(path)})


def tokenizer(name, path):
    return load(BUNDLED[name]) if name in BUNDLED else load_path(path)

"""Shared inputs and reporting for the runtime and proxy experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rai_superbpe import normalize
from rai_superbpe.names import COVERAGE, REGIONAL

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "reports" / "experiment"
PUBLIC = ("wiki", "books", "legal")
PARENTS = ("ro70-both", "ro70-baseline", "quota-both", "quota-baseline")
MATRIX = tuple(parent + suffix for parent in PARENTS for suffix in ("", "-A", "-B", "-C"))
# Only the original 12 fits have calibrated single-stage boundary programs.
NATIVE_FITS = tuple(sorted(set(MATRIX) - set(PARENTS)))
MODELS = MATRIX + COVERAGE + (REGIONAL, "ro70-digits", "ro70-hyphen", "quota-digits", "quota-hyphen")


def report_name(name: str) -> str:
    """Keep the original report keys while accepting package model names."""
    return name + "-BPE" if name in PARENTS else name


def output_dir(path: Path | None, smoke: bool) -> Path:
    dest = path or ROOT / "out" / ("smoke" if smoke else "benchmarks")
    if dest.resolve().is_relative_to(EXPERIMENT.resolve()):
        raise ValueError("Choose an output directory outside reports/experiment")
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def read(path: Path):
    return json.loads(path.read_bytes())


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())
    tmp.replace(path)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def texts(path: Path):
    """Stream JSONL. The historical training split uses 't' instead of 'text'."""
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                doc = json.loads(line)
                text = doc.get("text", doc.get("t")) if isinstance(doc, dict) else None
                if not isinstance(text, str) or not text:
                    raise ValueError(f"{path}:{i} requires a nonempty string in 'text' or 't'")
                yield normalize(text)


def domains(extra: Path | None = None, *, proxy: bool = False) -> dict[str, list[str]]:
    data = {key: list(texts(ROOT / "data" / "public" / f"{key}.jsonl")) for key in PUBLIC}
    if extra is not None:
        for key in (("web",) if proxy else ("web", "en", "code", "maths")):
            path = extra / f"{key}.jsonl"
            if path.is_file():
                data[key] = list(texts(path))
        if len(data) == len(PUBLIC):
            raise ValueError(f"No supplemental domain files found in {extra}")
    if not all(data.values()):
        raise ValueError("Empty evaluation corpus")
    return data


def require_cuda():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA benchmarks require a BF16-capable GPU and a CUDA build of PyTorch")
    return torch

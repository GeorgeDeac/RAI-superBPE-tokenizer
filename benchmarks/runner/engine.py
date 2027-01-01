"""Per-suite execution. Only a verified, complete object can satisfy a cache lookup."""

from __future__ import annotations

import importlib
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.common import ROOT, read, sha

from .store import digest, folder, resolve_fit, save, tokenizer

MODULES = {
    **dict.fromkeys(("compression", "fallback", "linguistic"), "romanian"),
    **dict.fromkeys(("sensitivity", "context", "parallel", "multilingual", "domains"), "panels"),
    **dict.fromkeys(("runtime", "integration", "quality", "gpu"), "systems"),
}
QUICK = ("compression", "linguistic", "runtime")
STANDARD = QUICK + ("fallback", "sensitivity", "context", "integration")
PRESETS = {
    "smoke": ("compression", "runtime"),
    "quick": QUICK,
    "standard": STANDARD,
    "full": tuple(MODULES),
    "release": tuple(MODULES),
}
OPTIONAL = {
    "integration": ("transformers", "huggingface-hub", "jinja2", "wrapt", "vllm", "sglang"),
    "quality": ("torch", "safetensors"),
    "gpu": ("torch",),
}


@dataclass
class Context:
    tok: object
    path: Path
    name: str
    root: Path
    work: Path
    inputs: dict[str, Path]
    smoke: bool
    device: str


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def signature(suite, inputs, smoke, device, *, repair_boundaries=False):
    module = importlib.import_module("." + MODULES[suite], __package__)
    files = set(module.dependencies(suite, ROOT, {} if smoke and suite == "quality" else inputs))
    files.update((Path(__file__), Path(__file__).with_name("store.py"), Path(module.__file__)))
    files.update(ROOT / "src/rai_superbpe" / f for f in ("__init__.py", "runtime.py", "text.py"))
    hashes = {}
    for path in sorted(files):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input {path}")
        label = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        # Input overrides can be outside the checkout. Do not expose machine paths.
        for key, base in inputs.items():
            if path.is_relative_to(base):
                label = f"@{key}/{path.relative_to(base).as_posix()}"
                break
        if label in hashes:
            raise ValueError(f"Ambiguous input name: {label}")
        hashes[label] = sha(path)
    packages = {}
    for package in ("tokenizers", "numpy", "scipy", *OPTIONAL.get(suite, ())):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    spec = {
        "suite": suite,
        "files": hashes,
        "packages": packages,
        "smoke": smoke,
        "python": platform.python_version(),
        "device": device,
        "normalization": "romanian",
        "repair_boundaries": repair_boundaries,
    }
    if MODULES[suite] == "systems":
        spec["machine"] = [
            platform.platform(),
            platform.processor(),
            os.cpu_count(),
            os.getenv("RAYON_NUM_THREADS"),
            os.getenv("OMP_NUM_THREADS"),
        ]
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise ImportError(
                "CUDA unavailable. Use --device cpu or supply --input cuda=FILE for projections."
            )
        spec["gpu"] = [torch.cuda.get_device_name(), torch.version.cuda]
    return spec


def check_result(result):
    metrics = result["metrics"]
    if not metrics or set(result["lower"]) - metrics.keys():
        raise ValueError("Missing or inconsistent metric directions")
    for row in [metrics, *result["references"].values()]:
        for label, x in row.items():
            if not isinstance(label, str) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ValueError(f"Invalid value in {label!r}")
    if result.get("errors"):
        raise ValueError(", ".join(result["errors"]))


def lookup(home, fingerprint, spec):
    key = digest([fingerprint, spec])
    index = home / "cache" / (key + ".json")
    if index.exists():
        try:
            uid = read(index)["object"]
        except (ValueError, KeyError, TypeError):
            return None, None
        if not isinstance(uid, str) or len(uid) != 64 or set(uid) - set("0123456789abcdef"):
            return None, None
        obj = home / "objects" / (uid + ".json")
        if obj.is_file() and sha(obj) == uid:
            data = read(obj)
            if data["checkpoint"] == fingerprint and data["protocol"] == spec:
                check_result(data["result"])
                return uid, data
    return None, None


def state_path(home, name, smoke):
    return folder(home, name) / ("smoke" if smoke else "full")


def inspect(home, name, inputs, smoke=False, *, fit=None):
    """Do not silently include stale or damaged results in a comparison."""
    fit = fit or resolve_fit(home, name)
    fingerprint = fit.fingerprint
    results, states = {}, {}
    for marker in sorted(state_path(home, name, smoke).glob("*.json")):
        suite = marker.stem
        state = read(marker)
        if state["checkpoint"] != fingerprint:
            states[suite] = "stale checkpoint"
        elif state["status"] != "complete":
            states[suite] = state["status"] + " " + state.get("reason", "")
        else:
            try:
                spec = signature(suite, inputs, smoke, state["device"], repair_boundaries=fit.repair_boundaries)
                obj = home / "objects" / (state["object"] + ".json")
                if digest(spec) != state["protocol"]:
                    states[suite] = "stale inputs or code"
                elif not obj.exists() or sha(obj) != state["object"]:
                    states[suite] = "missing or corrupt object"
                else:
                    data = read(obj)
                    if data["protocol"] != spec or data["checkpoint"] != fingerprint:
                        raise ValueError("Mismatched object")
                    check_result(data["result"])
                    results[suite] = data
                    states[suite] = "complete"
            except (OSError, ImportError, ValueError, KeyError) as exc:
                states[suite] = f"unavailable {exc}"
    return fingerprint, results, states


def run(home, name, inputs, suites, *, smoke=False, device="cpu", force=False, dry=False):
    fit = resolve_fit(home, name, remember=not dry)
    fingerprint = fit.fingerprint
    base = folder(home, name)
    target = state_path(home, name, smoke)
    ok = True

    def event(status, **extra):
        record = dict(
            time=now(),
            status=status,
            suite=suite,
            device=hardware,
            checkpoint=fingerprint,
            repair_boundaries=fit.repair_boundaries,
            smoke=smoke,
            **extra,
        )
        save(target / (suite + ".json"), record)
        save(base / "history" / f"{time.time_ns()}-{suite}.json", record)

    for suite in suites:
        hardware = device if suite in ("quality", "gpu") else "cpu"
        start = time.monotonic()
        if not dry:
            event("started")
        try:
            spec = signature(suite, inputs, smoke, hardware, repair_boundaries=fit.repair_boundaries)
            uid, _ = (None, None) if force else lookup(home, fingerprint, spec)
            cached = bool(uid)
            print(f"{suite}: {'cached' if cached else 'measure'}", flush=True)
            if dry:
                continue
            if not cached:
                module = importlib.import_module("." + MODULES[suite], __package__)
                with TemporaryDirectory(dir=base) as temp:
                    tok = tokenizer(name, fit.path, repair_boundaries=fit.repair_boundaries)
                    ctx = Context(tok, fit.path, name, ROOT, Path(temp), inputs, smoke, hardware)
                    result = getattr(module, suite)(ctx)
                    check_result(result)
                if signature(suite, inputs, smoke, hardware, repair_boundaries=fit.repair_boundaries) != spec:
                    raise ValueError("Dependencies changed during measurement")
                data = {"protocol": spec, "checkpoint": fingerprint, "measured": now(), "result": result}
                uid = digest(data)
            if resolve_fit(home, name).fingerprint != fingerprint:
                raise ValueError("Checkpoint changed during the run")
            if not cached:
                save(home / "objects" / (uid + ".json"), data)
                save(home / "cache" / (digest([fingerprint, spec]) + ".json"), {"object": uid})
            event(
                "complete",
                protocol=digest(spec),
                object=uid,
                cached=cached,
                seconds=round(time.monotonic() - start, 3),
            )
        except Exception as exc:  # noqa: BLE001 - record a suite failure and continue independent work
            status = "blocked" if isinstance(exc, (FileNotFoundError, ImportError)) else "failed"
            if not dry:
                event(status, reason=str(exc))
            print(f"{suite}: {status} ({type(exc).__name__}: {exc})", file=sys.stderr)
            ok = False
    return ok

"""Gate new fits against the current published tokenizer."""

from __future__ import annotations

import math

from rai_superbpe import DEFAULT, display_name
from rai_superbpe.names import label_for

from .engine import STANDARD, inspect
from .store import ALIASES, BUNDLED

REFERENCE = display_name(DEFAULT)
REFERENCE_TITLE = label_for(DEFAULT).title
TOKENS = "Public tokens"
FALLBACK = "G2 byte fallback (%)"


def entry(name):
    return display_name(BUNDLED[name]) if name in BUNDLED else f"`{name}`"


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    # Keep the published precision of small G2 fallback rates and their differences.
    precision = 8 if abs(value) < 1 else 6
    return f"{value:,.{precision}f}".rstrip("0").rstrip(".")


def _measurement_protocol(data):
    # Repair changes the candidate's IDs, while the measurement itself is identical.
    return {k: v for k, v in data["protocol"].items() if k != "repair_boundaries"}


def compare(home, name, other, inputs, suites):
    _, results, states = inspect(home, name, inputs)
    reference = display_name(ALIASES[other]) if other in ALIASES else None
    against = {} if reference else inspect(home, other, inputs)[1]
    print(f"| Suite | Metric | {entry(name)} | {entry(other)} | Difference |")
    print("|---|---|---:|---:|---:|")
    count, missing = 0, []
    for suite in suites or states:
        if suite not in results:
            missing.append(suite)
            continue
        data = results[suite]
        result = data["result"]
        if reference:
            ref = result["references"].get(reference, {})
        elif suite in against and _measurement_protocol(against[suite]) == _measurement_protocol(data):
            ref = against[suite]["result"]["metrics"]
        else:
            ref = {}
        matched = result["metrics"].keys() & ref.keys()
        if not matched:
            missing.append(suite)
        for key in sorted(matched):
            a, b = result["metrics"][key], ref[key]
            arrow = "↓" if key in result["lower"] else "↑"
            print(f"| {suite} | {key} {arrow} | {fmt(a)} | {fmt(b)} | {fmt(a - b)} |")
            count += 1
    if missing:
        print("No matching current measurements for " + ", ".join(missing))
    return bool(count) and not (suites and missing)


def validate(home, name, inputs, tokens=0, fallback=0, required=STANDARD):
    fingerprint, results, states = inspect(home, name, inputs)
    issues = [
        f"{s}: {states.get(s, 'not measured')}"
        for s in sorted(set(required) | set(states))
        if s not in results
    ]
    for suite, metric, limit in (("compression", TOKENS, tokens), ("fallback", FALLBACK, fallback)):
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("Tolerances must be finite and nonnegative")
        if suite not in results:
            continue
        row = results[suite]["result"]
        value = row["metrics"][metric]
        ref = row["references"].get(REFERENCE, {}).get(metric)
        if ref is None:
            issues.append(f"{suite}: missing {REFERENCE_TITLE} reference for {metric}")
            continue
        delta = (value - ref) * 100 / ref if metric == TOKENS else value - ref
        unit = "%" if metric == TOKENS else " pp"
        print(f"{metric}: {fmt(value)} vs {REFERENCE_TITLE} {fmt(ref)} ({delta:+.6f}{unit})")
        if delta > limit + 1e-10:
            issues.append(f"Increase in {metric.lower()} exceeds {fmt(limit)}{unit}")
    if issues:
        raise ValueError("Validation failed\n  " + "\n  ".join(issues))
    print(f"Validated {name} ({len(results)} current suites)")
    return {
        "name": name,
        "checkpoint": fingerprint,
        "results": results,
        "limits": {"tokens_pct": tokens, "fallback_pp": fallback},
    }

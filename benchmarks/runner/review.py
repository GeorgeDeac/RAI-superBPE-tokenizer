"""Gate new fits against the published SuperBPE B Unicode reference."""

from __future__ import annotations

import math

from rai_superbpe import DEFAULT, display_name

from .engine import STANDARD, inspect

REFERENCE = display_name(DEFAULT)
TOKENS = "Public tokens"
FALLBACK = "G2 byte fallback (%)"


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def compare(home, name, other, inputs, suites):
    _, results, states = inspect(home, name, inputs)
    use_archive = other == "superBPE-unicode"
    against = {} if use_archive else inspect(home, other, inputs)[1]
    print(f"| Suite | Metric | `{name}` | `{other}` | Difference |")
    print("|---|---|---:|---:|---:|")
    count, missing = 0, []
    for suite in suites or states:
        if suite not in results:
            missing.append(suite)
            continue
        data = results[suite]
        result = data["result"]
        if use_archive:
            ref = result["references"].get(REFERENCE, {})
        elif suite in against and against[suite]["protocol"] == data["protocol"]:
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
        ref = row["references"][REFERENCE][metric]
        delta = (value - ref) * 100 / ref if metric == TOKENS else value - ref
        unit = "%" if metric == TOKENS else " pp"
        print(f"{metric}: {fmt(value)} vs {fmt(ref)} ({delta:+.6f}{unit})")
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

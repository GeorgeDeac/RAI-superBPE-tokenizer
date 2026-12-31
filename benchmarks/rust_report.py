"""Rebuild the Rust comparison tables from measured runs and the stock reports."""

import argparse
from pathlib import Path
from statistics import median

from rai_superbpe import DEFAULT, display_name

from .common import ROOT, read


def render(directory):
    parity, speed, memory = (read(directory / p) for p in ("parity.json", "speed.json", "memory.json"))
    stock = read(ROOT / "reports/native-json/verified.json")
    stress = read(ROOT / "reports/native-json/stress.json")
    names = sorted(parity["models"], key=lambda n: (n != DEFAULT, display_name(n)))
    if not (
        len(names) == 12
        and set(names) == set(speed["models"]) == set(stock["models"]) == set(stress["models"])
    ):
        raise ValueError("Provide complete, matching runs of all 12 variants")
    if speed["tokenizers"] != parity["tokenizers"] or speed["transformers"] != parity["transformers"]:
        raise ValueError("Inconsistent library versions")
    errors, timing = [], []
    total = generated = old = old_stress = 0
    ratios = {key: [] for key in ("ids", "hf", "spans", "decode")}
    for name in names:
        current = parity["models"][name]
        original = stock["models"][name]["groups"]
        synthetic = stress["models"][name]
        if current["mismatches"] or current["stress_sha256"] != synthetic["sha256"]:
            raise ValueError(f"{name} has a mismatch or changed stress inputs")
        for key in ("controls", "aligned_controls"):
            checks = current[key]
            if checks["cases"] != 128 or any(v for k, v in checks.items() if k != "cases"):
                raise ValueError(f"{name} failed {key}")
        if current["groups"].keys() != original.keys():
            raise ValueError("Missing or unexpected domains")
        for key, group in current["groups"].items():
            if (
                group["samples"] != original[key]["samples"]
                or group["tokens"] != original[key]["trained_tokens"]
            ):
                raise ValueError(f"{name} changed {key} inputs or trained lengths")
            total += group["samples"]
        generated += sum(group["samples"] for group in current["stress"].values())
        mistakes = sum(group["after"] for group in original.values())
        stress_errors = sum(group["after"] for group in synthetic["groups"].values())
        old += mistakes
        old_stress += stress_errors
        label = display_name(name)
        if name == DEFAULT:
            label = f"**{label}**"
        errors.append(f"| {label} | {mistakes:,} | {stress_errors:,} | {current['mismatches']} |")
        row = speed["models"][name]
        for k, values in ratios.items():
            values.append(row["ratios"][k])
        timing.append("| " + label + " | " + " | ".join(f"{row['ratios'][k]:.2f}×" for k in ratios) + " |")
    if (total, generated) != (432768, 2400000):
        raise ValueError("The published report requires all optional domains and stress cases")
    sizes = memory["median_delta_bytes"]
    default = speed["models"][DEFAULT]["MB_s"]
    rows = []
    for key, title in zip(
        ratios, ("IDs only", "Transformers IDs", "Transformers with offsets", "Decode"), strict=True
    ):
        rows.append(
            f"| {title} | {default['portable_' + key]:.2f} | {default['rust_' + key]:.2f} | "
            f"{ratios[key][0]:.2f}× | {median(ratios[key]):.2f}× |"
        )
    newline = "\n"
    return f"""# Rust SuperBPE results

**{total + generated:,} input and variant comparisons, zero mismatches.** The Rust model executes both learned stages. The single-stage compiler previously changed IDs on {old:,} corpus cases and {old_stress:,} generated cases before verification. Rust needs no Python verification or fallback.

[Build and load](../../docs/rust-native.md) · [Per-domain IDs and controls](parity.json) · [CPU trials](speed.json) · [Memory trials](memory.json) · [Regression runs](regression.md)

## Correctness

Each tokenizer saw 36,064 historical inputs from 23 groups and 200,000 unique generated inputs. The same inputs were reused across variants. Counts include each variant once, even though we checked both learned and aligned layouts. The Rust column combines both sets. The stock columns count inputs with a different ID sequence before applying the optional Python verifier.

| Variant | Stock on historical inputs | Stock on generated inputs | Rust on both |
|---|---:|---:|---:|
{newline.join(errors)}

The [runner](../../benchmarks/rust_native.py) checks direct IDs, fast batch IDs, Transformers IDs and offsets against the trained portable encoder. It checks the alternate layout against the saved permutation and verifies normalized decoding in both layouts. It stops on the first error. All 128 literal control spellings, keep/skip decoding and trusted ChatML insertion were tested separately for each layout. Public document ID digests match the original reports. Generated input hashes match the [stock stress run](../native-json/stress.json).

The corpus covers Romanian Wikipedia, books, law, web text, clitics, diacritics, syntax, spacing, numbers, prompts, English, code, math, FLORES and WMT. The generated inputs cover Romanian, indentation, clitics, Unicode, code, markup, numbers and control strings. Repeated inputs across groups are possible. These tests establish agreement on the measured inputs. They do not measure language model quality.

## CPU throughput

The first two columns are MB/s for the default SuperBPE B. Ratios divide Rust throughput by portable throughput for the same task. Values above 1 favor Rust. The final column is the median of the 12 individual ratios.

| Operation | Portable | Rust | B ratio | Median ratio |
|---|---:|---:|---:|---:|
{newline.join(rows)}

The [benchmark](../../benchmarks/rust_speed.py) uses the same {sum(speed["documents"].values())} whole documents ({speed["source_bytes"]:,} UTF-8 bytes) as the previous adapter trials. The paths run in shuffled order after a warm-up. Each rate uses the median of {speed["repeats"]} timings. The runner checks outputs on every trial. The comparator is the optimized portable two-stage adapter with deferred alignments. Both paths use Tokenizers {speed["tokenizers"]}, Transformers {speed["transformers"]}, Python {speed["python"]} and {speed["rayon_threads"]} Rayon threads on {speed["platform"]}. This measures CPU tokenization on one host. It excludes loading and model inference.

| Variant | IDs | Transformers | With offsets | Decode |
|---|---:|---:|---:|---:|
{newline.join(timing)}

## Retained memory

For the default B checkpoint, the median increase in process resident memory was **{sizes["rust"] / 2**20:.1f} MiB for Rust** and **{sizes["portable"] / 2**20:.1f} MiB for the portable adapter**. The [memory check](../../benchmarks/rust_memory.py) used {len(memory["samples"]["rust"])} fresh processes per implementation. It measures the change after loading and an encode/decode pass, with common imports and source text already in memory. Peak allocation and model weights are outside this measurement.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "reports/rust-native")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.directory / "README.md"
    content = render(args.directory)
    if args.check:
        if output.read_text(encoding="utf-8") != content:
            raise ValueError("Rust results page needs updating")
    else:
        output.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

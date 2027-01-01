"""Rebuild the Rust comparison tables from measured runs and the stock reports."""

import argparse
from pathlib import Path
from statistics import median

from rai_superbpe import B96, DEFAULT, MODELS, display_name
from rai_superbpe.names import COVERAGE

from .common import ROOT, read


def render(directory):
    parity, speed, memory = (read(directory / p) for p in ("parity.json", "speed.json", "memory.json"))
    stock = read(ROOT / "reports/native-json/verified.json")
    stress = read(ROOT / "reports/native-json/stress.json")
    public = read(ROOT / "reports/public.json")
    catalog = {p.parent.name for p in MODELS.glob("*/manifest.json")}
    names = sorted(parity["models"], key=lambda n: (n != DEFAULT, display_name(n)))
    if not (
        len(names) == 14
        and parity.get("normalization", "romanian") == "romanian"
        and set(names) == set(speed["models"]) == catalog
        and catalog - set(COVERAGE) == set(stock["models"]) == set(stress["models"])
        and parity["corpus"] == stock["corpus"] == public["corpus"]
        and parity["count"] == stress["count"] == 200_000
        and parity["seed"] == stress["seed"]
    ):
        raise ValueError("Expected complete runs for the 12 fits and both B profiles")
    if speed["tokenizers"] != parity["tokenizers"] or speed["transformers"] != parity["transformers"]:
        raise ValueError("Inconsistent library versions")
    if parity["tokenizers"] != "0.23.3+superbpe.2":
        raise ValueError("Expected the coverage-enabled wheel")
    fingerprints = set()
    for mode in ("portable", "rust"):
        samples = memory["samples"][mode]
        if len(samples) < 3 or median(s["delta"] for s in samples) != memory["median_delta_bytes"][mode]:
            raise ValueError("Missing or inconsistent memory trials")
        for sample in samples:
            if (
                sample["model"] != DEFAULT
                or sample["delta"] != sample["after"] - sample["before"]
                or any(sample[k] != parity[k] for k in ("tokenizers", "transformers"))
            ):
                raise ValueError("Unexpected memory trial")
            fingerprints.add(sample["ids"])
    if len(fingerprints) != 1:
        raise ValueError("Memory trials used different IDs")
    stream = read(directory / "streaming.json")
    archived = read(ROOT / "reports/coverage/streaming.json")
    if set(stream) != {B96, *COVERAGE}:
        raise ValueError("Check all three B streaming profiles")
    stream_rows = []
    for name in (DEFAULT, COVERAGE[0], B96):
        sample = stream[name]
        expected = archived[name]
        fields = (
            "samples_sha256",
            "prompts",
            "tokens",
            "prefix_chars",
            "append_chars",
            "previous",
            "reused",
            "median_chars",
        )
        if (
            sample["backend"] != "rust"
            or sample["tokenizers"] != parity["tokenizers"]
            or sample["workers"] != speed["rayon_threads"]
            or any(sample[k] != expected[k] for k in fields)
            or any(len(sample[k + "_ids_sha256"]) != 64 for k in ("prefix", "full"))
        ):
            raise ValueError(f"{name} streaming evidence differs")
        full, append = (sample["seconds"][k] for k in ("full", "append"))
        if (
            len(full) != 5
            or len(append) != 5
            or min(*full, *append) <= 0
            or sample["speedup"] != median(full) / median(append)
        ):
            raise ValueError(f"{name} inconsistent streaming trials")
        stream_rows.append(
            f"| {display_name(name)} | {sample['reused']:,} / {sample['previous']:,} | "
            f"{1000 * median(full):.1f} | {1000 * median(append):.1f} | {sample['speedup']:.2f}× |"
        )
    errors, timing = [], []
    total = generated = old = old_stress = 0
    ratios = {key: [] for key in ("ids", "hf", "spans", "decode")}
    for name in names:
        current = parity["models"][name]
        # Stock compilation applies only to original fits. For the profiles
        # use B's *input* counts and hashes, never its output IDs or errors.
        baseline = B96 if name in COVERAGE else name
        original = stock["models"][baseline]["groups"]
        synthetic = stress["models"][baseline]
        manifest = read(MODELS / name / "manifest.json")
        if (
            current["coverage_rules"] != len(manifest.get("coverage", {}).get("pairs", []))
            or current["vocab"] != manifest["vocab"]
        ):
            raise ValueError(f"{name} incomplete rule or vocabulary coverage")
        if {k: v["samples"] for k, v in current["stress"].items()} != {
            k: v["samples"] for k, v in synthetic["groups"].items()
        }:
            raise ValueError(f"{name} incomplete stress coverage")
        for key, group in public["models"][name]["domains"].items():
            if current["groups"][key]["ids_sha256"] != group["ids_sha256"]:
                raise ValueError(f"{name} {key} public ID digest differs")
        if current["mismatches"] or current["stress_sha256"] != synthetic["sha256"]:
            raise ValueError(f"{name} has a mismatch or changed stress inputs")
        for key in ("controls", "aligned_controls"):
            checks = current[key]
            if checks != {
                "cases": 128,
                "bare_json_errors": 0,
                "flagged_json_errors": 0,
                "hf_literal_errors": 0,
                "skip_errors": 0,
                "keep_errors": 0,
                "chat_errors": 0,
            }:
                raise ValueError(f"{name} failed {key}")
        if len(current["groups"]) != 23 or current["groups"].keys() != original.keys():
            raise ValueError("Missing or unexpected domains")
        for key, group in current["groups"].items():
            if (
                group["samples"] != original[key]["samples"]
                or (name != DEFAULT and group["tokens"] != original[key]["trained_tokens"])
                or (name == DEFAULT and group["tokens"] > original[key]["trained_tokens"])
            ):
                raise ValueError(f"{name} changed {key} inputs or trained lengths")
            total += group["samples"]
        generated += sum(group["samples"] for group in current["stress"].values())
        columns = "— | —"
        if name not in COVERAGE:
            mistakes = sum(group["after"] for group in original.values())
            stress_errors = sum(group["after"] for group in synthetic["groups"].values())
            old += mistakes
            old_stress += stress_errors
            columns = f"{mistakes:,} | {stress_errors:,}"
        label = display_name(name)
        if name == DEFAULT:
            label = f"**{label}**"
        errors.append(f"| {label} | {columns} | {current['mismatches']} |")
        row = speed["models"][name]
        for k, values in ratios.items():
            for prefix in ("rust_", "portable_"):
                key = prefix + k
                times = row["nanoseconds"][key]
                if (
                    len(times) != speed["repeats"]
                    or min(times) <= 0
                    or row["MB_s"][key] != speed["source_bytes"] * 1000 / median(times)
                ):
                    raise ValueError(f"{name} inconsistent throughput for {key}")
            ratio = median(row["nanoseconds"]["portable_" + k]) / median(row["nanoseconds"]["rust_" + k])
            if row["ratios"][k] != ratio:
                raise ValueError(f"{name} inconsistent ratio for {k}")
            values.append(ratio)
        timing.append("| " + label + " | " + " | ".join(f"{row['ratios'][k]:.2f}×" for k in ratios) + " |")
    if (total, generated) != (504896, 2800000):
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

**{total + generated:,} comparisons across 14 configurations, zero mismatches.** Each export ran both stages in Rust. Checks covered the original 12 fits, B Reuse and the default B Unicode in learned and aligned ID order. No Python verification or fallback runs inside the exported model.

[Build and load](../../docs/rust-native.md) · [Per-domain IDs and controls](parity.json) · [CPU trials](speed.json) · [Memory trials](memory.json) · [Regression runs](regression.md)

## Correctness

Each tokenizer saw 36,064 historical inputs from 23 groups and 200,000 unique generated inputs. The same inputs were reused across variants. Counts include each variant once, even though we checked both learned and aligned layouts. The Rust column combines both sets. The historical [single-stage compiler](../native-json/README.md) changed IDs on {old:,} corpus cases and {old_stress:,} generated cases before verification across its 12 supported fits. The dashes mark the two coverage profiles it cannot export.

| Variant | Stock on historical inputs | Stock on generated inputs | Rust on both |
|---|---:|---:|---:|
{newline.join(errors)}

The [runner](../../benchmarks/rust_native.py) checks direct IDs, fast batch IDs, Transformers IDs and character offsets against the portable encoder and saved permutation. It also checks normalized decoding and word group agreement between the two layouts. It stops on the first error. All 128 literal control spellings, keep/skip decoding and trusted ChatML insertion were tested separately for each layout. Public document ID digests match the original reports. Generated input hashes match the [stock stress run](../native-json/stress.json).

Separately, both layouts passed direct stage-two probes for all **{parity["models"][DEFAULT]["coverage_rules"]} Unicode merges** and **{parity["models"][COVERAGE[0]]["coverage_rules"]} Reuse repairs**, plus standalone and in-context text probes for each rule. These probes are excluded from the comparison total. B Unicode uses 96,512 entries and its learned-order JSON occupies {parity["models"][DEFAULT]["json_bytes"]:,} bytes. Reuse retains 96,000 entries and B’s token counts while changing some IDs and character boundaries.

The corpus covers Romanian Wikipedia, books, law, web text, clitics, diacritics, syntax, spacing, numbers, prompts, English, code, math, FLORES and WMT. The generated inputs cover Romanian, indentation, clitics, Unicode, code, markup, numbers and control strings. Repeated inputs across groups are possible. These tests establish agreement on the measured inputs. They do not measure language model quality.

## CPU throughput

The first two columns are MB/s for the default SuperBPE B Unicode. Ratios divide Rust throughput by portable throughput for the same task. Values above 1 favor Rust. The final column is the median of the 14 individual ratios.

| Operation | Portable | Rust | B Unicode ratio | Median ratio |
|---|---:|---:|---:|---:|
{newline.join(rows)}

The [benchmark](../../benchmarks/rust_speed.py) uses the same {sum(speed["documents"].values())} whole documents ({speed["source_bytes"]:,} UTF-8 bytes) as the previous adapter trials. The paths run in shuffled order after a warm-up. Each rate uses the median of {speed["repeats"]} timings. The runner checks outputs on every trial. The comparator is the optimized portable two-stage adapter with deferred alignments. Both paths use Tokenizers {speed["tokenizers"]}, Transformers {speed["transformers"]}, Python {speed["python"]} and {speed["rayon_threads"]} Rayon threads on {speed["platform"]}. These Windows CPU trials ran alongside other local work. They exclude loading and inference. Small differences can reflect scheduling noise. The adapter can defer alignment construction, while standalone Transformers builds native encodings even for ID-only requests.

| Variant | IDs | Transformers | With offsets | Decode |
|---|---:|---:|---:|---:|
{newline.join(timing)}

## Appending to a prompt

The [streaming trials](streaming.json) append 80 characters to each of 512 prompts with 4,096-character prefixes from the [coverage benchmark](../coverage/streaming.json). Each timing is the median of five **whole-batch** measurements. The Python stream chooses a safe cut and computes prefix deltas. Rust encodes the affected chunks. The runner compares each update with full re-encoding and separately checks prefix and final IDs against the portable backend. Times exclude initial prefix encoding, stream cloning, cache operations on a model and inference.

| Variant | Prefix IDs kept / previous | Full batch (ms) | Append batch (ms) | Full / append |
|---|---:|---:|---:|---:|
{newline.join(stream_rows)}

## Retained memory

For the default B Unicode checkpoint, the median increase in process resident memory was **{sizes["rust"] / 2**20:.1f} MiB for Rust** and **{sizes["portable"] / 2**20:.1f} MiB for the portable adapter**. The [memory check](../../benchmarks/rust_memory.py) used {len(memory["samples"]["rust"])} fresh processes per implementation. It measures the change after loading and an encode/decode pass, with common imports and source text already in memory. Peak allocation and model weights are outside this measurement.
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

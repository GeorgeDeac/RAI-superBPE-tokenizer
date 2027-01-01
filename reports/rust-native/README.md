# Rust SuperBPE results

**3,304,896 comparisons across 14 configurations, zero mismatches.** Each export ran both stages in Rust. Checks covered the original 12 fits, B Reuse and the default B Unicode in learned and aligned ID order. No Python verification or fallback runs inside the exported model.

[Build and load](../../docs/rust-native.md) · [Per-domain IDs and controls](parity.json) · [CPU trials](speed.json) · [Memory trials](memory.json) · [Regression runs](regression.md)

## Correctness

Each tokenizer saw 36,064 historical inputs from 23 groups and 200,000 unique generated inputs. The same inputs were reused across variants. Counts include each variant once, even though we checked both learned and aligned layouts. The Rust column combines both sets. The historical [single-stage compiler](../native-json/README.md) changed IDs on 798 corpus cases and 11,527 generated cases before verification across its 12 supported fits. The dashes mark the two coverage profiles it cannot export.

| Variant | Stock on historical inputs | Stock on generated inputs | Rust on both |
|---|---:|---:|---:|
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | — | — | 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 117 | 2,611 | 0 |
| SuperBPE A · 65% Romanian · standard | 77 | 2,615 | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 215 | 1,393 | 0 |
| SuperBPE A · 70% Romanian · standard | 195 | 1,393 | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | — | — | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 10 | 368 | 0 |
| SuperBPE B · 65% Romanian · standard | 10 | 354 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 51 | 689 | 0 |
| SuperBPE B · 70% Romanian · standard | 49 | 705 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 7 | 253 | 0 |
| SuperBPE C · 65% Romanian · standard | 11 | 253 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 28 | 449 | 0 |
| SuperBPE C · 70% Romanian · standard | 28 | 444 | 0 |

The [runner](../../benchmarks/rust_native.py) checks direct IDs, fast batch IDs, Transformers IDs and character offsets against the portable encoder and saved permutation. It also checks normalized decoding and word group agreement between the two layouts. It stops on the first error. All 128 literal control spellings, keep/skip decoding and trusted ChatML insertion were tested separately for each layout. Public document ID digests match the original reports. Generated input hashes match the [stock stress run](../native-json/stress.json).

Separately, both layouts passed direct stage-two probes for all **512 Unicode merges** and **311 Reuse repairs**, plus standalone and in-context text probes for each rule. These probes are excluded from the comparison total. B Unicode uses 96,512 entries and its learned-order JSON occupies 7,366,243 bytes. Reuse retains 96,000 entries and B’s token counts while changing some IDs and character boundaries.

The corpus covers Romanian Wikipedia, books, law, web text, clitics, diacritics, syntax, spacing, numbers, prompts, English, code, math, FLORES and WMT. The generated inputs cover Romanian, indentation, clitics, Unicode, code, markup, numbers and control strings. Repeated inputs across groups are possible. These tests establish agreement on the measured inputs. They do not measure language model quality.

## CPU throughput

The first two columns are MB/s for the default SuperBPE B Unicode. Ratios divide Rust throughput by portable throughput for the same task. Values above 1 favor Rust. The final column is the median of the 14 individual ratios.

| Operation | Portable | Rust | B Unicode ratio | Median ratio |
|---|---:|---:|---:|---:|
| IDs only | 4.04 | 4.79 | 1.19× | 1.16× |
| Transformers IDs | 4.34 | 4.21 | 0.97× | 1.07× |
| Transformers with offsets | 2.97 | 3.80 | 1.28× | 1.33× |
| Decode | 38.89 | 34.07 | 0.88× | 0.99× |

The [benchmark](../../benchmarks/rust_speed.py) uses the same 90 whole documents (309,695 UTF-8 bytes) as the previous adapter trials. The paths run in shuffled order after a warm-up. Each rate uses the median of 5 timings. The runner checks outputs on every trial. The comparator is the optimized portable two-stage adapter with deferred alignments. Both paths use Tokenizers 0.23.3+superbpe.2, Transformers 5.27.1, Python 3.12.8 and 6 Rayon threads on Windows. These Windows CPU trials ran alongside other local work. They exclude loading and inference. Small differences can reflect scheduling noise. The adapter can defer alignment construction, while standalone Transformers builds native encodings even for ID-only requests.

| Variant | IDs | Transformers | With offsets | Decode |
|---|---:|---:|---:|---:|
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | 1.19× | 0.97× | 1.28× | 0.88× |
| SuperBPE A · 65% Romanian · digits + hyphens | 1.16× | 0.97× | 1.41× | 0.94× |
| SuperBPE A · 65% Romanian · standard | 1.06× | 1.11× | 1.18× | 1.13× |
| SuperBPE A · 70% Romanian · digits + hyphens | 1.10× | 1.09× | 1.25× | 0.96× |
| SuperBPE A · 70% Romanian · standard | 1.14× | 0.95× | 1.37× | 1.09× |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 1.22× | 1.15× | 1.50× | 1.01× |
| SuperBPE B · 65% Romanian · digits + hyphens | 1.14× | 1.08× | 1.24× | 1.03× |
| SuperBPE B · 65% Romanian · standard | 1.19× | 0.93× | 1.35× | 0.86× |
| SuperBPE B · 70% Romanian · digits + hyphens | 1.20× | 1.08× | 1.33× | 0.89× |
| SuperBPE B · 70% Romanian · standard | 1.27× | 0.96× | 1.44× | 1.05× |
| SuperBPE C · 65% Romanian · digits + hyphens | 1.17× | 1.17× | 1.33× | 0.98× |
| SuperBPE C · 65% Romanian · standard | 1.14× | 1.07× | 1.31× | 0.89× |
| SuperBPE C · 70% Romanian · digits + hyphens | 1.14× | 0.94× | 1.29× | 0.99× |
| SuperBPE C · 70% Romanian · standard | 1.16× | 1.07× | 1.33× | 1.10× |

## Appending to a prompt

The [streaming trials](streaming.json) append 80 characters to each of 512 prompts with 4,096-character prefixes from the [coverage benchmark](../coverage/streaming.json). Each timing is the median of five **whole-batch** measurements. The Python stream chooses a safe cut and computes prefix deltas. Rust encodes the affected chunks. The runner compares each update with full re-encoding and separately checks prefix and final IDs against the portable backend. Times exclude initial prefix encoding, stream cloning, cache operations on a model and inference.

| Variant | Prefix IDs kept / previous | Full batch (ms) | Append batch (ms) | Full / append |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 390,258 / 390,794 | 417.8 | 34.1 | 12.26× |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 390,562 / 391,098 | 345.2 | 35.3 | 9.79× |
| SuperBPE B · 65% Romanian · digits + hyphens | 390,562 / 391,098 | 284.8 | 33.6 | 8.48× |

## Retained memory

For the default B Unicode checkpoint, the median increase in process resident memory was **50.0 MiB for Rust** and **146.5 MiB for the portable adapter**. The [memory check](../../benchmarks/rust_memory.py) used 3 fresh processes per implementation. It measures the change after loading and an encode/decode pass, with common imports and source text already in memory. Peak allocation and model weights are outside this measurement.

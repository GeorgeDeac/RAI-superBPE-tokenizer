# Rust SuperBPE results

**2,832,768 input and variant comparisons, zero mismatches.** The Rust model executes both learned stages. The single-stage compiler previously changed IDs on 798 corpus cases and 11,527 generated cases before verification. Rust needs no Python verification or fallback.

[Build and load](../../docs/rust-native.md) · [Per-domain IDs and controls](parity.json) · [CPU trials](speed.json) · [Memory trials](memory.json) · [Regression runs](regression.md)

## Correctness

Each tokenizer saw 36,064 historical inputs from 23 groups and 200,000 unique generated inputs. The same inputs were reused across variants. Counts include each variant once, even though we checked both learned and aligned layouts. The Rust column combines both sets. The stock columns count inputs with a different ID sequence before applying the optional Python verifier.

| Variant | Stock on historical inputs | Stock on generated inputs | Rust on both |
|---|---:|---:|---:|
| **SuperBPE B · 65% Romanian · digits + hyphens** | 10 | 368 | 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 117 | 2,611 | 0 |
| SuperBPE A · 65% Romanian · standard | 77 | 2,615 | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 215 | 1,393 | 0 |
| SuperBPE A · 70% Romanian · standard | 195 | 1,393 | 0 |
| SuperBPE B · 65% Romanian · standard | 10 | 354 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 51 | 689 | 0 |
| SuperBPE B · 70% Romanian · standard | 49 | 705 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 7 | 253 | 0 |
| SuperBPE C · 65% Romanian · standard | 11 | 253 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 28 | 449 | 0 |
| SuperBPE C · 70% Romanian · standard | 28 | 444 | 0 |

The [runner](../../benchmarks/rust_native.py) checks direct IDs, fast batch IDs, Transformers IDs and offsets against the trained portable encoder. It checks the alternate layout against the saved permutation and verifies normalized decoding in both layouts. It stops on the first error. All 128 literal control spellings, keep/skip decoding and trusted ChatML insertion were tested separately for each layout. Public document ID digests match the original reports. Generated input hashes match the [stock stress run](../native-json/stress.json).

The corpus covers Romanian Wikipedia, books, law, web text, clitics, diacritics, syntax, spacing, numbers, prompts, English, code, math, FLORES and WMT. The generated inputs cover Romanian, indentation, clitics, Unicode, code, markup, numbers and control strings. Repeated inputs across groups are possible. These tests establish agreement on the measured inputs. They do not measure language model quality.

## CPU throughput

The first two columns are MB/s for the default SuperBPE B. Ratios divide Rust throughput by portable throughput for the same task. Values above 1 favor Rust. The final column is the median of the 12 individual ratios.

| Operation | Portable | Rust | B ratio | Median ratio |
|---|---:|---:|---:|---:|
| IDs only | 4.40 | 5.67 | 1.29× | 1.24× |
| Transformers IDs | 4.46 | 4.64 | 1.04× | 1.03× |
| Transformers with offsets | 3.09 | 4.24 | 1.37× | 1.35× |
| Decode | 38.10 | 34.41 | 0.90× | 1.02× |

The [benchmark](../../benchmarks/rust_speed.py) uses the same 90 whole documents (309,695 UTF-8 bytes) as the previous adapter trials. The paths run in shuffled order after a warm-up. Each rate uses the median of 9 timings. The runner checks outputs on every trial. The comparator is the optimized portable two-stage adapter with deferred alignments. Both paths use Tokenizers 0.23.3+superbpe.1, Transformers 5.27.1, Python 3.12.8 and 6 Rayon threads on Windows. This measures CPU tokenization on one host. It excludes loading and model inference.

| Variant | IDs | Transformers | With offsets | Decode |
|---|---:|---:|---:|---:|
| **SuperBPE B · 65% Romanian · digits + hyphens** | 1.29× | 1.04× | 1.37× | 0.90× |
| SuperBPE A · 65% Romanian · digits + hyphens | 1.23× | 1.07× | 1.33× | 1.05× |
| SuperBPE A · 65% Romanian · standard | 1.26× | 0.95× | 1.35× | 0.88× |
| SuperBPE A · 70% Romanian · digits + hyphens | 1.19× | 1.04× | 1.35× | 1.01× |
| SuperBPE A · 70% Romanian · standard | 1.30× | 0.93× | 1.31× | 1.00× |
| SuperBPE B · 65% Romanian · standard | 1.22× | 1.04× | 1.37× | 1.07× |
| SuperBPE B · 70% Romanian · digits + hyphens | 1.22× | 1.03× | 1.37× | 1.00× |
| SuperBPE B · 70% Romanian · standard | 1.23× | 1.08× | 1.34× | 1.02× |
| SuperBPE C · 65% Romanian · digits + hyphens | 1.24× | 1.11× | 1.28× | 1.04× |
| SuperBPE C · 65% Romanian · standard | 1.34× | 1.00× | 1.24× | 1.09× |
| SuperBPE C · 70% Romanian · digits + hyphens | 1.25× | 1.01× | 1.26× | 1.05× |
| SuperBPE C · 70% Romanian · standard | 1.22× | 0.93× | 1.42× | 1.00× |

## Retained memory

For the default B checkpoint, the median increase in process resident memory was **55.1 MiB for Rust** and **141.2 MiB for the portable adapter**. The [memory check](../../benchmarks/rust_memory.py) used 3 fresh processes per implementation. It measures the change after loading and an encode/decode pass, with common imports and source text already in memory. Peak allocation and model weights are outside this measurement.

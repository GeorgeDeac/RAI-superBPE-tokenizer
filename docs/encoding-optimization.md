# CPU batch encoding for SuperBPE B Unicode

The optional Cython extension encoded the 90-document batch in **12.05 ms** with the existing 96,512-row checkpoint. The previous Cython build took 103.52 ms and the experimental Rust model took 91.22 ms. All three produced the same 58,514 ordered IDs. These are local CPU results under concurrent load. The [current leaderboard](../reports/leaderboards/throughput.md) includes the new SuperBPE B Unicode + regional default in a separate run.

## Same checkpoint, three implementations

| Implementation | Median encode | Encode range | Encode MB/s | Decode MB/s |
|---|---:|---:|---:|---:|
| Cython at [ec7b159](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/commit/ec7b159f9680834ef8f27f0d4237df9069190bfe) | 103.52 ms | 86.08–112.42 ms | 2.99 | 19.31 |
| Cython with both stages | 12.05 ms | 11.28–14.13 ms | **25.71** | 20.12 |
| [Two-stage Rust export](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/2d2b85ce4afca7f2fa646d3cf4b753ef44128ca3/docs/rust-native.md) | 91.22 ms | 79.64–109.44 ms | 3.40 | 11.65 |

The [driver](../benchmarks/encoding_optimization.py) ran the builds in separate processes to isolate native modules. It warmed each model, then shuffled the order in each of 15 rounds and timed one process at a time. The [raw trials](../reports/encoding-optimization.json) include the order, elapsed nanoseconds, profile of the previous Cython build and public ID digests. Throughput divides 309,695 UTF-8 bytes by the median time in decimal MB/s. Each trial encoded one mixed batch of 69 Wikipedia, 13 book and 8 legal documents through the ordinary literal-content API, then decoded each document individually. It checked the IDs and decoded strings after timing. This measures preprocessing without offsets or model inference.

The new path ran **8.59×** as fast as the previous Cython build and **7.57×** as fast as the Rust export on this input. The Python decoder is unchanged. The small difference between its two timings illustrates run-to-run noise. All 90 rows qualified for native encoding. Batches rich in combining marks, emoji or other unsupported text will spend more time in the saved tokenizer.

Both runs used an AMD Ryzen 9 3900X on Windows, Python 3.12.8 and six workers. The Cython builds used Cython 3.3.2, MSVC 14.44 and stock Tokenizers 0.23.3. The Rust process used Tokenizers 0.23.3+superbpe.2 and a verified learned-order SuperBPE B Unicode export. Other CPU jobs ran during these tests. Absolute rates and close rankings can change with scheduling.

## Comparison with 58 tokenizers

The [full 58-tokenizer table](../reports/selection/cpu.md) and [raw replay](../reports/encoding-optimization-58.json) use the same batch, one warm-up and five timed pairs per model in the [original driver](../benchmarks/throughput.py). It ran each model in turn after a fixed shuffle. Here are selected rows from that run.

| Tokenizer | Encode rank | Encode MB/s | Decode rank | Decode MB/s |
|---|---:|---:|---:|---:|
| SuperBPE A · 65% Romanian · standard | 1 | 26.53 | 2 | 21.64 |
| SuperBPE C · 65% Romanian · digits + hyphens | 2 | 26.41 | 7 | 19.63 |
| SuperBPE B · 65% Romanian · digits + hyphens | 3 | 24.86 | 3 | 20.78 |
| **SuperBPE B Unicode · 65% Romanian · digits + hyphens** | **4** | **24.78** | **6** | **19.71** |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 10 | 20.28 | 9 | 19.22 |
| Salamandra 2B | 12 | 7.66 | 55 | 3.69 |
| Gemma 3 4B | 14 | 5.64 | 58 | 3.07 |
| Neurograf 80k · original | 19 | 3.56 | 36 | 8.30 |
| BPE 96k (released) · 70% Romanian · standard | 32 | 3.20 | 22 | 9.34 |

SuperBPE B Unicode encoded at 7.74× the rate of released RAI BPE in this run. All 58 rows retained their [historical](../reports/throughput-58.json) token totals and failed round-trip counts. The Lab Unigram control had nine failures. Every other row had zero.

## What changed

Profiling the previous Cython build separated normalization screening (1.56 ms), stage one for 86 simple rows (65.52 ms), stage one for four complex rows (21.66 ms) and stage two including ID conversion (8.99 ms). Reading the 67,562 intermediate IDs alone took 1.26 ms. These are independent warm medians, so they need not sum to the end-to-end timing.

The [extension](../src/rai_superbpe/_native/_merge.pyx) now reads immutable Python strings, identifies byte-level splits and applies the saved first-stage ranks. It compacts each split in place, reuses one priority queue per document and applies phrase merges to the resulting IDs before creating Python lists. No input text cache is retained. The [runtime](../src/rai_superbpe/runtime.py) still applies the repairs for SuperBPE B Reuse.

- The fast path requires the saved Romanian normalizer, one of the two recognized isolated split expressions, exact ByteLevel settings, the 128 literal control definitions, the complete byte alphabet and deterministic BPE ranks. Padding, truncation and post-processors disable it. The three 70% Romanian standard fits retain their template post-processor and original path.
- The scanner accepts NFC-stable starters below U+0300, U+2002–U+206F and individually NFC-stable letters in U+0370–U+05FF. It maps Romanian cedillas only when normalization is requested. Unsupported rows go through the saved tokenizer in a separate batch and return to their original positions. Trusted controls, single-string encodings and offset requests still use the original tokenizer.
- OpenMP schedules independent rows for batches with at least two rows and 16,384 candidate characters. The limit is six workers, capped by CPU count and positive `RAYON_NUM_THREADS` and `OMP_NUM_THREADS` settings. `TOKENIZERS_PARALLELISM=false` requests serial execution. Set `RAI_SUPERBPE_OPENMP=0` when building to omit OpenMP. The portable engine and earlier stage-two-only binaries remain usable.

## Correctness checks

All three implementations matched the [public reference](../reports/public.json) on 3,126 documents, including **2,240,189 ordered IDs**, per-document counts, normalization probes and zero round-trip failures. A further replay of all 14 SuperBPE configurations using the new build matched the archived results for **32,079,393 IDs** with zero round-trip failures.

The [native tests](../tests/test_stream.py) compare 61,072 examples per split expression with portable encoding, covering every character through U+206F, exhaustive five-character boundary combinations and seeded mixed strings. They exercise aligned and literal modes, control spellings, concurrent batches and fallback settings. The [coverage stress replay](../benchmarks/coverage_stress.py) matched the [saved results](../reports/coverage/stress.json) on 200,000 generated inputs each for SuperBPE B Unicode and SuperBPE B Reuse. A serial build without OpenMP matched all 58,514 IDs in the timing batch. Loading the Python runtime with an older extension and with no extension also passed mixed-input smoke checks.

One edge case distinguishes the saved normalizer from the standalone data preparation utility. For U+015F U+0327 U+0327, the trained tokenizer returns U+0219 U+0327 U+0326, or IDs `[420, 264, 228, 264, 227]`. The standalone utility converts both combining cedillas to comma-below marks. Encoding retains the trained behavior in all three builds.

## Replay

Use the [native prerequisites](runtime.md#acceleration) plus the test and benchmark extras. Build in a fresh process. On Windows, close processes using the binary before rebuilding in place. The [Rust build guide](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/2d2b85ce4afca7f2fa646d3cf4b753ef44128ca3/docs/rust-native.md) covers the experimental wheel and export. Install that wheel into a separate directory with `python -m pip install --no-deps --target out/rust13/wheel-path path/to/wheel.whl` and place the default export under `out/rust13/exports/quota-both-B-unicode`. The 58-model replay needs the [external files](evaluation.md#replaying-all-58).

The following PowerShell commands use a separate source snapshot for the previous Cython build. An existing snapshot with the compiled extension can be reused.

```powershell
New-Item -ItemType Directory -Force out/upgrade/speed | Out-Null
git archive --format=zip --output=out/upgrade/speed/before.zip ec7b159f9680834ef8f27f0d4237df9069190bfe src/rai_superbpe
Expand-Archive out/upgrade/speed/before.zip out/upgrade/speed/before
python out/upgrade/speed/before/src/rai_superbpe/_native/build.py
python src/rai_superbpe/_native/build.py
$env:PYTHONPATH = "src"
$env:RAYON_NUM_THREADS = "6"
$env:OMP_NUM_THREADS = "6"
$env:TOKENIZERS_PARALLELISM = "true"
$env:OPENBLAS_NUM_THREADS = "1"
python -m benchmarks.encoding_optimization --before-src out/upgrade/speed/before/src --rust-wheel-dir out/rust13/wheel-path --rust-export out/rust13/exports/quota-both-B-unicode --output out/upgrade/speed/encoding-optimization.json --repeats 15
python -m benchmarks.throughput --external-dir external --output out/upgrade/speed/throughput-58.json --repeats 5
python -m benchmarks.public --check --models ro70-both-A ro70-both-B ro70-both-C ro70-baseline-A ro70-baseline-B ro70-baseline-C quota-both-A quota-both-B quota-both-C quota-baseline-A quota-baseline-B quota-baseline-C quota-both-B-reuse quota-both-B-unicode --output out/upgrade/speed/public-14.json
python -m pytest -q tests/test_stream.py tests/test_coverage.py
python -m benchmarks.coverage_stress --check
```

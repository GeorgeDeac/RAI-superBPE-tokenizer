# CPU evaluation of SuperBPE+ X

[Aggregate results](../reports/x2/coverage.json) · [Evaluator](../experiments/plus/xeval.py) · [Original X](plus-x.md) · [SuperBPE B reference](../reports/plus/eval-quota-both-B.json) · [Model results](../reports/x2/README.md)

SuperBPE B (`quota-both-B`) emits one flat ID per position. Each SuperBPE+ X
variant emits a base ID plus an ending, a shape and a mark. A shorter
sequence can still require more computation or more bits to encode. These
counts measure sequence length only. Prediction quality, generation latency
and storage require separate measurements.

The original SuperBPE+ X uses its fixed ending list. [SuperBPE+ X learned](../reports/x2/learned.json)
uses a fitted list. [SuperBPE+ X adaptive](../reports/x2/adaptive.json) uses the same
list and can fall back to ordinary B pieces when a spelling change saves
too few positions. SuperBPE+ X parallel uses the adaptive encoding. The tables group these two
models because their input measurements are identical.

## What changed

**Learned produced the shortest sequences on every document set below.**
It removed 18,356 positions from the public X total, a 0.892% reduction
(paired 95% interval 0.812–0.978%). Across documents it shortened 1,754,
tied on 1,243 and lengthened 129 relative to X. Adaptive removed 9,694
positions from the X total, or 0.471% (0.387–0.566%). It shortened 1,216,
tied on 935 and lengthened 975.

| Normalized input | Documents | B IDs | X positions | Learned positions | Adaptive / parallel positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | 2,759 | 1,090,105 | 1,010,159 | 1,000,880 | 1,005,901 |
| Books | 235 | 426,974 | 391,385 | 386,628 | 387,557 |
| Legal | 132 | 724,832 | 656,488 | 652,168 | 654,880 |
| **Public total** | **3,126** | **2,241,911** | **2,058,032** | **2,039,676** | **2,048,338** |
| Romanian web | 1,526 | 878,970 | 812,879 | 804,624 | 807,140 |
| English | 230 | 183,407 | 171,271 | 169,435 | 169,835 |
| Code | 299 | 266,468 | 251,915 | 250,533 | 251,364 |
| Maths | 195 | 245,446 | 231,261 | 230,223 | 230,701 |
| RAI108 | 108 | 3,340 | 3,025 | 2,997 | 2,999 |
| RAI108 without diacritics | 108 | 3,398 | 3,093 | 3,036 | 3,043 |

Adaptive used 8,662 more public positions than learned but required a
nonzero modifier at only 177,283 positions (8.65%). Learned used modifiers
at 485,032 positions (23.78%) and X at 346,834 (16.85%). The [CPU timing table](../reports/x2/README.md#cpu-encoding-and-decoding)
shows the cost of converting text to and from these positions. Even the
shortest encoding took longer to produce than B on this host.

| Encoding | Extended positions reused | G2 positions/word | UD p95 distance | UD missed at 64 |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B | 99.620% | 1.1207 | 12 | 40 |
| SuperBPE+ X | 99.587% | 1.0611 | 11 | 31 |
| SuperBPE+ X learned | 99.582% | 1.0440 | 11 | 28 |
| SuperBPE+ X adaptive / parallel | 99.584% | 1.0469 | 11 | 28 |

Each encoding changed 72 of 500 public word-boundary prefixes and 2,557 of
14,633 extended prefixes. The largest extended rollback was four positions.
G2 includes 704 words in its domain passages. UD covers 9,524 sentences
and 208,940 dependency arcs. All 1,000 isolated strings from 000 through
999 took one position apiece, and all 1,000 numeric templates retained B's
digit groups. All normalized and literal round trips passed.

### Parallel text

Each pair of counts below gives Romanian followed by English. The same
FLORES sentences occur in both columns. One sentence per language changes
under normalization in each view. For example, the normalized B counts
on stripped FLORES are 47,984 and 46,006, matching the earlier report.

| Encoding | FLORES stripped | RO/EN gap | FLORES raw | WMT16 | WMT16 gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B | 47,986 / 46,010 | +4.29% | 48,077 / 46,010 | 43,938 / 44,980 | −2.32% |
| SuperBPE+ X | 43,590 / 42,564 | +2.41% | 43,681 / 42,564 | 40,468 / 41,830 | −3.26% |
| SuperBPE+ X learned | 43,215 / 42,018 | +2.85% | 43,306 / 42,018 | 40,132 / 41,354 | −2.95% |
| SuperBPE+ X adaptive / parallel | 43,310 / 42,118 | +2.83% | 43,401 / 42,118 | 40,225 / 41,450 | −2.96% |

Learned shortened both sides of stripped FLORES relative to X. The
English side lost more positions (546) than Romanian (375), increasing
the relative gap despite shorter Romanian sequences.

## Reproduce the run

From the checkout root, install the `bench` and `test` extras. Supply the four
historical JSONL files (`web`, `en`, `code`, `maths`) and the pinned
`flores.tgz` and `wmt.tgz` archives from the [parallel benchmark](parallel.md).
The command reads local files only. It fixes Rayon at three workers, limits
BLAS and OpenMP to one thread each, disables CUDA and uses the portable backend.

```sh
python -m experiments.plus.xeval --extra ../results/audit/recovery/eval --archives ../rai-superbpe/out/parallel-inputs
python -m pytest -q tests/test_xeval.py
```

By default the new run writes `out/x-eval/coverage.json`. Use `--output` to
choose a different file. To publish a fresh measurement, pass
`--output reports/x2/coverage.json` and run `python -m experiments.plus.xreport`
to refresh the timing tables. The tests check the published summary and use tiny
offline inputs to exercise the evaluator. Neither the tests nor the report
need to redistribute the external corpora.

## Measurement details

- **Matched views.** Domains use the benchmark's NFC and Romanian cedilla
  normalization. `literal` preserves the JSONL strings. RAI108 joins the
  passage and question with one newline. Its plain view removes Romanian
  diacritics after normalization. Identical views reuse the same audited
  encodings. Each different view gets a complete pass. All four encoders
  receive exactly the same bytes within each view, without BOS, EOS or
  automatic control recognition.
- **Archives.** The evaluator checks the B bundle and input hashes, every
  archived B document and sentence length, public ordered B ID hashes, and
  the original X totals and modifier counts for each public and parallel
  set. It also reproduces B's G2, UD, number and rollback baselines. Every
  structured position must consume whole consecutive B pieces with exactly
  the same bytes. Round-trip or span errors abort the run.
- **Paired comparisons.** `vs_B` and `vs_X` give 100 × (1 − candidate length /
  reference length) from totals, with positive values for shorter sequences.
  The 95% percentile intervals use 1,000 whole-document resamples with seed
  42. Public totals pool documents from all three domains. Each comparison
  uses the same document draws for both encodings.
- **Parallel inputs.** `flores` strips outer whitespace in FLORES-200 dev and
  devtest. `raw` retains it for those same 2,009 pairs. WMT16 includes all
  1,999 pairs. Primary counts preserve literal Unicode, with a `normalized`
  alternative on each side. The older X report used normalized B alongside
  literal X, so B has separate checks for each view. The gap is 100 ×
  (RO length / EN length − 1). Intervals use 10,000 paired article resamples
  with seed 42. Parallel comparison arrays hold the estimate and both 95%
  limits in that order.
- **G2 and UD.** The [linguistic probes](linguistic.md) retain their original
  field names. For structured variants, `tokens` counts positions,
  `vocab_size` counts base IDs, and first-ID sharing compares the entire
  tuple. The evaluator maps each tuple to the first and last B character
  offsets it covers, preserving repeated offsets for UTF-8 fragments.
  `literal_changes` lists replacements for metrics that differ when running
  the same probes on literal text. A distance of 64 already falls outside
  a 64-position window.
- **Stability.** A rollback removes the suffix after the longest identical
  prefix on full re-encoding. A change to any modifier counts. Five public
  prompt types each use 500 cases with 40-character continuations. The
  extended set uses 14,633 word-boundary continuations of 80 characters
  from the public and web documents. Reuse divides all retained positions
  by all previous positions. These are potential cache hits under exact
  prefix reuse. The test does not execute a model cache.
- **CPU speed.** Every timed pass uses all 3,126 normalized public documents
  (11,670,415 UTF-8 bytes) in batches of up to 64 by domain. A 64-document
  warm-up precedes three passes with shuffled model order. Encode and
  per-document decode use separate wall clocks. Output hashes and decoded
  text are checked outside the timers. The report retains individual
  nanosecond totals and reports decimal MB/s from median elapsed time.
  Timing is sensitive to concurrent work on the host.
- **Provenance.** The report includes SHA-256 digests of inputs, bundle,
  specs, source code and references. Each ordered output digest hashes the
  row length followed by each ID or tuple in field order as unsigned
  little-endian 32-bit integers. This fixes a hashing convention only.
  The report contains aggregates and digests, with no text or ID sequences.

# CPU evaluation of SuperBPE+ X

[Aggregate results](../reports/structured/coverage.json) · [Evaluator](../experiments/plus/xeval.py) · [Linguistic tables](../reports/linguistic/README.md) · [B Unicode controls](../reports/coverage/README.md) · [Historical 96k results](../reports/x2/README.md)

SuperBPE B Unicode (`quota-both-B-unicode`, abbreviated B here) emits one flat ID
per position from a vocabulary of 96,512. Each SuperBPE+ X variant emits a base
ID plus an ending, a shape and a mark. A shorter sequence can still require
more computation or more bits to encode. These counts measure sequence length
only. Prediction quality, generation latency and storage require separate
measurements.

The original SuperBPE+ X uses its fixed ending list. [SuperBPE+ X learned](../reports/x2/learned.json)
uses a fitted list. [SuperBPE+ X adaptive](../reports/x2/adaptive.json) uses the same
list and can fall back to ordinary B pieces when a spelling change saves
too few positions. SuperBPE+ X parallel uses the adaptive encoding. The tables group these two
models because their input measurements are identical.

All four configurations use B Unicode. The learned suffixes and adaptive
routing policy come from the original 96k experiments and were reused without
refitting. The [96k coverage archive](../reports/x2/coverage.json) retains the
earlier results. To reproduce the original tokenizer and its spelling policy,
import `B96` from `rai_superbpe` and use
`XTokenizer(spec, base_name=B96, normalization="literal")`.

**B and X now apply Romanian normalization by default.** They compose Unicode
to NFC and convert legacy cedillas to comma-below letters (`ş → ș`, `ţ → ț`,
including uppercase). Use `normalization="literal"` to preserve the input bytes
for source code, historical spellings or Unicode diagnostics. Both modes use
the same vocabulary, packing rules and checkpoints.

```python
from experiments.plus.xcodec import XTokenizer

text = "Ştiinţa"
default = XTokenizer()
literal = XTokenizer(normalization="literal")
assert default.decode(default.encode(text)) == "Știința"
assert literal.decode(literal.encode(text)) == text
```

## Position counts

**Learned used the fewest positions on every document set below.**
Compared with fixed X on the public corpus, learned saved
18,329 positions (0.891%, paired 95% interval 0.812–0.978%).
It shortened 1,753 documents, tied on 1,244 and lengthened 129.
Adaptive saved 9,691 positions (0.471%, paired 95% interval 0.387–0.566%).
It shortened 1,215 documents, tied on 935 and lengthened 976.

| Normalized input | Documents | B IDs | X positions | Learned positions | Adaptive / parallel positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | 2,759 | 1,088,770 | 1,008,818 | 999,564 | 1,004,564 |
| Books | 235 | 426,878 | 391,289 | 386,532 | 387,460 |
| Legal | 132 | 724,541 | 656,190 | 651,872 | 654,582 |
| **Public total** | **3,126** | **2,240,189** | **2,056,297** | **2,037,968** | **2,046,606** |
| Romanian web | 1,526 | 878,875 | 812,781 | 804,528 | 807,044 |
| English | 230 | 183,361 | 171,227 | 169,391 | 169,791 |
| Code | 299 | 266,288 | 251,740 | 250,361 | 251,189 |
| Maths | 195 | 245,118 | 230,933 | 229,895 | 230,373 |
| RAI108 | 108 | 3,340 | 3,025 | 2,997 | 2,999 |
| RAI108 without diacritics | 108 | 3,398 | 3,093 | 3,036 | 3,043 |

Adaptive used 8,638 more public positions than learned. It needed a
nonzero modifier at 177,296 positions (8.66%). Learned used modifiers
at 484,561 positions (23.78%) and fixed X at 346,388 positions (16.85%).

Only one maths document changed under normalization. Its literal spelling
added ten positions for each encoder. All other document sets in the table
had identical ordered encodings in both modes.

### Portable CPU speed

The three timed passes covered the same public documents for each encoder,
including the default normalization step. The rates below use median wall
time on a shared host. They describe the portable Python implementation
and include the cost of producing or decoding all four fields for X.

| Encoding | Encode MB/s | Decode MB/s |
| --- | ---: | ---: |
| SuperBPE B Unicode | 1.823 | 16.017 |
| SuperBPE+ X | 0.534 | 4.219 |
| SuperBPE+ X learned | 0.629 | 3.954 |
| SuperBPE+ X adaptive / parallel | 0.528 | 5.190 |

### Prefix stability and linguistic probes

| Encoding | Extended positions reused | G2 positions/word | UD p95 distance | UD missed at 64 |
| --- | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode | 99.620% | 1.1207 | 12 | 40 |
| SuperBPE+ X | 99.587% | 1.0611 | 11 | 31 |
| SuperBPE+ X learned | 99.581% | 1.0440 | 11 | 28 |
| SuperBPE+ X adaptive / parallel | 99.584% | 1.0469 | 11 | 28 |

Each encoding changed 72 of 500 public word-boundary prefixes and 2,557 of
14,633 extended prefixes. The largest extended rollback was four positions.
G2 includes 704 words in its domain passages. UD covers 9,524 sentences
and 208,940 dependency arcs. All 1,000 isolated strings from 000 through
999 took one position apiece, and all 1,000 numeric templates retained B's
digit groups. All normalized and literal round trips passed.

### Parallel text

Each pair gives Romanian followed by English under **default Romanian
normalization**. Both FLORES columns use the same sentences. “Raw” retains
outer whitespace and “stripped” removes it. Both use the same spelling policy.

| Encoding | FLORES stripped | RO/EN gap | FLORES raw | WMT16 | WMT16 gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperBPE B Unicode | 47,976 / 45,998 | +4.30% | 48,067 / 45,998 | 43,938 / 44,980 | −2.32% |
| SuperBPE+ X | 43,580 / 42,552 | +2.42% | 43,671 / 42,552 | 40,468 / 41,830 | −3.26% |
| SuperBPE+ X learned | 43,205 / 42,006 | +2.85% | 43,296 / 42,006 | 40,132 / 41,354 | −2.95% |
| SuperBPE+ X adaptive / parallel | 43,300 / 42,106 | +2.84% | 43,391 / 42,106 | 40,225 / 41,450 | −2.96% |

Learned shortened both sides of stripped FLORES relative to fixed X. The
English side lost more positions (546) than Romanian (375), increasing
the relative gap despite shorter Romanian sequences.

The **literal control** changes one sentence per language on each FLORES
view, adding two positions in Romanian and four in English for each encoder.
WMT16 gives identical ordered encodings in both modes.

| Encoding | Literal FLORES stripped | RO/EN gap | Literal FLORES raw |
| --- | ---: | ---: | ---: |
| SuperBPE B Unicode | 47,978 / 46,002 | +4.30% | 48,069 / 46,002 |
| SuperBPE+ X | 43,582 / 42,556 | +2.41% | 43,673 / 42,556 |
| SuperBPE+ X learned | 43,207 / 42,010 | +2.85% | 43,298 / 42,010 |
| SuperBPE+ X adaptive / parallel | 43,302 / 42,110 | +2.83% | 43,393 / 42,110 |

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

The evaluator writes `out/x-eval/coverage.json` by default. To refresh the
checked-in Unicode results and the [packing and gate report](../reports/linguistic/x.json),
run these commands with the same input paths. The final command rebuilds
the linguistic tables offline from the saved flat and structured reports.

```sh
python -m experiments.plus.xeval --output reports/structured/coverage.json
python -m benchmarks.xlinguistic --output reports/linguistic/x.json
python -m benchmarks.linguistic --render-only --output reports/linguistic
```

The tests check the saved summary using local fixtures. Neither the tests
nor the renderer needs the held-out files or translation archives.

## Measurement details

- **Matched views.** Each domain and language gets two complete passes over
  the same source strings. Each encoder applies its own default normalization
  on the first pass. The evaluator checks the decoded bytes against
  `rai_superbpe.normalize` independently. The second pass uses
  `normalization="literal"` and checks against the source bytes. The evaluator
  also compares ordered ID hashes whenever the two views are identical.
  RAI108 joins the passage and question with one newline. Its plain view
  removes Romanian diacritics after normalization. Both passes disable
  BOS, EOS and automatic control recognition.
- **Flat controls.** The evaluator verifies the B Unicode manifest and its
  shared B files, the corpus hashes, all saved public, RAI108 and parallel
  lengths, and the ordered public ID hashes. For the four extra domains it
  regenerates the B count vectors and verifies the ordered token and
  partial-token count digests in [the coverage CSV](../reports/coverage/domains.csv).
  It also checks B's G2, UD, number and short-prompt baselines. Every X
  position must consume whole consecutive B pieces with exactly the same
  bytes. Round-trip or span errors abort the run.
- **Paired comparisons.** `vs_B` and `vs_X` give 100 × (1 − candidate length /
  reference length) from totals, with positive values for shorter sequences.
  The 95% percentile intervals use 1,000 whole-document resamples with seed
  42. Public totals pool documents from all three domains. Each comparison
  uses the same document draws for both encodings.
- **Parallel inputs.** `flores` strips outer whitespace in FLORES-200 dev and
  devtest. `raw` retains it for those same 2,009 pairs. WMT16 includes all
  1,999 pairs. Schema 2 uses the same default normalization as the
  [parallel benchmark](parallel.md). Earlier reports put literal counts first.
  Each side now stores its byte-preserving counts and hashes under `literal`.
  The pair's own `literal` object records its gap and comparisons with literal
  B and X. The gap is 100 × (RO length / EN length − 1).
  Intervals use 10,000 paired article resamples
  with seed 42. Parallel comparison arrays hold the estimate and both 95%
  limits in that order.
- **G2 and UD.** The [linguistic probes](linguistic.md) retain their original
  field names. For structured variants, `tokens` counts positions,
  `vocab_size` counts base IDs, and first-ID sharing compares the entire
  tuple. G2 passes the original strings to `encode` and `encode_with_offsets`.
  UD uses the corresponding batch methods. The evaluator compares IDs across
  both APIs and independently checks the reported character offsets against
  the outer B spans, preserving repeated offsets for UTF-8 fragments.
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

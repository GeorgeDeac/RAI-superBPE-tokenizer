# Choosing 1,280 Unicode rows from training evidence

**Keep the published priority lists for general use.** The training-ranked
extension activated 664 new IDs on its fitting sample, up from 476 at the
same vocabulary size. On 2,250 held-out documents it produced **556 more
tokens and 1,165 more partial tokens**. One maths document accounts for
1,224 of the extra partial tokens. The aggregate is sensitive to long,
symbol-heavy documents.

[Results and tables](../reports/optimized-unicode/README.md) ·
[Per-panel counts](../reports/optimized-unicode/counts.csv) ·
[Per-ID use](../reports/optimized-unicode/allocation.csv) ·
[Machine-readable summary](../reports/optimized-unicode/summary.json)

![Partial tokens in the four held-out domains](../reports/optimized-unicode/evaluation.svg)

## What changes

All runs begin with **SuperBPE B Unicode · 65% Romanian · digits + hyphens**
and freeze its 96,512 IDs. The [previous upgrade](unicode-upgrade.md), the
training-ranked candidate and a forced diagnostic each add exactly 1,280
merge rules for a total of 97,792. All measurements precede the regional
extension and use the standard Romanian normalizer without boundary repair.
The package default and catalog stay unchanged.

[TOFU](https://arxiv.org/abs/2612.35311) motivates looking at character
coverage. Here the unit of interest is an **emitted partial token**, a
piece whose bytes do not decode independently as UTF-8. Fallback divides
the number of such tokens by all emitted tokens. Several complete tokens
can represent an emoji sequence with no fallback. A split code point
can contribute more than one partial token.

## Training sample and exclusions

The [sampler](../training/optimized_unicode.py) checks both recovered training
streams against [their digests](../data/training.json). It scans the files
once for hashes and offsets. For each source it retains at most twice the
requested number of offsets, ordered by SHA-256 of the bytes `unicode-v1\0`
followed by the exact JSONL line. The null byte follows the digit. File
offset breaks ties. Accepted documents contribute at most the first 4,096
normalized characters. Exact duplicate excerpts across sources are skipped.
This is a stratified sample of the recovered training pools, distinct from
the historical 8,192-document prefix and the full tokenizer mixture.

| Source in sampling order | Accepted | Characters | Excluded for overlap | Duplicate or empty |
|---|---:|---:|---:|---:|
| Romanian web | 8,192 | 18,143,970 | 0 | 0 |
| English education | 2,048 | 5,661,700 | 2 | 2 |
| Code | 2,048 | 6,618,802 | 113 | 1 |
| Maths | 2,048 | 5,586,841 | 224 | 0 |
| Total | 14,336 | 36,011,313 | 339 | 3 |

The recovery files already exclude matches to the public Romanian
Wikipedia, books and legal collections plus the web and English holdouts.
The later code and maths holdouts require an additional exclusion. The
sampler verifies their hashes and runs the existing
[13-word overlap filter](training-data.md#what-was-held-out) on **full
documents before clipping**, with the original short-document rules.
Exclusion counts refer to attempted documents until each target filled.
Held-out text supplies only a rejection decision. No held-out frequencies,
emoji inventory counts or perturbation results enter the ranking.

The [saved statistics](../reports/optimized-unicode/training.json) contain
source counts and ordered excerpt digests, then frozen token totals and
triples of atom path, occurrence count and supporting document count. Each
digest frames a UTF-8 excerpt with its eight-byte big-endian byte length.
No training documents are distributed here. Exact screening cannot exclude
paraphrases. Earlier experiments influenced the protected families, and
these evaluation sets have been used in prior development.

## Cost and selection

1. **Reserve rare forms.** Start with the previous 1,280-rule inventory.
   Retain all complete forms in its emoji and regional families, the Greek
   and Coptic block from its science family, and other-script forms from
   U+0590 through U+097F, including Hebrew, Arabic and Devanagari. Retain
   their prefix dependencies. These protections cost 820 IDs, including
   518 charged to emoji, 119 to regional forms, 44 to science and 139 to
   other scripts. A shared prefix is charged to its first protected user.
   These design choices preserve coverage even when an ID sees zero hits.
2. **Measure actual fragment paths.** Count left-to-right paths of two to
   four incomplete stage-one atoms in the frozen training encodings. Each
   prefix gets its own occurrence count and distinct document support.
   A leading ASCII space fused into the first atom creates a separate
   path. An ordinary complete space remains untouched. For the remaining
   460 IDs, admit only observed single scalars, optionally with a fused
   leading space, whose isolated encoding reproduces the observed path.
   Exclude duplicate byte surfaces, normalization changes, U+FFFD and
   Unicode categories beginning with `C` except the joiner U+200D.
3. **Price only new merges.** For each unpaid step let `n` be applications,
   `d` supporting documents and `k` partial tokens removed per application.
   A prefix has `k=1` and a completed scalar has `k=2`. The score is
   the sum of `k(n+4d)` over unpaid steps divided by their number. The
   factor four rewards breadth across documents. It is a heuristic.
   The prefix term counts **all** its uses, including those for unselected
   descendants. A paid prefix earns no further credit and costs no further ID.
4. **Select greedily.** Order affordable paths by descending score,
   then by descending document support and frequency for the final form,
   fewer new IDs, and finally ascending atom IDs. Reprice paths after any
   shared prefix is added. Every chosen path ends at a complete scalar.
   This procedure gives a deterministic allocation without claiming a
   global optimum.

For example, the ranked prefix with hexadecimal bytes `e68d` applied
49 times in 14 documents. Its child `e68dae` applied 45 times in 13
documents. Together these two entries removed 139 partial tokens. The
prefix appeared by itself only four times. The final allocation includes
132 prefix rows and 1,148 complete forms. A total of 438 rows include
a leading space.

![How often the new IDs appeared in the fitting sample](../reports/optimized-unicode/allocation.svg)

Independent re-encoding checked every new ID's emitted count, total tokens
and total partial tokens for each allocation. The training-ranked rules
reduced partial tokens from 13,221 to 7,441 relative to the previous
upgrade. The number of rows with ten or more hits rose from 77 to 170.
The 14,336 excerpts supplied both the ranking and these exposure figures.
They do not estimate generalization.

## What carried over

Code saved 164 tokens and English saved 20. Romanian web required seven
extra tokens and maths required 733 more. Twelve documents got shorter
and twelve got longer. The largest maths increase came from a document
with repeated mathematical italic letters and operators. The previous
upgrade had kept forms such as mathematical italic capital N and the
parallel symbol after a space. The new ranking displaced them. This is a
post-fit inspection. All documents remain in the comparison and the
allocation stayed frozen.

The [Unicode 16.0 inventory](https://unicode.org/Public/emoji/16.0/emoji-test.txt)
contains 1,177 fully qualified singletons and 2,604 sequences. Each appears
bare and after one ASCII space. Pooled fallback rose from 47.4258% to
48.3741%. These figures weight each inventory input once before pooling
token counts. They do not describe emoji frequencies in conversation.

### Forced coverage is a diagnostic

The [three-seed follow-up](../reports/repair-probe/README.md) also appends the 512
regional rules and switches boundary repair on and off at 98,304 IDs. Repair
cleared the 22 fragments in the clean passages. The 28 targeted rules removed
the fragments from the inserted emoji. Only the combination reached zero on
all three draws.

![Clean and edited partial tokens at three edit seeds](../reports/repair-probe/seeds.svg)

The existing perturbation benchmark draws from U+1F600 through U+1F64F.
Both the previous upgrade and the training-ranked candidate cover 66 of
the 80 characters without fragments in each context. The inherited emoji
priorities already include forms from this block. Only the diagnostic
requires the remaining 14, using 28 rows from the same 1,280-row budget
and reranking for the remaining 432 learned rows.

| Probe | Previous upgrade | Training-ranked | Forced diagnostic |
|---|---:|---:|---:|
| Partial tokens on clean passages | 22 | 22 | 22 |
| Partial tokens after 10% edits | 814 | 814 | 22 |
| Partial tokens after 100% edits | 8,350 | 8,350 | 22 |
| Fallback on all 7,562 Unicode 16.0 inputs | 47.4258% | 48.3741% | 47.2133% |
| Fallback on 7,168 inputs outside the probe | 47.1357% | 48.1221% | 48.1221% |

The edited panel uses the [existing 288 Romanian passages](../benchmarks/sensitivity_noise.py)
and seed 7243. Outside the probe, remove every singleton **and sequence**
containing any of the 80 characters. This removes 197 forms in each
context. Training-ranked and forced encodings have identical token and
partial-token counts per input on the remaining subset. Training-ranked
rules use no forced rows. The forced allocation is discarded after scoring.

## Replay and compatibility

Use the repository's benchmark dependencies and run from its root. The
recorded fit used Python 3.12, Unicode data 15.0, tokenizers 0.23.3 and
two Rayon threads on CPU. The offline check recomputes the ranking and
both diagnostic and comparison checkpoints from saved statistics. It
checks rule hashes, probe encodings, archived ordered count digests, paired
changes, totals, figures and tables. It needs no private text or network.
It cannot independently recover the training sample or verify all
encodings without the source files.

```sh
python -m benchmarks.optimized_unicode --check
python -m pytest -q tests/test_optimized_unicode.py tests/test_names.py
python -m benchmarks.optimized_unicode --render
```

For a full refresh, supply the two recovered training files in `--parts`,
the four locked held-out JSONL files in `--heldout` and the unmodified
Unicode 16.0 file linked above. The example writes a separate evidence
directory. Omit `--report-dir` to refresh the tracked report. The same
path option selects the inputs and outputs for `--render` and the inputs
for `--check`.

```sh
python -m benchmarks.optimized_unicode --refresh --parts ../results/audit/recovery/parts --heldout ../results/audit/recovery/eval --emoji-test out/upgrade/unicode/emoji-test-16.0.txt --report-dir out/research/optimized-evidence --checkpoint out/research/optimized-unicode
python -m benchmarks.optimized_unicode --check --report-dir out/research/optimized-evidence
```

A refresh checks normalized byte reconstruction and reserved IDs for
every scored input. The [paired archive](../reports/optimized-unicode/paired.json.gz)
stores ordered token and partial-token counts, plus split totals per
panel. Digests use little-endian uint32 pairs. The frozen and previous
upgrade measurements reproduce the [archived diagnostic results](../reports/unicode-upgrade/diagnostic-counts.csv)
for all common panels. Outside-probe and edited panels overlap other
collections, so their counts are never pooled with held-out text.

To build only the research checkpoint from the [saved rules](../reports/optimized-unicode/rules.json),
use a new destination. The builder refuses an existing folder. The refresh
command also accepts an existing matching research checkpoint.

```python
from pathlib import Path
from rai_superbpe import load_path
from training.optimized_unicode import SOURCE, extend_checkpoint

path = extend_checkpoint(SOURCE, Path("out/research/optimized-unicode"))
tokenizer = load_path(path, normalization="literal")
```

The builder validates the frozen stage one and 512 Unicode pairs, keeps
every source rank, materializes those pairs in the TSV and appends the
new rules. Count fields from ID 96,000 onward are zero placeholders.
Each new merge consumes incomplete pieces only. The alignment extends
by identity. The result accepts the existing 512-row regional extension.
Although vocabulary size matches the earlier upgrade, the tail IDs have
different meanings. Rebuild token caches and train or remap the changed
embedding and output rows before using a language model. No language-model
quality or runtime improvement follows from these counts.

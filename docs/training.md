# Training RAI BPE and SuperBPE

The small run below works offline after installation. Use Python 3.11 or newer
with `tokenizers==0.23.3`. The Python reference learner uses the standard
library for stage two. Training runs on CPU and requires neither a GPU nor
NumPy. The optional compiled learner is for large samples.

See [how SuperBPE works](../README.md#how-superbpe-works) for the vocabulary
allocations and [training data](training-data.md) for the source mixtures.
The [model index](model-index.md) lists the IDs used in commands.
After training, [register the output directory](experiments.md) to compare a new fit with the published tokenizers.

The [experimental training stages](research.md#training-and-evaluation-stages)
show where the [byte predictor](bytespan.md), [training-ranked Unicode rules](optimized-unicode.md)
and [regional allocation policies](adaptive-regional.md) enter the pipeline.
Each experiment keeps the vocabulary budget fixed within its comparison.
The [optional repair pass](repair.md) runs at encoding time and needs no additional rows.

To reproduce the default, [build SuperBPE B Unicode + regional](#rebuild-the-default-tokenizer)
from the bundled SuperBPE B Unicode tokenizer and the frozen regional pairs.
This step works offline. A fresh 98,304-entry fit with `rai-train superbpe`
would learn different rules.

## Train and load a small model

Run the following from the repository root. Every command writes a **new**
directory and checks the requested vocabulary size before publishing it.

~~~sh
python -m pip install -e .
python -m rai_superbpe.train bpe --input data/toy.txt --output out/bpe --vocab-size 448 --variant both
python -m rai_superbpe.train superbpe --input data/toy.txt --output out/super --parent out/bpe/tokenizer.json --cutoff 424 --vocab-size 448 --min-documents 2 --align-to out/bpe/tokenizer.json
~~~

The second command keeps the first 424 BPE IDs and learns 24 new rules. To
fit both stages from scratch, omit `--parent` and select the split rule.

~~~sh
python -m rai_superbpe.train superbpe --input data/toy.txt --output out/fresh --variant both --cutoff 424 --vocab-size 448 --min-documents 2
~~~

~~~python
from rai_superbpe import load_path, raw_batch

texts = ["În fiecare dimineață, Mara merge pe jos.", "Text cu <think> şi ţară."]
for path in ("out/bpe", "out/super", "out/fresh"):
    model = load_path(path)
    for ids in raw_batch(model, texts):
        print(len(ids), model.decode(ids))
~~~

`rai-train` is an alias for `python -m rai_superbpe.train`. Use `--help`
after a subcommand to inspect its options. The toy corpus has 20 documents
and exercises the pipeline. Evaluate model quality on separate, held-out data.

## Documents and vocabulary

[Gage (1994)](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm) introduced
byte pair encoding for compression. [Sennrich et al. (2016)](https://aclanthology.org/P16-1162/)
adapted it to learn subword units. RAI starts with a byte alphabet and uses
the [SuperBPE approach of Liu et al. (2025)](https://arxiv.org/abs/2503.13423)
to learn merges across word boundaries in a second stage.

* For UTF-8 text, each nonblank line is one document. The file's line ending
  is removed. Use `.jsonl` for documents containing newlines or significant
  whitespace. Each nonblank JSON line holds a string or an object such as
  `{"text":"Prima linie.\nA doua linie."}`. Both formats support `.gz`.
* Keep document order and boundaries stable. The sample digest frames each
  UTF-8 document with its eight-byte big-endian byte length. It is calculated
  before tokenization. A repeated document counts as a separate observation.
  Split, filter and deduplicate raw sources before training as appropriate.
* Every vocabulary includes the 128 RAI controls and all 256 byte symbols.
  The minimum size is 384. The tokenizer applies two rounds of NFC and
  Romanian cedilla replacement. For ordinary documents, `raw_batch` encodes
  literal strings such as `<|end_of_text|>` as content. The trainer checks
  that content never emits control IDs.
* The plain BPE learner is `tokenizers.trainers.BpeTrainer` with
  `--min-frequency 2` by default. It writes `tokenizer.json` and a manifest.
  Fit from Python with `rai_superbpe.train_bpe.fit_bpe(documents, 448, "both")`.

| Split rules | `--variant` | `mi-a` before BPE | `1234` before BPE |
|---|---|---|---|
| standard | `standard` (trainer default) | `mi` + `-a` | `1` + `2` + `3` + `4` |
| digits | `digits` | `mi` + `-a` | `123` + `4` |
| hyphens | `hyphen` | `mi-a` | `1` + `2` + `3` + `4` |
| digits + hyphens | `both` | `mi-a` | `123` + `4` |

Hyphen joining applies to letters separated by ASCII hyphens. Digit grouping
matches runs of one to three Unicode numbers, left to right. Byte-level BPE
can further subdivide each of these pieces.

## Reproduce the split-rule pilots

The eight `pilot-32k-*` and `pilot-96k-*` controls in
[data/controls](../data/controls/) use a separate Romanian Wikipedia sample.
The [pilot helper](../training/prepare_pilot.py) accepts a local copy of the
[2025-12-29 Romanian CirrusSearch dump](https://dumps.wikimedia.org/other/cirrussearch/20251229/rowiki-20251229-cirrussearch-content.json.gz)
from Romanian Wikipedia contributors under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The dump is
external and its historical URL may expire. Its pinned SHA-256 is
`276e29613fef909983931f00ae586aa7bb0ade6cfb1a00f4699d500fdfb648bd`.
The corresponding cleaned `clean.jsonl` of JSON strings in dump order also
works. Its SHA-256 is `d240da6b9a0405b9d5aa0073271e04e6571b3a8884cdda7af1353dfdad919919`.

~~~sh
python training/prepare_pilot.py --input rowiki-20251229-cirrussearch-content.json.gz --vocab-size 32000 --output out/pilot32.jsonl
python -m rai_superbpe.train bpe -i out/pilot32.jsonl -o out/pilot-32k-both --vocab-size 32000 --variant both
~~~

Repeat the second command with `standard`, `hyphen` and `digits`, changing
the output directory each time. For the larger pilot, use 96000 in both
commands and a separate output file. The helper cleans and deduplicates
articles, shuffles with seed 42, then skips the first 7,568 articles. It
rejects duplicates and 13-word overlaps with the first 1,000 articles,
the public evaluation sets and the G2 domain texts. It checks the original
digest of the selected documents joined by a zero byte. The 32k sample
has 3,178 documents and 11,998,121 characters. The 96k sample has 14,959
documents and 59,940,413 characters. Allow 8 GiB or more for the in-memory
article shuffle and exclusion index.

## How the second stage works

With `--parent`, supply a bundled plain BPE name, a folder with
`tokenizer.json` or the file itself. The trainer verifies the control IDs,
byte alphabet and merge order. Each learned BPE ID must come after both
operands. To recover a prefix, the trainer keeps the first
`cutoff - 384` merges and recursively expands later IDs. Fresh training fits
the requested cutoff directly and reads the input again to encode it.

For each new ID the learner counts adjacent pairs **within each document**.
It requires at least `--min-documents` distinct documents per pair (default
100). It picks the most frequent pair, breaking ties by the lowest left ID
and then the lowest right ID. Overlapping occurrences count toward frequency.
Replacements proceed left to right without overlap. Duplicate token strings
are skipped. If the corpus cannot support the budget, the fit fails. Use more
documents, fewer rules or a smaller support threshold.

Tokens containing a Unicode numeric character, U+FFFD (including incomplete
UTF-8 byte fragments), or a blocked sentence or line separator are ineligible.
The exact set is `BLOCK` in [train_stage2.py](../src/rai_superbpe/train_stage2.py).
This still allows joins across spaces. The three required runtime files are
`stage1.json`, `rules.tsv` and `manifest.json`. Rule rows store the two
operand IDs, frequency, document count and replacement count. Row zero
creates ID `cutoff`.

`--align-to` takes a same-sized plain RAI BPE. It writes `fit_to_aligned.json`
and `alignment.json`. Each shared token string keeps its reference ID.
New strings take the unused IDs in ascending order, following the new fit's
merge order. Load with `load_path("out/super", aligned=True)` to apply the
permutation. The default retains fit IDs. **Alignment does not make existing
weights or tokenized shards compatible.** SuperBPE B · 65% Romanian · digits + hyphens
still assigns new meanings to 23,757 rows relative to the released BPE.

## Rebuild the original document mixtures

The [training data guide](training-data.md) traces the selected documents to
five datasets and compares every sample by document count, character share and
UTF-8 bytes. See [versions and acquisition](training-data.md#source-datasets)
before preparing the two input partitions.

The original multi-gigabyte training data and supplementary holdouts are
external inputs. The repository includes trained models, the small example
and the code to mix already filtered documents. Exact reproduction starts
from the same normalized, language-filtered and decontaminated RAI parts.
Acquire the source material under its applicable terms. Keep evaluation
documents out of model training.

Supply `parts/ro.jsonl` and `parts/other.jsonl`. Each row has a document
`t` and source `s`, or equivalently `text` and `source`. For example,
`{"s":"corpora/other_full/code/train.parquet","t":"print(42)"}`. For the
65% Romanian recipe (`--recipe quota`), use `code`, `en_edu` or `maths` as
the other source name or the parent directory of the source file. The
historical parts already exclude wiki, books, legal, web and English holdouts.
The 65% Romanian recipe additionally screened code and maths as shown below.

~~~sh
python -m rai_superbpe.train mix --parts parts --recipe ro70 --output out/ro70
python -m rai_superbpe.train mix --parts parts --recipe quota --exclude heldout/code.jsonl heldout/maths.jsonl --output out/quota
~~~

The optional `--exclude` filter compares normalized, case-folded word
sequences. A shared 13-word sequence excludes a document. Held-outs of 6–12
words must occur in full. Shorter ones must match all the document's words.

Both recipes count Unicode characters and pack whole documents up to 0.1%
below each target. They default to `--budget 2000000000`. A smaller budget
must be divisible by 10 for the 70% mix or 20 for the 65% mix. A source shortfall fails
the build.

| Recipe | Selection | Original documents | Original characters |
|---|---|---:|---:|
| 70% Romanian (`ro70`) | Alternate Romanian and other documents in source order until each side reaches its 70% or 30% budget. Preserve duplicates. | 506,014 | 1,998,030,232 |
| 65% Romanian (`quota`) | Deduplicate globally. Rank each source by seeded SHA-256 and interleave by proportional deficit. | 515,238 | 1,998,021,121 |

In the 70% Romanian sample, code and English filled the other stream
before reaching maths. The 65% Romanian recipe targets 65% Romanian web, 20% educational English, 10% code and 5%
maths. It visits source names alphabetically for deduplication and breaks
equal deficits alphabetically. The rank is SHA-256 over `b"42\0"` followed
by the binary SHA-256 digest of the UTF-8 text.

Compare these SHA-256 values with the resulting `manifest.json` files. The [source trace](training-data.md#verify-the-counts) also reconstructs the historical 47.5% sample.
The 70% Romanian digest uses framed documents. The historical 65% Romanian
digest covers the exact source-labelled JSONL bytes, including LF endings.
New model manifests use the framed sample digest for either recipe.

| Item | SHA-256 |
|---|---|
| `parts/ro.jsonl` | `47d9eb4d12c176a1cf58cda0e7b9f4994f362550c8cc095b753c2be021b0c757` |
| `parts/other.jsonl` | `faf6c313beb1d5af47b8310fb84b5653fcc4618a086d2d0fd7ef61876bb03627` |
| `heldout/code.jsonl` | `e3ff4f7cf84f93b52e0b6c0ec8043ac3a4a825a7811733ee9a7f7d4568677845` |
| `heldout/maths.jsonl` | `86c3da70050965285f9c75387b38d6db45b797a3ca71bd4bd3942a99c5799266` |
| 47.5% Romanian `sample_sha256` (ordered reconstruction) | `cd44a769d47be10971f678fd479c4b9b095746b9d8eb3d6ba04b3ffa38f4d38e` |
| 70% Romanian `sample_sha256` | `0b057a25e384529bbba840442e2de69d96e456926220c09e03afcca5ab90df98` |
| 65% Romanian `sample_sha256` | `ccd341fa5fa61273247aeca0397ae7b434909ccf3e07d83efd34918280f179ee` |
| 65% Romanian `sha256` | `0e68e7b0350f54d970391f42753ec448a0f231bb6569c50050070f3dd43caa15` |

## Repeat the 96k experiment

The original CPU fits used six Rayon threads. Set `RAYON_NUM_THREADS=6`
before starting Python. For the closest reproduction use 64-bit CPython
3.12.8 and `tokenizers==0.23.3`. To rebuild the plain BPE controls use
each of the four variants on each mixture, keeping vocabulary size 96,000
and minimum frequency 2. Only the released BPE (70% Romanian, standard)
uses `--identity-template`, which reproduces the saved no-op post-processor and pair type IDs.

~~~sh
python -m rai_superbpe.train bpe -i out/ro70/sample.jsonl -o out/ro70-baseline --variant standard --identity-template --vocab-size 96000
python -m rai_superbpe.train bpe -i out/quota/sample.jsonl -o out/quota-both --variant both --vocab-size 96000
~~~

For stage two, compile the unchanged [large-corpus trainer](../training/superbpe_train.rs)
from a source checkout with Rust 1.84 or newer and a system linker. It uses
only the Rust standard library. The `.exe` suffix below also works on Unix.
An installed wheel can use a compiled executable supplied with `--trainer`.

~~~sh
rustc -O --edition 2021 training/superbpe_train.rs -o out/train.exe
python -m rai_superbpe.train prepare -i out/quota/sample.jsonl --parent quota-both -o out/cache-quota-both
python -m rai_superbpe.train superbpe --parent quota-both --cache out/cache-quota-both --cutoff 80000 --vocab-size 96000 --min-documents 100 --trainer out/train.exe --align-to ro70-baseline -o out/quota-both-B
~~~

These commands train **SuperBPE B · 65% Romanian · digits + hyphens** from
the bundled **BPE 96k · 65% Romanian · digits + hyphens**. Substitute `out/quota-both/tokenizer.json`
in **both** commands to use a refit. The cache holds little-endian uint32
parent IDs with EOS ID 1 after every document. Keep its `train.json` beside
`train.u32`. Before reusing the cache, the trainer checks the parent SHA-256, tokenizers version, file size
and encoded SHA-256. For one cutoff, substitute `--input out/quota/sample.jsonl`
for `--cache out/cache-quota-both` to encode into temporary storage.

To reproduce the original 12 SuperBPE fits, use each of these four parents with its
own sample. Keep the alignment reference fixed at the released BPE
(`ro70-baseline`), even for tokenizers trained on the 65% Romanian mix.

| Parent tokenizer | `--parent` ID | Input sample |
|---|---|---|
| BPE 96k (released) · 70% Romanian · standard | `ro70-baseline` | `out/ro70/sample.jsonl` |
| BPE 96k · 70% Romanian · digits + hyphens | `ro70-both` | `out/ro70/sample.jsonl` |
| BPE 96k · 65% Romanian · standard | `quota-baseline` | `out/quota/sample.jsonl` |
| BPE 96k · 65% Romanian · digits + hyphens | `quota-both` | `out/quota/sample.jsonl` |

Each SuperBPE tokenizer inherits the mix and split rules of its parent.
The letter specifies the vocabulary allocation.

| Tokenizer | Cutoff | New rules | Final size |
|---|---:|---:|---:|
| SuperBPE A | 64,000 | 32,000 | 96,000 |
| SuperBPE B | 80,000 | 16,000 | 96,000 |
| SuperBPE C | 88,000 | 8,000 | 96,000 |

Compare model payloads directly. Manifests may differ in provenance fields.

~~~python
from pathlib import Path
from rai_superbpe import MODELS

name = "quota-both-B"
for file in ("stage1.json", "rules.tsv", "fit_to_aligned.json"):
    assert (Path("out") / name / file).read_bytes() == (MODELS / name / file).read_bytes()
~~~

## Rebuild the default tokenizer

**SuperBPE B Unicode + regional** keeps the 80,000 first-stage IDs, 16,000 learned
merges and 512 Unicode pairs of **SuperBPE B Unicode**. The two builders
below append 1,792 rules in order. The [vocabulary breakdown](training-data.md#how-the-98304-entries-were-built)
separates the 65% Romanian base mix from the regional Wikipedia fit.
At inference, all 18,304 rules run in the same second stage.

The [regional fitter](regional.md#how-the-six-languages-share-the-vocabulary)
ranks pairs once on the frozen segmentation. See the [method comparison](references.md#regional-vocabulary)
for how this relates to ByteSpan’s language allocation and continued BPE training.

Use the source checkout with the benchmark dependencies installed and fresh output directories.

~~~python
from rai_superbpe import MODELS, REGIONAL, UNICODE, load_path
from training.unicode_upgrade import extend_checkpoint as add_unicode
from training.regional import extend_checkpoint as add_regional

expanded = add_unicode(MODELS / UNICODE, "out/unicode-97792", extra=1280)
folder = add_regional(expanded, "out/unicode-regional", extra=512, arm="mixed")
assert load_path(folder).get_vocab_size() == 98_304
for name in ("stage1.json", "rules.tsv", "manifest.json", "alignment.json", "fit_to_aligned.json"):
    assert (folder / name).read_bytes() == (MODELS / REGIONAL / name).read_bytes()
~~~

1. The [Unicode builder](unicode-upgrade.md#selection-and-compatibility)
   appends IDs 96,512–97,791 for emoji, scientific notation, symbols,
   regional letters and other scripts. Some rules form partial UTF-8 prefixes.
2. The [regional builder](regional.md#build-or-replay) appends IDs
   97,792–98,303 using compatible pairs from the [mixed table](../reports/regional/vocab.json).
   It resolves both operands by their bytes. The table comes from a
   [separate six-language Wikipedia sample](training-data.md#regional-pair-training).

Use Python 3.12.8 with Unicode data 15.0 and Tokenizers 0.23.3 to match
the recorded build. The resulting `rules.tsv` contains all 18,304 rules,
including the original 512 Unicode pairs. Counts from ID 96,000 onward
are zero placeholders. The manifest preserves the original 100-document
threshold under `unicode_upgrade` and the regional training table digest
under `regional`. Both builders extend the alignment by identity.

Train all 98,304 input and output rows. Relative to SuperBPE B Unicode,
the extra rows cost `1,792 × d` parameters with tied weights of width
`d`, twice that with untied weights, or no additional allocation if
the matrices already have 98,304 rows. Previously unused rows still need
training. Rebuild tokenized data and prompt caches. See the
[combined comparison](../reports/selection/README.md#translation-held-out-text-and-proxy-training)
for the measured results.

## Rebuild the byte coverage profiles

Both earlier profiles start from the same **SuperBPE B** fit with the 65% Romanian
mixture, digit grouping and hyphen splitting. They share its 80,000 stage-one
entries, 16,000 learned merges, 128 reserved IDs, normalization and decoding.
The [implementation](../training/fit_coverage.py) considers pairs of incomplete
UTF-8 pieces that form valid text together. It skips pairs whose concatenation
already has a vocabulary entry. Control IDs are excluded.

**SuperBPE B Reuse** enumerates pairs from the frozen vocabulary. For each pair it tries
every byte boundary from left to right and takes the first split into two
complete, existing pieces. This yields 311 two-to-two rules. A lookup after
the learned merges can shift the boundary without adding rows or changing
the token count. The runtime adjusts character offsets as well. To recover
the original first-stage segmentation, `expand()` may need to re-encode
complete spans containing a replacement pair.

**SuperBPE B Unicode** appends 512 two-to-one merges at ranks below every learned
merge. IDs 96,000 through 96,511 represent whole UTF-8 strings. Each rule
can save one token. The added symbols cannot trigger an earlier merge.
The existing ID meanings and the aligned permutation below 96,000 stay
fixed. The selection has three parts.

1. Reserve 307 missing pairs for U+00A0–U+017F. Check both the bare
   character and the character preceded by a space. Skip control,
   unassigned and normalization-changing characters.
2. Take 178 observed pairs from U+0180–U+052F, U+2000–U+206F,
   U+2190–U+22FF and U+2500–U+25FF, using the same two forms.
3. Fill the remaining 27 slots with other observed pairs. Rank observed
   pairs by descending document count, then descending occurrence count,
   then ascending ID pair. Remove duplicates while preserving priority.

The counts use the first 8,192 records in the [65% training
sample](training-data.md) in file order. That prefix contains 6,222
Romanian web, 1,343 English educational, 314 mathematics and 313 code
records. Its exact JSONL bytes, including line endings, have SHA-256
`4592e01ddea99ddf2b515d0b35749918c350a50cfcd934c022d821d4e9514ead`.
G2 diagnostics motivated the design. Neither builder uses evaluation text
to count or rank pairs. Treat G2 as a targeted regression check.

~~~sh
python -m training.fit_coverage /path/to/sample.jsonl --output src/rai_superbpe/models --check
python -m training.fit_coverage /path/to/sample.jsonl --output out/coverage-fits
~~~

The first command verifies the bundled manifests byte for byte. The second
writes self-contained folders to a new destination. Open one with
`load_path("out/coverage-fits/quota-both-B-unicode")`. The installed package
shares the four immutable SuperBPE B files across profiles to keep the wheel small.

**Training a model** requires using the same profile to encode the training
shards, validation set and prompts. Rebuild cached token IDs and prompt
caches when changing profiles. SuperBPE B Reuse changes some sequences even though
the vocabulary size stays fixed. SuperBPE B Unicode requires at least 96,512 usable
embedding and output rows. If the model pads to 98,304, enable and train
the new IDs and keep unused padding masked. With tied embeddings of width
`d`, an unpadded model adds `512 × d` parameters. Untied input and output
matrices of that width add twice as many. Neither profile needs another
decoder. See the [measured costs and model tests](../reports/coverage/README.md).

## Plan memory and disk space

* **Toy runs** fit on a normal laptop. The Python learner keeps all expanded
  documents and pair counters in memory and scans the corpus for every new
  rule. Use it for small examples and correctness checks. Always pass
  `--trainer` for the two-billion-character recipes.
* **Full fits** should run one at a time on a 64-bit machine. Budget 32 GiB
  of system RAM per run, with extra headroom for high-diversity inputs.
  Replaying **SuperBPE A · 65% Romanian · standard** used 14.97 GiB at peak for
  the compiled process alone on Windows. The 12 original fits span roughly
  433–461 million expanded positions. Each node occupies 16 bytes, with
  additional memory for the input buffer, candidate positions and heap.
  Plain BPE streams documents, but its model trainer retains unique pieces
  and pair statistics. Its memory use depends on the corpus.
* **Disk** for the original experiment includes about 3.6 GB of filtered
  input parts, roughly 4 GB of sample JSONL and 7 GB of encoded IDs if all
  four caches are kept. Mixing the 65% Romanian sample stages unique UTF-8
  documents on the output filesystem. Allow about 20 GB including inputs
  and scratch space, plus any raw source downloads. The cache and sample
  files contain recoverable training content. Keep them private.
* The stage-one cutoff is at most 131,072. The final SuperBPE vocabulary
  must be larger than the cutoff and at most 262,144. The compiled learner
  supports at most 4,294,967,294 expanded positions including document
  separators. For larger sources, select a smaller training sample first.

## Verify the training code

~~~sh
python -m pip install -e ".[test]"
python -m pytest -q tests/test_train.py tests/test_train_mix.py
~~~

The suite checks all split variants, document support and tie-breaking,
literal controls, parent expansion, cache integrity, ID alignment and the
two mixing recipes. With `rustc` and a linker installed, it also compares
the compiled learner with the Python learner on the toy example and six
seeded random corpora.

The original full-data replay also verified the following
artifacts outside the small test suite.

| Replay | Verified against the archived outputs |
|---|---|
| Plain BPE fits | All eight 32k and 96k pilot tokenizer files matched byte for byte. |
| Sample construction | The 70% and 65% Romanian mixes matched the original sample digests. |
| Parent truncation and ID alignment | All 12 stage-one files and all 12 permutations matched byte for byte. |
| Compiled stage two from cached parent IDs | SuperBPE A · 65% Romanian · standard (32,000 rules) and SuperBPE B · 65% Romanian · digits + hyphens (16,000 rules) matched byte for byte. |

# Romanian morphological boundaries

[Results for 68 tokenizers](../reports/morphology/README.md) · [Annotated forms](../data/morphology/forms.tsv) · [Counts and scores](../reports/morphology/metrics.csv) · [Scorer](../benchmarks/morphology.py)

**The 256-form panel is synthetic and awaits independent Romanian linguistic review.** It tests whether token cuts recover proposed surface divisions. It gives no estimate of their frequency in natural text or of language-model quality. A second check uses observed syntactic-word boundaries in the licensed Romanian Reference Trees test split. Its 47 forms stay outside the synthetic scores.

The panel deliberately includes the motivating examples `întrebărilor`, `neînțelegerile`, `responsabilitatea` and `electroventilului`. Related inflections share stems. The examples were selected for inspection, and overlap with tokenizer training text is unknown. Treat small differences as descriptive.

## Reading the results

The [independent AI-assisted review](../data/morphology/REVIEW.md) checked all proposed
cuts. It flagged the rare spelling `portvoce` and several possible alternative analyses.
We retained the original readings for this first comparison. No human adjudication has
taken place. The [matched refit study](../reports/interactions/README.md) uses the same forms.
The [leave-one-out analysis](../reports/morphology/README.md#how-much-can-one-form-change-the-comparison)
recomputes pooled F1 after removing both contexts of each form, including `portvoce`.
The [full table](../reports/morphology/sensitivity.csv) gives the smallest and largest paired
differences from RAI BPE 96k, omitting the same form from both tokenizers each time.

SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens recovers 123 of 484 target cuts and produces 317 extra cuts. Its full F1 is **26.62%**, compared with **26.01%** for RAI BPE 96k (released). Restricting each tokenizer to its own representable forms reverses that order, **34.83%** against **38.10%**. The subsets cover 265 and 261 of 512 inputs respectively.

One leading space changes the tradeoff. For the default, coverage rises from 36.72% to 66.80%, while recall falls from 33.06% to 17.77%. A word can have every target part in the vocabulary and still become a single token. The table shows actual default cuts with the context space hidden. Each middle dot marks one division.

| Form | Proposed analysis | Isolated | After a space |
|---|---|---|---|
| brazi | braz·i | bra·zi | brazi |
| dansăm | dans·ăm | d·ans·ăm | dans·ăm |
| întrebărilor | întrebăr·i·lor | în·treb·ărilor | întrebărilor |
| electroventilului | electro·ventil·ului | elect·ro·ven·til·ului | electro·ven·til·ului |
| dă-mi | dă·-mi | dă·-mi | dă·-mi |

![Comparison of full F1, covered F1 and coverage](../reports/morphology/comparison.svg)

Among unmodified external tokenizers, Inkling 2 Mini has the highest full F1 here (46.33%). Its coverage is 44.92%. Qwen 3 8B scores 70.90% F1 on its own covered subset, which includes just 23.05% of inputs. Use **full F1** for comparisons. The [ByteSpan paper, §4 and Figure 3](https://arxiv.org/pdf/2506.18639) explains why vocabulary filtering can distort comparisons. The Romanian panel and scoring conventions here are a separate adaptation.

## How to read an annotation

Each UTF-8 TSV row specifies a stable ID, category, surface word, proposed segments separated by `|`, and roles in the same order joined by `+`. Concatenation must recover the surface word exactly. The reference uses NFC, Romanian comma-below letters and original casing. The loader rejects legacy or decomposed spellings in the synthetic source so offsets cannot change silently. Each of eight groups has 32 distinct forms.

| Group | Proposed division | Convention |
|---|---|---|
| Bare stems | `brad` | Undivided noun used as a negative control. No boundary for a zero ending. |
| Singular | `cas\|ă` | Separate the visible singular ending from the surface stem. |
| Plural | `braz\|i` | Keep alternations in the observed stem, including the final z in this example. |
| Definite article | `drum\|uri\|le` | Separate visible plural and article. Treat article forms such as `ului` as one unit. |
| Conjugation | `cit\|ești` | One block for the inflection after the chosen stem, including theme material. |
| Derivation | `ne\|clar`, `lemn\|ar` | Mark the targeted prefix or suffix. Most bases remain whole. |
| Hyphenated clitics | `mi-\|a`, `dă\|-mi` | Keep the written hyphen on the weak pronoun. The host remains whole. |
| Compounds | `unt\|de\|lemn` | Mark constituent joins and written linking material. Include combining forms such as `electro`. |

These are coarse surface analyses. They allow visible allomorphy and group fused endings. An inflected base can have multiple marked cuts. Each form still belongs to one primary group. The panel was authored for this project under its [Apache 2.0 license](../LICENSE). No external word list or gold segmentation was copied. The published inventories of [UniSegments](https://ufal.mff.cuni.cz/universal-segmentations) and the [SIGMORPHON 2022 shared task](https://github.com/sigmorphon/2022SegmentationST) did not yield a verified Romanian gold panel covering these categories. The synthetic choices should be reviewed before using the scores for selection.

## Independent clitic check

The [bundled Romanian Reference Trees](../data/ud/README.md) supply a narrower annotation. We use only the checksum-verified test split of [UD Romanian-RRT](https://universaldependencies.org/treebanks/ro_rrt/index.html), by Verginica Barbu Mititelu, Elena Irimia, Cenel-Augusto Perez, Radu Ion, Radu Simionescu and Martin Popel. The treebank and any extracted UD annotations remain under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [original acknowledgments](../data/ud/TREEBANK.md).

Take adjacent integer CoNLL-U rows joined by `SpaceAfter=No`. Require a weak pronoun (`PRON`, `Strength=Weak`) next to a verb or auxiliary and a single hyphen at their join. Normalize both surfaces with the repository’s Romanian mapping, preserve UD’s hyphen attachment, exclude case-insensitive matches to the synthetic panel, then sort distinct case-sensitive spellings. Duplicated spellings must agree. These are **syntactic-word** divisions. UD provides no target cuts inside the verb for this check.

The default puts a cut on the annotated side of the hyphen in 8 of 94 observations (7.73% full F1). RAI BPE 96k (released) does so in 56 (43.92% full F1). Even allowing either side, the two recover 28 and 94 joins respectively. For example, after a space the default keeps `aflându-se` whole, while the released tokenizer emits `aflându` and `-se`. The two clitic samples have different word mixes and conventions. Their results should stay separate.

![Context and category breakdown](../reports/morphology/categories.svg)

## Scoring and evidence

1. Encode each surface alone and with one ASCII space. Disable special-token insertion. No sentence context is inferred. The same form in both settings contributes two observations.
2. Recover the raw token payloads using the ByteLevel alphabet, Metaspace marker and byte fallback, or tiktoken bytes. Verify the concatenation against the whole word. Remove only leading space markers from the coordinate system, including dummy markers added by some tokenizers. Verify the decoder separately. A stripped requested space is counted in `dropped_space`. Any other mismatch, unknown token or empty piece stops the run.
3. Express boundaries as UTF-8 byte offsets from the word start. Use the cumulative lengths of all reference segments except the last. Compare to all interior token cuts. Ignore word edges and standalone space tokens. A cut inside a multibyte letter is one false positive, recorded in `partial_cuts`. It cannot match a reference cut. This avoids rounding overlapping character offsets or counting two replacement characters as two cuts.
4. For each input, count matched, extra and missed cuts as TP, FP and FN. Pool these counts before computing precision `TP/(TP+FP)`, recall `TP/(TP+FN)` and F1 `2TP/(2TP+FP+FN)`. Undefined rates are blank in the CSV. If there are no reference cuts, use `exact/forms` for intact stems and leave recall and F1 undefined. Their extra cuts still lower overall precision. `exact` counts observations with identical predicted and reference cuts. `joins` counts an observation once if either edge of a hyphen is a token boundary.
5. Test each target segment for **one-token vocabulary membership**, regardless of what the merge rules actually emit. The first segment can carry any of the observed leading spaces, with leftover spaces represented by whitespace-only tokens. Subsequent segments must exist without a space. Coverage equals `representable/forms` on the full panel. The representable view re-pools just those inputs, so its own coverage is one when nonempty. Every exact match must be representable.

The [evidence](../reports/morphology/evidence.json) records input and tokenizer lock digests, library versions, ordered form IDs, each context’s marker width, dropped-space indices and all internal cuts. The `vocab` list contains zero-based indices into `inventory(rows)`, the sorted unique segments, their one- and two-space initial variants and the two whitespace strings. For each model the ID digest hashes little-endian uint32 length followed by IDs per observation, isolated panel first. Within each context the synthetic rows precede the sorted UD rows. `--check` validates this structure, regenerates scores, checks the evidence digest in the report and compares all outputs. Re-encoding verifies the original ID streams and vocabulary matches.

## Reproduce

From the repository root with the package and benchmark dependencies installed, run the following commands. The first two need only the committed files. No GPU or network is needed for either.

```sh
python -m benchmarks.morphology --check
python -m benchmarks.morphology
python -m pytest -q tests/test_morphology.py
```

The first command verifies without writing. The second regenerates the Markdown, CSV and SVGs from the existing evidence. For a full refresh install the `parallel` extra and supply the pinned [external JSONs](../src/rai_superbpe/external.json) and [parallel reference files](../data/parallel.json). The defaults are `external/` and `out/parallel-inputs/`. Add `--download` only to a measurement command to fetch missing pinned files after checking their terms.

```sh
python -m benchmarks.morphology --measure --check
python -m benchmarks.morphology --measure --output out/morphology
python -m benchmarks.morphology --output out/morphology
python -m benchmarks.morphology --measure
```

These commands respectively verify fresh predictions against the archive without writes, measure into scratch, re-render scratch, and refresh the published evidence. A single local fit can use the same synthetic full micro score. Rates returned by Python and the CSV are fractions.

```python
from benchmarks.morphology import score
from rai_superbpe import load_path

result = score(load_path("out/my-fit"))
print(result["precision"], result["recall"], result["f1"], result["coverage"])
```

## Independent review workflow

1. Generate a fresh blind sheet per Romanian-speaking reviewer. Provide the segmentation conventions and withhold the proposed answers, model names and scores. The exporter refuses to overwrite an existing sheet.
2. Keep the source digest, IDs and spellings unchanged. Enter one consistent reviewer identifier and an independent `segments` answer on every row. Use the original word for a bare stem, `|` between pieces, or `EXCLUDE` with a reason in `note` for an ambiguous or unsuitable item. Record competing analyses in the notes.
3. Validate each sheet separately. The checker rejects stale, missing, repeated or malformed rows and lists disputed IDs. It never changes the reference or promotes the results to reviewed status.

```sh
python -m benchmarks.morphology --review-sheet out/reviewer-one.tsv
python -m benchmarks.morphology --check-review out/reviewer-one.tsv
```

Before publishing a reviewed revision, reconcile disputed forms with a second Romanian linguist. Record the reviewers, agreement on exact segmentations and boundary F1, exclusions and reasons for adjudicated changes. Freeze a new dataset revision, keep this pilot identifiable and rerun every tokenizer against the same revision. Review completeness alone cannot establish reviewer independence.

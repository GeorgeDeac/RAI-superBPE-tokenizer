# Reproduce the Romanian and English comparison

[Main results](../README.md#romanian-and-english-on-the-same-content) · [All configurations](../reports/parallel/README.md) · [Vocabulary study](../reports/parallel/vocabulary.md) · [Calculator](../reports/parallel/index.html)

The question is how much input space the same translated content takes. A community comparison of 12 tokenizers motivated this experiment. We retain its three controls, add SuperBPE, its single-stage parents and [SuperBPE+ X](plus-x.md), and test the savings in a second domain. The [training samples](training-data.md) and existing tokenizer files are unchanged.

One position holds a flat token or an X tuple of base ID, ending, shape and mark. X uses a separate model. X adaptive and X parallel have the same encoder and different prediction heads, giving **69 configurations and 68 encoders**. Position savings measure sequence length. They do not establish lower prices, fewer bytes or faster decoding.

## Check the archived run offline

Run from the root of this checkout. Only the core package and NumPy are required to recompute the statistics and rebuild the reports. Open `reports/parallel/index.html` directly for an offline comparison of any two configurations.

```sh
python -m pip install -e ".[bench]"
python -m benchmarks.parallel_stats --check
python -m benchmarks.report --check
```

The first command after installation reads three original archives and three X archives, requires identical input metadata, verifies the shared X encoding, recomputes all estimates and checks them against [summary.json](../reports/parallel/summary.json). The report command verifies both HTML pages, figures, tables and the generated README sections. Omit `--check` from these two commands to regenerate the statistics and then the presentation. Neither uses the internet or needs a GPU.

### Export the chart for sharing

The [2080 × 2596 PNG](../reports/parallel/romanian-english.png) is a 2× raster export of [the main SVG](../reports/figures/parallel.svg) for chat clients. After regenerating the SVG, this optional step refreshes the PNG. The rasterizer uses available system fonts, so the pixels can vary between computers. The offline checks use the SVG.

```sh
python -m pip install resvg-py==0.6.0
python -c "from pathlib import Path; import resvg_py; Path('reports/parallel/romanian-english.png').write_bytes(resvg_py.svg_to_bytes(svg_path='reports/figures/parallel.svg', zoom=2, background='#ffffff'))"
```

## Re-encode the text

Check [terms and identities](../THIRD_PARTY.md#parallel-corpora-and-additional-references) before fetching files. The [archive and tokenizer lock](../data/parallel.json) and [external JSON lock](../src/rai_superbpe/external.json) pin the inputs by URL and SHA-256. The downloader fetches missing selected inputs on request, checks each digest before use and rejects existing files with different bytes. It downloads no model weights. Supply authorized local copies if an upstream provider requires access.

For a small replay, compare the default, its own BPE parent and RAI BPE 128k. The first command downloads both corpus archives. The second runs the whitespace control on bundled Romanian documents.

```sh
python -m benchmarks.parallel --download --models quota-both-B quota-both bpe-128k-ro70 --check
python -m benchmarks.parallel --spacing --models quota-both-B quota-both bpe-128k-ro70 --check
```

For X alone, run the three commands below from the checkout. The default portable encoder uses the [fixed endings](../experiments/plus/compositional.py), [learned endings](../reports/x2/learned.json) and [adaptive policy](../reports/x2/adaptive.json). No external tokenizer or model weights are needed. To mix flat and structured rows, pass IDs such as `--models quota-both-B x-fixed x-learned x-adaptive x-parallel` for the translation or spacing measurement.

```sh
python -m benchmarks.parallel --download --x-only --check
python -m benchmarks.parallel --x-only --sweep --check
python -m benchmarks.parallel --x-only --spacing --check
```

For the complete replay, the first measurement loads the corpora and all 69 configurations. The other two commands reuse the files. Each command compares every selected length with the checked-in measurements and writes separate flat and X archives under `out/parallel/`. Subset runs replace the corresponding scratch file. Run the full commands again to recreate the full scratch set.

```sh
python -m pip install -e ".[parallel]"
python -m benchmarks.parallel --external-dir external --extended --download --check
python -m benchmarks.parallel --external-dir external --extended --sweep --check
python -m benchmarks.parallel --external-dir external --extended --spacing --check
```

- **Default roster.** The 25 packaged, 19 historical and four X configurations run with the two archives alone. `--models` selects specific [stable IDs](model-index.md). The sweep has its own fixed roster.
- **Earlier references.** `--external-dir external` enables 11 files at `external/<id>/tokenizer.json` and a second normalization policy for Neurograf. This takes the roster to 60. With `--download`, missing JSONs are requested from the external lock.
- **Nine extra references.** `--extended` adds the [additional references](model-index.md#additional-paired-references). The six standard Tokenizers files use `<id>.json`. The remaining files are `mistral5.json`, `o200k.tiktoken`, `kimi.tiktoken` and `kimi-pattern.txt`. Store these and `flores.tgz` and `wmt.tgz` in `out/parallel-inputs/` or set `--inputs DIR`.
- **Adapters.** Mistral uses the pinned Tekken byte ranks and split expression. Kimi uses the pinned ranks and extracts literal regex strings from the locked source by parsing its syntax tree. The loader never imports downloaded Python. OpenAI uses the o200k_base ranks and the pattern from the installed tiktoken release. We used Tokenizers 0.23.3, tiktoken 0.14.0 and NumPy 2.6.0. All runs count ordinary content without a chat template, BOS or EOS.

## Which sentences were scored?

| Corpus | Source and alignment | Resampling unit |
|---|---|---|
| [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) | `ron_Latn` and `eng_Latn` in file order, 997 dev followed by 1,012 devtest. Each sentence uses the metadata row at the same position. | 562 distinct article URLs across both splits |
| [WMT16 news](https://www.statmt.org/wmt16/translation-task.html) | `newstest2016-enro-src.en.sgm` and `newstest2016-enro-ref.ro.sgm`. Require the same ordered document and segment IDs, with matching `origlang`. | 93 articles covering 999 sentences originally Romanian and 1,000 originally English |

FLORES uses Python `str.strip()` on each side for the primary comparison. It removes 94 Romanian edge characters and zero English ones. The raw control retains all of them. WMT uses the exact contents of the segment tags and counts each pair once, without adding the reverse direction. Both tests retain every sentence, including repeated text at distinct positions. Different domains check whether the result carries to news. Training overlap with web-derived corpora remains possible.

Each tokenizer receives the same strings before its own normalization. We record changes after decoding and failures after applying NFC and Romanian cedilla substitution to both input and decoded text. SuperBPE B changes one string per side on FLORES and zero on WMT, with zero normalized failures. Lab Unigram 32,768 · 5% stripped copies fails on one sentence per side in each main test. The raw control also exposes failures for Salamandra. The [full table](../reports/parallel/README.md) flags these counts. No scores are filtered by the outcome of decoding.

X preserves the exact input on each side, including original FLORES edge whitespace in the raw control. All four X configurations have zero changed strings and zero normalized failures. The [X audit](../reports/x2/coverage.json) independently verifies those totals. Its own savings use literal B, which takes 47,986 RO and 46,010 EN positions on trimmed FLORES. The comparison here uses B’s normal policy, giving 47,984 RO and 46,006 EN. On WMT the two B policies agree.

**Spacing is a separate experiment.** On the [Romanian documents](evaluation.md), replace every run of two or more spaces, tabs or nonbreaking spaces with a single ordinary space. Newlines and isolated whitespace stay intact. For the original 56 configurations, the implementation reuses the saved per-document input counts, retokenizes the changed texts and verifies both aggregate totals. For the nine additional references and four X configurations, it measures the originals as well. For X it checks exact decoding on both views. This isolates layout sensitivity without changing either translation corpus.

## Reading the estimates

Let `R` and `E` be total content positions over the Romanian and English sides, and `N` the number of pairs. For comparisons between tokenizers, `C` and `F` are candidate and reference totals in one language.

| Quantity | Formula | Interpretation |
|---|---|---|
| Positions per sentence | `R / N` or `E / N` | Average input positions, counting each sentence equally |
| Language gap | `100 × (R / E − 1)` | A positive result means Romanian takes more positions for the same content |
| Character-adjusted gap | `100 × ((R / RO characters) / (E / EN characters) − 1)` | Separates part of the length difference from segmentation. Characters are Unicode code points in the scored input. |
| Positions saved | `100 × (1 − C / F)` | Also the input-only cost reduction when both sides bill flat tokens at the same positive rate |
| Nominal capacity gain | `100 × (F / C − 1)` | Percent more content at a fixed available position budget |
| USD per million sentences | `price per million tokens × C / N` | Content only, flat tokens only. X is unpriced. |
| Sentences per window | `(window − reserved positions) × N / C` | Mean-length estimate, ignoring packing boundaries |

These are ratios of pooled totals. For example, on FLORES, Llama 3 8B uses 86.66% more tokens per Romanian sentence and 65.75% more tokens per Romanian character. For SuperBPE B the corresponding figures are +4.30% and −7.39%. A gap near zero alone says little about either total.

The [statistics code](../benchmarks/parallel_stats.py) draws 10,000 bootstrap samples per corpus with NumPy seed 42. Each draw samples as many articles with replacement as the corpus contains. All sentences in an article stay together. The same article weights apply to both languages, every tokenizer and every matched size on that corpus. Each replicate divides by its own sentence count and recomputes the ratios. The spacing test resamples whole documents. Brackets show the 2.5th and 97.5th percentiles. These pointwise intervals measure uncertainty from the sample of texts. They exclude training variation and carry no correction for selecting the best row among many.

## Matching vocabulary sizes

The [sweep](../benchmarks/pruning.py) uses 25 evenly spaced integer budgets from 32,000 to 80,174 plus 63,872, 79,872, 87,872, 90,000, 92,000, 94,000 and 95,872. Eleven flat curves and four X curves cover all 32 budgets. Neurograf ends at 80,174 after 27 budgets. The [published grid](../reports/parallel/vocabulary.md) contains 379 flat and 128 X configuration–budget pairs. X adaptive and X parallel tie throughout.

1. Count the alphabet and learned content entries. Exclude the 128 RAI controls and tokens marked special in the external specifications. We compare vocabulary cardinality. A pruned file may have gaps in its IDs.
2. For RAI, require the training ID order. Undo every merge above the chosen cutoff by recursively expanding its operands. Each undone binary merge adds one position. Verify the smallest budget against a directly encoded BPE prefix. Require exact agreement with the full fit where the curve reaches it.
3. For SuperBPE, retain first-stage entries before the second-stage rules. The 64k, 80k and 88k first stages contain 63,872, 79,872 and 87,872 content entries. Below or at those thresholds every per-sentence count must match the corresponding parent. The second-stage count includes all learned rules, even those that do not cross a word boundary.
4. For Neurograf and Ergo, preserve all spellings without a producing merge, including byte fallback symbols. Fill the remaining slots in ID order, keep every valid derivation of each retained spelling and re-encode at each size. Several merges can produce the same symbol. Truncating the merge list by row count can remove required spellings. Verify the requested size and exact WMT round trips.
5. For X, expand B’s actual merge operands in sequence order at each cutoff. Exclude every stem outside that prefix, then run the frozen ending, shape, mark and routing rules. Require all output base IDs to fall below the cutoff, every sentence to decode exactly and each length to be at most the corresponding B length. The budget counts base entries only. Extra modifier fields and their model parameters are outside it.

The two 65% and 70% Romanian families use digits + hyphens. Their savings use their own BPE parent at the same budget. The other curves use the 65% parent for the stored `vs_parent` field. Pruning answers what the existing fits retain at a given size. It does not predict a fresh training run at that size or equalize neural model parameters.

## Evidence and limits

[Sentence counts](../reports/parallel/counts.json.gz) store ordered lengths, article groups, strata, corpus hashes and round-trip diagnostics. [Spacing counts](../reports/parallel/spacing.json.gz) store before and after lengths. [Sweep counts](../reports/parallel/sweep.json.gz) store the same ordered WMT pairs at every size. The hashes for the text sides cover UTF-8 compact JSON arrays, preserving sentence boundaries. Each estimate in [summary.json](../reports/parallel/summary.json) with three values is ordered `[point, lower, upper]`. Raw news, translations, external vocabularies and model weights are excluded.

The original 65 controls are unchanged. The [X sentence](../reports/parallel/x-counts.json.gz), [X spacing](../reports/parallel/x-spacing.json.gz) and [X sweep](../reports/parallel/x-sweep.json.gz) archives follow the same schemas. The summary’s `structured` list identifies X keys. For those rows `tokens` counts positions, `usd_per_million_sentences` is null and `vs_default` compares X with B at the same base budget. The `vs_parent` field uses the single-stage BPE parent.

The community graphic used short family names. All 12 FLORES language gaps agree at its displayed precision under the [documented mappings](../THIRD_PARTY.md#parallel-corpora-and-additional-references). This is an independent replay. The source revisions, exact pruning grid and resampling code behind the graphic were unavailable.

To measure **cost per correct answer**, compare trained models at matched training budgets and quality targets on the same held-out tasks. Include input, output, cached tokens and retries in total spend, then divide by the number of correct results. To measure **effective context**, vary the position of evidence and the amount of intervening text, measure accuracy against a short-context control and publish the acceptance threshold. Neither result follows from a vocabulary alone.

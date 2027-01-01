# Reproduce the FLORES+ comparison

[Findings](../reports/flores-plus/README.md) · [Frozen roster](../reports/flores-plus/frozen.md) · [Extended roster](../reports/flores-plus/extended.md) · [Exact PR comparison](../reports/flores-plus/pr-check.csv)

## Offline verification

Run from the root of this repository with Python 3.12. We used NumPy 2.6.0 and SciPy 1.18.1. The checks use CPU only. The text, tokenizer cache, bake-off checkout and model weights are unnecessary for this step.

```sh
python -m pip install -e ".[analysis,test]"
python -m benchmarks.flores_plus_report --check
python -m pytest -q tests/test_flores_plus.py
```

Omit `--check` to regenerate the two tables, both aggregate CSVs, all test records, the PR comparison, figures and overview. To export both SVGs at 2× resolution to `out/flores-plus/`, install `resvg-py==0.6.0` and add `--png`. The checks compare SVG source because raster fonts depend on the machine.

## Which pairs and tokenizers?

[Romanian AI Initiative, tokenizer-bakeoff PR #5](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/5) supplies the frozen comparison at `4a40d7da777a967bc244943c10d3d4f4b64d755902c0450b29df9e32bea46e76`. We preserve the [manifest](../data/flores-plus/flores.json) and [published aggregate CSV](../data/flores-plus/flores-parity.csv) byte for byte. The original files are [corpus/flores.json](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/4a40d7da777a967bc244943c10d3d4f4b64d755902c0450b29df9e32bea46e76/corpus/flores.json) and [results/flores-parity.csv](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/4a40d7da777a967bc244943c10d3d4f4b64d755902c0450b29df9e32bea46e76/results/flores-parity.csv). The [upstream notice](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/4a40d7da777a967bc244943c10d3d4f4b64d755902c0450b29df9e32bea46e76/NOTICE) credits the Romanian AI Initiative contributors.

The PR identifies [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) revision `678db6d442be1fba659c835c24dffb50e079ce38` (CC BY-SA 4.0). For this evaluation we used the equivalent rows in the [locked FLORES-200 archive](../data/parallel.json) from the [NLLB Team](https://github.com/facebookresearch/flores/blob/main/flores200/README.md). See the [corpus terms](../THIRD_PARTY.md#parallel-corpora-and-additional-references). We distribute counts only and used these rows solely for evaluation.

1. Read `corpora(inputs)["flores"]` from [the parallel loader](../benchmarks/parallel_inputs.py). It strips the sentence edges on both sides. Skip the first 997 dev rows. Use all 1,012 aligned `ron_Latn` and `eng_Latn` devtest rows in file order, including repeated text at distinct positions.
2. Form `(str(i), ro, en)` tuples for i from 0 through 1011. Before normalization, the UTF-8 bytes of `json.dumps(pairs, ensure_ascii=False)` have SHA-256 `f158495efc2c5d72c79445dcb72cdbf24d984ed450ef5ff90da9a7ba250a48ec`. This exactly matches the PR’s **aligned pairs**. The two original gated JSONL files were not fetched or checked separately. FLORES-200 metadata supplies the 281 distinct article URLs. Their sorted positions replace URLs in the archive.
3. Use [G2's measure_flores](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/1ad383a158c60275e8803e4ae505d7c3bcbbe2446bfd08ab0c4800c31f18b26a/bakeoff/metrics.py) on every sentence independently. Normalize Romanian to NFC with the G2 legacy cedilla correction, changing one sentence, and leave English unchanged. Each adapter applies its own internal rules. Count content tokens without a chat template, padding, BOS, EOS or truncation. These lengths alone cannot detect information loss.

### Frozen roster

The CSV names determine membership even if a newer registry contains other ready entries. The script checks a digest of those 55 registry specifications in CSV order, excluding notes and homepage links. It loads the 54 ready adapters from [the registry](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/1ad383a158c60275e8803e4ae505d7c3bcbbe2446bfd08ab0c4800c31f18b26a/tokenizers.yaml). This includes a byte counter as a control. The pinned Transformers version warns about Mistral Nemo’s legacy split expression. We kept the registry behavior to reproduce the published counts.

For `eurollm-9b`, the PR’s status is gated. We used a separate authorized [ModelScope tokenizer.json](https://modelscope.cn/utter-project/EuroLLM-9B/resolve/4e3a2ac771ec7aa87295c87268f5843062425a6c/tokenizer.json), SHA-256 `a25fe2b15ebf63338f3a9bda8655ea6ffbb7eafe719fdd891f42a0e468aae982`, via the G2 JSON adapter. It matches the published totals and bootstrap figures. That is a numerical cross-check only. We make no claim to have used the gated Hub artifact.

### Extended roster

The [58-row comparison](../reports/flores-plus/extended.md) adds the three profiles in [bake-off PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) to the frozen 55. We measured all three locally through the [ProfileAdapter](../benchmarks/g2_controls.py), which checks the manifest and loads the corresponding stage 1 and merge files with their hashes. The local measurements share the frozen pair order, normalization and article identifiers.

| Local profile ID | Vocabulary | Change from the original 96,000 IDs |
|---|---:|---|
| `rai-superbpe-ro65-dh-b-reuse` | 96,000 | Repairs fragments within the existing budget |
| `rai-superbpe-ro65-dh-b-unicode` | 96,512 | Adds 512 Unicode completion entries |
| `rai-superbpe-ro65-dh-b-unicode-regional` | 98,304 | Retains the 512 completions and appends 1,280 Unicode and 512 regional entries |

SuperBPE B Unicode + regional is the v1.4.0 default and the focus of the extended comparisons. The frozen tables retain the original 96,000-entry SuperBPE B as their focus. All three profiles share a 65% Romanian base mix and digit and hyphen splitting. SuperBPE B Unicode + regional also uses a [separate Wikipedia sample](training-data.md#regional-pair-training) for the final 512 merges. In the SuperBPE IDs, `ro70` denotes the 70% mixture, `std` standard splitting and `dh` digit and hyphen splitting. SuperBPE A, SuperBPE B and SuperBPE C allocate 64k, 80k and 88k IDs to stage 1 respectively within the original 96k budget.

## Estimates and uncertainty

We adapt compression rate, fertility, overhead and matched tests from [Alostad and Almutairi (2026)](https://doi.org/10.3390/bdcc10100356) to Romanian and English translations. The published PR reports the total-token ratio. Our word-adjusted measure uses [G2 shared words](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/1ad383a158c60275e8803e4ae505d7c3bcbbe2446bfd08ab0c4800c31f18b26a/bakeoff/words.py). Letter runs joined by hyphens count as one word, as do digit runs joined by commas or periods. Apostrophes split words. Token counts include punctuation. The choice of word rule affects the cross-language comparison.

Let `T`, `W` and `C` be sums of tokens, shared words and Unicode code points over one language. Use the same definitions within each bootstrap draw and within each article for matched tests.

| Measure | Formula | Interpretation |
|---|---|---|
| Compression rate (CR) | `C / T` | More characters per token means shorter encodings |
| Fertility (FR) | `T / W` | Fewer tokens per word means shorter encodings |
| Raw gap | `100 × (T_RO / T_EN − 1)` | Extra tokens for the Romanian translations |
| Token overhead (TO) | `100 × (FR_RO / FR_EN − 1)` | Extra tokens per G2 word in Romanian |
| Candidate savings | `100 × (1 − T_candidate / T_reference)` | Positive values mean the candidate is shorter |

The Romanian side has 23,777 words and 148,571 characters. English has 22,165 words and 131,966 characters. A raw gap of +7.27% therefore corresponds to approximately equal fertility. Near-zero overhead can coexist with long sequences in both languages. These translations provide a single direction of comparison. Translation conventions, source length, vocabulary sizes, normalization and possible training overlap can affect the results. Reversing the denominator would change the percentages.

- **PR reproduction.** Use 1,000 paired sentence bootstrap draws with NumPy’s default generator, seed 20260101. Each draw uses multinomial weights for 1,012 equally likely pairs sampled with replacement. Take the 2.5th and 97.5th percentiles of the ratios of totals. The encoder uses the upstream implementation. The offline check recomputes all 55 ratios and bounds independently and compares them at six decimal places, plus both exact integer totals.
- **Article uncertainty.** Use the [parallel study bootstrap](../benchmarks/parallel_stats.py) with 10,000 draws, seed 42. Sample 281 complete articles with replacement, sharing weights across languages, denominators and tokenizers. The number of sentences can vary. Divide totals by the sampled sentence count for mean lengths. All rates are ratios of pooled totals. The percentile intervals are pointwise 95% intervals. They do not adjust for multiple comparisons or quantify training variation.
- **Ranks.** Within each roster, rank by exact token totals before rounding. Ties share the best occupied position. Combined length adds the RO and EN totals with one copy of each translation. The raw and word-adjusted gaps describe asymmetry, so neither determines the efficiency rank.

## Matched tests

The independent sampling unit assumed for inference is an article. Each receives equal weight in the rank tests, even when article lengths differ. The aggregate estimates instead retain every sentence. Article grouping reduces dependence among sentences from the same source. The procedure cannot account for all relationships between sources.

| Bonferroni family | Frozen 55 | Extended 58 |
|---|---:|---:|
| Friedman omnibus tests, one per outcome | 6 | 6 |
| Two-sided Wilcoxon tests for every unordered pair × six outcomes | 8,910 | 9,918 |
| Within-tokenizer paired language tests, two per tokenizer | 110 | 116 |

The six outcomes are Romanian and English FR, Romanian and English CR, raw gap and TO. We use tie-corrected Friedman χ² with k − 1 degrees of freedom and report Kendall’s W = χ² / (281 × (k − 1)). Post hoc comparisons subtract the second tokenizer’s article value from the first. The language tests subtract English article token count or fertility from its Romanian counterpart. A signed-rank test addresses symmetry of paired differences around zero. Its p-value and a percentile interval for a pooled ratio answer different questions.

The [shared test code](../benchmarks/efficiency_stats.py) rounds differences to 12 decimals to stabilize numerical ties, omits zeros and assigns midranks to equal absolute differences. With at most 50 nonzero differences it enumerates the sign-flip distribution by dynamic programming. Larger samples use the tie-adjusted normal approximation without continuity correction. The matched rank-biserial effect is (W₊ − W₋) / (W₊ + W₋). An all-tied comparison has p = 1 and an undefined effect. A large effect among very few nonzero differences may reflect a negligible total change.

Each family uses `min(1, p × family_size)` and a threshold of 0.05. Extremely small values display as `<1e-300`. The frozen analysis stands alone. The extension is exploratory and shares 55 rows with it, so it provides no independent replication.

## Inspect the saved data

- [Frozen counts](../data/flores-plus/frozen-counts.json.gz) hold `inputs.ids`, `inputs.article`, shared word, character and UTF-8 byte vectors per language, plus `models[name].ro` and `.en` lengths in pair order. The [first two additions](../data/flores-plus/additions-counts.json.gz) and [v1.4.0 regional counts](../reports/flores-plus/regional-counts.json.gz) use the same pair digest and order. The source tag, vocabulary size and file hashes identify each adapter. The archives contain no sentence text, URLs or token IDs.
- The [frozen](../reports/flores-plus/frozen.csv) and [extended](../reports/flores-plus/extended.csv) CSVs give all totals, means, ranks and rates. A `_lo` or `_hi` field uses article draws except for `pair_ro_en`, which uses the PR sentence draws. The `focus` column identifies the candidate in `_saved_pct`, `_fewer` and `_more`. The latter two count sentences versus that row. The `ro_minus_en_*` columns instead count articles and give the within-tokenizer effects and tests.
- In the [55-row](../reports/flores-plus/frozen-tests.json.gz) and [58-row](../reports/flores-plus/extended-tests.json.gz) compressed JSON files, `friedman` contains omnibus results, `languages` the RO minus EN tests and `wilcoxon` all tokenizer contrasts by metric. In a contrast, `fewer` and `more` count articles with lower and higher **metric values** for the first tokenizer. For CR, a higher value means fewer tokens.

## Re-encode the corpus

Use the [bake-off harness at 1ad383a](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/1ad383a158c60275e8803e4ae505d7c3bcbbe2446bfd08ab0c4800c31f18b26a) and its Python 3.12 environment with `requirements.lock`. Follow its [adapter instructions](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/1ad383a158c60275e8803e4ae505d7c3bcbbe2446bfd08ab0c4800c31f18b26a/README.md) to cache the 54 ready inputs. The corpus loader verifies the [two parallel archives](parallel.md#re-encode-the-text) in `out/parallel-inputs` because it reads both. Only FLORES devtest contributes counts.

To replay only the three local profiles with the harness on `PYTHONPATH`, run `python -m benchmarks.flores_plus --profiles-only --check`. This path needs the two parallel archives and the bundled tokenizers. It skips the registry adapters and EuroLLM.

For the full replay provide a G2 local registry with the authorized EuroLLM JSON. An existing `artifacts/local.yaml` works. A minimal file saved in `out/flores-plus/local.yaml` can also point to a local copy. Resolve the example path relative to the YAML file.

```yaml
version: 1
tokenizers:
  - name: local-eurollm-9b
    kind: tokenizers_json
    status: ready
    group: reference
    licence: apache-2.0
    path: ../../external/eurollm-9b/tokenizer.json
    sha256: a25fe2b15ebf63338f3a9bda8655ea6ffbb7eafe719fdd891f42a0e468aae982
```

This PowerShell example uses a sibling bake-off checkout and populated caches.

```powershell
$up = "../upstream/tokenizer-bakeoff"
$env:PYTHONPATH = "src;$up"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OPENBLAS_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
$env:RAYON_NUM_THREADS = "2"
& "$up/.venv/Scripts/python.exe" -m benchmarks.flores_plus --controls "$up/artifacts/local.yaml" --check
```

On POSIX use a colon between the Python paths and the environment's `bin/python`. The encoder writes to `out/flores-plus/`. The full replay verifies all published figures even when `--check` is omitted. Adding `--check` also compares all three decompressed archives against the saved data, including each per-pair count. No upstream result or registry needs editing.

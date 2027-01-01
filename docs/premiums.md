# Measuring byte and token premiums

[Results](../reports/premiums/README.md) · [204 language and script variants](../reports/premiums/languages.md) · [Implementation](../benchmarks/premiums.py)

## What the ratios mean

We follow [Liang et al. (2026), TOFU, figure 5 and table 5](https://arxiv.org/html/2612.35311v1) in comparing how much space a translation takes in UTF-8 bytes and in tokens. The paper uses FLORES-200 devtest. Our archived measurements combine dev and devtest and cover a different set of tokenizers. These are new estimates for that combined panel.

For a variant `L` and English `E = eng_Latn`, sum the input bytes `B` and content tokens `T` over aligned positions before dividing. Each tokenizer supplies its own English token count. We encode each sentence separately, without templates, added controls, file separators or padding.

| Quantity | Formula | Reading a value of 1.20× |
|---|---|---|
| [Byte premium](https://aclanthology.org/2024.sigul-1.1/) (Arnett, Chang and Bergen, 2024) | `B(L) / B(E)` | 20% more UTF-8 bytes for the same content |
| [Token premium](https://arxiv.org/abs/2305.15425) (Petrov et al., 2023) | `T(L) / T(E)` | 20% more content positions for that tokenizer |
| Relative tokens per byte | `(T(L) / B(L)) / (T(E) / B(E))` | 20% more tokens per byte than the same tokenizer uses for English |

The third measure equals the token premium divided by the byte premium. Values below one can coexist with more tokens overall. For example, Romanian uses 1.188× the input bytes and 0.878× the tokens per byte with the v1.4 default, giving 1.043× the English tokens before rounding. A high English token count can also lower the premium. For a fixed language and workload, compare absolute counts.

Each [script row](../reports/premiums/scripts.csv) pools all variants with that FLORES suffix. For a group of `n` variants divide summed bytes and tokens by `n` copies of English, then divide the two premiums. This weights the group’s tokens per byte by input size. The 29 groups partition all 204 variants, including English and Romanian in Latin. The median token premium instead gives each non-English variant equal weight. Script labels describe a corpus and can include mixed text. Differences reflect translations, spelling, UTF-8 widths, training exposure, vocabulary sizes, splitting rules and normalization. They cannot establish a causal effect of script, model quality, service prices or fairness.

## Inputs and normalization

The [NLLB Team’s FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) provides 997 dev and 1,012 devtest positions per variant. The [archive lock](../data/parallel.json) identifies the release. We keep FLORES tags separate where one language has multiple scripts. Every reported variant has 2,009 sentences, in split order, with surrounding whitespace stripped.

- The five local tokenizers use [coverage counts](../reports/coverage/domains.csv). The [domain leaderboard](../reports/leaderboards/domains.csv) supplies shared input byte lengths and eleven external references. We verify the common panel and matching local counts with the [leaderboard checks](../benchmarks/compare_domains.py). Held-out domains and synthetic probes are excluded.
- `input_bytes` in the [language CSV](../reports/premiums/premiums.csv) is the common UTF-8 size before each tokenizer’s own normalization. All cross-tokenizer comparisons use this denominator. We check that no unknown IDs or decode discrepancies after [RAI normalization](../src/rai_superbpe/text.py) remain. The `changed` count records sentences whose decoded text differs from the trimmed input. Each local tokenizer changes 18,772 of 409,836 sentences and Qwen 3 8B changes 11,274. The other ten references change none. Matching after normalization does not imply exact preservation of spelling.
- The local tokenizers apply NFC and Romanian cedilla mapping. Total bytes change in 33 variants. For example, `kas_Deva` rises from 619,681 to 635,191 bytes. Romanian and English each change one sentence with no net byte difference. The `normalized_bytes`, `normalized_byte_premium` and `normalized_relative_tokens_per_byte` columns use the local normalized text on both sides. They are blank for external models because their normalized byte lengths were not archived. The token totals are identical across the two calculations.
- The two chart references are selected by total content tokens and number of shortest variants across this panel. Every tie gets full credit. The [per-language table](../reports/premiums/languages.md) separately finds the shortest of the eleven external tokenizers on each variant. That column combines different tokenizers.

## Paired uncertainty

The [Romanian–English archive](../reports/parallel/counts.json.gz) supplies article groups and ordered token counts for all 16 tokenizers. The smaller [regional file](../reports/premiums/regional-counts.csv) adds seven input byte lengths and ten token lengths per position, covering the five other regional languages under the default and its predecessor. The rows follow the same 2,009 positions. No sentence text is included.

We use the [parallel study’s bootstrap](../benchmarks/parallel_stats.py) with seed 42. Each of 10,000 draws samples 562 source article URLs with replacement and applies identical article weights to every column. Each replicate recomputes all three ratios and the percent saved on a given language, `100 × (1 − default tokens / previous tokens)`. The comparison with SuperBPE B Unicode · 65% Romanian · digits + hyphens includes both the extra 1,280 Unicode rules and the 512 regional merges in SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens. The [regional ablation](regional.md) isolates the added regional vocabulary.

The [summary](../reports/premiums/summary.json) stores estimates as `[observed, 2.5th percentile, 97.5th percentile]`. These pointwise intervals measure article sampling variation. They exclude training variation and make no adjustment for multiple comparisons or selecting leaders. Other variants and script groups have aggregate evidence only, so their results are descriptive.

## Reproduce the results

Run from the checkout with the core package and NumPy installed (`.[bench]`). The first command compares the tables, intervals and SVGs with the saved files offline. The second writes a separate copy.

```sh
python -m benchmarks.premiums --check
python -m benchmarks.premiums --output out/premiums
```

With the [pinned FLORES archive](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz) available locally, the following commands also verify every variant’s input and normalized byte counts, check article ordering and rebuild the regional file. The replay encodes five regional translations using the two packaged profiles and verifies the ordered token and partial-token digests. The remaining lengths still come from the archives. For full external retokenization see the [domain leaderboard replay](../reports/leaderboards/domains.md#reproduce-on-cpu).

```sh
python -m benchmarks.premiums --flores out/parallel-inputs/flores.tgz --check
python -m benchmarks.premiums --flores out/parallel-inputs/flores.tgz --output out/premiums
python -m pytest -q tests/test_premiums.py
```

# What changes when Romanian wording changes?

[Results by tokenizer](tables.md) · [Data, review and Lab export](../../data/romanian_pairs/README.md) · [All measurements](summary.csv) · [95% intervals](intervals.csv) · [Paired tests](tests.csv) · [Counts](counts.json.gz)

**SuperBPE B Unicode + regional uses 11.72% fewer tokens than released RAI BPE 96k** across both sides of 450 synthetic meaning-preserving pairs. The paired 95% interval runs from 10.27% to 13.16%. Savings narrow from 12.33% on standard wording to 11.12% on variants. The new default saves 20 tokens over SuperBPE B Unicode, all on 15 variants containing emoji.

| Meaning-preserving sample | Tokenizer | Standard → variant tokens | Raw change | Overhead per word | Partial IDs, standard → variant |
|---|---|---:|---:|---:|---:|
| Synthetic · 450 | **SuperBPE B Unicode + regional** | 5,740 → 5,873 | +2.32% | +6.04% | 0 → 0 |
| Synthetic · 450 | SuperBPE B Unicode | 5,740 → 5,893 | +2.67% | +6.41% | 0 → 35 |
| Synthetic · 450 | Released BPE 96k | 6,547 → 6,608 | +0.93% | +4.61% | 0 → 45 |
| PR #4 · 26 | **SuperBPE B Unicode + regional** | 309 → 322 | +4.21% | +10.59% | 0 → 0 |
| PR #4 · 26 | SuperBPE B Unicode | 309 → 322 | +4.21% | +10.59% | 0 → 0 |
| PR #4 · 26 | Released BPE 96k | 355 → 362 | +1.97% | +8.22% | 0 → 0 |

Compared with released RAI BPE 96k, the default uses fewer tokens on 680 of the 900 synthetic inputs, ties on 183 and uses more on 37. Contractions and abbreviations can reduce word count even as they break up common token sequences. Across the 450 pairs the word count falls from 4,410 to 4,255 and UTF-8 bytes fall by 5.22%. The default’s overhead per word exceeds released BPE by **1.44 percentage points** (95% interval 0.58 to 2.29).

These are CPU tokenization measurements. The synthetic answers and labels await independent review. The [Rai-150M answer study](../g4/README.md) tests the 576 pairs with answer keys. Its SuperBPE B Unicode checkpoints use the earlier 96,512-ID vocabulary. How often these patterns occur in real conversations remains unknown.

The [sensitivity study](../sensitivity/README.md) separates net growth from changes in either direction. It traces the additional tokens to [lost merges](../sensitivity/merges.md) and checks how often a rewrite [changes the answer grade](../sensitivity/downstream.md).

## Where the extra tokens appear

![Variant changes in total tokens and tokens per word by topic](overhead.svg)

- **OCR and dates.** Simulated OCR adds 55 tokens across 30 equivalent variants. The 15 date and clock variants cost 30 extra tokens. There are only three date and clock templates.
- **Chat and legal text.** Forum, chat and SMS variants increase total tokens by 1.11% and tokens per word by 16.03%. For `legal-letter-02`, abbreviating `articolul 3 alineatul (2) litera b)` as `art. 3 alin. (2) lit. b)` takes the whole prompt from 17 to 21 tokens.
- **Contractions.** Total tokens fall from 444 to 439. The word rule treats `n-am` as one word and `nu am` as two. The denominator drops from 405 to 365 words, raising tokens per word by 9.71%.
- **Emoji coverage.** The default has no partial IDs on these 450 variants. SuperBPE B Unicode has 35 of 5,893 (0.594%), all on the 15 variants containing 🙏, ☕ or 🎉. Released BPE has 45 of 6,608 (0.681%). No tokenizer emitted an unknown ID or lost text after Romanian normalization on any of the 1,314 inputs.

## Does a different vocabulary help?

![Pooled savings by tokenizer with paired family bootstrap intervals](savings.svg)

The comparison includes 15 SuperBPE configurations, three Romanian BPE controls and six external tokenizers. The lowest total is **11,241** for SuperBPE A with 70% Romanian and digit and hyphen splitting. Its variants produce 50 partial IDs. The 65% Romanian SuperBPE B with digit and hyphen splitting, SuperBPE B Reuse and SuperBPE B Unicode have **identical ID sequences on all 1,314 inputs** with normal settings. The 98,304-ID default matches them on 1,299 inputs. Its added Unicode rules account for all 15 differences. No regional pair fired on these prompts. The UTF-8 byte reference and five literal runs are diagnostics outside the chart.

The six external controls use the pinned JSONs for RAI Lab 300M, Neurograf 80k, EuroLLM 9B, Qwen 3 8B, Llama 3 8B and RoGemma 2 9B. The roster compares deployed tokenizers with different vocabulary sizes, training corpora and normalization choices. It cannot isolate the effect of cross-word merges alone.

### Legacy cedillas

| Encoder mode on 45 pairs | Modern tokens | Legacy tokens | Matching ID sequences | Legacy partial IDs | Legacy texts decoded exactly |
|---|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional · Romanian | 699 | 699 | 45 | 0 | 0 |
| SuperBPE B Unicode + regional · literal | 699 | 1,048 | 0 | 314 | 45 |
| Released BPE · Romanian | 695 | 695 | 45 | 0 | 0 |
| Released BPE · literal | 695 | 1,069 | 0 | 314 | 45 |

The same prompts cover lowercase and uppercase `ș/ş` and `ț/ţ`. Romanian normalization maps cedillas to comma-below forms before tokenization. This gives invariant IDs but changes the original legacy spelling on decode. Disabling normalization preserves the spelling and raises the default’s legacy count by 49.93%. This control measures the value of the spelling map separately from vocabulary coverage.

### How much do legacy spellings affect the ranking?

The [68-tokenizer comparison](../leaderboards/rewrites.md) counts the absolute change in length for each pair. The first two columns of bars compare all 450 rewrites with the 405 left after removing the cedilla controls. The final column divides total movement by the token count on standard wording.

![Mean absolute change with and without legacy spelling and relative change on all 450 pairs](../leaderboards/rewrites.svg)

The 45 controls account for 397 of Neurograf 80k’s 765 tokens of movement. With the controls removed, Neurograf 80k averages 0.909 tokens of movement per pair and SuperBPE B Unicode + regional averages 0.832. [Paired intervals for the remaining 405 pairs](../leaderboards/rewrites.md#405-pairs-without-legacy-spelling)

## What happens when the answer changes?

The other 181 synthetic pairs are excluded from the meaning-preserving comparison. SuperBPE B Unicode + regional distinguishes all **100 contrast pairs** by ID sequence, even though 66 of them have equal token counts. One example changes `N-am primit dosarul.` to `Am primit dosarul.` The expected answers to `Am primit obiectul?` are `nu` and `da`.

The **46 ambiguous pairs** have uncertain readings or missing information. The **35 collision pairs** turn distinct source texts into 15 shared plain spellings before tokenization. For example, `fată`, `față` and `făta` all yield `fata`. The information was already lost by the text transformation. Neither group has a single scored answer. Their token counts remain available in [summary.csv](summary.csv) by relation and topic.

## Separate replay of PR #4

On Dan Stan’s [26-pair pilot](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4), SuperBPE B Unicode + regional uses 631 tokens across the 52 inputs and released BPE uses 717. Savings are **11.99%** (95% interval 8.40% to 15.57%). The default shortens 36 inputs, ties on 16 and lengthens none. The pilot estimates remain separate from the template study.

| Pilot phenomenon | Pairs | SuperBPE B Unicode + regional tokens | Raw change | Overhead per word | UTF-8 byte change |
|---|---:|---:|---:|---:|---:|
| Register | 8 | 108 → 100 | −7.41% | +14.24% | −23.92% |
| Abbreviation | 6 | 73 → 82 | +12.33% | +12.33% | −12.09% |
| Punctuation | 6 | 65 → 65 | 0% | 0% | +5.86% |
| Simulated OCR | 6 | 63 → 75 | +19.05% | +12.18% | +2.26% |

The register rewrites remove 18 of 95 words. Total tokens fall, yet each remaining word costs more on average. The pilot's six abbreviations differ from the 55 contextual synthetic chat abbreviations. Comparing their magnitudes directly would confound wording, topic and length.

## Measurement and uncertainty

Each standalone prompt is encoded as untrusted content, without wrappers, padding or control tokens. Each tokenizer keeps its own normalizer unless marked literal. Bundled weights and external tokenizer JSON files are checksum verified. [External references](../../src/rai_superbpe/external.json) use the local project's pinned versions, which can differ from other bake-off registries.

For each slice, sum tokens `T`, Unicode code points `C` and words `W` on each side before division. Count words using the upstream [shared rule](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/592ff0858b4c0e00f43bbc6bff666f1252bad6675407b533cfdb9a83b8742b4a/bakeoff/words.py). Hyphen-joined letters form one word. Digit runs linked by commas or periods form one number. Slash and colon separators split numbers. Characters and words refer to the supplied text.

| Quantity | Definition |
|---|---|
| Compression rate (CR) | `C / T` characters per token |
| Fertility (FR) | `T / W` tokens per word |
| Raw token change, as in PR #4 | `100 × (T_variant / T_standard − 1)` |
| Token overhead (TO) | `100 × (FR_variant / FR_standard − 1)` |
| Byte fallback | `100 × partial / T`. Count each non-unknown ID whose isolated decode contains U+FFFD. Inputs contain no U+FFFD. |
| Savings relative to a row | `100 × (1 − T_default / T_row)` on the same text. The `default_*` columns compare the 98,304-ID default with each row. |
| Round trips | `changed` counts exact decode differences. `lossy` counts differences remaining after normalizing both texts. |

`summary.csv` uses `phenomenon=all` for each origin and relation subtotal. Avoid summing those rows again with topic rows. `shorter`, `same` and `longer` compare variant length with standard length within that tokenizer. `same_ids` requires equality of entire sequences. The [archive](counts.json.gz) holds lengths, fallback and round-trip counts in input order. Each side’s profile stores characters, words and UTF-8 bytes. The ordered-ID digest hashes each length and its IDs as little-endian 32-bit unsigned integers. The archive contains no prompts, answer keys or recoverable ID lists.

[Intervals](intervals.csv) use 5,000 paired percentile bootstrap draws, seed 20270101. Resample whole families with replacement within each phenomenon. In the pilot each pair is a unit. Keep all members, both sides and all tokenizers together. Recompute pooled ratios for each draw. Intervals describe sensitivity to the selected templates at a fixed topic mix. Shared vocabulary, deliberate construction and small strata limit extrapolation. These are pointwise intervals.

[Sign tests](tests.csv) compare SuperBPE B Unicode + regional with each of 23 other ordinary tokenizers on the 90 synthetic equivalent families. Sum both sides within each family, omit ties and test the remaining signs against equal probabilities using an exact two-sided binomial test. Apply Bonferroni correction across the 23 comparisons. Against released BPE the family counts are 75 shorter, 10 tied and 5 longer (adjusted p = 9.78 × 10⁻¹⁶). Against SuperBPE B Unicode, the default shortens three families and ties on 87 (adjusted p = 1). The test concerns the direction of family differences. The pooled savings estimate also reflects their magnitude.

## Reproduce

Run from the repository root with `PYTHONPATH=src` or an installed package and the `bench` dependencies. The archived run used `tokenizers==0.23.3` and `numpy==2.6.0`. All commands are CPU-only.

```sh
# Offline, including reconstruction of the archived pilot tables from counts
python -m benchmarks.romanian_pairs validate
python -m benchmarks.romanian_pairs report --out out/romanian-pairs/rebuilt
python -m pytest -q tests/test_romanian_pairs.py

# Opt in to the pinned pilot TSV, then rerun the bundled tokenizers
python -m benchmarks.romanian_pairs build --download
python -m benchmarks.romanian_pairs run --check

# Include all six external controls and verify all measurements and ID digests
python -m benchmarks.romanian_pairs run --external-dir external --download --check
python -m benchmarks.romanian_pairs report --counts out/romanian-pairs/counts.json.gz --out out/romanian-pairs/replay
```

`--download` fetches only missing pinned files. Omit it with a populated local cache. See the [data card](../../data/romanian_pairs/README.md) for hashes, review instructions, source terms, the G4 contract and the Inference Lab export. The checked-in files retain only pilot identifiers, grouping metadata, references and measurements.

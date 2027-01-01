# Romanian byte fallback · G2 corpus v0

**SuperBPE B Unicode + regional**, the v1.4.0 default, ranked **7th for byte fallback** and **4th for fertility** among **57 candidates**. Compared with the v1.3.0 default, SuperBPE B Unicode, it reduced the mean fallback rate by **46.50%** and saved **3,580 tokens** across 3,806 documents. Its vocabulary grew from 96,512 to 98,304 entries.

[Fallback rankings](table.md#byte-fallback) · [Fertility and spelling rankings](table.md#fertility-and-spelling) · [CSV with 95% intervals](summary.csv) · [Counts by domain](domains.csv) · [Paired comparisons](paired.json)

The [original registry](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7) had **54 ready entries**. We measured three additional profiles locally on the same corpus. [PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) includes all three. The **local** labels in the [tables](table.md) identify how we obtained the measurements. The [archived replay](#registered-replay) covers the first two additions. Among the original 54, SuperBPE B ranked 4th for fertility and 19th for byte fallback.

## What changed for SuperBPE B?

Both stages of SuperBPE B learned from [515,238 documents](../../docs/training-data.md#65-romanian) with a 65% Romanian character budget. SuperBPE B Reuse moves boundaries between existing tokens. SuperBPE B Unicode adds 512 completion entries using a character inventory and the first 8,192 records in the same training sample. SuperBPE B Unicode + regional appends 1,280 Unicode entries and 512 pairs learned separately from [six Wikipedia editions](../../docs/training-data.md#regional-pair-training). G2 diagnostics influenced the coverage rules, so we treat these measurements as a regression check.

| Tokenizer | Vocabulary | Mean fallback (95% interval) | Partial / total tokens | Split characters | Affected documents |
|---|---:|---:|---:|---:|---:|
| **SuperBPE B Unicode + regional · local** | 98,304 | **0.0220%** [0.0138, 0.0346] | **779 / 2,565,402** | **344** | **94** |
| SuperBPE B Unicode · local | 96,512 | 0.0411% [0.0259, 0.0664] | 1,464 / 2,568,982 | 685 | 114 |
| SuperBPE B Reuse · local | 96,000 | 0.1041% [0.0643, 0.1586] | 4,522 / 2,570,711 | 2,214 | 239 |
| SuperBPE B · 96k | 96,000 | 0.1168% [0.0736, 0.1741] | 4,922 / 2,570,711 | 2,414 | 264 |
| RAI BPE 96k · released | 96,000 | 0.2052% [0.0905, 0.3420] | 9,417 / 3,059,690 | 4,650 | 259 |

A **partial token** produces the replacement character U+FFFD when decoded alone. The [G2 metric](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7/bakeoff/metrics.py) divides partial tokens by all content tokens in a domain, then averages the five rates equally. Unknown IDs count separately. A character can span multiple tokens, so we also count each split character once.

All four SuperBPE B profiles recovered every normalised document exactly, emitted zero unknown IDs and kept all 540,020 Romanian diacritics intact. At the original 96,000-entry vocabulary size, SuperBPE B Reuse reduced mean fallback by 10.85% without changing any document’s length. SuperBPE B Unicode reduced mean fallback by 64.82% relative to SuperBPE B. The v1.4.0 default reduced it by **81.18%** relative to the same tokenizer.

[Coverage designs](../coverage/README.md) · [Independent document checks](../coverage/g2.md#paired-comparisons) · [All ten paired comparisons](paired.json)

## How do the other candidates compare?

The ranks below use all 57 candidates. Lower is better for both metrics. Equal scores share a rank. The six SuperBPE configurations shown here share a 65% Romanian base mix with digit and hyphen splitting.

| Selected tokenizer | Fallback rank | Mean fallback | Fertility rank | Tokens per word | TO without diacritics | TO with cedillas |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE A | 27 | 0.1743% | 2 | 1.2597 | +1.09% | 0.00% |
| **SuperBPE B Unicode + regional · local** | **7** | **0.0220%** | **4** | **1.2659** | +1.01% | 0.00% |
| SuperBPE B Unicode · local | 11 | 0.0411% | 5 | 1.2669 | +0.99% | 0.00% |
| SuperBPE B Reuse · local | 19 | 0.1041% | 6 | 1.2675 | +0.99% | 0.00% |
| SuperBPE B · 96k | 22 | 0.1168% | 6 | 1.2675 | +0.99% | 0.00% |
| SuperBPE C | 20 | 0.1093% | 9 | 1.2877 | +0.90% | 0.00% |
| RAI BPE 128k | 28 | 0.1778% | 23 | 1.4897 | +0.24% | 0.00% |
| ROEN 96k | 29 | 0.1893% | 25 | 1.5191 | +0.11% | 0.00% |
| ROEN Code Math 96k | 16 | 0.0950% | 26 | 1.5192 | −0.03% | 0.00% |
| RAI BPE 96k | 33 | 0.2052% | 27 | 1.5199 | +0.30% | 0.00% |
| Neurograf 80k | 52 | 0.7848% | 39 | 1.7339 | +0.73% | +13.61% |
| Gemma 2 | 3 | 0.0008% | 49 | 1.9732 | −3.05% | +0.48% |
| Qwen 3 | 5 | 0.0172% | 55 | 2.2889 | −7.00% | −0.33% |

Six candidates had lower fallback rates than SuperBPE B Unicode + regional. All six used more tokens per word. Three also lost text on decoding. For example, Ro-BERT had zero partial tokens but emitted 8,602 unknown IDs. Check the [unknown IDs and lossy documents](table.md#byte-fallback) alongside the percentages.

<details>
<summary>See all 57 candidates ranked by byte fallback</summary>

![All 57 candidates, with mean byte fallback, tokens per word and fertility rank. Three rows flag lost text or unknown IDs.](leaderboard.svg)

</details>

**Token overhead (TO)** follows [equation 7 of the Kuwaiti dialect study](https://www.mdpi.com/2504-2289/10/10/356). In each domain we compute `100 × (FR_variant / FR_normalised − 1)` with the same word count for both spellings. All four SuperBPE B profiles map legacy ş/ţ to ș/ț internally, so cedilla overhead is zero by construction. Stripping diacritics raised fertility for SuperBPE B Unicode + regional by **1.01%** (95% interval 0.83% to 1.16%). It used 2,594,382 tokens on stripped text compared with 3,070,933 for RAI BPE.

![Token overhead for 13 tokenizers with diacritics removed or with legacy cedillas. All four SuperBPE B profiles have zero overhead for cedillas.](spelling.svg)

## Compression and paired changes

![Characters per token and tokens per word with domain-averaged 95% intervals](../figures/g2-rates.svg)

The [full table](table.md#fertility-and-spelling) shows compression rate (CR, Unicode characters per token) alongside fertility (FR, tokens per shared word). Both rates use the same normalized text. The [CSV](summary.csv) includes equal-domain and pooled results with 95% intervals. The [domain breakdown](domains.csv) includes the character and word counts behind each rate.

| Candidate | CR ↑ [95%] | FR ↓ [95%] |
|---|---:|---:|
| SuperBPE B Unicode + regional | 5.1516 [5.0153, 5.2678] | 1.2659 [1.2311, 1.3230] |
| SuperBPE B Unicode | 5.1480 [5.0115, 5.2643] | 1.2669 [1.2322, 1.3242] |
| SuperBPE B Reuse | 5.1462 [5.0095, 5.2630] | 1.2675 [1.2328, 1.3249] |
| SuperBPE B | 5.1462 [5.0095, 5.2630] | 1.2675 [1.2328, 1.3249] |
| RAI BPE 96k | 4.2787 [4.1800, 4.3677] | 1.5199 [1.4867, 1.5709] |

![Matched documents by direction of token-count change](../figures/g2-paired.svg)

SuperBPE B Unicode + regional shortened 815 documents compared with SuperBPE B Unicode and left 2,991 unchanged. It used fewer tokens than RAI BPE 96k on 3,736 documents, the same number on 36 and more on 34. Removing diacritics lengthened 2,219 of its sequences, shortened 676 and left 911 unchanged.

The [document checks](../coverage/g2.json) show why token counts and rates can move differently. Compared with SuperBPE B Unicode, the default emitted fewer partial tokens on 50 documents and the same number on the other 3,756. In 34 of those ties, fewer total tokens made the fallback percentage rise.

The table reports changes for **SuperBPE B Unicode + regional** against each reference. The fallback reduction compares equal-domain means. Token savings compare pooled totals. Each 95% interval uses paired bootstrap draws within domains.

| Reference | Relative reduction in mean fallback [95%] | Tokens saved overall [95%] |
|---|---:|---:|
| SuperBPE B Unicode | 46.50% [28.58, 61.79] | 0.1394% [0.1161, 0.1674] |
| SuperBPE B Reuse | 78.89% [66.13, 87.81] | 0.2065% [0.1560, 0.2759] |
| SuperBPE B · 96k | 81.18% [70.18, 88.74] | 0.2065% [0.1560, 0.2759] |
| RAI BPE 96k | 89.29% [75.25, 94.42] | 16.1548% [15.2631, 17.1097] |

The [Friedman and signed-rank tests](../efficiency/README.md#paired-tests) use each document as a matched observation. See the [57-candidate comparisons](../efficiency/comparisons.md#shared-g2-corpus) and [spelling comparisons](../efficiency/comparisons.md#spelling) for ties, rank-biserial effects and Bonferroni-adjusted p-values. The [ordered counts](paired-counts.json.gz) include token lengths for original, normalised, stripped and cedilla text, partial-token counts for original and normalised text and local manifest hashes. They contain no document text.

## Why spacing matters

![Byte fallback by domain for the four SuperBPE B profiles and RAI BPE, with mean rates before and after replacing nonbreaking spaces](fallback.svg)

Legal documents contained 22,061 of the corpus’s 23,235 nonbreaking spaces. RAI BPE split 1,872 of those characters. In a [separate run](spaces.json) replacing only U+00A0 with U+0020, mean fallback nearly converged for 96k SuperBPE B (0.1169%) and RAI BPE (0.1173%). The same change gave 0.1042% for SuperBPE B Reuse, 0.0413% for SuperBPE B Unicode and 0.0220% for SuperBPE B Unicode + regional. The rankings preserve the source spacing.

The choice of average also matters. Wikipedia contributed 3,600 of SuperBPE B’s 4,922 partial tokens. Pooling tokens across all documents gives fallback rates of **0.1915% for SuperBPE B**, **0.1759% for SuperBPE B Reuse**, **0.0570% for SuperBPE B Unicode**, **0.0304% for SuperBPE B Unicode + regional** and **0.3078% for RAI BPE**. The leaderboard gives legal, news, forums, books and Wikipedia equal weight.

The [paired comparisons](paired.json) use the same documents for each tokenizer in every bootstrap draw. Compared with SuperBPE B, the 95% intervals for the relative reduction in mean fallback were 4.45–21.64% for SuperBPE B Reuse and 48.31–78.97% for SuperBPE B Unicode. The interval for the difference between 96k SuperBPE B and RAI BPE included zero (−0.2258 to +0.0060 percentage points).

## What does the second stage change?

| Same 65% Romanian training mix and digit/hyphen rules | Partial tokens | Total tokens | Mean fallback |
|---|---:|---:|---:|
| BPE 96k trained on this mix | 4,372 | 2,926,649 | 0.0924% |
| SuperBPE B’s first stage alone, 80k | 4,922 | 2,975,836 | 0.1012% |
| SuperBPE B with 16k additional phrase entries | 4,922 | 2,570,711 | 0.1168% |
| SuperBPE B Reuse with the same vocabulary | 4,522 | 2,570,711 | 0.1041% |
| SuperBPE B Unicode with 512 extra entries | 1,464 | 2,568,982 | 0.0411% |
| SuperBPE B Unicode + regional with 2,304 extra entries | 779 | 2,565,402 | 0.0220% |

Stage two removed 405,125 tokens while the partial count remained unchanged. The smaller denominator increased the rate. SuperBPE B Reuse removed 400 partial tokens by moving boundaries. SuperBPE B Unicode removed 3,458 partial tokens through merges. The v1.4.0 additions removed a further 685 partial tokens. The first two rows are diagnostic controls outside the ranking. The released RAI BPE differs in both training mix and splitting rules.

## Scope and verification

The five domains are Wikipedia (2,759 documents), books (235), legal (132), news (355) and forums (325). The first three overlap the earlier Romanian leaderboard. G2 counts hyphenated forms and formatted numbers as words. The 1,899,833 words use its shared rule. Each document is encoded separately without BOS/EOS. Normalisation applies NFC and Romanian cedilla correction. Intervals use 1,000 paired document resamples within domains, seed 20260101. G2 helped identify the issue, so these results measure progress on a known problem. See the [wider multilingual and code checks](../coverage/domains.md) for other inputs.

The [audit](audit.json) compares ordered IDs from the local batch encoder with the registered G2 adapters for 12 RAI SuperBPE variants and RAI BPE 96k. For all three local profiles, it checks the portable encoder one document at a time against the batch API. All three also ran through the unmodified G2 scoring harness using a [custom adapter](../../benchmarks/g2_controls.py). The audit checks raw UTF-8 bytes and per-document token and fallback counts. The normalised corpus contained no literal U+FFFD.

Four planned entries had no released artifacts. Access to the registered Llama 3, Gemma 3 and EuroLLM-9B revisions was gated. We ran three existing JSON files from other sources as [separate controls](table.md#additional-local-json-controls). They do not enter either ranking.

## Reproduce

Use Python 3.12 from the SuperBPE repository root. The following commands use a POSIX shell and a separate environment. The corpus builder downloads pinned sources. Keep the text outside Git.

```sh
git -c core.autocrlf=false clone https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff.git out/bakeoff
git -C out/bakeoff checkout --detach cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7
python3.12 -m venv out/g2-env
. out/g2-env/bin/activate
python -m pip install -r out/bakeoff/requirements.lock
export PYTHONPATH="$PWD/src:$PWD/out/bakeoff"
python -m bakeoff.corpus
python -m bakeoff.run --jobs 2 --results out/g2/counts
python -m benchmarks.g2_controls --profiles
python -m benchmarks.g2_controls --combine out/g2/counts
python -m benchmarks.g2_audit
python -m benchmarks.g2_controls
python -m benchmarks.g2_fallback --results out/g2/combined
```

The profile run writes three local entries to `out/g2/profiles.yaml`. The combine step builds the full upstream report, vocabulary plot and per-tokenizer pages in `out/g2/combined` without changing the registered run. The last command checks all 57 sets of counts against the harness and writes the ranked tables, plots and comparisons under `out/g2/report`. Timings in the full report come from separate runs and should not be used to rank speed.

On Windows, preserve LF in the checked-in manifest and registry. Build with `python -m bakeoff.corpus --out out/rebuilt`, verify the manifest against the checkout after line ending conversion and copy only the generated `data` folder into `out/bakeoff/corpus`. The pinned harness hashes the manifest bytes.

For the optional controls, provide the three verified files listed in the [external lock](../../src/rai_superbpe/external.json) as `external/<key>/tokenizer.json`. Run `python -m benchmarks.g2_controls --external-dir external`, then repeat the last command with `--local out/g2/local`.

## Registered replay

[PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) registered the profiles in two steps.

| Revision | Profiles added | Ready entries |
|---|---|---:|
| [`6a4d408`](https://github.com/GeorgeDeac/tokenizer-bakeoff/tree/6a4d4089b2a67a1258a07c8508a8f30b047a5c057bb46c29ceaf2839e8cc7abb) | SuperBPE B Reuse and SuperBPE B Unicode | 56 |
| [`456cc68`](https://github.com/GeorgeDeac/tokenizer-bakeoff/tree/456cc68ab6cce05c9f4c7b927fdc63a14a8d73335a6f6e2a6bcc8323a94c055b) | SuperBPE B Unicode + regional | 57 |

The [saved digests](registered.json) cover the **first revision**. That checkout loads the two profiles from the Hub and verifies their hashes. We ran all 56 entries on the same 3,806 documents. The measurement hashes matched the earlier run, including all six spelling and case forms, partial tokens and round-trip failures. The new names drop the `local-` prefix. The comparison excludes timestamps, registry identifiers, source metadata, library versions and machine-dependent timings.

To repeat the archived replay, use revision `6a4d408` of the PR as `out/bakeoff`, install its dependencies and prepare the corpus as above. Point `PYTHONPATH` at `src` and this checkout. Keep the two sets of results in separate folders.

```sh
python -m bakeoff.run --jobs 2 --results out/g2/registered
python -m bakeoff.report --results out/g2/registered
python -m benchmarks.g2_registered --results out/g2/registered --registry out/bakeoff/tokenizers.yaml
```

The last command excludes the later regional profile and checks the 56 [saved digests](registered.json), [paired counts](paired-counts.json.gz) and [fallback totals](summary.csv). To regenerate the digests, add `--previous out/g2/combined` with the complete earlier run.

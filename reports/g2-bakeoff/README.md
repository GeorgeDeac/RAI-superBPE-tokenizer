# Romanian byte fallback · G2 corpus v0

**SuperBPE B Unicode**, the default since v1.3.0, had the lowest fallback rate of the 14 RAI SuperBPE configurations. Across all **56 candidates**, it ranked **10th for byte fallback** and **4th for fertility** (tokens per word). It used 512 extra vocabulary entries. With a fixed vocabulary of 96,000, **SuperBPE B Reuse** reduced fallback by **10.85%** while keeping the token count of every document unchanged.

[Fallback rankings](table.md#byte-fallback) · [Fertility and spelling rankings](table.md#fertility-and-spelling) · [CSV with 95% intervals](summary.csv) · [Counts by domain](domains.csv) · [Paired comparisons](paired.json)

We also reran all 56 entries together using the proposed registry in [bake-off PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6). The [registered replay](#registered-replay) checks whether loading the two coverage profiles from the Hub changes any measurements. The original ranks below retain the original registry membership.

## What changed for SuperBPE B?

**We used the existing checkpoints throughout.** Both stages of SuperBPE B learned from [515,238 documents](../../docs/training-data.md#65-romanian) with a 65% Romanian character budget. SuperBPE B Reuse derives rules from that vocabulary. SuperBPE B Unicode also uses a character inventory and the first 8,192 records in the same training sample. The G2 documents served as evaluation inputs. G2 diagnostics influenced the design of the coverage rules, so we treat this as a regression check.

We ran both profiles through [Raul Nastasie’s G2 bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7) with a separate local registry. The comparison combines these two additions with all 54 ready entries at `cc28cd6`. The [tables](table.md) show both rankings. Among the original 54, 96k SuperBPE B remains 4th for fertility and 19th for byte fallback.

| Tokenizer | Vocabulary | Mean fallback (95% interval) | Partial / total tokens | Split characters | Affected documents |
|---|---:|---:|---:|---:|---:|
| SuperBPE B Unicode · local | 96,512 | **0.0411%** [0.0259, 0.0664] | **1,464 / 2,568,982** | **685** | **114** |
| SuperBPE B Reuse · local | 96,000 | 0.1041% [0.0643, 0.1586] | 4,522 / 2,570,711 | 2,214 | 239 |
| SuperBPE B · 96k | 96,000 | 0.1168% [0.0736, 0.1741] | 4,922 / 2,570,711 | 2,414 | 264 |
| RAI BPE 96k · released | 96,000 | 0.2052% [0.0905, 0.3420] | 9,417 / 3,059,690 | 4,650 | 259 |

A **partial token** produces the replacement character U+FFFD when decoded alone. The [G2 metric](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7/bakeoff/metrics.py) divides partial tokens by all content tokens in a domain, then averages the five rates equally. Unknown IDs count separately. A character can span multiple tokens, so we also count each split character once.

All three SuperBPE B profiles recovered every normalised document exactly, emitted zero unknown IDs and kept all 540,020 Romanian diacritics intact. SuperBPE B Reuse moves a boundary between two existing tokens. SuperBPE B Unicode merges selected fragments into new tokens. Compared with SuperBPE B, those merges reduced mean fallback by **64.82%** and saved **1,729 tokens** overall, a **0.0673% reduction in sequence length**. Relative to RAI BPE 96k, SuperBPE B Unicode used 16.04% fewer tokens. The other two profiles each used 15.98% fewer.

[Profile design and model compatibility](../coverage/README.md) · [Paired intervals and per-document checks](../coverage/g2.md#paired-comparisons)

## How do the other candidates compare?

The ranks below use all 56 candidates. Lower is better for both metrics. Equal scores share a rank. The SuperBPE B profiles, SuperBPE A and SuperBPE C shown here all use the 65% Romanian mix with digit and hyphen splitting.

| Selected tokenizer | Fallback rank | Mean fallback | Fertility rank | Tokens per word | TO without diacritics | TO with cedillas |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE A | 26 | 0.1743% | 2 | 1.2597 | +1.09% | 0.00% |
| **SuperBPE B Unicode · local** | **10** | **0.0411%** | **4** | **1.2669** | +0.99% | 0.00% |
| SuperBPE B Reuse · local | 18 | 0.1041% | 5 | 1.2675 | +0.99% | 0.00% |
| SuperBPE B · 96k | 21 | 0.1168% | 5 | 1.2675 | +0.99% | 0.00% |
| SuperBPE C | 19 | 0.1093% | 8 | 1.2877 | +0.90% | 0.00% |
| RAI BPE 128k | 27 | 0.1778% | 22 | 1.4897 | +0.24% | 0.00% |
| ROEN 96k | 28 | 0.1893% | 24 | 1.5191 | +0.11% | 0.00% |
| ROEN Code Math 96k | 15 | 0.0950% | 25 | 1.5192 | −0.03% | 0.00% |
| RAI BPE 96k | 32 | 0.2052% | 26 | 1.5199 | +0.30% | 0.00% |
| Neurograf 80k | 51 | 0.7848% | 38 | 1.7339 | +0.73% | +13.61% |
| Gemma 2 | 3 | 0.0008% | 48 | 1.9732 | −3.05% | +0.48% |
| Qwen 3 | 5 | 0.0172% | 54 | 2.2889 | −7.00% | −0.33% |

Nine candidates had lower fallback rates than SuperBPE B Unicode. All nine used more tokens per word. Three also lost text on decoding. For example, Ro-BERT had zero partial tokens but emitted 8,602 unknown IDs. Check the [unknown IDs and lossy documents](table.md#byte-fallback) alongside the percentages.

<details>
<summary>See all 56 candidates ranked by byte fallback</summary>

![All 56 candidates, with mean byte fallback, tokens per word and fertility rank. Three rows flag lost text or unknown IDs.](leaderboard.svg)

</details>

**Token overhead (TO)** follows [equation 7 of the Kuwaiti dialect study](https://www.mdpi.com/2504-2289/10/10/356). In each domain we compute `100 × (FR_variant / FR_normalised − 1)` with the same word count for both spellings. All three SuperBPE B profiles map legacy ş/ţ to ș/ț internally, so the cedilla overhead is zero by construction. Stripping diacritics raised their fertility by about 0.99%. SuperBPE B Unicode still used 2,596,996 tokens on stripped text compared with 3,070,933 for RAI BPE.

![Token overhead for 12 tokenizers with diacritics removed or with legacy cedillas. All three SuperBPE B profiles have zero overhead for cedillas.](spelling.svg)

## Compression and paired changes

![Characters per token and tokens per word with domain-averaged 95% intervals](../figures/g2-rates.svg)

The [full table](table.md#fertility-and-spelling) shows compression rate (CR, Unicode characters per token) alongside fertility (FR, tokens per shared word). Both rates use the same normalized text. The [CSV](summary.csv) includes equal-domain and pooled results with 95% intervals. The [domain breakdown](domains.csv) includes the character and word counts behind each rate.

| Candidate | CR ↑ [95%] | FR ↓ [95%] |
|---|---:|---:|
| SuperBPE B | 5.1462 [5.0095, 5.2630] | 1.2675 [1.2328, 1.3249] |
| SuperBPE B Reuse | 5.1462 [5.0095, 5.2630] | 1.2675 [1.2328, 1.3249] |
| SuperBPE B Unicode | 5.1480 [5.0115, 5.2643] | 1.2669 [1.2322, 1.3242] |
| RAI BPE 96k | 4.2787 [4.1800, 4.3677] | 1.5199 [1.4867, 1.5709] |

![Matched documents by direction of token-count change](../figures/g2-paired.svg)

SuperBPE B used fewer tokens than RAI BPE on 3,725 documents. SuperBPE B Unicode shortened 204 documents compared with SuperBPE B and left the other 3,602 unchanged. The median document therefore saved zero tokens. Removing diacritics had a mixed effect on SuperBPE B, with 2,115 longer sequences and 725 shorter ones.

The [Friedman and signed-rank tests](../efficiency/README.md#paired-tests) use each document as a matched observation. See the [56-candidate comparisons](../efficiency/comparisons.md#shared-g2-corpus) and [spelling comparisons](../efficiency/comparisons.md#spelling) for ties, rank-biserial effects and Bonferroni-adjusted p-values. The [ordered counts](paired-counts.json.gz) contain no document text.

## Why spacing matters

![Byte fallback by domain for SuperBPE B, SuperBPE B Reuse, SuperBPE B Unicode and RAI BPE, including the mean after replacing nonbreaking spaces](fallback.svg)

Legal documents contained 22,061 of the corpus’s 23,235 nonbreaking spaces. RAI BPE split 1,872 of those characters. In a [separate run](spaces.json) replacing only U+00A0 with U+0020, mean fallback nearly converged for 96k SuperBPE B (0.1169%) and RAI BPE (0.1173%). SuperBPE B Reuse stayed at 0.1042% and SuperBPE B Unicode at 0.0413%. The rankings preserve the source spacing.

The choice of average also matters. Wikipedia contributed 3,600 of SuperBPE B’s 4,922 partial tokens. Pooling tokens across all documents gives fallback rates of **0.1915% for SuperBPE B**, **0.1759% for SuperBPE B Reuse**, **0.0570% for SuperBPE B Unicode** and **0.3078% for RAI BPE**. The leaderboard gives legal, news, forums, books and Wikipedia equal weight.

The [paired comparisons](paired.json) use the same documents for each tokenizer in every bootstrap draw. Compared with SuperBPE B, the 95% intervals for the relative reduction in mean fallback were 4.45–21.64% for SuperBPE B Reuse and 48.31–78.97% for SuperBPE B Unicode. The interval for the difference between 96k SuperBPE B and RAI BPE included zero (−0.2258 to +0.0060 percentage points).

## What does the second stage change?

| Same 65% Romanian training mix and digit/hyphen rules | Partial tokens | Total tokens | Mean fallback |
|---|---:|---:|---:|
| BPE 96k trained on this mix | 4,372 | 2,926,649 | 0.0924% |
| SuperBPE B’s first stage alone, 80k | 4,922 | 2,975,836 | 0.1012% |
| SuperBPE B with 16k additional phrase entries | 4,922 | 2,570,711 | 0.1168% |
| SuperBPE B Reuse with the same vocabulary | 4,522 | 2,570,711 | 0.1041% |
| SuperBPE B Unicode with 512 extra entries | 1,464 | 2,568,982 | 0.0411% |

Stage two removed 405,125 tokens while the partial count remained unchanged. The smaller denominator increased the rate. SuperBPE B Reuse removed 400 partial tokens by moving boundaries. SuperBPE B Unicode removed 3,458 partial tokens through merges. The first two rows are diagnostic controls outside the ranking. The released RAI BPE differs in both training mix and splitting rules.

## Scope and verification

The five domains are Wikipedia (2,759 documents), books (235), legal (132), news (355) and forums (325). The first three overlap the earlier Romanian leaderboard. G2 counts hyphenated forms and formatted numbers as words. The 1,899,833 words use its shared rule. Each document is encoded separately without BOS/EOS. Normalisation applies NFC and Romanian cedilla correction. Intervals use 1,000 paired document resamples within domains, seed 20260101. G2 helped identify the issue, so these results measure progress on a known problem. See the [wider multilingual and code checks](../coverage/domains.md) for other inputs.

The [audit](audit.json) compares ordered IDs from the local batch encoder with the registered G2 adapters for 12 RAI SuperBPE variants and RAI BPE 96k. For both coverage profiles, it checks the portable encoder one document at a time against the batch API. Both profiles also ran through the unmodified G2 scoring harness using a [custom adapter](../../benchmarks/g2_controls.py). The audit checks raw UTF-8 bytes and per-document token and fallback counts. The normalised corpus contained no literal U+FFFD.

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
python -m bakeoff.run --jobs 4 --results out/g2/counts
python -m benchmarks.g2_controls --profiles
python -m benchmarks.g2_controls --combine out/g2/counts
python -m benchmarks.g2_audit
python -m benchmarks.g2_controls
python -m benchmarks.g2_fallback --results out/g2/combined
```

The profile run writes two local entries to `out/g2/profiles.yaml`. The combine step builds the full upstream report, vocabulary plot and per-tokenizer pages in `out/g2/combined` without changing the registered run. The last command checks all 56 sets of counts against the harness and writes the ranked tables, plots and comparisons under `out/g2/report`. Timings in the full report come from separate runs and should not be used to rank speed.

On Windows, preserve LF in the checked-in manifest and registry. Build with `python -m bakeoff.corpus --out out/rebuilt`, verify the manifest against the checkout after line ending conversion and copy only the generated `data` folder into `out/bakeoff/corpus`. The pinned harness hashes the manifest bytes.

For the optional controls, provide the three verified files listed in the [external lock](../../src/rai_superbpe/external.json) as `external/<key>/tokenizer.json`. Run `python -m benchmarks.g2_controls --external-dir external`, then repeat the last command with `--local out/g2/local`.

## Registered replay

[PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) adds the two coverage profiles directly to the shared registry. Its [pinned revision](https://github.com/GeorgeDeac/tokenizer-bakeoff/tree/6a4d4089b2a67a1258a07c8508a8f30b047a5c057bb46c29ceaf2839e8cc7abb) loads their tokenizer files from the Hub and verifies their hashes. We ran that checkout with all 56 entries on the same 3,806 documents. The measurement hashes matched the earlier run, including all six spelling and case forms, partial tokens and round-trip failures. The new names drop the `local-` prefix. The comparison excludes timestamps, registry identifiers, source metadata, library versions and machine-dependent timings.

To repeat, use the PR checkout as `out/bakeoff`, install its dependencies and prepare the corpus as above. Point `PYTHONPATH` at `src` and this checkout. Keep the two sets of results in separate folders.

```sh
python -m bakeoff.run --jobs 4 --results out/g2/registered
python -m bakeoff.report --results out/g2/registered
python -m benchmarks.g2_registered --results out/g2/registered --registry out/bakeoff/tokenizers.yaml
```

The last command checks the [saved digests](registered.json), [paired counts](paired-counts.json.gz) and [fallback totals](summary.csv). To regenerate the digests, add `--previous out/g2/combined` with the complete earlier run.

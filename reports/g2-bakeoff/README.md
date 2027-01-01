# Romanian byte fallback · G2 corpus v0

The default **SuperBPE B 96k** used **15.98% fewer tokens** than the released RAI BPE 96k on 3,806 documents. Its byte fallback rate averaged **0.1168%** across the five domains, compared with **0.2052%** for RAI BPE. Most of the difference disappeared when we changed only nonbreaking spaces to ordinary spaces.

[All 54 entries](table.md) · [CSV with 95% intervals](summary.csv) · [Domain counts](domains.csv) · [Paired comparison](paired.json) · [Fallback chart](fallback.svg)

## What counts as fallback?

Raul’s [G2 metric](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7/bakeoff/metrics.py) decodes each token ID by itself. A token counts as partial if its isolated decoding contains the Unicode replacement character U+FFFD. Unknown IDs are counted separately. The denominator includes all emitted content tokens. An ordinary ASCII token such as a comma counts as a complete character.

One character can span two or more tokens. Decoding the complete sequence can still recover every byte. For B, **4,922 partial tokens** covered **2,414 split characters** in 264 documents. None of the **540,020** occurrences of ă, â, î, ș, ț or their uppercase forms crossed a token boundary. B produced zero unknown IDs and reproduced all 3,806 normalised documents exactly.

| Selected tokenizer | Fallback | Tokens per word | TO without diacritics | TO with cedillas |
|---|---:|---:|---:|---:|
| SuperBPE A · 65% Romanian · digits + hyphens | 0.1743% | 1.2597 | +1.09% | 0.00% |
| **SuperBPE B · 65% Romanian · digits + hyphens** | **0.1168%** | **1.2675** | **+0.99%** | **0.00%** |
| SuperBPE C · 65% Romanian · digits + hyphens | 0.1093% | 1.2877 | +0.90% | 0.00% |
| RAI BPE 96k · released | 0.2052% | 1.5199 | +0.30% | 0.00% |
| RAI BPE 128k | 0.1778% | 1.4897 | +0.24% | 0.00% |
| ROEN 96k | 0.1893% | 1.5191 | +0.11% | 0.00% |
| ROEN Code Math 96k | 0.0950% | 1.5192 | −0.03% | 0.00% |
| Neurograf 80k | 0.7848% | 1.7339 | +0.73% | +13.61% |
| Gemma 2 | 0.0008% | 1.9732 | −3.05% | +0.48% |
| Qwen 3 | 0.0172% | 2.2889 | −7.00% | −0.33% |

Each column averages five domain rates with equal weight. B ranked **4th of 54** for fertility and **19th of 54** for fallback. Lower fallback by itself can be misleading. For instance, Ro-BERT had zero partial tokens but emitted 8,602 unknown IDs.

**Token overhead (TO)** follows [equation 7 of the Kuwaiti dialect study](https://www.mdpi.com/2504-2289/10/10/356). In each domain, compute `100 × (FR_variant / FR_normalised − 1)`, where fertility (FR) is tokens per word. The paired variants keep word counts fixed, so the ratio equals the ratio of token totals. G2 already stores both comparisons. B maps legacy ş/ţ to ș/ț internally. Its zero overhead for cedillas comes from that normalisation. Removing diacritics cost B more in relative terms than RAI BPE, yet B still used 15.38% fewer tokens on stripped text.

## Why the average changes

![Byte fallback rates by domain for SuperBPE B and RAI BPE, including the average after replacing nonbreaking spaces](fallback.svg)

- **Equal domain weights.** The average for B was 0.1168% (95% interval 0.0736–0.1741%). The paired difference from RAI BPE was −0.0884 percentage points, with a 95% interval from −0.2258 to +0.0060. This includes zero. A general fallback advantage remains uncertain.
- **Pooled tokens.** B had 4,922 / 2,570,711 = 0.1915% and RAI BPE had 9,417 / 3,059,690 = 0.3078%. Wikipedia contributed 3,600 of B’s partial tokens. B used fewer tokens overall, with paired savings of 15.98% (95% interval 15.06–16.96%).
- **Formatting.** Legal documents contained 22,061 of the corpus’s 23,235 nonbreaking spaces. RAI BPE split 1,872 such characters. In a [separate run](spaces.json) replacing only U+00A0 with U+0020, macro fallback was 0.1169% for B and 0.1173% for RAI BPE. The official results preserve the original spacing.

## What does the second stage change?

| Same 65% Romanian training mix and digit/hyphen rules | Partial tokens | Total tokens | Macro fallback |
|---|---:|---:|---:|
| BPE 96k trained on this mix | 4,372 | 2,926,649 | 0.0924% |
| B’s first stage alone, 80k | 4,922 | 2,975,836 | 0.1012% |
| B with 16k additional phrase entries | 4,922 | 2,570,711 | 0.1168% |

Stage two removed 405,125 tokens while the partial count remained unchanged. The smaller denominator increased the percentage. Compared with the matched 96k single-stage model, B used 12.16% fewer tokens with 550 more partial tokens. The released RAI BPE also differs in training mix and splitting rules.

## Scope and verification

This is a local replay of [Raul Nastasie’s RAI G2 bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7) at `cc28cd6`. It includes all 54 ready entries, including 12 RAI SuperBPE variants. Four planned entries had no released artifacts. Access to the registered Llama 3, Gemma 3 and EuroLLM-9B revisions was gated. We ran three existing JSON files from other sources as [separate controls](local.csv), outside the 54 entries.

The five domains are Wikipedia (2,759 documents), books (235), legal (132), news (355) and forums (325). The first three overlap the earlier Romanian leaderboard. G2 counts hyphenated forms and formatted numbers as words. The 1,899,833 words use its shared rule. Each document is encoded separately without BOS/EOS. The reference uses NFC and Romanian cedilla correction. Original input remains as supplied by each source. Intervals use 1,000 paired document resamples within domains, seed 20260101. They describe sampling uncertainty on this corpus.

The [independent replay](audit.json) compared every normalised document’s ordered IDs with the installed implementation in learned-ID order for all 12 SuperBPE variants and RAI BPE 96k. It checked the raw UTF-8 bytes and the per-document fallback counts. The normalised corpus contained no literal U+FFFD. Other tokenizer families can expose incomplete characters differently through their decoders. Read their rates alongside unknown IDs and lossless decoding.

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
python -m bakeoff.report --results out/g2/counts
python -m benchmarks.g2_audit
python -m benchmarks.g2_controls
python -m benchmarks.g2_fallback --results out/g2/counts
```

The last command checks the official report against the counts and writes the comparison under `out/g2/report`. On Windows, preserve LF in the checked-in manifest and registry. Build with `python -m bakeoff.corpus --out out/rebuilt`, verify the manifest against the checkout after line ending conversion and copy only the generated `data` folder into `out/bakeoff/corpus`. The pinned harness hashes the manifest bytes.

For the optional controls, provide the three verified files listed in the [external lock](../../src/rai_superbpe/external.json) as `external/<key>/tokenizer.json`. Run `python -m benchmarks.g2_controls --external-dir external`, then repeat the last command with `--local out/g2/local`.

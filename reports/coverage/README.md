# SuperBPE B byte coverage

[G2 by domain and spelling](g2.md) · [204 FLORES language and script sets](domains.md) · [How the rules were built](../../docs/training.md#rebuild-the-byte-coverage-profiles) · [Load a profile](../../README.md#quick-start)

**SuperBPE B Unicode + regional is the v1.4.0 default.** On the same 3,806 Romanian documents it reduced mean fallback from **0.0411% to 0.0220%** compared with SuperBPE B Unicode. It retains all 96,512 earlier IDs and adds [1,280 Unicode rules](../../training/unicode_upgrade.py) and [512 regional merges](../../docs/regional.md). An existing model should keep the tokenizer it was trained with. Using the new IDs requires 98,304 trained rows.

| On 3,806 G2 documents | SuperBPE B | SuperBPE B Reuse | SuperBPE B Unicode | SuperBPE B Unicode + regional |
|---|---:|---:|---:|---:|
| Vocabulary entries | 96,000 | 96,000 | 96,512 | 98,304 |
| Mean partial-token rate across five domains | 0.1168% | 0.1041% | 0.0411% | **0.0220%** |
| Documents with at least one split | 264 | 239 | 114 | **94** |
| Characters split across tokens | 2,414 | 2,214 | 685 | **344** |
| Tokens saved over SuperBPE B | 0 | 0 | 1,729 | **5,309** |

G2 helped identify the problem and serves as a regression check. The [expanded G2 leaderboard](../g2-bakeoff/table.md) ranks the three profiles in [PR #6](../g2-bakeoff/README.md#registered-replay) alongside the original 54 candidates and preserves the original ranks. For a new model with a fixed budget of 96,000 rows, **SuperBPE B Reuse** reduces partial tokens without changing the token count.

[TOFU](https://arxiv.org/abs/2612.35311) examines which characters a vocabulary can represent whole. Our [byte coverage measurements](../../docs/references.md#unicode-and-byte-fallback) also account for how often a split occurs in the evaluation text.

On the [wider evaluation](domains.md#per-input-checks), SuperBPE B Unicode + regional shortened **197,770 of 421,334 inputs** compared with SuperBPE B. No input became longer or gained partial tokens. The fallback rate rose on 4,072 inputs because the denominator shrank. The [48 emoji probes](domains.md#robustness-probes) produced 147 partial tokens, down from 450. Many non-Latin scripts still have high fallback.

Across the [five regional FLORES languages](domains.md#five-languages-in-the-regional-training-mix), the new default used **15.88% fewer tokens** than SuperBPE B Unicode. Partial tokens fell from 27,814 to 38. On the [four heldout domains](domains.md#matched-sentences-and-heldout-documents), exact byte fallback dropped from 0.3684% to 0.1752%.

On the [RAI Lab sample](../../benchmarks/supplement.py) of 1,000 Romanian Wikipedia documents, SuperBPE B and SuperBPE B Reuse each used 674,692 tokens, SuperBPE B Unicode used 673,798 and SuperBPE B Unicode + regional used 671,428. All four decoded the normalized documents exactly.

On [200,000 synthetic inputs per profile](stress.json), Cython and portable IDs matched. All inputs decoded to their normalized text, recovered their original stage-one IDs and kept literal controls out of the reserved ID range. The stress set includes the 8,000 mixed probes above.

| Stress profile | Inputs with changed IDs vs SuperBPE B | Tokens saved vs SuperBPE B |
|---|---:|---:|
| SuperBPE B Reuse | 496 | 0 |
| SuperBPE B Unicode | 496 | 496 |
| SuperBPE B Unicode + regional | 20,913 | 78,936 |

<details>
<summary>🌍 &nbsp;<strong>Compare coverage across writing systems</strong> &nbsp;<kbd>204 FLORES subsets</kbd></summary>

The chart groups the same FLORES-200 sentences by script. Read down a column to compare tokenizers on identical text. SuperBPE B Unicode + regional used the fewest tokens for Romanian and English in this group. Gemma 4 31B IT used the fewest across all subsets combined.

![Input bytes per token and estimated fallback by writing system](../leaderboards/domains-languages.svg)

The wider test flags tokens that decode in isolation to a replacement character. For SuperBPE B Unicode + regional, it also flags 184 intact replacement characters in the math file. This raises the four-domain estimate from 0.1752% at actual byte boundaries to 0.187% with isolated decoding. [How the measures differ](domains.md#how-do-other-tokenizers-compare-on-the-same-four-domains) · [All script groups and decoding checks](../leaderboards/domains.md#flores-200-across-204-language-and-script-subsets)

</details>

For other workloads, see the [four-domain comparison](../leaderboards/domains.md) and [Latin letter and emoji substitutions](../leaderboards/noise.md#partial-utf-8-tokens).

## What did the models learn?

This original study covers the profiles with 96,000 and 96,512 entries. The [separate selection experiment](../selection/README.md#translation-held-out-text-and-proxy-training) includes the 98,304-entry SuperBPE B Unicode + regional model.

![Two individual training seeds per profile with random and composed embeddings](quality.svg)

All runs used the same 4,096 training windows, 256 optimizer steps and 256 evaluation windows from Wikipedia, books, legal text and the web. Lower bits per byte (BPB) means better prediction on that text. The composed runs initialized merged tokens using their components and random weights. Each row compares to SuperBPE B with the same initialization.

| Profile | Initialization | Seed 42 | Seed 73 | Mean BPB | Change vs SuperBPE B [95% interval] |
|---|---|---:|---:|---:|---:|
| SuperBPE B | Random | 2.7957 | 2.8067 | 2.8012 | Reference |
| SuperBPE B Reuse | Random | 2.8042 | 2.7968 | 2.8005 | −0.00066 [−0.00224, +0.00083] |
| SuperBPE B Unicode | Random | 2.8148 | 2.7920 | 2.8034 | +0.00217 [−0.00361, +0.00647] |
| SuperBPE B | Composed | 2.8028 | 2.7670 | 2.7849 | Reference |
| SuperBPE B Reuse | Composed | 2.7975 | 2.7693 | 2.7834 | −0.00147 [−0.00294, −0.00005] |
| SuperBPE B Unicode | Composed | 2.7753 | 2.8020 | 2.7887 | +0.00378 [−0.00195, +0.00740] |
| Released RAI BPE | Random | 2.7551 | 2.7606 | 2.7578 | Separate control |
| BPE on SuperBPE B’s training mix | Random | 2.7699 | 2.7517 | 2.7608 | Separate control |

**No reliable quality winner emerged among the three SuperBPE B profiles.** Averaging the two seeds first and resampling the paired windows 1,000 times measures uncertainty from evaluation text. The interval for SuperBPE B Reuse with composed embeddings narrowly excludes zero, but the two seeds disagree on the direction of the change. These intervals cannot capture variation across new training runs.

The 512 new IDs appeared only **38 times** in 269,142 SuperBPE B Unicode training tokens. Only **26 distinct new IDs** appeared in training and nine appeared in evaluation. The model had 27,855,616 parameters versus 27,724,544 for SuperBPE B and SuperBPE B Reuse. The 131,072 extra parameters come from 512 tied embedding rows of width 256. A larger run should measure how often each new ID is trained and compare loss on text with and without split characters.

[16 run summaries and intervals](proxy.json) · [Protocol](../../docs/benchmarks.md#equal-byte-language-model-proxy) · [Training overlap](../../docs/training-data.md#what-trained-the-small-language-models)

We also [repeated the 44 earlier runs](proxy-replay.json) with their [original window hashes](../experiment/proxy.json). All token and padded position counts matched. 43 checkpoint hashes matched. For SuperBPE C with 70% Romanian and standard splitting, seed 42 scored 2.747113 versus 2.747523 previously. The largest two-seed mean difference was 0.000206 BPB after rounding up. The original measurements remain in the historical comparison.

## Runtime and integration

The timings and CUDA projections below cover the original profiles with 96,000 and 96,512 entries. For a CPU comparison that includes SuperBPE B Unicode + regional, see the [90-document leaderboard](../leaderboards/throughput.md).

The three rows use the same normalized samples on a Ryzen 9 3900X with six Rayon workers. The Cython comparison uses eight text groups, including code, mathematics and legal text with and without repeated spaces. The Transformers adapter uses a separate 90-document batch and the portable backend. Values are decimal MB/s from five measured repetitions. Timing varies with system load.

| Profile | Cython encode | Cython decode | Fast adapter IDs | Fast adapter offsets | Fast adapter decode | Append speedup | Prefix IDs reused |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperBPE B | 5.11 | 40.76 | 4.75 | 3.48 | 14.94 | 6.90× | 99.863% |
| SuperBPE B Reuse | 5.02 | 42.39 | 4.84 | 3.08 | 15.73 | 7.21× | 99.863% |
| SuperBPE B Unicode | 5.13 | 41.93 | 4.96 | 3.40 | 15.70 | 6.63× | 99.863% |

The append test extends 512 prompts by 80 characters after 4,096 characters. The resulting IDs matched a full encoding every time. SuperBPE B Reuse has a small extra boundary lookup. These timings do not establish an overall speed advantage for either variant.

[CPU repetitions](runtime.json) · [Streaming](streaming.json) · [Transformers timings](fast-speed.json) · [90-document CPU rankings](../leaderboards/throughput.md) · [Prefix reuse on shorter appends](../leaderboards/context.md#prefix-reuse-on-public-text)

The CUDA test used three seeds each at 150M, 500M and 1B on an RTX 3090. All three tokenizers fit the test’s 98,304 padded rows. We divided the same measured token throughput by the public tokens per word for each profile. At 150M and batch one, 58.9 tokens/s projects to 42.07 words/s for SuperBPE B and SuperBPE B Reuse, and 42.10 for SuperBPE B Unicode. These projections describe the small change in input length. They cannot establish a serving speedup.

[CUDA measurements](cuda.json) · [Projection inputs](projection-inputs.json) · [All projected rates](projection.json)

In the original integration study, the portable Transformers exports, exported fast adapters and registered fast adapters reproduced the ordered public IDs and normalized text on all 14 configurations. The vLLM 0.36.0 and SGLang 1.0.1 tokenizer loaders also passed on SuperBPE B Reuse and SuperBPE B Unicode with both adapter types. Fast loaders matched offsets on 311 strings derived from SuperBPE B Reuse rules and 512 from SuperBPE B Unicode rules. Scripted CPU checkpoints passed gateway tests for streaming, reasoning, tools and usage. [Live GPU engine and prefix-cache checks](../../docs/serving.md#what-we-verified) cover the 96k SuperBPE B only.

## Reproduce the comparison

Use the [benchmark dependencies and input files](../../docs/benchmarks.md). The [G2](g2.md#reproduce) and [translation](domains.md#reproduce-offline) reports have separate corpus instructions. The following commands assume a shell with `TRAIN` pointing to the Romanian training JSONL and `EVAL` to the four held-out files. The stress and domain checks include the v1.4.0 default. The original timing and language-model study keeps its three profiles.

```sh
export RAYON_NUM_THREADS=6
profiles="quota-both-B quota-both-B-reuse quota-both-B-unicode"
python -m benchmarks.coverage_stress --check
python -m benchmarks.coverage_domains --extra-domains "$EVAL" --check
python -m benchmarks.supplement --models $profiles quota-both-B-unicode-regional --extra-domains "$EVAL" --lab-wiki /path/to/clean.jsonl --check
python -m benchmarks.runtime cpu streaming --models $profiles --extra-domains "$EVAL" --out out/coverage
python -m benchmarks.runtime cuda project --models $profiles --out out/coverage
python -m benchmarks.fast_adapter --output out/coverage/fast-speed.json
python -m benchmarks.proxy --train "$TRAIN" --extra-domains "$EVAL" --models $profiles ro70-baseline quota-both --compose --out out/quality
python -m benchmarks.coverage_report --quality out/quality --train "$TRAIN" --extra-domains "$EVAL" --output out/coverage
python -m benchmarks.proxy --train "$TRAIN" --extra-domains "$EVAL" --matrix --out out/history
python -m benchmarks.hf_parity --all --engine fast
RAI_SUPERBPE_AUTO_REGISTER=0 python -m benchmarks.hf_parity --all --fast-export
RAI_SUPERBPE_AUTO_REGISTER=0 python -m benchmarks.hf_parity --all
```

For an offline check of the published charts and score comparisons, run `python -m benchmarks.coverage_report --check` and `python -m pytest -q tests/test_coverage_report.py tests/test_coverage_domains.py tests/test_coverage_g2.py tests/test_coverage.py`. No GPU or training corpus is needed for either check.

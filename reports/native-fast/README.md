# Fast tokenizer compatibility and performance

All 12 SuperBPE variants preserved their trained token IDs through the [experimental fast adapter](../../docs/native-fast.md). The main benefit is access to Transformers alignment APIs and local loading without executing Hub code. The adapter still calls Python. For large preprocessing jobs, use `tok.encode_batch_fast(texts)` when only IDs are needed.

## Can I reuse the same checkpoint?

Yes, with the **same variant and ID layout**. The [full replay](../../benchmarks/hf_parity.py) compared ordered token IDs and document boundaries with the [published digests](../public.json) for 2,759 Wikipedia articles, 235 book excerpts and 132 legal documents. It also checked decoding on every document. All rows use the learned ID layout.

| Loading path | Fits | Documents per fit | IDs checked across fits | Mismatches |
|---|---:|---:|---:|---:|
| Original Transformers export | 12 | 3,126 | 27,597,293 | 0 |
| Locally registered fast adapter, including its ID-only path | 12 | 3,126 | 27,597,293 | 0 |
| Standalone fast export in Transformers | 12 | 3,126 | 27,597,293 | 0 |
| vLLM 0.36.0 tokenizer loader with fast export | 12 | 3,126 | 27,597,293 | 0 |
| SGLang 1.0.1 tokenizer loader with fast export | 12 | 3,126 | 27,597,293 | 0 |

The [installed wheel check](../../tools/check_hub.py) compared IDs, offsets and decoded text on 138 prompts per [Hub variant](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/639799d0733a77541f09f07e14775409897bb7a5), including every reserved control spelling. A separate [local Transformers source integration](../../docs/native-fast.md#test-the-transformers-source-patch) loaded all 12 variants without a RAI installation or Hub code and checked IDs and offsets on 131 prompts each. Stock Transformers still needs the installed adapter or a trusted export.

Both [live GPU servers](../../docs/serving.md#what-we-verified) also passed the scripted OpenAI client checks for text, streamed output, chat, reasoning and tool calls. The repeated 269-token chat reused 256 tokens on vLLM and 268 on SGLang. The server test uses the ID gateway. The tokenizer loader tests above exercise the engines directly.

## Why keep two stages?

The first stage respects word boundaries. The second can combine selected phrases across those boundaries. A single BPE merge list with a single splitting rule changed IDs even when the decoded text was identical. Here are all four [compiler experiments](../../benchmarks/native_compile.py). Counts are documents whose sequence differed out of 3,126. The range covers the 12 fitted vocabularies.

| Single-stage candidate | Default SuperBPE B | Range across fits | Default token count |
|---|---:|---:|---:|
| Keep the first-stage splits | 3,120 | 3,111–3,125 | 2,575,157 |
| Combine merges and drop the splits | 1,622 | 1,012–1,622 | 2,233,892 |
| Keep numeric boundaries only | 1,015 | 1,011–1,015 | 2,233,442 |
| Also guard punctuation and whitespace | 1,397 | 1,388–1,431 | 2,253,541 |
| **Two-stage adapter** | **0** | **0** | **2,241,911** |

Every candidate decoded the corpus correctly. Even the closest changed a third of the default fit's documents. The [raw counts](compilation.json) include 139 additional probes per candidate and fit. None of these candidates ships as a `tokenizer.json`. Use `save_pretrained()` to preserve both stages.

## What does the fast interface cost?

These are median MB/s of original UTF-8 input for the default SuperBPE B, with one warm-up and five shuffled repeats. The [measurement code](../../benchmarks/fast_adapter.py) uses 90 complete documents (309,695 bytes, 58,560 tokens) and checks the outputs on every repeat. [Raw timings for all variants](fast-speed.json) include host and library versions.

| Operation | Python adapter | Fast adapter |
|---|---:|---:|
| IDs only | 2.545 | 2.554 |
| Batch with offsets | 2.039 | 0.243 |
| Batch decode | 8.647 | 10.877 |

The fast offset path constructs native `Encoding` objects for word, sequence and character lookup. The simpler Python path returns offsets as lists. Rich alignment took about 8.4 times as long here. Ordinary `tok(texts)` also builds alignment objects. The ID-only row uses `encode_batch_fast`. Both use the portable engine on Windows, Python 3.12.8, Transformers 5.27.1, Tokenizers 0.23.3 and six Rayon threads. Other jobs shared the machine, so small timing differences are inconclusive.

## Wider regression checks

- The [public](../comparison.md), [linguistic](../linguistic/README.md) and supplemental evaluations reproduced their saved measurements. The [parallel suites](../parallel/README.md) also matched across 65 tokenizers, including FLORES, WMT, spacing and the variant sweep.
- Repeated the [56-tokenizer throughput test](throughput.json), [16 CPU runs](cpu.json), [runtime comparisons](runtime.json) and [12 streaming runs](streaming.json). Incremental appends were 7.59× faster than full re-encoding for the default fit on 512 prompts using Cython. This measures the standalone streaming API.
- All nine [RTX 3090 trials](cuda.json) completed across 150M, 500M and 1B model shapes. [Projections](projection.json) use [these inputs](projection-inputs.json). These are model compute measurements and estimates.
- Retrained the 22 [language-model proxy configurations](../experiments.md) on seeds 42 and 73. The [44-run replay](proxy-replay.json) matched all [archived](../experiment/proxy.json) input hashes, token counts and padded positions. **40 of 44** checkpoint hashes matched on the first pass. Three of the four differing runs matched on retry. SuperBPE B with 70% Romanian and standard splitting, seed 42, gave 2.763495 bits per byte twice versus 2.765486 archived. The largest change in the two-seed mean was 0.00099524 bits per byte. We kept the first pass and retries separate. These runs exercise the existing training path and do not establish an effect of the adapter on model quality.

## Reproduce

From the checkout with `.[hf,bench]` installed, use the commands below. Set `RAI_SUPERBPE_AUTO_REGISTER=0` for the two export tests to isolate the bundled code. The registered path opts in explicitly. The compiler and timing scripts write to `out/native-fast` by default.

```sh
python -m benchmarks.hf_parity --all --engine fast
RAI_SUPERBPE_AUTO_REGISTER=0 python -m benchmarks.hf_parity --all
RAI_SUPERBPE_AUTO_REGISTER=0 python -m benchmarks.hf_parity --all --fast-export
python -m benchmarks.native_compile --all
python -m benchmarks.fast_adapter --repeats 5
```

See the [Hub and wheel checks](../../docs/native-fast.md#build-and-verify-the-python-distributions), [serving setup](../../docs/serving.md#reproduce-the-checks), [corpus checks](../../README.md#reproduce-the-results) and [hardware and proxy protocols](../../docs/benchmarks.md) for additional dependencies and input requirements.

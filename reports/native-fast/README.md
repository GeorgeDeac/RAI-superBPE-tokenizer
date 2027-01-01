# Fast tokenizer compatibility and performance

All 12 SuperBPE variants preserved their trained token IDs through the [v1.1.0 fast adapter](../../docs/native-fast.md). The 96k SuperBPE B batch returned offsets **7.20× faster** than the previous callback on the same machine. Building every native alignment in the batch was **4.00× faster**. The adapter still calls Python. For large preprocessing jobs, use `tok.encode_batch_fast(texts)` when only IDs are needed.

## Can I reuse the same checkpoint?

Yes, with the **same variant and ID layout**. The [full replay](../../benchmarks/hf_parity.py) compared ordered token IDs and document boundaries with the [published digests](../public.json) for 2,759 Wikipedia articles, 235 book excerpts and 132 legal documents. It also checked decoding on every document. All rows use the learned ID layout.

| Loading path | Fits | Documents per fit | IDs checked across fits | Mismatches |
|---|---:|---:|---:|---:|
| Original Transformers export | 12 | 3,126 | 27,597,293 | 0 |
| Locally registered fast adapter, including its ID-only path | 12 | 3,126 | 27,597,293 | 0 |
| Standalone fast export in Transformers | 12 | 3,126 | 27,597,293 | 0 |
| vLLM 0.36.0 tokenizer loader with fast export | 12 | 3,126 | 27,597,293 | 0 |
| SGLang 1.0.1 tokenizer loader with fast export | 12 | 3,126 | 27,597,293 | 0 |

The [installed wheel check](../../tools/check_hub.py) compared IDs, offsets and decoded text on 138 prompts per [Hub variant](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/2f6b4d8431e8bc5e6c92fb0e86ba233b4b94ba58), including every reserved control spelling. The installed wheel passed both online and offline. A clean Transformers environment also loaded all 12 published fast exports directly, using reviewed Hub code and no local RAI installation. Each passed 134 prompts. A separate [local Transformers source integration](../../docs/native-fast.md#test-the-transformers-source-patch) loaded all 12 variants without a RAI installation or Hub code and checked IDs and offsets on 131 prompts each. Stock Transformers still needs the installed adapter or a trusted export.

Both [live GPU servers](../../docs/serving.md#what-we-verified) also passed the scripted OpenAI client checks for text, streamed output, chat, reasoning and tool calls. The repeated 269-token chat reused 256 tokens on vLLM and 268 on SGLang. The server test uses the ID gateway. The tokenizer loader tests above exercise the engines directly.

## Why keep two stages?

The first stage respects word boundaries. The second can combine selected phrases across those boundaries. A single BPE merge list with a single splitting rule changed IDs even when the decoded text was identical. Here are all four [compiler experiments](../../benchmarks/native_compile.py). Counts are documents whose sequence differed out of 3,126. The range covers the 12 fitted vocabularies.

| Single-stage candidate | 96k SuperBPE B | Range across fits | 96k SuperBPE B token count |
|---|---:|---:|---:|
| Keep the first-stage splits | 3,120 | 3,111–3,125 | 2,575,157 |
| Combine merges and drop the splits | 1,622 | 1,012–1,622 | 2,233,892 |
| Keep numeric boundaries only | 1,015 | 1,011–1,015 | 2,233,442 |
| Also guard punctuation and whitespace | 1,397 | 1,388–1,431 | 2,253,541 |
| **Two-stage adapter** | **0** | **0** | **2,241,911** |

Every candidate decoded the corpus correctly. Even the closest changed a third of the 96k SuperBPE B fit's documents. The [raw counts](compilation.json) include 139 additional probes per candidate and fit. None of these candidates ships as a `tokenizer.json`. Use `save_pretrained()` to preserve both stages.

## What does the fast interface cost?

These are median MB/s of original UTF-8 input for the 96k SuperBPE B, with one warm-up and five shuffled repeats. The [measurement code](../../benchmarks/fast_adapter.py) uses 90 complete documents (309,695 bytes, 58,560 tokens) and checks the outputs on every repeat. [Raw timings for all variants](fast-speed.json) include host and library versions.

| Operation | MB/s ↑ | Median per batch ↓ |
|---|---:|---:|
| Original fast callback with offsets | 0.262 | 1,181.4 ms |
| v1.1.0 offsets, lookups on demand | **1.886** | **164.2 ms** |
| v1.1.0 offsets, all native alignments built | 1.050 | 295.1 ms |
| Python adapter with offsets | 2.097 | 147.7 ms |
| v1.1.0 regular batch, IDs only | 2.723 | 113.7 ms |
| v1.1.0 `encode_batch_fast` | 2.801 | 110.6 ms |
| Python adapter, IDs only | 3.467 | 89.3 ms |
| v1.1.0 batch decode | 8.882 | 34.9 ms |
| Python adapter batch decode | 9.462 | 32.7 ms |

The previous callback took about 8.4× as long as the Python adapter in the [original experiment](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/6f4f582a2fa6fc5ad24cdf24f7f6e80abacf0f49/reports/native-fast/fast-speed.json). We reran both paths alongside the new implementation. The comparisons above use only this new run. Returning offsets now takes about 11% longer than the Python adapter on the 96k SuperBPE B fit. Across the 12 fits, returning offsets sped up by 6.87–9.14× relative to the original callback.

The deferred measurement ends when the IDs, offsets and masks are available. The next row includes constructing all 90 native `Encoding` objects. The benchmark checks the complete serialized alignment states outside the timer on every repeat. The Python adapter returns plain lists and does not provide native word lookups. The ID-only rows omit attention masks. All methods use the portable engine on Windows, Python 3.12.8, Transformers 5.27.1, Tokenizers 0.23.3 and six Rayon threads. Other jobs shared the machine, so small timing differences are inconclusive.

## Wider regression checks

- The [public](../comparison.md), [linguistic](../linguistic/README.md) and supplemental evaluations reproduced their saved measurements. The [parallel suites](../parallel/README.md) also matched across 65 tokenizers, including FLORES, WMT, spacing and the variant sweep.
- The [56-tokenizer throughput test](throughput.json) used the same 90 documents as the adapter comparison. With Cython, SuperBPE B encoded 5.18 MB/s and decoded 43.65 MB/s. The released RAI BPE encoded 5.86 MB/s and decoded 18.08 MB/s. These are standalone CPU measurements. The [earlier leaderboard](../comparison.md#cpu-throughput) retains its original timings.
- We repeated the [16 CPU runs](cpu.json), [runtime comparisons](runtime.json) and [12 streaming runs](streaming.json). With Cython, extending 512 prompts by 80 characters each took 31.8 ms for SuperBPE B versus 246.2 ms for full re-encoding, a **7.74× speedup**. Each cached prefix was 4,096 characters long. All updated IDs matched full re-encoding.
- All nine [RTX 3090 trials](cuda.json) completed across 150M, 500M and 1B model shapes. [Projections](projection.json) use [these inputs](projection-inputs.json). These are model compute measurements and estimates.
- Retrained the 22 [language-model proxy configurations](../experiments.md) on seeds 42 and 73. The [44-run replay](proxy-replay.json) matched all [archived](../experiment/proxy.json) input hashes, token counts and padded positions. **40 of 44** checkpoint hashes matched on the first pass. All four differing runs matched on retry. The largest first-pass change in the two-seed mean was 0.002426 bits per byte for SuperBPE A with 65% Romanian and digit and hyphen splitting. We kept the first pass and retries separate. These runs exercise the existing training path and do not establish an effect of the adapter on model quality.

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

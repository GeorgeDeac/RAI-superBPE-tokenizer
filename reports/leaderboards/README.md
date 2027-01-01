# Cross-tokenizer comparisons

Which tokenizer saves the most space, and which one changes least when the input changes? The answer depends on the text and the unit of measurement. Each comparison uses the same content for every tokenizer in its panel. The [original RAI studies](../../README.md#benchmark-plots) isolate changes within one model family.

| Study | Tokenizers | Common inputs | What to compare |
|---|---:|---|---|
| [Romanian rewrites](rewrites.md) | 68 | 450 synthetic pairs, then 405 without legacy spelling | [Absolute and relative sensitivity](rewrites.svg) · [Compression frontier](rewrites-frontier.svg) |
| [Controlled edits](noise.md) | 29 | 288 passages, five edits at five doses | [Growth curves](noise-curves.svg) · [Degradation](noise.svg) · [Partial UTF-8 tokens](noise-fallback.svg) |
| [RAI108](rai108.md) | 68 | 108 prompts with and without diacritics | [Length and movement](rai108.svg) |
| [Mixed domains](domains.md) | 29 | 2,250 documents in Romanian, English, code and math | [Compression and fallback](domains.svg) |
| [FLORES-200](domains.md#flores-200-across-204-language-and-script-subsets) | 16 | 409,836 sentences across 204 language and script subsets | [Script breakdown](domains-languages.svg) |
| [Prompt length and reuse](context.md) | 29 | 72 documents at four lengths, 2,500 appends and 450 rewrites | [Length](context.svg) · [Prefix reuse](context-cache.svg) |
| [Technical vocabulary](technical.md) | 68 | 40 Romanian sentences in three groups | [Token counts](technical.svg) |
| [Three-digit strings](numbers.md) | 68 | Each string from `000` through `999` | [Single-token coverage](numbers.svg) |
| [CPU speed](throughput.md) | 59 | 90 documents from three Romanian sources | [Encoding and decoding](throughput.svg) |

## Reading the comparisons

- **SuperBPE B Unicode + regional** is the v1.4.0 default. Every study includes the previous **SuperBPE B Unicode** for comparison. The regional rules saved 20 IDs on the rewrite pairs and 37,588 IDs on the edited passages. Both tokenizers produced identical ID sequences for every RAI108 prompt, technical sentence and three-digit string in these probes.
- The short probes cover the [full parallel roster](../parallel/README.md). Their pinned inputs and counts reproduce the overlapping results from [Romanian pairs](../romanian-pairs/README.md), [RAI108](../rai108.json), the [public benchmark](../public.json) and the [technical pilot](../../docs/domain.md).
- Controlled edits, mixed domains and prompt reuse use the [same 29 tokenizers](../../benchmarks/compare_common.py), including all 15 SuperBPE configurations, three BPE tokenizers and eleven references. The 204-subset extension uses the five [coverage candidates](../coverage/domains.md) and those eleven references. All 59 CPU timings come from a single session with six Rayon workers and concurrent system load.
- The compact figures show selected rows. Rankings use the full panel for each task. Raw lengths can reward information loss. Each report identifies changed text, unknown tokens or incomplete UTF-8 where relevant.
- Model-specific measurements stay with the [trained models](../../README.md#compression-and-model-quality). Counting IDs cannot measure answer quality, generation latency or speedups from a particular cache.

## Reproduce

Install the repository with `python -m pip install -e ".[analysis]"`. Verify the tables and figures offline from the bundled evidence.

```sh
python -m benchmarks.compare_features --check
python -m benchmarks.compare_noise --check
python -m benchmarks.compare_domains --check
python -m benchmarks.compare_context --check
```

To re-encode, install the `parallel` extra and supply the [external files](../../src/rai_superbpe/external.json) under `external/<id>/tokenizer.json` and [parallel reference files](../../data/parallel.json) under `out/parallel-inputs`. See the [parallel replay](../parallel/README.md) for input preparation. The domain run needs the four [locked historical files](../experiment/input_hashes.json). The other commands use public inputs. The full runs can use scratch output directories.

```sh
python -m benchmarks.compare_features --measure --check
python -m benchmarks.compare_noise --output out/leaderboards/noise
python -m benchmarks.compare_domains --extra-domains /path/to/eval --check
python -m benchmarks.compare_context --out out/leaderboards/context
python -m benchmarks.throughput --external-dir external --output out/throughput.json
```

The first command compares every measured count and ordered ID digest with the saved evidence. The timing command checks token counts and writes new timings separately. Speeds vary with machine and load.

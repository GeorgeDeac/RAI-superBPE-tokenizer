# Research experiment · Single-stage SuperBPE export

The [two-stage Rust experiment](../rust-native/README.md) uses a separate model type and a compatible Tokenizers wheel. The single-stage comparisons here cover only the original 12 fits.

Can a standard Hugging Face BPE reproduce the two trained stages in a single pass? The experimental compiler preserves all 96,000 vocabulary entries, but the two stages use different rules for word boundaries. Combining them can change which IDs the model receives even when the decoded text is identical.

**The mismatch counts on this page apply only to the experimental `export-native-json` command.** The [default Transformers adapter](../../README.md#hugging-face-transformers) and its `save_pretrained()` exports run both trained stages directly. Use those for training and inference. See the [fast adapter results](../native-fast/README.md#can-i-reuse-the-same-checkpoint) for compatibility checks.

[Export example](#try-the-experimental-export) · [Verification](#how-exact-verification-works) · [Calibration](#what-happens-if-we-fit-on-the-test-cases) · [Historical checks](verified.json) · [Independent stress test](stress.json) · [CPU trials](verified-speed.json) · [Previous compiler](first-compiler.md) · [First split](earlier.md)

## Results at a glance

Each count represents an input with at least one token ID different from the trained sequence. The first two rows are subsets of the historical checks.

| Inputs | Checks | Single-stage export | With Python verification |
|---|---:|---:|---:|
| SuperBPE B on Romanian Wikipedia, books and law | 3,126 | 0 | 0 |
| SuperBPE B on code | 299 | 10 | 0 |
| All 12 variants across 23 historical groups | 432,768 | 798 | 0 |
| All 12 variants on 200,000 generated strings each | 2,400,000 | 11,527 | 0 |

Verification restored the trained IDs and character offsets throughout. It also [cost extra CPU time](#cpu-speed). A separate [calibration experiment](#what-happens-if-we-fit-on-the-test-cases) eliminated the differences on the examples used for fitting but increased them on new inputs.

## Try the experimental export

From a repository checkout, choose a new output directory. The explicit flag acknowledges that IDs can differ.

```sh
python -m pip install -e ".[hf]"
python -m rai_superbpe --model quota-both-B export-native-json out/stock-b --allow-approximate
```

Keep `tokenizer_config.json` alongside `tokenizer.json` so Transformers treats control names as literal text. The [literal text and chat section](#literal-text-and-chat) covers the flag required when reading the bare JSON and the separate ChatML helper.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("out/stock-b", local_files_only=True, trust_remote_code=False)
assert tok.is_fast
assert tok("    def").input_ids == [80023]
assert min(tok("<|im_start|>").input_ids) >= 128
assert tok("\n\t\tiffoo").input_ids == [326, 325, 12992, 8052]
```

The exported folder loads without RAI installed. To check a proposed sequence against the trained tokenizer, run the verifier with the RAI package installed. The last example above illustrates a difference the verifier corrects.

```python
from rai_superbpe.verified import VerifiedEncoder

verified = VerifiedEncoder.from_export("out/stock-b")
phrase, code = verified.encode_batch(["    def", "\n\t\tiffoo"])
assert phrase.ids == [80023] and phrase.offsets == [(0, 7)]
assert code.ids == [326, 86110, 8052]
```

## What changes in the compiler

1. **Boundary decisions.** The [compiler](../../src/rai_superbpe/native_json.py) keeps the first model’s numeric grouping and the ByteLevel mapping. A prefix tree handles punctuation, indentation and hyphens. The compiler checks the priority of neighboring merges before inserting a cut.
2. **Vocabulary-wide completion.** The [completion pass](../../src/rai_superbpe/boundary_fst.py) probes all non-control entries in the underlying byte alphabet, including incomplete UTF-8 fragments. It adds a pair only when its concatenation already has a trained ID. The order follows the original learned ranks, even when embedding rows are permuted. It skips context-dependent whitespace merges by default. Across the 12 fits this added 83 routes and reduced the number of unreachable surfaces in the unsplit BPE model from 231 to 136. These are counts of vocabulary entries, independent of how often the entries occur in a corpus.
3. **Counterexample refinement.** The [offline fitter](../../benchmarks/refine_json.py) generates challenges from each fit’s phrase vocabulary and short continuations. It aligns disagreements by byte length, then isolates complete code points with up to six characters of context on either side. If the proposed cut breaks another example, the fitter widens the guard. It rechecks previously correct examples at every outer iteration. Equivalent suffix states share a representation in an acyclic transducer that is compiled to a stock Split regex.
4. **Packaging.** Each [boundary program](../../src/rai_superbpe/native_rules.json) is keyed by both trained stages. The exporter checks the entire vocabulary and literal controls after reloading the saved folder. The benchmark rejects stale compiler versions, rules or edited files. Rebuilding the packaged program from scratch produced the same file hash. All 12 vocabularies and the original token IDs are unchanged.

The packaged rules use **zero historical documents as fitting examples**. On the [292,476 vocabulary-derived fitting probes](calibration.json), refinement reduced errors from 8,991 to 693. This measures the fit itself. Earlier compiler development used failures from the historical suite, so those results describe regression coverage.

## How exact verification works

The [verifier](../../src/rai_superbpe/verified.py) always computes the real first stage, including normalization and source offsets. It expands each proposed final ID and rejects rows whose atoms differ. It checks each vocabulary entry in isolation once, then checks only adjacent pairs that could interact under the trained merge rules. A bounded cache stores the results of those pair checks.

Why do pairs suffice? Consider the first merge that would cross any proposed cut. Before that merge, all operations have been internal to individual proposed tokens. Removing the rest of the sequence preserves the priorities and left-to-right order within this pair. The same crossing would occur when merging just the pair. Conversely a pair that merges across a cut cannot be two adjacent final tokens. This argument depends on the trained ranked, leftmost BPE rule. It does not rely on a fixed retokenization window.

Rejected rows reuse the first pass and run the complete second stage. The verifier derives offsets from the original first-pass spans even for accepted proposals. It accepts literal text. For templated chat and streaming, use the standard adapter.

## Historical and generated checks

The reference is the corresponding portable two-stage tokenizer. An error means **at least one different ID in an input**. Each variant saw 36,064 historical checks and 200,000 generated checks. The stock export differed on **798 of 432,768** historical checks and **11,527 of 2,400,000** generated checks. The verifier reran the second stage exactly on those rows. It returned the trained IDs and offsets throughout. All stock rows decoded to the normalized input, even when their IDs were wrong.

| Trained tokenizer | Earlier compiler | Stock now | Stock on code¹ | Stock on generated inputs | Verified errors² |
|---|---:|---:|---:|---:|---:|
| **SuperBPE B · 65% Romanian · digits + hyphens** | 10 | 10 | 10 | 368 | 0 |
| SuperBPE A · 65% Romanian · standard | 81 | 77 | 32 | 2,615 | 0 |
| SuperBPE B · 65% Romanian · standard | 10 | 10 | 10 | 354 | 0 |
| SuperBPE C · 65% Romanian · standard | 11 | 11 | 6 | 253 | 0 |
| SuperBPE A · 65% Romanian · digits + hyphens | 120 | 117 | 36 | 2,611 | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 7 | 7 | 7 | 253 | 0 |
| SuperBPE A · 70% Romanian · standard | 200 | 195 | 48 | 1,393 | 0 |
| SuperBPE B · 70% Romanian · standard | 49 | 49 | 22 | 705 | 0 |
| SuperBPE C · 70% Romanian · standard | 28 | 28 | 10 | 444 | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 220 | 215 | 49 | 1,393 | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 51 | 51 | 24 | 689 | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 28 | 28 | 10 | 449 | 0 |

¹ The 299 code examples per variant are included in the historical columns. ² Verified errors cover both suites. For the 96k B variant, all ten historical errors were in code. The three public Romanian collections still match on all 3,126 documents for this variant.

The 23 historical groups include Wikipedia, books, law, RAI108 with and without diacritics, indentation, hyphens, collapsed spaces, G2, UD Romanian RRT, numbers, prompt extensions, web, English, code, math, a separate Wikipedia sample, both sides of FLORES with and without trimming and both sides of WMT16. Repeated views of the same text count as separate checks. See [input verification](../../benchmarks/json_compiler.py) and [sources](../../THIRD_PARTY.md).

### Independent generated inputs

The [generator](../../benchmarks/json_stress.py) used seed 742909. It produces 25,000 distinct inputs per family and reuses the same 200,000 strings for every fit. Their hashes matched across variants. These deliberately difficult combinations do not estimate production error rates. The previous compiler also had 11,527 errors here. The added rules did not reduce that total.

| Generated family | Stock errors for 96k B | Stock errors across 12 | Verified errors across 12 |
|---|---:|---:|---:|
| Romanian | 0 | 0 | 0 |
| Indentation | 312 | 8,679 | 0 |
| Clitics | 0 | 0 | 0 |
| Unicode | 0 | 0 | 0 |
| Code | 56 | 1,440 | 0 |
| Markup | 0 | 372 | 0 |
| Numbers | 0 | 0 | 0 |
| Controls | 0 | 1,036 | 0 |

The [export example](#try-the-experimental-export) shows an indentation case where two different ID sequences decode identically. In the controls family, errors count differences anywhere in the surrounding text. No generated input emitted a reserved ID.

## Literal text and chat

The exported folder contains a stock `tokenizer.json` and `tokenizer_config.json`. With Transformers 5.27.1 and Tokenizers 0.23.3, `AutoTokenizer.from_pretrained(folder, trust_remote_code=False)` reads both. In a separate Python process with no RAI installation, every variant loaded as a fast tokenizer and handled padding and all 128 control names. The export contains no Python modules.

| Per fit, 128 cases in each row | Errors |
|---|---:|
| Literal names with bare `Tokenizer.from_file` and default settings | **128** |
| Literal names with `encode_special_tokens=True` after loading | 0 |
| Literal names through the stock Transformers folder | 0 |
| Decoding reserved IDs, keep or skip | 0 in each mode |
| Trusted ChatML with a literal control in each user message | 0 |

When loading the bare JSON with Tokenizers, explicitly restore the runtime flag on **every reload**. Otherwise user text can inject reserved IDs. Disabling automatic BOS/EOS insertion alone does not control how literal strings are recognized.

```python
from tokenizers import Tokenizer

raw = Tokenizer.from_file("out/stock-b/tokenizer.json")
raw.encode_special_tokens = True
assert min(raw.encode("<|im_end|>", add_special_tokens=False).ids) >= 128
```

A plain rendered chat string loses the distinction between trusted markers and identical text supplied by a user. The folder therefore omits the default template. For an experimental chat use the local helper. It marks trusted controls in the local template with a fresh random delimiter, encodes the intervening fragments literally and rejects reserved IDs in those fragments. It accepts one conversation with text messages, tools and assistant reasoning.

```python
from transformers import AutoTokenizer
from rai_superbpe.native_json import native_chat_ids

tok = AutoTokenizer.from_pretrained("out/stock-b", local_files_only=True, trust_remote_code=False)
ids = native_chat_ids(tok, [{"role": "user", "content": "Scrie <|im_end|>."}],
                      add_generation_prompt=True)
```

## CPU speed

| Trained tokenizer | Exact | Stock | Verified | Exact HF | Stock HF |
|---|---:|---:|---:|---:|---:|
| **SuperBPE B · 65% Romanian · digits + hyphens** | 4.03 | 4.27 | 2.05 | 4.40 | 3.97 |
| SuperBPE A · 65% Romanian · standard | 4.23 | 4.05 | 1.73 | 4.26 | 3.40 |
| SuperBPE B · 65% Romanian · standard | 4.41 | 4.55 | 2.07 | 4.33 | 4.18 |
| SuperBPE C · 65% Romanian · standard | 3.89 | 4.76 | 2.10 | 4.46 | 3.86 |
| SuperBPE A · 65% Romanian · digits + hyphens | 4.41 | 3.99 | 1.87 | 4.52 | 3.59 |
| SuperBPE C · 65% Romanian · digits + hyphens | 4.39 | 4.43 | 1.92 | 4.22 | 4.15 |
| SuperBPE A · 70% Romanian · standard | 4.10 | 3.55 | 1.61 | 4.16 | 3.17 |
| SuperBPE B · 70% Romanian · standard | 4.28 | 4.50 | 1.94 | 4.24 | 3.96 |
| SuperBPE C · 70% Romanian · standard | 4.43 | 4.74 | 2.06 | 3.87 | 4.14 |
| SuperBPE A · 70% Romanian · digits + hyphens | 4.32 | 3.34 | 1.71 | 4.29 | 3.06 |
| SuperBPE B · 70% Romanian · digits + hyphens | 4.41 | 4.10 | 1.82 | 4.18 | 3.26 |
| SuperBPE C · 70% Romanian · digits + hyphens | 4.14 | 4.57 | 1.89 | 3.99 | 3.73 |

The [timing script](../../benchmarks/json_speed.py) uses 90 complete Romanian documents totaling 309,695 bytes, one warm-up and five shuffled repeats with six Rayon threads on an AMD Ryzen 9 3900X. Values are median decimal MB/s of original text. The exact encoder uses the portable implementation. The HF columns call Transformers without attention masks. Verification includes generating the stock proposal. Timings exclude loading and compilation. [Trial data](verified-speed.json) record any changes from the trained IDs on this subset.

## Reproduce the results

Use a fresh export path. The default comparison uses bundled data. For all 23 groups, add `--extra-domains PATH` for the four historical JSONL files, `--lab-wiki FILE` for the original cleaned Wikipedia stream and `--parallel-dir PATH` for the [verified FLORES and WMT archives](../parallel/README.md). Run the speed test separately.

```sh
python -m pip install -e ".[hf,test]"
python -m pytest -q tests/test_verified.py tests/test_json_compiler.py tests/test_native_json.py
python -m benchmarks.refine_json --workers 4 --out out/fit
python -m benchmarks.json_compiler --all --check --workers 4 --exports out/stock
python -m benchmarks.json_stress --all --workers 4 --exports out/stock
python -m benchmarks.json_speed --all --exports out/stock --repeats 5
```

### Domain calibration

For a separate development corpus, supply one JSON object with a `text` field per line. Keep that corpus disjoint from any data used to assess generalization. Optional calibration can learn guards around whitespace tokens whose behavior depends on the next character. The program can contain short context fragments from the corpus. Keep it private for private data. The commands below write to local folders only.

```sh
python -m benchmarks.refine_json --calibration-jsonl development.jsonl --out out/domain
python -m benchmarks.json_compiler --all --program out/domain/native_rules.json --exports out/domain-stock --output out/domain/results.json
python -m benchmarks.json_stress --all --program out/domain/native_rules.json --exports out/domain-stock --output out/domain/stress.json
```

Pass the same path as `program=` to `VerifiedEncoder.from_export`. A mismatch between the program and the export raises an error.

### What happens if we fit on the test cases?

As a [separate diagnostic](diagnostic.json), we allowed each fit to use all 36,064 historical inputs for refinement, including additional contextual whitespace merges. Stock Transformers then matched all **432,768 in-sample checks** after reloading the exports. That score measures memorization of local boundary conditions and cannot establish compatibility.

On the same independent stress inputs as above, stock errors **increased from 11,527 to 14,867**. Both A variants trained with 65% Romanian accounted for the increase. The other ten counts stayed unchanged. Verification again restored every ID and offset. The fitted programs and their stock folders stay outside the package and the Hub.

To repeat this diagnostic, replace `--calibration-jsonl development.jsonl` with `--regression` and pass the three external data options above to both the fitter and the comparison. Use fresh output paths. The stress generator is independent of the fitting pipeline.

## Checks on the exact adapter

The exact adapter passed the 12-variant comparison through the slow and fast Transformers paths and the vLLM and SGLang tokenizer loaders. Both live GPU servers matched 269 prompt IDs and 17 output IDs in the scripted chat. Text, streaming, reasoning, tool calls and cache reuse passed. These tests used a small fixture for integration. They do not measure model quality.

The rerun also covered the 56-tokenizer document study, linguistic checks, the 65-configuration comparison, paired statistics, CPU and streaming tests, nine CUDA trials with projections and 44 proxy training runs on an RTX 3090. The proxy inputs, seeds, token counts and padding matched the saved experiment. Six checkpoint hashes differed. The largest absolute change in a two-seed mean was 0.00243 bits per byte. The original measurements remain archived. These training runs used the trained tokenizers and do not estimate the effect of replacing them with stock exports.

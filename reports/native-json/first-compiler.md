# First compiler results (archived)

These measurements belong to [the first compiler](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/689695a2becac5612bc47e6e3171a4e265aa233a). Use that revision for the commands below. [Current results](README.md)

The default **SuperBPE B** export reproduced all **2,241,911 IDs** and their character offsets in 3,126 Romanian documents. It still changed **10 of 299 code samples**. Use the [two-stage adapter](../../docs/native-fast.md) for checkpoints. Use the compiler to study portability and test inputs from your own domain.

[Build a stock export](../../README.md#experimental-stock-transformers-export) · [Measurements](compiled.json) · [CPU timings](speed.json) · [Earlier experiment](earlier.md)

## What the compiler does

In the trained tokenizer, the first pass has its own word and number boundaries. The second pass can join selected neighboring pieces across those boundaries. A stock BPE has a single ordered list of merges and sees only the splits chosen before merging. Joining the lists can change the outcome even with an identical vocabulary.

The [compiler](../../src/rai_superbpe/native_json.py) takes the vocabulary, split pattern and merge ranks from the selected fit. It uses no evaluation documents as input. The rules were developed by analyzing previous failures, so these results measure regression coverage. They do not establish parity on unseen inputs.

1. **Compile boundaries.** Shared prefixes go into a trie. Branches with identical continuations share a character class. The compiler tests short continuations against the first-stage model and builds guards for indentation, hyphens, digits, punctuation and line endings. On the default fit this reduced the preliminary prototype's pattern from 770,537 to **145,810 characters**.
2. **Check competing merges.** An earlier merge on the right can take a token away from the pair to its left. The compiler looks ahead at bounded chains of competing pairs, including closing parentheses in list labels. Longer interactions and partial words can still defeat the approximation.
3. **Add alternate paths.** The compiler probes learned whitespace and punctuation strings. When two adjacent pieces concatenate to an existing second-stage phrase, it can append that pair without changing the original ranks or allocating IDs. It repeats until no new pair remains and fails if eight passes are insufficient. The default adds **346** rules. Four spaces followed by `def` now give the trained ID `80023`, where the [earlier split](earlier.md) gave `[457, 807]`. Of 600 targeted phrase probes, 15 still fail in isolation. Some trailing-space probes qualify only when followed by a digit.
4. **Save and reload.** The exporter validates the entire vocabulary, literal controls and both decode modes through stock Transformers before moving the folder into place. It declines to overwrite existing files. The benchmarks use learned IDs. The default also has focused tests for the aligned permutation.

## Across the 12 trained variants

Each cell counts inputs with at least one different ID, compared with the corresponding trained tokenizer. The two Romanian columns cover the same 3,126 documents. **New RO** counts cases where the earlier split was correct and the compiler now fails. **All** covers all 23 groups, including repeated views of the same text.

| Trained variant | Earlier RO | Compiled RO | New RO | Code | Math | All |
|---|---:|---:|---:|---:|---:|---:|
| **SuperBPE B · 65% Romanian · digits + hyphens** | 87 | 0 | 0 | 10 | 0 | 10 |
| SuperBPE A · 65% Romanian · standard | 98 | 23 | 8 | 33 | 16 | 81 |
| SuperBPE B · 65% Romanian · standard | 70 | 0 | 0 | 10 | 0 | 10 |
| SuperBPE C · 65% Romanian · standard | 68 | 3 | 0 | 6 | 0 | 11 |
| SuperBPE A · 65% Romanian · digits + hyphens | 113 | 25 | 10 | 36 | 17 | 120 |
| SuperBPE C · 65% Romanian · digits + hyphens | 82 | 0 | 0 | 7 | 0 | 7 |
| SuperBPE A · 70% Romanian · standard | 170 | 118 | 33 | 50 | 5 | 200 |
| SuperBPE B · 70% Romanian · standard | 98 | 22 | 11 | 22 | 1 | 49 |
| SuperBPE C · 70% Romanian · standard | 69 | 16 | 10 | 10 | 1 | 28 |
| SuperBPE A · 70% Romanian · digits + hyphens | 184 | 120 | 33 | 51 | 7 | 220 |
| SuperBPE B · 70% Romanian · digits + hyphens | 117 | 22 | 10 | 24 | 1 | 51 |
| SuperBPE C · 70% Romanian · digits + hyphens | 88 | 16 | 10 | 10 | 1 | 28 |

The public Romanian total fell from **1,244 to 365** mismatches in 37,512 comparisons. This includes **125 new failures**. Across all groups, 4,672 mismatches fell to **815 in 432,768 comparisons**, including 224 new failures. There were 815 inputs with changed offsets and zero normalized decoding failures. Three fits match every public Romanian document. Every fit has at least one code mismatch.

### Default SuperBPE B by domain

| Input | Samples | Earlier ID differences | Compiled ID differences | Compiled offset differences |
|---|---:|---:|---:|---:|
| Wikipedia | 2,759 | 34 | 0 | 0 |
| Books | 235 | 5 | 0 | 0 |
| Legal | 132 | 48 | 0 | 0 |
| RAI108 | 108 | 0 | 0 | 0 |
| RAI108 stripped | 108 | 0 | 0 | 0 |
| Indentation | 217 | 43 | 0 | 0 |
| Hyphens | 418 | 39 | 0 | 0 |
| Collapsed spaces | 1,056 | 22 | 0 | 0 |
| G2 linguistic probes | 223 | 0 | 0 | 0 |
| UD Romanian RRT | 9,524 | 3 | 0 | 0 |
| Numeric prompts | 1,000 | 0 | 0 | 0 |
| Append stability inputs | 5,000 | 28 | 0 | 0 |
| Romanian web | 1,526 | 26 | 0 | 0 |
| English | 230 | 7 | 0 | 0 |
| Code | 299 | 102 | 10 | 10 |
| Math | 195 | 46 | 0 | 0 |
| Lab Wikipedia | 1,000 | 12 | 0 | 0 |
| FLORES Romanian | 2,009 | 0 | 0 | 0 |
| FLORES English | 2,009 | 0 | 0 | 0 |
| FLORES Romanian, raw | 2,009 | 0 | 0 | 0 |
| FLORES English, raw | 2,009 | 0 | 0 | 0 |
| WMT16 Romanian | 1,999 | 0 | 0 | 0 |
| WMT16 English | 1,999 | 0 | 0 | 0 |

The default changed 10 sequences in 36,064 checks, down from 415. One of those 10 had matched before. In code, 12 spans differed across the 10 samples. For instance, an indented `println` can start with one trained token for four spaces and `print`, while the compiled tokenizer emits a three-space token and a separate token for the last space and `print`. Both versions recover the same text. They select different embedding rows.

The two FLORES views use the same pairs before and after trimming outer whitespace. WMT is a separate collection. The prompt tests include both the prefix and extended text, and the collapsed-space tests reuse public documents. These counts describe the checks performed, without implying statistical independence. See [evaluation data and licenses](../../THIRD_PARTY.md) and [input verification](../../benchmarks/json_compiler.py).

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

A plain rendered chat string loses the distinction between trusted markers and identical text supplied by a user. The folder therefore omits the default template. For an experimental chat use the helper from this branch. It marks trusted controls in the local template with a fresh random delimiter, encodes the intervening fragments literally and rejects reserved IDs in those fragments. It accepts one conversation with text messages, tools and assistant reasoning.

```python
from transformers import AutoTokenizer
from rai_superbpe.native_json import native_chat_ids

tok = AutoTokenizer.from_pretrained("out/stock-b", local_files_only=True, trust_remote_code=False)
ids = native_chat_ids(tok, [{"role": "user", "content": "Scrie <|im_end|>."}],
                      add_generation_prompt=True)
```

## CPU speed

| Trained variant | Exact | Earlier split | Compiled | Exact HF | Compiled HF |
|---|---:|---:|---:|---:|---:|
| **SuperBPE B · 65% Romanian · digits + hyphens** | 4.89 | 7.10 | 5.01 | 4.28 | 4.55 |
| SuperBPE A · 65% Romanian · standard | 4.78 | 7.14 | 5.44 | 4.55 | 4.75 |
| SuperBPE B · 65% Romanian · standard | 4.71 | 6.85 | 5.45 | 4.66 | 4.93 |
| SuperBPE C · 65% Romanian · standard | 4.83 | 7.14 | 5.86 | 4.59 | 4.66 |
| SuperBPE A · 65% Romanian · digits + hyphens | 4.11 | 6.52 | 5.18 | 4.47 | 4.05 |
| SuperBPE C · 65% Romanian · digits + hyphens | 4.80 | 7.06 | 4.98 | 4.53 | 4.49 |
| SuperBPE A · 70% Romanian · standard | 4.63 | 6.90 | 5.50 | 4.46 | 4.58 |
| SuperBPE B · 70% Romanian · standard | 4.59 | 6.78 | 5.62 | 4.59 | 4.55 |
| SuperBPE C · 70% Romanian · standard | 4.75 | 6.58 | 5.63 | 4.57 | 4.63 |
| SuperBPE A · 70% Romanian · digits + hyphens | 4.29 | 6.43 | 4.93 | 4.23 | 4.15 |
| SuperBPE B · 70% Romanian · digits + hyphens | 4.64 | 6.95 | 4.74 | 4.42 | 4.24 |
| SuperBPE C · 70% Romanian · digits + hyphens | 4.62 | 6.81 | 4.80 | 4.40 | 4.29 |

The [speed benchmark](../../benchmarks/json_speed.py) uses 90 complete Romanian documents totaling 309,695 UTF-8 bytes. Each method gets one warm-up and five shuffled repeats with six Rayon threads on an AMD Ryzen 9 3900X. Values are median decimal MB/s of original text. Timings exclude loading and compilation. Both exact columns use the portable two-stage implementation. The HF columns call each Transformers tokenizer on the batch with attention masks disabled. Each wrapper must agree with its own backend. The [raw report](speed.json) records any changes from the trained IDs on this subset.

## Reproduce the checks

Run from the root of this branch. Use a fresh export path after any compiler change. Without `--exports`, the comparison builds temporary folders and discards them. Existing folders under `--exports` are reused.

```sh
python -m pip install -e ".[hf,test]"
python -m pytest -q tests/test_json_compiler.py tests/test_native_json.py
python -m benchmarks.json_compiler --all --check --exports out/native-json/exports
python -m benchmarks.json_speed --all --exports out/native-json/exports --repeats 5
```

The first comparison covers the bundled public documents, RAI108, G2, UD, prompt and synthetic checks. For the extended replay add `--extra-domains PATH` for the four historical JSONL files, `--lab-wiki FILE` for the original cleaned Wikipedia stream and `--parallel-dir PATH` for the [verified FLORES and WMT archives](../parallel/README.md). These external files are checked against recorded hashes. Use `--workers 4` to compare several fits concurrently when memory permits. Run timing separately.

### Released pipeline regression checks

The [released adapter](../native-fast/README.md) passed the 12-fit public comparison through the slow and fast Transformers paths and the vLLM and SGLang tokenizer loaders. Both live GPU servers passed the scripted ID gateway tests for chat, text, streaming, reasoning, tool calls and cache reuse. These serving checks exercised the exact two-stage path.

The separate regression run also covered the 56-tokenizer document study, linguistic checks, the 65-configuration comparison, paired statistics, CPU and streaming tests, nine CUDA trials with projections and 44 proxy runs on an RTX 3090. The proxy inputs, seeds, token counts and padding matched the saved experiment. Five checkpoint hashes differed. The largest absolute change in a two-seed mean was 0.002051 bits per byte. These reruns provide no estimate of the effect of replacing a model's tokenizer with the approximate export.

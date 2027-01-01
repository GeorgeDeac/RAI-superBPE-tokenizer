# SuperBPE with the Transformers fast API

The v1.5.0 adapter keeps both trained stages. The default **SuperBPE B Unicode + regional** encodes `Și-a luat o carte de la bibliotecă în 2026.` in nine IDs. Four of the words combine into two phrases, ` o carte` and ` de la`. Each phrase has a single character span. The default requires 98,304 trained input and output rows.

On v1.5.0, the root and `variants/ro65-digits-hyphens-b-unicode-regional` hold the same tokenizer. For checkpoints trained with SuperBPE B Unicode (v1.3.0, 96,512 IDs), pass `subfolder="variants/ro65-digits-hyphens-b-unicode"`. For SuperBPE B (v1.2.0, 96,000 IDs), use `subfolder="variants/ro65-digits-hyphens-b"`.

[Compatibility results](../reports/native-fast/README.md) · [Adapter source](../src/rai_superbpe/tokenization_rai_fast.py) · [Trainer and chat](transformers.md)

The [optional repair pass](repair.md#runtime-details) can move a character from one token
to its neighbor. The fast adapter preserves the original character coordinates in both
immediate and deferred offset lookups. A standalone single-stage JSON cannot apply this pass.

Every loading method below retains both trained stages.

## Choose a loading method

| Environment | What to use | Executes downloaded Python? |
| --- | --- | --- |
| RAI installed with `.[hf]` | Import `rai_superbpe` and call `AutoTokenizer.from_pretrained(repo)` | No |
| Same installation, offline | `RAISuperBPETokenizerFast.from_rai()` | No |
| Stock Transformers, no RAI package | Load a reviewed `--fast` export with `trust_remote_code=True` | Yes |
| Stock Transformers, public Hub main, no RAI package | The published fast adapter with `trust_remote_code=True` | Yes |
| Local build with the [proposed integration](#test-the-transformers-source-patch) | `AutoTokenizer.from_pretrained(repo)` | No |

Install the [v1.5.0 package](../README.md#use-the-installed-fast-adapter) with Python 3.11 or newer. The test target is Transformers 5.27.1 and Tokenizers 0.23.3. The Hub has 15 SuperBPE variants. The [original compatibility study](../reports/native-fast/README.md) covers the first 12. The [coverage study](../reports/coverage/README.md) tested SuperBPE B Reuse and SuperBPE B Unicode separately.

```python
import rai_superbpe
from transformers import AutoTokenizer, PreTrainedTokenizerFast

repo = "XooR/RAI-superBPE-tokenizer"
revision = "v1.5.0"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
assert isinstance(tok, PreTrainedTokenizerFast) and tok.is_fast
assert tok.vocab_size == 98_304
assert tok(["🙂", "нд"]).input_ids == [[96516], [98303]]
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text, return_offsets_mapping=True)
assert row.input_ids == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
assert row.char_to_token(22) == 3
assert text[slice(*row.token_to_chars(3))] == " de la"
print(row.word_ids())
```

For another fit pass `subfolder` from the [catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json). The Hub provides the manifest, phrase rules and first-stage vocabulary. The `hf` extra uses a `wrapt` post-import hook to call `AutoTokenizer.register` after the AutoTokenizer module loads. Either import order works. Standalone tokenization does not import Transformers or PyTorch. To disable the hook, set `RAI_SUPERBPE_AUTO_REGISTER=0` before importing RAI. Use `rai_superbpe.register_transformers()` for explicit registration or if you installed Transformers separately without the extra. You can also use `RAISuperBPETokenizer.from_rai()` directly for the Python API.

## What alignment means

Ordinary strings and batches use the two trained stages directly. Calling `tok(texts)` computes IDs and the requested model inputs. Asking for offsets retains the first-stage alignment. Otherwise a later lookup reconstructs first-stage spans for that row. The first call to `word_ids(i)`, `token_to_chars(i, j)` or `batch[i]` constructs a native `Encoding` in bulk and caches it. Serializing the batch materializes every row so worker processes never receive the tokenizer itself.

The bulk conversion uses the in-memory Encoding state format tested on Tokenizers 0.23.2 and 0.23.3. It only constructs state from the current input and trained vocabulary. Other versions, sequence pairs and explicit overflow windows use the original Tokenizers callback. The callback also backs direct calls to `tok.backend_tokenizer`. The [tests](../tests/test_native_fast.py) compare the complete native states, including overflow rows, masks and offsets.

- A word ID describes a contiguous group of first-stage splits. When a token bridges two groups, they share a word ID. For annotations tied to external linguistic words, align the original character spans. Pass full strings so the encoder sees the whitespace.
- Multiple tokens can share a character span, including fragments of emoji. Decoding the complete sequence restores the normalized text. NFC and Romanian cedilla replacement still apply.
- Use `apply_chat_template` to distinguish trusted template controls from identical user text. The marked chat path retains its own offsets and assistant masks. Use the plain text path for native word and sequence lookup.
- `is_fast` identifies the Transformers interface. The bridge still calls Python. Reading every alignment costs additional CPU time. See the [measured timings](../reports/native-fast/README.md#what-does-the-fast-interface-cost). Use `tok.encode_batch_fast(texts)` for preprocessing when only IDs are needed. `tok.encode(text)` also skips alignment for plain unpadded input.

## Export and reload

```sh
rai-superbpe export-hf out/fast --fast
```

The Python equivalent is `tok.save_pretrained("out/fast")`. Use a new directory. Omit `--fast` to export the original Python interface. The CLI also packages attribution and a model card. When sharing with a user who has only Transformers, have them review the included Python files before enabling execution.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("out/fast", local_files_only=True, trust_remote_code=True)
assert tok.is_fast and tok(" de la").input_ids == [80002]
```

Use `save_pretrained()` to preserve both trained stages, templates and verification hashes. Keep the entire folder. Calling `backend_tokenizer.save()` alone cannot serialize the Python pre-tokenizer.

## Test the Transformers source patch

The [patch builder](../tools/prepare_upstream.py) copies the installed Transformers 5.27.1 source to a new directory, adds a tokenizer mapping and the implementation, then writes a unified patch. It leaves the installed library untouched. The patch is a local proposal. It has not been submitted to or released by Hugging Face.

In a clean environment without RAI installed, run the following from the checkout.

```sh
python -m pip install "transformers==5.27.1" "tokenizers==0.23.3" numpy jinja2
python -I tools/prepare_upstream.py out/upstream
python -I tools/check_upstream.py out/upstream --all --revision v1.5.0
```

The [check](../tools/check_upstream.py) imports the disposable copy and uses the public repo ID without importing RAI or trusting Hub code. It verifies the loaded class, exact IDs, offsets, control isolation, saving and offline reloading. The proposed integration still uses Python between the two native passes. For standalone JSON research, see the [single-stage experiment](../reports/native-json/README.md) and the [two-stage Rust branch](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/rust-native).

## Build and verify the Python distributions

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

Install the generated wheel with the `[hf]` extra in a new environment. The [Hub check](../tools/check_hub.py) downloads the pinned catalog and verifies each of the 15 variants against the bundled files, including all 128 control spellings. It also checks the named copy of the root tokenizer.

```sh
python -I tools/check_hub.py --revision v1.5.0
python -I tools/check_hub.py --revision v1.5.0 --offline
```

To prepare a runtime-only update, use `python tools/prepare_hub.py path/to/catalog.json out/hub-update`. It validates each trained file against the existing catalog and writes only the adapter modules and tokenizer configuration.

To stage a full release from a v1.1.0, v1.2.0, v1.3.0, v1.4.0 or v1.5.0 catalog, install `resvg-py==0.6.0` for the PNG figures. Then verify both loading paths in separate processes.

```sh
python tools/prepare_hub.py path/to/catalog.json out/hub-release --release
python tools/check_hub.py --folder out/hub-release --offline
RAI_SUPERBPE_AUTO_REGISTER=0 python tools/check_hub.py --folder out/hub-release --offline --remote-code
```

These commands check the packages locally. They do not publish to PyPI or change any Hub revision.

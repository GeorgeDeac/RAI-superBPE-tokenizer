# SuperBPE with the Transformers fast API

The experimental adapter keeps both trained stages. The public SuperBPE B checkpoint still encodes `Și-a luat o carte de la bibliotecă în 2026.` in nine IDs. Four of the words combine into two phrases, ` o carte` and ` de la`. Each phrase has a single character span. No embedding or model changes are needed for a model already trained on these exact IDs.

[Compatibility results](../reports/native-fast/README.md) · [Adapter source](../src/rai_superbpe/tokenization_rai_fast.py) · [Trainer and chat](transformers.md)

## Choose a loading method

| Environment | What to use | Executes downloaded Python? |
| --- | --- | --- |
| This branch installed with `.[hf]` | Import `rai_superbpe` and call `AutoTokenizer.from_pretrained(repo)` | No |
| Same installation, offline | `RAISuperBPETokenizerFast.from_rai()` | No |
| Stock Transformers, no RAI package | Load a reviewed `--fast` export with `trust_remote_code=True` | Yes |
| Stock Transformers, public Hub main, no RAI package | The published Python adapter with `trust_remote_code=True` | Yes |
| Local build with the [proposed integration](#test-the-transformers-source-patch) | `AutoTokenizer.from_pretrained(repo)` | No |

Install the [experimental branch](../README.md#use-the-installed-fast-adapter) with Python 3.11 or newer. The test target is Transformers 5.27.1 and Tokenizers 0.23.3. The public Hub files remain unchanged.

```python
import rai_superbpe
from transformers import AutoTokenizer, PreTrainedTokenizerFast

repo = "XooR/RAI-superBPE-tokenizer"
revision = "639799d0733a77541f09f07e14775409897bb7a5"
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
assert isinstance(tok, PreTrainedTokenizerFast) and tok.is_fast
text = "Și-a luat o carte de la bibliotecă în 2026."
row = tok(text, return_offsets_mapping=True)
assert row.input_ids == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
assert row.char_to_token(22) == 3
assert text[slice(*row.token_to_chars(3))] == " de la"
print(row.word_ids())
```

For another fit pass `subfolder` from the [catalog](https://huggingface.co/XooR/RAI-superBPE-tokenizer/blob/main/catalog.json). The Hub provides the manifest, phrase rules and first-stage vocabulary. The installed package registers both class names through `AutoTokenizer.register`. To keep the core Python import lightweight when Transformers is installed, set `RAI_SUPERBPE_AUTO_REGISTER=0` before importing RAI. Call `rai_superbpe.register_transformers()` later to opt in. You can also use `RAISuperBPETokenizer.from_rai()` directly for the Python API.

## What alignment means

The backend is a `tokenizers.Tokenizer`. Its custom pre-tokenizer passes normalized text through the original byte-level BPE, applies the ranked second-stage rules, and emits the resulting IDs with exact byte spans. Tokenizers maps the spans back to the original input and supplies native `Encoding` objects. These support `tokens()`, `word_ids()`, `sequence_ids()`, token and character lookup, pairs, padding, truncation and overflow windows.

- A word ID describes a contiguous group of first-stage splits. When a token bridges two groups, they share a word ID. For annotations tied to external linguistic words, align the original character spans. Pass full strings so the encoder sees the whitespace.
- Multiple tokens can share a character span, including fragments of emoji. Decoding the complete sequence restores the normalized text. NFC and Romanian cedilla replacement still apply.
- Use `apply_chat_template` to distinguish trusted template controls from identical user text. The marked chat path retains its own offsets and assistant masks. Use the plain text path for native word and sequence lookup.
- `is_fast` identifies the Transformers interface. The bridge still calls Python. Rich alignment costs CPU time. Use `tok.encode_batch_fast(texts)` for preprocessing when only IDs are needed. `tok.encode(text)` also skips alignment for plain unpadded input.

## Export and reload

```sh
rai-superbpe export-hf out/fast --fast
```

The Python equivalent is `tok.save_pretrained("out/fast")`. Use a new directory. The CLI also packages attribution and a model card. When sharing with a user who has only Transformers, have them review the included Python files before enabling execution.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("out/fast", local_files_only=True, trust_remote_code=True)
assert tok.is_fast and tok(" de la").input_ids == [80002]
```

The trained bundle is the serialization format. A Python custom pre-tokenizer cannot be serialized by `backend_tokenizer.save()`. Save through `save_pretrained()` to preserve both stages, templates and verification hashes. The [single-file study](../benchmarks/native_compile.py) tests four alternative BPE configurations in memory. All four changed token IDs. Even perfect decoding can hide an incompatible input sequence.

## Test the Transformers source patch

The [patch builder](../tools/prepare_upstream.py) copies the installed Transformers 5.27.1 source to a new directory, adds a tokenizer mapping and the implementation, then writes a unified patch. It leaves the installed library untouched. The patch is a local proposal. It has not been submitted to or released by Hugging Face.

In a clean environment without RAI installed, run the following from the checkout.

```sh
python -m pip install "transformers==5.27.1" "tokenizers==0.23.3" numpy jinja2
python -I tools/prepare_upstream.py out/upstream
python -I tools/check_upstream.py out/upstream --all --revision 639799d0733a77541f09f07e14775409897bb7a5
```

The [check](../tools/check_upstream.py) imports the disposable copy and uses the public repo ID without importing RAI or trusting Hub code. It verifies the loaded class, exact IDs, offsets, control isolation, saving and offline reloading. The proposed integration still uses Python between the two native passes. A fully self-contained stock `tokenizer.json` remains an open problem.

## Build and verify the Python distributions

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

Install the generated wheel with the `[hf]` extra in a new environment. The [Hub check](../tools/check_hub.py) downloads the pinned catalog and verifies every fit against the bundled files, including all 128 control spellings.

```sh
python -I tools/check_hub.py
python -I tools/check_hub.py --offline
```

These commands check the packages locally. They do not publish to PyPI or change any Hub revision.

# Two-stage SuperBPE in Hugging Face Tokenizers

The `experimental/rust-native` branch adds a Rust model and a Python binding to Hugging Face Tokenizers. **After installing this build of Tokenizers, an application can load the exported JSON without the RAI package, Python callbacks or remote code.** The model runs both learned stages on every input. It uses no calibration rules or fallback encoder.

The [results](../reports/rust-native/README.md) cover all 12 trained variants. Each variant has two supported ID layouts. Choose the one used for model training. Switching layouts changes embedding rows.

## Choose a loader

| What you have | What to use |
|---|---|
| An existing public RAI Hub checkpoint | [The production adapter](native-fast.md) |
| The experimental export and a compatible build | `AutoTokenizer.from_pretrained(directory, trust_remote_code=False)` |
| Only the experimental `tokenizer.json` and a compatible build | `tokenizers.Tokenizer.from_file(path)` |
| A stock installation that you cannot change | Keep the production adapter for exact IDs. The [single-stage export](../reports/native-json/README.md) is approximate. |

The public Hub snapshots still contain the production checkpoints. This branch does not change their loading behavior. The official Tokenizers 0.23.3 wheel rejects the new model type. The Rust patch must be accepted and released upstream before a standard installation can read this format.

## Build a wheel

For a recent successful run of the [branch workflow](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/actions?query=branch%3Aexperimental%2Frust-native), the `experimental-superbpe-linux-x86_64` artifact contains the tested Linux wheel, the default B export and a complete source patch. The download requires GitHub sign-in and expires after 14 days. On a compatible Linux host, install Transformers 5.27.1 and NumPy, then install the extracted wheel with `python -m pip install --no-deps --force-reinstall path/to/the.whl`. Pass the extracted directory containing `tokenizer_config.json` to AutoTokenizer. For other platforms or variants follow the build instructions below.

Use a fresh virtual environment. The build needs Python 3.11 or newer, Git, a stable Rust toolchain, a C/C++ toolchain and internet access to obtain the pinned sources and dependencies. For Windows, run from a Visual Studio developer shell with MSVC and the Windows SDK installed.

```sh
git switch experimental/rust-native
python -m venv .venv-rust
# Linux or macOS
. .venv-rust/bin/activate
# In PowerShell use .\.venv-rust\Scripts\Activate.ps1 instead
python -m pip install "maturin==1.17.3" "transformers==5.27.1" ".[hf,test]"
python tools/prepare_rust.py out/tokenizers
cargo test --manifest-path out/tokenizers/tokenizers/Cargo.toml --lib --features parity-aware-bpe
maturin build --release --locked --manifest-path out/tokenizers/bindings/python/Cargo.toml --out out/wheels
python -c "import pathlib,subprocess,sys; w, = pathlib.Path('out/wheels').glob('tokenizers-*superbpe*.whl'); subprocess.check_call([sys.executable,'-m','pip','install','--force-reinstall','--no-deps',str(w)])"
python -c "import tokenizers; print(tokenizers.__version__, tokenizers.models.SuperBPE)"
python -m pytest -q tests/test_rust_native.py native/hf/test_superbpe.py
```

The [preparation script](../tools/prepare_rust.py) checks out [Tokenizers v0.23.3](https://github.com/huggingface/tokenizers/tree/301277072263fb3830eb66eec7e47adadf76f1dc) at the pinned revision, checks and applies the integration changes and writes a combined patch. Use `--source /path/to/tokenizers` for a local clone with the same tag. The destination must be new. The local distribution is labeled `tokenizers 0.23.3+superbpe.1` so it can be distinguished from upstream. Use a matching platform wheel on every inference or training host.

## Export and load

```sh
python -m rai_superbpe export-rust out/romanian
python -m rai_superbpe list
# Optional example with the saved embedding permutation
python -m rai_superbpe --model quota-both-B --aligned export-rust out/romanian-aligned
```

Exporting checks the stored model hashes, vocabulary, literal controls and reload behavior. The exporter refuses to overwrite an existing folder. It produces these files.

| File | Purpose |
|---|---|
| `tokenizer.json` | All model data, normalization, splits, both stages, decoder and control policy |
| `tokenizer_config.json` | Transformers metadata, control roles and left padding |
| `rust_native.json` | Source model, ID layout, Tokenizers version and file hashes |
| `README.md`, `LICENSE`, `NOTICE` | Distribution and attribution |

For the following example a second environment only needs Transformers, NumPy and the compatible Tokenizers wheel. No RAI import, class registration or model-specific Python code is required. Keep both JSON files together for Transformers.

```python
from tokenizers import Tokenizer
from transformers import AutoTokenizer

text = "Și-a luat o carte de la bibliotecă în 2026."
tok = AutoTokenizer.from_pretrained("out/romanian", trust_remote_code=False)
assert tok.is_fast
assert tok.encode(text) == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
assert tok(text, return_offsets_mapping=True).offset_mapping[3] == (17, 23)
batch = tok([text, " de la"], padding=True, truncation=True, max_length=8, return_tensors="np")
assert batch.input_ids.shape == (2, 8)
raw = Tokenizer.from_file("out/romanian/tokenizer.json")
assert raw.encode(text).ids == tok.encode(text)
assert raw.encode(" de la").ids == [80002]
assert raw.decode(raw.encode(text).ids) == text
```

Use `python -I tools/check_rust.py out/romanian` to test the default export independently. It checks all 128 control spellings and verifies that no RAI or remote modules were imported. Loading from a Hub ID will require a repository revision containing these exported files. Passing a local directory is sufficient today.

## What runs inside the model

1. Tokenizers applies the saved Unicode normalizer and split expression, then the original byte-level BPE. A word boundary can still stop a first-stage merge.
2. The [Rust implementation](../native/hf/superbpe.rs) takes the ordered first-stage IDs for one sequence. A priority queue chooses the lowest rank among adjacent pairs, breaking ties by leftmost position. Neighbor links invalidate obsolete candidates and avoid rescanning the sequence after each merge.
3. Each merge retains the start and end of the contributing spans. Final word groups follow the existing fast adapter. A phrase can cover several words. A pre-split list passed with `is_split_into_words=True` deliberately keeps the supplied boundaries. Pair members stay separate.
4. The model translates IDs through the optional embedding permutation only after merging. Truncation, overflow, templates and padding see the compressed sequence. The byte-level decoder joins the final surfaces, including incomplete UTF-8 fragments. No additional model output head is needed.

The model object holds `base` (the trained BPE), `pairs` in learned order, optional `id_map`, `reserved` and `literal_special_tokens`. The output ID of pair number `i` before permutation is `base_vocab_size + i`, counting from zero. Validation rejects forward references, repeated pairs or surfaces, invalid permutations and excessive expansion. The main entry point is the full Tokenizer. Calling `model.tokenize` directly bypasses normalization and pre-tokenization, just as it does for other Tokenizers models.

### Chat and streaming

Ordinary text containing `<|im_end|>` or another control spelling is encoded literally, including after a bare JSON reload. Decoding can still skip real control IDs. Keep this default for untrusted text. Setting `split_special_tokens=False` or `encode_special_tokens=False` enables special-token recognition and changes this contract.

A plain rendered chat string cannot distinguish a trusted delimiter from an identical string supplied by a user. The export therefore omits an implicit chat template. For RAI ChatML with reasoning or tools, use [`native_chat_ids`](../src/rai_superbpe/native_json.py) from the local package, or insert trusted delimiters as integer IDs in the application. The Rust export supports Tokenizers' incremental `DecodeStream`. The RAI append/rollback prompt stream, cache helpers and serving gateway remain available through the existing adapter.

### Scope and contribution

The implementation loads learned checkpoints. Continue using the [RAI trainers](training.md) to fit new tokenizers. The public Python CLI exports the 12 bundled variants. For a separate local fit, call `rust_tokenizer(load_path(path))` from `rai_superbpe.rust_native` and `rai_superbpe` respectively.

[Integration changes](../native/hf/integration.patch) add a model hook after pre-tokenization, a default control policy, model dispatch, support for an owned nested BPE type tag, Python bindings and Node wrapper forwarding. The existing model implementations retain the single-stage behavior. Rust and Python are the tested interfaces. Node, WASM and independent GGUF tokenizers require separate validation.

```sh
git -C out/tokenizers apply --reverse --check superbpe.patch
git -C out/tokenizers diff --check
```

For upstream review, apply `out/tokenizers/superbpe.patch` to a clean checkout of the pinned revision. It includes the Rust source and independent Python binding tests. The local distribution version change is excluded. No upstream release or acceptance is implied.

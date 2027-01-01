# Two-stage SuperBPE in Hugging Face Tokenizers

The `experimental/rust-native` branch adds a Rust model and a Python binding to Hugging Face Tokenizers. **After installing this build of Tokenizers, an application can load the exported JSON without the RAI package, Python callbacks or remote code.** The model runs both learned stages on every input. It uses no calibration rules or fallback encoder.

The [results](../reports/rust-native/README.md) cover all 12 original fits and both B coverage profiles. Every configuration supports learned and aligned ID order. Match the tokenizer, vocabulary size and layout used for training. A change of profile can invalidate tokenized data and prompt caches even when the vocabulary size stays the same.

| Selection | Entries | Behavior on `" Č"` in learned order |
|---|---:|---|
| B Unicode, the v1.3.0 default | 96,512 | `[96106]` |
| B Reuse, `--model quota-both-B-reuse` | 96,000 | `[29120, 362]` |
| Previous B, `--model quota-both-B` | 96,000 | `[29120, 362]` |

B Reuse changes the two fragments of `" ■"` into the space and square tokens `[348, 50753]` with character spans `[(0, 1), (1, 2)]`. B Unicode adds 512 rows to the 96k B vocabulary. A model using B Unicode needs **96,512 trained input and output rows**, even if many prompts only use the first 96,000 IDs.

## Choose a loader

| What you have | What to use |
|---|---|
| An existing public RAI Hub checkpoint | [The production adapter](native-fast.md) |
| The experimental export and a compatible build | `AutoTokenizer.from_pretrained(directory, trust_remote_code=False)` |
| Only the experimental `tokenizer.json` and a compatible build | `tokenizers.Tokenizer.from_file(path)` |
| A stock installation that you cannot change | Keep the production adapter for exact IDs. The [single-stage export](../reports/native-json/README.md) is approximate. |

The public Hub snapshots still contain the production checkpoints. This branch does not change their loading behavior. The official Tokenizers 0.23.3 wheel rejects the new model type. The Rust patch must be accepted and released upstream before a standard installation can read this format.

## Build a wheel

On successful runs of the [branch workflow](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/actions?query=branch%3Aexperimental%2Frust-native), the `experimental-superbpe-linux-x86_64` artifact contains a Linux wheel, the default B Unicode export and a complete source patch. Check the revision and wheel version before using an older artifact. The download requires GitHub sign-in and expires after 14 days. On a compatible Linux host, install Transformers 5.27.1 and NumPy, then install the extracted wheel with `python -m pip install --no-deps --force-reinstall path/to/the.whl`. Pass the extracted directory containing `tokenizer_config.json` to AutoTokenizer. For other platforms or variants follow the build instructions below.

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

The [preparation script](../tools/prepare_rust.py) checks out [Tokenizers v0.23.3](https://github.com/huggingface/tokenizers/tree/301277072263fb3830eb66eec7e47adadf76f1dc) at the pinned revision, checks and applies the integration changes and writes a combined patch. Use `--source /path/to/tokenizers` for a local clone with the same tag. The destination must be new. The local distribution is labeled `tokenizers 0.23.3+superbpe.2` so it can be distinguished from upstream. Use a matching platform wheel on every inference or training host.

## Export and load

```sh
python -m rai_superbpe export-rust out/romanian
python -m rai_superbpe --normalization literal export-rust out/literal
python -m rai_superbpe list
# Optional example with the saved embedding permutation
python -m rai_superbpe --aligned export-rust out/romanian-aligned
python -m rai_superbpe --model quota-both-B-reuse export-rust out/reuse
python -m rai_superbpe --model quota-both-B export-rust out/b96
```

The default `--normalization romanian` applies NFC and maps Romanian cedillas to comma-below letters. Choose `--normalization literal` to preserve the original UTF-8 bytes, including decomposed accents. The exporter stores that choice in the tokenizer itself. Both modes treat control spellings in ordinary text as text. Use the same normalization as your training data when comparing IDs or reusing a cache.

Exporting checks the stored model hashes, vocabulary, literal controls and reload behavior. The exporter refuses to overwrite an existing folder. It produces these files.

| File | Purpose |
|---|---|
| `tokenizer.json` | All model data, normalization, splits, both stages, decoder and control policy |
| `tokenizer_config.json` | Transformers metadata, control roles and left padding |
| `rust_native.json` | Source model, manifest digest, profile, vocabulary size, ID layout, normalization, Tokenizers version and file hashes |
| `README.md`, `LICENSE`, `NOTICE` | Distribution and attribution |

For the following example a second environment only needs Transformers, NumPy and the compatible Tokenizers wheel. No RAI import, class registration or model-specific Python code is required. Keep both JSON files together for Transformers.

```python
from tokenizers import Tokenizer
from transformers import AutoTokenizer

text = "Și-a luat o carte de la bibliotecă în 2026."
tok = AutoTokenizer.from_pretrained("out/romanian", trust_remote_code=False)
assert tok.is_fast and len(tok) == 96_512
assert tok.encode(" Č") == [96106]
assert tok.encode(text) == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
assert tok(text, return_offsets_mapping=True).offset_mapping[3] == (17, 23)
batch = tok([text, " de la"], padding=True, truncation=True, max_length=8, return_tensors="np")
assert batch.input_ids.shape == (2, 8)
raw = Tokenizer.from_file("out/romanian/tokenizer.json")
assert raw.encode(text).ids == tok.encode(text)
assert raw.encode(" de la").ids == [80002]
assert raw.decode(raw.encode(text).ids) == text

probe = "Şi a\u0306 <|im_end|>"
literal = Tokenizer.from_file("out/literal/tokenizer.json")
assert raw.decode(raw.encode(probe).ids) == "Și ă <|im_end|>"
assert literal.decode(literal.encode(probe).ids) == probe
assert all(i >= 128 for i in literal.encode(probe).ids)
```

Use `python -I tools/check_rust.py out/romanian` to test the default export independently. It checks all 128 control spellings and verifies that no RAI or remote modules were imported. Loading from a Hub ID will require a repository revision containing these exported files. Passing a local directory is sufficient today.

## What runs inside the model

1. Tokenizers applies the saved Unicode normalizer in Romanian mode and skips normalization in literal mode. Both modes use the same split expression and original byte-level BPE. A word boundary can still stop a first-stage merge.
2. The [Rust implementation](../native/hf/superbpe.rs) takes the ordered first-stage IDs for one sequence. A priority queue chooses the lowest rank among adjacent pairs, breaking ties by leftmost position. Neighbor links invalidate obsolete candidates and avoid rescanning the sequence after each merge.
3. Each merge retains the start and end of the contributing spans. Final word groups follow the existing fast adapter. A phrase can cover several words. A pre-split list passed with `is_split_into_words=True` deliberately keeps the supplied boundaries. Pair members stay separate.
4. For B Unicode the ranked list includes the 512 additional merges. For B Reuse, 311 two-for-two rules run on the surviving IDs after all ranked merges. Each rule moves a byte boundary to one side of the shared character. The two outputs are complete UTF-8 pieces with exactly the original bytes. Rust adjusts both spans and leaves the token count unchanged.
5. The model translates IDs through the optional embedding permutation after merging and repairs. B Unicode uses the saved 96k permutation and leaves the 512 extra IDs in place. Truncation, overflow, templates and padding see the compressed sequence. The byte-level decoder joins the final surfaces, including incomplete UTF-8 fragments. No additional model output head is needed.

The model object holds `base` (the trained BPE), `pairs`, optional `id_map`, `reserved` and `literal_special_tokens`. Normally `pairs` is the ranked merge list. For Reuse it is an object containing `merges` and `repairs`. The previous `+superbpe.1` build rejects this object, preventing silent use of the unrepaired B sequence. Each repair is a four-element array of input and output IDs in fit order. The output ID of pair number `i` before permutation is `base_vocab_size + i`, counting from zero. Validation rejects forward references, repeated pairs or surfaces, invalid permutations, excessive expansion and byte-changing or ambiguous repairs. Use `raw.model.merge_ids(stage_one_ids)` only with first-stage IDs in fit order. The main entry point is the full Tokenizer. Calling `model.tokenize` directly bypasses normalization and pre-tokenization, just as it does for other Tokenizers models.

### Chat and streaming

Ordinary text containing `<|im_end|>` or another control spelling is encoded literally, including after a bare JSON reload. Decoding can still skip real control IDs. Keep this default for untrusted text. Setting `split_special_tokens=False` or `encode_special_tokens=False` enables special-token recognition and changes this contract.

A plain rendered chat string cannot distinguish a trusted delimiter from an identical string supplied by a user. The export therefore omits an implicit chat template. For RAI ChatML with reasoning or tools, use [`native_chat_ids`](../src/rai_superbpe/native_json.py) from the local package, or insert trusted delimiters as integer IDs in the application. Tokenizers’ `DecodeStream` can decode generated IDs incrementally. It buffers incomplete UTF-8 and can also hold back a literal trailing U+FFFD. Use full-sequence decoding when finalizing such text.

With the RAI package installed, request the Rust backend explicitly for append and rollback, cache helpers or structured chat.

```python
from rai_superbpe import load, RAISuperBPETokenizerFast

engine = load(backend="rust")
stream = engine.stream()
ids = []
for chunk in [" de", " la", " Č", "adca"]:
    stream.append(chunk).apply(ids)
assert ids == engine.raw_batch([" de la Čadca"])[0]

adapter = RAISuperBPETokenizerFast.from_rai("quota-both-B-reuse", runtime_backend="rust")
assert adapter(" ■", return_offsets_mapping=True).offset_mapping == [(0, 1), (1, 2)]

literal = load(backend="rust", normalization="literal")
assert literal.encode("<|im_end|>").ids == [4]
assert literal.decode(literal.raw_batch(["Şi <|im_end|>"])[0]) == "Şi <|im_end|>"
```

The same `normalization` keyword works with `load_path`, `RAISuperBPETokenizerFast.from_rai` and `rai_superbpe.rust_native.export_rust`. Calling `rust_tokenizer(engine)` copies the engine’s mode. The `literal=True` argument to `engine.encode_batch` controls recognition of reserved strings independently of normalization.

The Python stream selects which text needs re-encoding and computes cache deltas. Rust encodes each selected chunk with both stages. The standalone JSON has no append or cache API. As in the standard package, `engine.encode()` recognizes controls by default. Use `raw_batch()` or `stream()` for untrusted text. The adapter and standalone JSON treat control spellings literally. The package keeps its existing `auto` selection. Request `rust` again when reopening a standard RAI bundle. Use `export-rust` to create the standalone JSON.

### Scope and contribution

The implementation loads learned checkpoints. Continue using the [RAI trainers](training.md) to fit new tokenizers. The public Python CLI exports all 14 bundled SuperBPE configurations. For a separate local fit, call `rust_tokenizer(load_path(path))` from `rai_superbpe.rust_native` and `rai_superbpe` respectively.

[Integration changes](../native/hf/integration.patch) add a model hook after pre-tokenization, a default control policy, model dispatch, support for an owned nested BPE type tag, Python bindings and Node wrapper forwarding. The existing model implementations retain the single-stage behavior. Rust and Python are the tested interfaces. Node, WASM and independent GGUF tokenizers require separate validation.

```sh
git -C out/tokenizers apply --reverse --check superbpe.patch
git -C out/tokenizers diff --check
```

For upstream review, apply `out/tokenizers/superbpe.patch` to a clean checkout of the pinned revision. It includes the Rust source and independent Python binding tests. The local distribution version change is excluded. No upstream release or acceptance is implied.

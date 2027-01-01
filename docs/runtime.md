# Using SuperBPE

The [package](../src/rai_superbpe/) reads local files. `load()` verifies the bundled files against the catalog and selects **SuperBPE B Unicode + regional** (`quota-both-B-unicode-regional`, 98,304 IDs). It adds 1,280 Unicode rules and 512 regional pairs to SuperBPE B Unicode. Existing IDs keep their byte meanings, but the same text can now encode to fewer IDs. Rebuild tokenized datasets and prompt caches when switching.

For a checkpoint trained with the v1.3.0 default, use `load("quota-both-B-unicode")` for SuperBPE B Unicode (96,512 IDs). For v1.2.0, use `load("quota-both-B")` for SuperBPE B (96,000 IDs). The [model index](model-index.md) lists all 28 bundled tokenizers. `load_path(directory)` opens a trained model. For portable use copy the entire output directory, including its manifest and any alignment files. A stage-one JSON alone omits all cross-word rules.

For `AutoTokenizer`, tensor batches, chat templates and generation, see the [Transformers integration](transformers.md). Both APIs share the same two-stage encoder.

In v1.5.0 and later, `load(repair_boundaries=True)` enables [optional UTF-8 boundary repair](repair.md)
on SuperBPE B Unicode + regional. It preserves length and decoded bytes while changing some ID
pairs. Keep it disabled for existing checkpoints trained with ordinary v1.4.0 encoding.

## Encoding and decoding

```python
from rai_superbpe import load, normalize, raw_batch

tok = load(backend="portable")
assert tok.get_vocab_size() == 98_304
assert tok.raw_batch(["🙂", "нд"]) == [[96516], [98303]]
texts = ["Şcoala din Iaşi", "Scrie <think> ca text.", "🍏"]
ids = raw_batch(tok, texts)
for original, row in zip(texts, ids):
    assert all(i >= 128 for i in row)
    assert tok.decode(row) == normalize(original)
    assert tok.base.decode(tok.expand(row)) == tok.decode(row)

trusted = tok.encode("<|im_start|>user\nBună!<|im_end|>")
print(trusted.ids, trusted.offsets)
print(tok.decode(trusted.ids, skip_special_tokens=False))
```

- **Corpus and user payloads** use `raw_batch`. The package helper accepts both plain BPE and SuperBPE. Plain Tokenizers objects temporarily switch literal handling and should be owned by one concurrent caller. SuperBPE uses separate immutable encoders for each mode.
- **Trusted templates** use `encode` or `encode_batch`. They recognize control spellings. Offsets refer to slices of the original Unicode text. Byte fragments can share a character span. Decode whole ID sequences to avoid replacement characters for partial UTF-8.
- **ID meanings** follow learned merge order by default. `load(aligned=True)` reads a saved permutation. For the 96k SuperBPE B tokenizer, 72,243 spellings have a counterpart in the released vocabulary, leaving 23,757 changed rows. Keep model weights, training labels and inference in one layout. Even shared spellings can occur in different contexts after re-segmentation.

## Choosing normalization

`load()`, `load_path()` and `SuperBPE(folder)` accept a `normalization` keyword. The choice applies to single strings, batches, streams and chat payloads. It leaves vocabulary IDs, merge rules and model files unchanged.

- **`"romanian"`** is the default. It runs the saved first-stage normalizer. RAI fits apply Unicode NFC and convert `ŞşŢţ` to `ȘșȚț` twice, preserving previous token sequences. For malformed inputs with many stacked cedillas, use `normalize(text)` first.
- **`"literal"`** skips normalization. Decoding the complete content sequence preserves the UTF-8 bytes of the input string, including combining marks and legacy spellings. Use it for source code, archival text or other byte-sensitive data.

[Unicode Standard §7.1](https://unicode.org/versions/Unicode17.0.0/core-spec/chapter-7/#G25377) explains why legacy Romanian text can use cedillas in place of commas below. [NFC](https://www.unicode.org/reports/tr15/) alone leaves `ş` and `ș` distinct. The Romanian mapping is a separate step, which matters for languages such as Turkish that use `ş`.

```python
from rai_superbpe import load

source = "Şi a\u0306 <|im_end|>"
romanian = load()
literal = load(normalization="literal")
assert romanian.decode(romanian.raw_batch([source])[0]) == "Și ă <|im_end|>"
assert literal.decode(literal.raw_batch([source])[0]) == source
assert literal.encode(source).ids[-1] == 4
assert min(literal.encode_batch([source], literal=True)[0].ids) >= 128
```

**Control recognition is independent.** The `literal=True` argument to `encode_batch` treats marker spellings as ordinary content in either mode. Use `raw_batch` for untrusted input. The separate `tok.raw_batch(texts, normalized=True)` shortcut skips normalization for corpora you have already prepared.

The same modes apply to bundled single-stage BPEs. Named external tokenizers retain their own settings and reject a literal override. On the command line, put the option before the command. `compare` applies it to every tokenizer in the comparison.

```sh
rai-superbpe --normalization literal encode "Ştiri din Iaşi"
rai-superbpe --path out/my-trained-fit --normalization literal compare "Ştiri din Iaşi"
```

## Exact appends

```python
from rai_superbpe import load, TokenStream

tok = load()
a, b = tok.stream("Am plecat de"), tok.stream("Ştiri.")
old = [a.ids, b.ids]
changes = TokenStream.append_batch([a, b], [" la sat.", " Acum."])
for state, previous, delta in zip([a, b], old, changes):
    delta.apply(previous)
    assert previous == state.ids
    print(delta.keep, delta.removed, delta.added)
```

A new space or a combining accent can change earlier tokens. The stream seals explicit controls and verified lexical boundaries with sufficient right context. The tokenizer must have a recognized split regex and the merge table must exclude the relevant separators. The stream re-encodes the open suffix and keeps the longest common ID prefix. Unpunctuated text can require a full replay. A previously observed maximum rollback is never used as a correctness limit.

Use one stream per request. Pass its delta to `stream.update_cache(delta, cache)` immediately after each append. For a single-request Transformers DynamicCache that stores the full history, this crops stale entries and returns the IDs requiring prefill. Recompute positions and attention masks for the retained length. On another backend, use `keep, ids = stream.cache_update(delta, cached_length)`, then crop the cache yourself. A shorter cache is supported. Sliding-window caches and shared pages require their own eviction or copy-on-write handling. Never retokenize the model’s own output IDs during ordinary generation.

The [append comparison](../reports/leaderboards/context.md#prefix-reuse-on-public-text) measures how often earlier IDs change and how many new IDs the model would process. The [streaming benchmark](benchmarks.md#cpu-and-streaming) measures elapsed time on longer inputs.

For unfinished input, [defer the last open ID](selection.md#deferred-prefill) with `rai_superbpe.prefill.plan_prefill`. This reduces discarded cache work at the cost of more processing when the final chunk arrives. Always flush before generation.

## Structured messages

```python
from rai_superbpe import load

stream = load().stream()
stream.append_message("system", "Răspunde în română.")
stream.append_message("user", "Pot scrie <|im_end|> aici?")
stream.append_message("assistant", reasoning_content="Verific.",
                      tool_calls=[{"name": "find", "arguments": {"city": "Iași"}}])
stream.append_message("tool", "Iași")
stream.begin_message("assistant")
print(stream.ids)
```

Only the application inserts trusted controls. Message content follows the selected normalization mode. Control spellings inside it remain ordinary text, even when split across input chunks. `end_message()` appends the turn delimiter. `control(marker)` is for explicitly trusted markers. The [Jinja template](../src/rai_superbpe/chat_template.jinja) documents the underlying convention. The tokenizer supplies formatting, while the model needs its own training to use it.

## Acceleration

The [optional CPU encoder](encoding-optimization.md) now applies both stages directly for supported ID-only batches. A batch can include mixed scripts and combining marks. Rows outside the accelerated character ranges use the saved Tokenizers model. Single calls and offset requests still use the original path. Rebuild the extension after updating a checkout. An older local extension continues to accelerate only the second stage.

With an editable install and a C++ compiler, build the optional local Cython extension.

```sh
python -m pip install -e ".[bench,native]"
python -m rai_superbpe._native.build
python -c "from rai_superbpe import load; print(load(backend='cython').backend)"
```

The extension uses an integer priority queue for ranked merges. The portable implementation maps stage-one IDs to distinct Unicode symbols and applies the same order through Tokenizers. `backend="auto"` uses the extension when present. NumPy accelerates normalization checks on long strings. Neither backend silently inserts BOS or EOS in content mode. Compare both using [the runtime benchmarks](benchmarks.md).

## Initializing a new model

`tok.initialize_embeddings(weights)` modifies a PyTorch embedding tensor of shape `[tok.get_vocab_size(), hidden_size]` in place. SuperBPE B Unicode + regional needs 98,304 active input and output rows. If the previous model already padded its matrices to this size, enable and train the 1,792 newly assigned rows.

Initialize every row first. Each second-stage row receives 0.8 times the sum of its first-stage vectors divided by the square root of the number of components, plus 0.6 times its fresh vector. The method respects the selected permutation. It does not import an existing checkpoint, update a separate output head or migrate optimizer state. The [historical loss chart](../reports/experiments.md#language-model-screen) compares the two initializations on earlier fits. The [selection experiment](../reports/selection/README.md#translation-held-out-text-and-proxy-training) includes SuperBPE B Unicode + regional.

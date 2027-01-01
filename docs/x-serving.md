# Running SuperBPE+ X with vLLM and SGLang

These research adapters run one local GPU engine per Python process. They accept
text or structured X positions and yield one new `Position(base, ending, shape, mark)`
at a time. Both serial and parallel X heads use the checkpoint's vocabulary,
endings and routing rules. Choose text normalization when opening the engine.
There is no HTTP listener. The stock OpenAI-compatible endpoints and the static
SuperBPE gateway cannot carry these positions.

## Run

Use the separate Linux environments from [the engine setup guide](serving.md).
Run from this checkout so worker processes can import the experiment modules.
Use vLLM 0.36.0 with Transformers 5.27.1 or SGLang 1.0.1 with its pinned
Transformers 5.19.0. Allow space in the local temporary directory for the converted
weights, a 3 MB position table and the engine's kernel caches.

```bash
export PYTHONPATH="$PWD/src:$PWD"
model=out/x-unicode/proxy/parallel-42
.venv-vllm/bin/python -m experiments.plus.xserve vllm "$model" \
    --prompt 'Cărților! În România' --prompt '' --steps 8 --stream
.venv-sglang/bin/python -m experiments.plus.xserve sglang "$model" \
    --prompt 'Cărților! În România' --prompt '' --steps 8 --stream
```

The checkpoint directory needs the `config.json` and `model.safetensors` written by
[`save_checkpoint`](../experiments/plus/xmodel.py). The source stays unchanged.
To run the serial model with learned endings, set `model=out/x-unicode/proxy/learned-42`.
The default `--normalization romanian` applies SuperBPE B's NFC and Romanian
cedilla conversion to each text prompt. Both `Ş` and `S\u0327` become `Ș`.
Pass `--normalization literal` to preserve the original UTF-8 bytes, including
decomposed accents. The setting applies to every prompt in the session.

The default memory fraction is 0.18. Adjust `--memory-fraction` for the available GPU.
Each streamed JSON record gives a request index, a position and its decoded delta.
The final record contains the continuation positions and text. Engines may also
print startup logs. vLLM may warn that chat template warmup cannot find a
tokenizer because the adapter intentionally skips engine tokenization.
For programmatic use, run the following in a fresh script.

```python
from experiments.plus.xserve.runner import open_engine

if __name__ == "__main__":
    with open_engine("sglang", "out/x-unicode/proxy/parallel-42", normalization="literal") as session:
        for pos in session.generate("Ştiri din Iaşi", 8):
            print(session.tok.decode([pos]), end="", flush=True)
```

The adapter inserts BOS. In both modes, marker spellings like `<|im_end|>`
in a string stay content. To insert controls, pass a list of X positions
excluding BOS. Control bases 0–127 require zero modifiers. The driver
preserves structured prompts exactly, including incomplete UTF-8 pieces.
Generated positions go directly back into the model, with no text
normalization or re-encoding. Each generated base is a complete content
piece, so it is safe to decode each prediction on its own.

## How generation works

* [Weight conversion](../experiments/plus/xserve/weights.py) splits the SwiGLU
  gate and up projections and converts interleaved rotary pairs to the two
  half-vectors used by Qwen3. The same per-head permutation applies to the Q/K
  projections and Q/K norm scales. The decoder uses the checkpoint's GQA layout,
  context, RoPE base and RMSNorm epsilon. The backbone projections are bias-free
  and the base output weights share the input embedding. X retains its learned
  modifier biases.
* The [vLLM registry class](../experiments/plus/xserve/vllm_model.py) and
  [SGLang external model](../experiments/plus/xserve/sg_models/x.py)
  feed X's summed embeddings to native Qwen3 attention with each engine's own
  within-request KV cache. The worker runs X's greedy base and conditional modifier
  heads on the final hidden state. All allowed combinations are available.
* A [private memory-mapped table](../experiments/plus/xserve/transport.py)
  stores the full tuples. Engine IDs index the rows for one sequence, beginning at
  zero for BOS. The worker writes the tuple before returning logits with only the
  next row enabled. That handle comes back through the engine's sampler, selects
  the correct four-field embedding at the next step and lets the driver stream
  exactly the tuple the worker chose. Handles have no meaning outside that request.
* The driver checks every prompt tuple and compares decoded text prompts to
  `session.tok.normalize(prompt)`. It checks handle order, valid modifiers and
  the number of outputs. Closing an iterator early drains the remaining steps before
  another prompt can reuse the table. Use `contextlib.closing` on a generation
  iterator if you may stop consuming it early.

## Limits

Greedy generation only, with one active sequence, one GPU, eager execution and
no cross-request prefix reuse. BOS, prompt and requested continuation must fit the
configured context. A fresh process per engine avoids inherited registry and
multiprocessing settings. These adapters use host/device copies and synchronize
during each generation step. The mapped transport preserves every field exactly.
FP16 kernels can still choose a different winner from a CPU FP32 reference near
a tie. The output logits encode a handle, so they cannot provide model log
probabilities, sampling, or ranking. This is a correctness experiment with no
throughput claim.

## Checks

```bash
python -m pytest -q tests/test_xserve.py
.venv-vllm/bin/python -m experiments.plus.xserve.smoke vllm --fixture serial
.venv-vllm/bin/python -m experiments.plus.xserve.smoke vllm --checkpoint "$model"
.venv-sglang/bin/python -m experiments.plus.xserve.smoke sglang --fixture serial
.venv-sglang/bin/python -m experiments.plus.xserve.smoke sglang --checkpoint "$model"
```

[CPU tests](../tests/test_xserve.py) compare transformed Qwen3 hidden states and
cached continuations against X under both text policies and head layouts.
Install the `lm` and `test` extras in the CPU test environment for the full check. The
[live smoke check](../experiments/plus/xserve/smoke.py) compares both prompt
positions and streamed tuples with PyTorch and checks that concatenated
fragments decode exactly. Pass `--normalization literal` to run both paths in
literal mode. Use `--out path.json` to save the selected policy, versions,
checkpoint hashes and request details.
The controlled fixture biases the three modifier heads to exercise nonzero
endings, shapes and marks. The checkpoint check uses unchanged trained weights.

## Live checkpoint results

### B Unicode with both input modes

On an RTX 3090 we compared every streamed position against PyTorch. The two
trained models use 96,512 base rows and seed 42. Each row below links to the
request traces, including prompt positions, output tuples and checkpoint hashes.
Both engines used the same weights and the same seven prompts per trained run.
Each prompt generated eight positions.

| Checkpoint | Spelling | vLLM 0.36.0 | SGLang 1.0.1 |
| --- | --- | ---: | ---: |
| X learned | Romanian | [56/56](../reports/structured/serving/vllm-romanian-learned.json) | [56/56](../reports/structured/serving/sglang-romanian-learned.json) |
| X learned | Literal | [56/56](../reports/structured/serving/vllm-literal-learned.json) | [56/56](../reports/structured/serving/sglang-literal-learned.json) |
| X parallel | Romanian | [56/56](../reports/structured/serving/vllm-romanian-parallel.json) | [56/56](../reports/structured/serving/sglang-romanian-parallel.json) |
| X parallel | Literal | [56/56](../reports/structured/serving/vllm-literal-parallel.json) | [56/56](../reports/structured/serving/sglang-literal-parallel.json) |
| Controlled serial fixture | Romanian | [24/24](../reports/structured/serving/vllm-romanian-fixture.json) | [24/24](../reports/structured/serving/sglang-romanian-fixture.json) |

The prompt `🍃 ș Ş i` includes a decomposed comma below and a legacy cedilla.
Both trained tokenizers represented it in five positions by default and eight
in literal mode. The controlled serial fixture uses three prompts and forces
all three modifiers at every step. These checks measure prompt handling and
greedy decoding agreement. They do not measure text quality or throughput.

### Archived 96k runs

The following results used the older 96,000-row checkpoints with literal input.

Each engine processed seven requests per trained 27.7M checkpoint, including an
empty string, decomposed accents, an emoji and a repeat of the first prompt. Each
request generated eight positions. The table counts complete four-field matches
against the CPU reference. Both engines also produced identical streamed text.

| X checkpoint | vLLM 0.36.0 | SGLang 1.0.1 | Outputs with modifiers per engine |
|---|---:|---:|---:|
| SuperBPE+ X learned, seed 42 | [56/56](../reports/x2/vllm-learned.json) | [56/56](../reports/x2/sglang-learned.json) | 5 |
| SuperBPE+ X parallel, seed 42 | [56/56](../reports/x2/vllm-parallel.json) | [56/56](../reports/x2/sglang-parallel.json) | 0 |

The serial model generated `[1487, 10, 0, 0]` for ` schimbat` and
`[385, 0, 3, 0]` for `a`. The parallel checkpoint used null modifiers throughout
this sample, even with inputs such as `[7821, 8, 4, 5]` for `Cărților!`.

On the separate controlled serial fixture, both engines streamed 24/24 expected
positions across three requests. Every step produced `[1900, 1, 2, 1]`, which
decodes to ` COPILUL,` with a leading space. This exercises all three modifiers
simultaneously. These short checks measure agreement with the source model.
They do not measure text quality or guarantee agreement on other prompts.

# Serving SuperBPE with vLLM and SGLang

One local API works with either inference engine. The client sends text or structured messages. [RAI SuperBPE](../README.md) runs both stages, inserts trusted ChatML controls and sends the exact token IDs to the GPU. The server decodes the generated IDs and streams text, reasoning and function calls back to the client.

**Checkpoint requirement.** Use a text decoder trained with the same fit and ID layout as its tokenizer. Put the tokenizer in the checkpoint directory with `tok.save_pretrained(checkpoint)` at training time. The gateway checks the file digests, vocabulary size and configured special IDs. Only the training record can establish that every embedding row has the right meaning. Keep the original BPE with an existing BPE checkpoint.

Local Transformers exports carry their [boundary repair setting](repair.md). Use v1.5.0 or newer to load a repaired export. Keep the ordinary encoding for models trained with it. Changing this setting can invalidate cached prompts even when their lengths stay the same.

The v1.5.0 default, **SuperBPE B Unicode + regional**, requires 98,304 active input and output rows. A SuperBPE B Unicode checkpoint can have that many physical rows with only 96,512 trained. Keep the [matching tokenizer](transformers.md#sharing-on-the-hugging-face-hub) until the extra 1,792 rows have been trained. Rebuild cached prompts and discard incompatible KV caches when changing tokenizers.

## Install

Use Python 3.12. Run these commands from the repository root. Create the gateway environment once and choose **one** engine environment. The backend needs Linux and a supported GPU. The gateway also runs on Windows when it can reach the backend over a private connection. The commands below use a Linux shell. On Windows use the gateway environment’s `Scripts\python.exe` and `Scripts\Activate.ps1`.

```sh
# Gateway and OpenAI client
python -m venv .venv-gateway
.venv-gateway/bin/python -m pip install -e ".[serve,serve-test]"

# vLLM environment
python -m venv .venv-vllm
.venv-vllm/bin/python -m pip install vllm==0.36.0 transformers==5.27.1 tokenizers==0.23.3

# SGLang environment
python -m venv .venv-sglang
.venv-sglang/bin/python -m pip install sglang==1.0.1
```

SGLang 1.0.1 pins Transformers 5.19.0 and Tokenizers 0.23.2. The gateway uses Transformers 5.27.1 with Tokenizers 0.23.3 in our checks. Keep the engine environments separate from the gateway. Follow the [vLLM](https://docs.vllm.ai/en/latest/getting_started/installation/) or [SGLang](https://docs.sglang.ai/get_started/install.html) installation instructions for driver and CUDA dependencies. Some GPU backends require a compiler and CUDA toolkit at startup.

## Launch a trained checkpoint

Start one [backend launcher](../deployment/launch.py) in a terminal. The commands below assume a checkpoint at `out/checkpoint`.

```sh
. .venv-vllm/bin/activate
python deployment/launch.py vllm out/checkpoint --context 2048
```

For SGLang use the following instead.

```sh
. .venv-sglang/bin/activate
python deployment/launch.py sglang out/checkpoint --context 2048
```

In a second terminal, start the gateway with the same engine, checkpoint and context limit.

```sh
. .venv-gateway/bin/activate
rai-serve vllm out/checkpoint --context 2048
# For the SGLang backend use
# rai-serve sglang out/checkpoint --context 2048
```

The launcher defaults to a 2,048-token context. The gateway accepts `--context` up to the checkpoint’s configured maximum. Use the same setting on both sides. The engine listens on loopback port 8001 and the gateway on loopback port 8000. If ports change, pair the launcher’s `--port` with `rai-serve --upstream http://127.0.0.1:PORT`. Set `--model` on both commands to change the served name from `rai`.

The gateway is a local development service with no authentication. Keep the raw engine port private. For a container, the launcher can bind `--host 0.0.0.0` inside the container with a loopback-only host port mapping. Keep untrusted users away from both ports. Both processes must point to the same checkpoint. The gateway uses installed Python code and needs no remote-code trust.

## Call it from Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
result = client.completions.create(
    model="rai", prompt="La poalele munților", max_tokens=48, temperature=0
)
print(result.choices[0].text)
print(result.usage)
```

For a chat-trained checkpoint, pass messages directly. An assistant can return a function request when the application supplies tools.

```python
tools = [{"type": "function", "function": {
    "name": "meteo", "description": "Vremea la Iași",
    "parameters": {"type": "object", "properties": {}},
}}]
events = client.chat.completions.create(
    model="rai", messages=[{"role": "user", "content": "Cum este vremea la Iași?"}],
    tools=tools, max_tokens=96, temperature=0, stream=True,
    stream_options={"include_usage": True},
)
for event in events:
    if event.usage:
        print(event.usage)
    for choice in event.choices:
        if choice.delta.content:
            print(choice.delta.content, end="", flush=True)
        for call in choice.delta.tool_calls or []:
            print(call.function.name, call.function.arguments)
```

The server formats function requests and never runs functions. Validate arguments and permissions before execution. Return the assistant message and a `role="tool"` result on the next turn. The adapter parses JSON argument strings into objects before applying ChatML, so the template encodes them once.

## What the API supports

| Endpoint | Behavior |
|---|---|
| `GET /health` | Checks the selected backend. Returns 503 when unavailable. |
| `GET /v1/models` | Lists the configured model alias. |
| `POST /v1/completions` | Accepts a single nonempty text prompt. Strings spelling control markers stay literal. |
| `POST /v1/chat/completions` | Accepts system, user, assistant and tool messages, text blocks, reasoning and function schemas. |

Both generation endpoints support a single choice, `temperature`, `top_p`, `max_tokens` or `max_completion_tokens`, `stream` and `stream_options.include_usage`. The default generation budget is 128 tokens. Requests over the context limit fail before generation. The API supports `tool_choice="auto"` and `"none"`. It returns reasoning in `reasoning_content` and emits a complete `tool_calls` entry once the closing marker and valid arguments have arrived. Applications should handle a `length` finish as an incomplete response. The gateway does not enforce JSON Schema, support forced tool selection, logprobs, multimodal inputs, string stops or the Responses API.

The [protocol implementation](../src/rai_superbpe/serving/protocol.py) recognizes controls by ID. A user typing `<|im_end|>` or a model spelling `<tool_call>` with ordinary byte tokens cannot create a control. Generation stops at EOS or the ChatML turn end. The incremental decoder joins UTF-8 fragments across streamed tokens. Malformed tool output or an unavailable backend produces a gateway error, including an error event if streaming has already begun.

## Prefix caching and token identity

A string round trip through `apply_chat_template(tokenize=False)` and `encode` loses the distinction between trusted template markers and user data. The gateway calls `apply_chat_template(tokenize=True)` once and passes unpadded IDs with `--skip-tokenizer-init`. The [engine adapters](../src/rai_superbpe/serving/backends.py) use these interfaces.

- **vLLM** receives an integer `prompt` on `/v1/completions` with `return_token_ids=True` and no extra BOS. The launcher enables automatic prefix caching and prompt-token details. Each response chunk contains new IDs.
- **SGLang** receives `input_ids` on `/generate`. The launcher preserves RadixAttention caching and requests incremental output. The adapter also handles cumulative output by checking `meta_info.completion_tokens`. Repeated identical tokens survive either mode.

Always submit the entire corrected prompt. Appending ` la` to ` de` can change the last token. The engine selects reusable KV blocks from the common ID prefix. For interactive edits, use [exact append deltas](runtime.md#exact-appends) to update the client’s IDs. Never send just the new suffix as a fresh request. The API reports `usage.prompt_tokens_details.cached_tokens` when the engine supplies it. Different block sizes, eviction, request scheduling and cache state affect reuse. There is no cross-engine cache sharing.

## Try the scripted checkpoint

The [fixture builder](../benchmarks/serve_fixture.py) writes a one-layer Llama with a deterministic transition table. It emits a known Romanian sentence for `Salut` and a known reasoning span and `meteo` call for a chat generation header. Its role is to expose changes to IDs, stop handling and response framing. It has no learned language ability.

```sh
# Gateway environment, once, using a new directory
.venv-gateway/bin/python -m pip install -e ".[integration]"
.venv-gateway/bin/python -m benchmarks.serve_fixture out/fixture --fast --model quota-both-B-unicode-regional

# Engine terminal, with the selected environment activated
python deployment/launch.py vllm out/fixture --smoke

# Gateway terminal, with the gateway environment activated
python -m benchmarks.serve_check vllm out/fixture
```

Use `sglang` in both commands to run the other backend. The check starts a temporary local gateway, calls it with the OpenAI SDK and closes it. It also checks the prompt IDs echoed by the engine before measuring cache reuse. Use `--upstream` to target a different private backend address. The `--smoke` settings limit GPU memory and disable graph capture for the tiny test. Reserve production settings for a capacity-tested model.

### What we verified

The example above builds a 98,304-row SuperBPE B Unicode + regional fixture. The GPU measurements below used the original 96,000-row SuperBPE B fixture. To replay that run, use `--model quota-both-B` when creating the fixture in a new directory.

The [SuperBPE B Reuse and SuperBPE B Unicode checks](../reports/coverage/README.md#runtime-and-integration) cover both engines’ tokenizer loaders, fast and Python exports, and CPU generation with the gateway. To reproduce these older fixtures, select `--model quota-both-B-reuse` (96,000 rows) or `--model quota-both-B-unicode` (96,512 rows).

Both launchers ran on an NVIDIA GeForce RTX 3090 with Linux containers under Docker Desktop. The scripted fixture used the 96k SuperBPE B vocabulary. The [live test](../benchmarks/serve_check.py) checked all 269 input IDs and 17 output IDs for a chat request, non-streamed and streamed text, a tool call, reasoning, usage and an append that forced a token rollback. Both engines reported nonzero reuse on the repeated chat and on the extended prompt. These are interoperability checks. They do not measure throughput or the quality of a trained Romanian model. The cache counts below came from a fresh server run. A second run can find the complete extended prompt in cache.

| Check | vLLM 0.36.0 | SGLang 1.0.1 |
|---|---|---|
| Direct Hugging Face loader, example and structured chat | 9 and 62 IDs matched | 9 and 62 IDs matched |
| Ordered IDs across the original 12 SuperBPE fits | 27,597,293 matched | 27,597,293 matched |
| Cached tokens on the repeated 269-token chat | 256 | 268 |
| Cached tokens after extending the prompt | 128 | 129 |

When replaying tokenizer-only directories, vLLM may log a missing `model_type` before it loads the tokenizer. The export intentionally omits an architecture because it contains no model weights. A trained model directory should declare its actual architecture.

Both engines recognized the [fast adapter](native-fast.md) in the fixture and reproduced the table above. The loader checks use reviewed local exports with `trust_remote_code=True`. vLLM wraps the loaded class for caching. SGLang can log that it skipped a fix for a missing `tokenizer.json`. Both use the complete two-stage bundle.

The separate GPU test runs through the gateway, which passes IDs to the engines with their own tokenizer initialization disabled. The gateway can use [optional Cython acceleration](runtime.md#acceleration). The standard text-only chat endpoints of an arbitrary engine configuration are outside this test.

### Reproduce the checks

```sh
# Offline unit and HTTP tests, in the gateway environment
python -m pip install -e ".[test,serve]"
python -m pytest -q tests/test_serving.py

# Inside the corresponding engine environment, from the checkout
python benchmarks/serve_loader.py vllm out/fixture
PYTHONPATH=src python -m benchmarks.hf_parity --all --engine vllm --fast-export
```

Replace `vllm` with `sglang` for its environment. Omit `--fast` and `--fast-export` to test the original Python adapter. The [loader probe](../benchmarks/serve_loader.py) expects the default fit in learned ID order. The [full replay](../benchmarks/hf_parity.py) now checks 34,316,012 IDs across 15 locally exported variants on the 3,126 included Romanian documents. It needs no GPU generation. The live test requires a running backend.

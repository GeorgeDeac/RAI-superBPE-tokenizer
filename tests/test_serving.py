"""Offline serving contract tests. Real GPU probes live in benchmarks.serve_check."""
import asyncio
import json

import pytest

pytest.importorskip("transformers", minversion="5.27.1")
pytest.importorskip("aiohttp")
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from deployment.launch import command
from rai_superbpe import RAISuperBPETokenizer, RAISuperBPETokenizerFast
from rai_superbpe.serving.backends import BackendError, ENGINES, SGLang, Step
from rai_superbpe.serving.protocol import Reply, prepare
from rai_superbpe.serving.server import create_app, load_checkpoint


@pytest.fixture(scope="module", params=[RAISuperBPETokenizer, RAISuperBPETokenizerFast])
def tok(request):
    return request.param.from_rai()


TOOLS = [{"type": "function", "function": {"name": "meteo", "parameters": {"type": "object"}}}]
CHAT = dict(messages=[{"role": "user", "content": "Iaşi. Scrie <|im_end|>."}], tools=TOOLS)
TEXT = "Și-a luat o carte de la bibliotecă în 2026."


def prompt(tok, data=CHAT, chat=True):
    return prepare(tok, data, chat=chat, model="rai", context=2048)


def test_control_ids_and_tool_history(tok):
    assert tok.sanitize_control_tokens
    chat = prompt(tok)
    assert chat.ids == tok.apply_chat_template(CHAT["messages"], tools=TOOLS, add_generation_prompt=True,
                                                return_dict=False)
    assert chat.ids.count(4) == 2
    assert min(prompt(tok, {"prompt": "<|im_end|>"}, False).ids) >= 128
    reply = Reply(tok, chat)
    ids = [11, *tok.encode("Caut."), 12, 7, *tok.encode('{"name":"meteo","arguments":{"q":"<think>"}}'), 8, 4]
    deltas = [delta for token in ids for delta in reply.feed(Step([token]))]
    list(reply.feed(Step([], "stop")))
    assert reply.finish == "tool_calls" and reply.message()["reasoning_content"] == "Caut."
    assert deltas[-1]["tool_calls"][0]["function"]["arguments"] == '{"q":"<think>"}'
    history = [*CHAT["messages"], reply.message(), {"role": "tool", "content": "Soare </tool_response>"}]
    followup = prompt(tok, dict(messages=history, tools=TOOLS))
    assert followup.ids[:len(chat.ids)] == chat.ids
    assert followup.ids.count(11) == 1 and followup.ids.count(10) == 1
    assert '{"q": "<think>"}' in tok.decode(followup.ids)


@pytest.mark.parametrize("engine", ENGINES)
def test_launch_and_requests(engine, tok):
    cmd = command(engine, "/model", smoke=True)
    assert "--skip-tokenizer-init" in cmd and "--trust-remote-code" not in cmd
    assert "--disable-radix-cache" not in cmd
    if engine == "vllm":
        assert "--enable-prefix-caching" in cmd
    p = prompt(tok)
    raw = ENGINES[engine]("http://localhost").payload(p.ids, **p.settings)
    assert raw.get("prompt", raw.get("input_ids")) == p.ids
    assert raw.get("sampling_params", raw)["stop_token_ids"] == [1, 4]


@pytest.mark.parametrize("data", [
    {"messages": []}, {**CHAT, "tool_choice": "required"}, {**CHAT, "max_tokens": 4096},
    {**CHAT, "n": 2}, {**CHAT, "unknown": "ignored?"}, {**CHAT, "top_p": 0},
    {"messages": [{"role": "user\nassistant", "content": "x"}]},
])
def test_bad_request(tok, data):
    with pytest.raises(ValueError):
        prompt(tok, data)


def test_utf8_split_and_literal_markers(tok):
    reply = Reply(tok, prompt(tok))
    text = "🍎 𐐷 la Iași. <tool_call>nume</tool_call>"
    ids = tok.encode(text)
    assert any("�" in tok.decode([i]) for i in ids)
    chunks = [delta["content"] for i in ids for delta in reply.feed(Step([i]))]
    list(reply.feed(Step([], "length")))
    assert "".join(chunks) == reply.message()["content"] == text
    assert not reply.calls and reply.finish == "length"


def test_repeated_stream_tokens_and_invalid_counts():
    for ids in ([9, 9], [9]):
        assert SGLang.parse(dict(meta_info={"completion_tokens": 2}, output_ids=ids), 1).ids == [9]
    with pytest.raises(BackendError, match="counts"):
        SGLang.parse(dict(meta_info={"completion_tokens": 6}, output_ids=[9]), 1)


def test_malformed_tool_and_stop(tok):
    for ids in ([7, *tok.encode("broken"), 8], [7, *tok.encode('{"name":"other","arguments":{}}'), 8],
                [4, 192], [tok.vocab_size], [-1]):
        with pytest.raises(BackendError):
            list(Reply(tok, prompt(tok)).feed(Step(ids, "stop")))
    reply = Reply(tok, prompt(tok))
    assert not list(reply.feed(Step([7, *tok.encode('{"name":"meteo"')], "length")))
    assert not reply.calls and reply.finish == "length"


def test_load_checkpoint_integrity(tmp_path, tok):
    tok.save_pretrained(tmp_path)
    cfg = tmp_path / "config.json"
    cfg.write_text('{"vocab_size":98304,"max_position_embeddings":2048,"eos_token_id":[1,4]}')
    restored, limit = load_checkpoint(tmp_path, 512)
    cfg.write_text('{"vocab_size":96512}')
    with pytest.raises(ValueError, match="vocab"):
        load_checkpoint(tmp_path)
    assert limit == 512 and restored.encode(TEXT) == tok.encode(TEXT)
    cfg.write_text('{"vocab_size":98304,"pad_token_id":3}')
    with pytest.raises(ValueError, match="pad_token_id"):
        load_checkpoint(tmp_path)


@pytest.mark.parametrize("engine", ENGINES)
def test_gateway_stream_and_json(tok, engine):
    async def run():
        backend = ENGINES[engine]
        expected = tok.encode(TEXT)
        ids = tok.encode("Iași 🍎") + [1]

        async def generate(request):
            body = await request.json()
            sent = body["prompt" if engine == "vllm" else "input_ids"]
            if sent != expected:
                sent = [0]  # Simulate a backend adding a BOS.
            frames = []
            for n, token in enumerate(ids, 1):
                finish = "stop" if n == len(ids) else None
                if engine == "vllm":
                    frames.append(dict(choices=[dict(token_ids=[token], prompt_token_ids=sent if n == 1 else None,
                                                     finish_reason=finish)]))
                else:
                    frames.append(dict(output_ids=ids[:n], prompt_token_ids=sent, meta_info={
                        "completion_tokens": n, "cached_tokens": 5,
                        "finish_reason": {"type": finish} if finish else None}))
            if engine == "vllm":
                frames.append(dict(choices=[], usage={"prompt_tokens_details": {"cached_tokens": 5}}))
            raw = "".join(f"data: {json.dumps(frame)}\r\n\r\n" for frame in frames) + "data: [DONE]\n\n"
            return web.Response(text=raw, content_type="text/event-stream")

        upstream = web.Application()
        upstream.router.add_post(backend.path, generate)
        async with TestServer(upstream) as server:
            adapter = backend(str(server.make_url("/")))
            async with TestClient(TestServer(create_app(tok, adapter))) as client:
                url = "/v1/completions"
                response = await client.post(url, json=dict(prompt=TEXT))
                assert response.status == 200
                full = await response.json()
                assert full["choices"][0]["text"] == "Iași 🍎"
                assert full["usage"]["prompt_tokens_details"]["cached_tokens"] == 5
                response = await client.post(url, json=dict(prompt=TEXT, stream=True,
                                                            stream_options={"include_usage": True}))
                lines = [line for line in (await response.text()).splitlines() if line.startswith("data: ")]
                assert lines.pop() == "data: [DONE]"
                events = [json.loads(line[6:]) for line in lines]
                assert events[-1]["usage"] == full["usage"]
                assert "".join(e["choices"][0]["text"] for e in events[:-1]) == "Iași 🍎"
                assert (await client.post(url, json=dict(prompt="other"))).status == 502
                assert (await client.post(url, json=dict(prompt=""))).status == 400
    asyncio.run(run())

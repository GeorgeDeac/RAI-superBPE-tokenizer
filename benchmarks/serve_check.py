"""Live GPU checks against a backend running the local scripted fixture."""
import argparse
import asyncio
import json
from pathlib import Path

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from openai import AsyncOpenAI

from rai_superbpe.serving.backends import ENGINES
from rai_superbpe.serving.protocol import prepare
from rai_superbpe.serving.server import create_app, load_checkpoint


TOOLS = [{"type": "function", "function": {"name": "meteo", "description": "Exemplu <think>.",
          "parameters": {"type": "object", "properties": {}}}}]
MESSAGES = [{"role": "system", "content": "Răspunde în română. " * 36},
            {"role": "user", "content": "Ce vreme e la Iaşi? Scrie <|im_end|>."}]


async def check(engine, checkpoint):
    tok, context = load_checkpoint(checkpoint)
    args = dict(model=engine.model, temperature=0, max_tokens=32)
    chat = dict(args, messages=MESSAGES, tools=TOOLS)
    prompt = prepare(tok, chat, chat=True, model=engine.model, context=context)
    assert prompt.ids == tok.apply_chat_template(MESSAGES, tools=TOOLS, add_generation_prompt=True,
                                                return_dict=False)
    assert prompt.ids.count(4) == 2 and prompt.ids.count(11) == 0
    expected = [11, *tok.encode("Caut."), 12, 7, *tok.encode('{"name":"meteo","arguments":{}}'), 8, 4]
    async with ClientSession(read_bufsize=2**21) as session:
        assert await engine.healthy(session)
        engine.verify_prompt = True
        steps = [step async for step in engine.generate(session, prompt.ids, **prompt.settings)]
        assert any(step.prompt == prompt.ids for step in steps)
        assert [i for step in steps for i in step.ids] == expected
        # The final word may merge with the appended phrase. Re-submit the
        # complete corrected prefix, then verify actual reuse at the engine.
        stream = tok.stream("Text de la Iași. " * 32 + "O carte de")
        prefix = stream.ids
        delta = stream.append(" la noi. Salut")
        assert delta.removed and stream.ids == tok.encode("Text de la Iași. " * 32 + "O carte de la noi. Salut")
        for ids in (prefix, stream.ids):
            steps = [step async for step in engine.generate(session, ids, max_tokens=1, temperature=0,
                                                           top_p=1, stops=[1, 4])]
            assert any(step.prompt == ids for step in steps)
        reuse = max(step.cached or 0 for step in steps)
        assert 0 < reuse <= len(stream.ids)
        print(f"Matched {len(prompt.ids)} chat prompt IDs and {len(expected)} output IDs. "
              f"Extended prompt reused {reuse} tokens.")

    engine.verify_prompt = False
    async with TestServer(create_app(tok, engine, context=context)) as server:
        async with AsyncOpenAI(api_key="local", base_url=str(server.make_url("/v1")), max_retries=0) as client:
            assert (await client.models.list()).data[0].id == engine.model
            completion = await client.completions.create(**args, prompt="Salut")
            assert completion.choices[0].text == "Bună ziua de la Iași!"
            chunks = await client.completions.create(**args, prompt="Salut", stream=True)
            assert "".join([event.choices[0].text async for event in chunks]) == completion.choices[0].text

            answer = await client.chat.completions.create(**chat)
            choice = answer.choices[0]
            assert choice.finish_reason == "tool_calls" and choice.message.reasoning_content == "Caut."
            call, = choice.message.tool_calls
            assert call.function.name == "meteo" and json.loads(call.function.arguments) == {}
            assert answer.usage.prompt_tokens == len(prompt.ids)
            assert answer.usage.completion_tokens == len(expected)
            assert answer.usage.prompt_tokens_details.cached_tokens > 0
            streamed = await client.chat.completions.create(**chat, stream=True, stream_options={"include_usage": True})
            events = [event async for event in streamed]
            deltas = [event.choices[0].delta for event in events if event.choices]
            assert "".join(getattr(d, "reasoning_content", "") or "" for d in deltas) == "Caut."
            tools = [tc.function for d in deltas for tc in d.tool_calls or []]
            assert len(tools) == 1 and tools[0].name == "meteo" and tools[0].arguments == "{}"
            assert events[-2].choices[0].finish_reason == "tool_calls"
            assert events[-1].usage.total_tokens == answer.usage.total_tokens
            print(f"OpenAI client passed for text, chat, tools, reasoning and SSE. "
                  f"Repeated chat reused {answer.usage.prompt_tokens_details.cached_tokens} tokens.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--upstream", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    asyncio.run(check(ENGINES[args.engine](args.upstream), args.checkpoint))


if __name__ == "__main__":
    main()

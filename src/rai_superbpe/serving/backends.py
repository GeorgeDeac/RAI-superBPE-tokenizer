"""HTTP adapters for engines running with tokenizer initialization disabled."""
from dataclasses import dataclass
import json

import aiohttp


class BackendError(RuntimeError):
    """The serving engine did not return a valid token stream."""


@dataclass(frozen=True)
class Step:
    ids: list[int]
    finish: str | None = None
    cached: int | None = None
    prompt: list[int] | None = None


def _check_prompt(expected, actual):
    if actual is not None and actual != expected:
        raise BackendError("Engine changed the prompt IDs")


async def _events(response):
    """Both local engines emit one JSON data line per server-sent event."""
    async for line in response.content:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        obj = json.loads(data)
        if "error" in obj:
            raise BackendError("Engine reported an error while generating")
        yield obj
    raise BackendError("Engine closed the stream before [DONE]")


class Engine:
    def __init__(self, base_url, model="rai", *, verify_prompt=False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.verify_prompt = verify_prompt

    async def generate(self, session, ids, *, max_tokens, temperature, top_p, stops):
        body = self.payload(ids, max_tokens, temperature, top_p, stops)
        async with session.post(self.base_url + self.path, json=body, allow_redirects=False) as response:
            if response.status != 200:
                raise BackendError(f"Engine returned HTTP {response.status}")
            if response.content_type != "text/event-stream":
                raise BackendError("Expected an SSE stream from the engine")
            count = 0
            finished = False
            verified = False
            async for event in _events(response):
                step = self.parse(event, count)
                _check_prompt(ids, step.prompt)
                verified |= step.prompt is not None
                if finished and (step.ids or step.finish):
                    raise BackendError("Received additional output after finish")
                count += len(step.ids)
                if count > max_tokens:
                    raise BackendError("Engine exceeded the requested generation length")
                if step.finish:
                    finished = True
                yield step
            if not finished or count == 0:
                raise BackendError("Missing token IDs or finish reason from engine")
            if self.verify_prompt and not verified:
                raise BackendError("Engine did not echo the requested prompt IDs")

    async def healthy(self, session):
        async with session.get(self.base_url + "/health", timeout=aiohttp.ClientTimeout(total=5),
                               allow_redirects=False) as response:
            return response.status == 200


class VLLM(Engine):
    path = "/v1/completions"

    def payload(self, ids, max_tokens, temperature, top_p, stops):
        return dict(model=self.model, prompt=ids, add_special_tokens=False, return_token_ids=True,
                    temperature=temperature, top_p=top_p, max_tokens=max_tokens, stop_token_ids=stops,
                    stream=True, stream_options={"include_usage": True})

    @staticmethod
    def parse(event, count):
        # The final usage event has no choices. A streaming choice carries only
        # the new IDs, even if consecutive tokens happen to be identical.
        usage = event.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if not event["choices"]:
            return Step([], cached=cached)
        choice, = event["choices"]
        return Step(choice.get("token_ids") or [], choice.get("finish_reason"), cached,
                    choice.get("prompt_token_ids"))


class SGLang(Engine):
    path = "/generate"

    def payload(self, ids, max_tokens, temperature, top_p, stops):
        # Echoing a long prompt on every event is expensive. Only request
        # those echoes during conformance checks.
        return dict(input_ids=ids, stream=True, return_prompt_token_ids=self.verify_prompt,
                    sampling_params=dict(temperature=temperature, top_p=top_p,
                                         max_new_tokens=max_tokens, stop_token_ids=stops))

    @staticmethod
    def parse(event, count):
        meta = event["meta_info"]
        reason = meta.get("finish_reason")
        if isinstance(reason, dict):
            reason = reason["type"]
        if reason == "abort":
            raise BackendError("SGLang aborted the request")
        # SGLang can emit cumulative or incremental IDs. Token counts disambiguate
        # identical repeated chunks without guessing from their content.
        total = meta["completion_tokens"]
        ids = event.get("output_ids") or []
        if len(ids) == total:
            ids = ids[count:]
        if count + len(ids) != total:
            raise BackendError("SGLang returned inconsistent token counts")
        return Step(ids, reason, meta.get("cached_tokens"), event.get("prompt_token_ids"))


ENGINES = {"vllm": VLLM, "sglang": SGLang}

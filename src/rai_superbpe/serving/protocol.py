"""Translate the supported OpenAI text and chat fields into one unpadded RAI prompt."""
import codecs
from dataclasses import dataclass
import json
import math
from uuid import uuid4

from .backends import BackendError


@dataclass
class Prompt:
    ids: list[int]
    settings: dict
    tools: set[str]
    chat: bool
    stream: bool
    include_usage: bool


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _function(call):
    _object(call, "tool call")
    fn = _object(call.get("function", call), "function")
    if call.get("type", "function") != "function" or not isinstance(fn.get("name"), str) or not fn["name"]:
        raise ValueError("Expected a named function")
    return fn


def _messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Provide a nonempty messages array")
    result = []
    for msg in messages:
        item = _object(msg, "message").copy()
        if "reasoning" in item and "reasoning_content" not in item:
            item["reasoning_content"] = item["reasoning"]
        if item.get("tool_calls"):
            calls = []
            for call in item["tool_calls"]:
                fn = _function(call)
                args = fn.get("arguments", {})
                # OpenAI returns arguments as a JSON string. ChatML serializes
                # the object once, keeping the prefix stable on the next turn.
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append({"name": fn["name"], "arguments": _object(args, "arguments")})
            item["tool_calls"] = calls
        result.append(item)
    return result


def _number(data, name, default, low, high):
    value = data.get(name, default)
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def prepare(tok, data, *, chat, model, context):
    _object(data, "request")
    allowed = {"model", "stream", "stream_options", "n", "temperature", "top_p", "max_tokens",
               "max_completion_tokens", "user"}
    allowed.update({"messages", "tools", "tool_choice"} if chat else {"prompt"})
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unsupported parameters: {', '.join(sorted(unknown))}")
    if data.get("model", model) != model:
        raise ValueError(f"Expected model {model!r}")
    if data.get("n", 1) != 1:
        raise ValueError("Only one completion per request is supported")
    if "max_tokens" in data and "max_completion_tokens" in data:
        raise ValueError("Set only one completion length")
    limit = data.get("max_tokens", data.get("max_completion_tokens", 128))
    if type(limit) is not int or limit <= 0:
        raise ValueError("Completion length must be a positive integer")
    options = _object(data.get("stream_options") or {}, "stream_options")
    stream = data.get("stream", False)
    include_usage = options.get("include_usage", False)
    if type(stream) is not bool or type(include_usage) is not bool or set(options) - {"include_usage"}:
        raise ValueError("Pass boolean stream and stream_options.include_usage flags")
    settings = dict(max_tokens=limit, temperature=_number(data, "temperature", 1, 0, 2),
                    top_p=_number(data, "top_p", 1, 0, 1),
                    stops=[tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")])
    if not settings["top_p"]:
        raise ValueError("top_p must be positive")
    names = set()
    if chat:
        tools = data.get("tools") or []
        if not isinstance(tools, list) or data.get("tool_choice", "auto") not in ("auto", "none"):
            raise ValueError("Use a function list and tool_choice auto or none")
        if data.get("tool_choice") == "none":
            tools = []
        names = {_function(tool)["name"] for tool in tools}
        ids = tok.apply_chat_template(_messages(data.get("messages")), tools=tools or None,
                                      add_generation_prompt=True, tokenize=True, return_dict=False)
    else:
        text = data.get("prompt")
        if not isinstance(text, str) or not text:
            raise ValueError("Provide a nonempty prompt string")
        ids = tok.encode(text, add_special_tokens=False)
    if not ids or len(ids) + limit > context:
        raise ValueError(f"Prompt ({len(ids)}) plus completion ({limit}) exceeds context ({context})")
    return Prompt(ids, settings, names, chat, stream, include_usage)


class Reply:
    """Decode token bytes once. Only explicit generated control IDs change channels."""

    def __init__(self, tok, prompt):
        self.engine = tok.engine
        self.prompt = prompt
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.mode = "content"
        self.parts = {"content": [], "reasoning_content": [], "tool": []}
        self.calls = []
        self.generated = 0
        self.cached = None
        self.finish = None
        self.stopped = False

    def _emit(self, text):
        if text:
            self.parts[self.mode].append(text)
            if self.mode != "tool":
                yield {self.mode: text}

    def _call(self):
        try:
            fn = _function(json.loads("".join(self.parts["tool"])))
            args = _object(fn["arguments"], "arguments")
            if fn["name"] not in self.prompt.tools:
                raise ValueError("Tool was not offered")
            encoded = json.dumps(args, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (KeyError, ValueError, TypeError) as exc:
            raise BackendError("Invalid or unrequested model tool call") from exc
        call = {"id": "call_" + uuid4().hex, "type": "function",
                "function": {"name": fn["name"], "arguments": encoded}}
        self.calls.append(call)
        self.parts["tool"].clear()
        return {"tool_calls": [{"index": len(self.calls) - 1, **call}]}

    def feed(self, step):
        if step.cached is not None:
            self.cached = step.cached
        for token in step.ids:
            if type(token) is not int or not 0 <= token < self.engine.get_vocab_size():
                raise BackendError("Invalid generated token ID")
            if self.stopped:
                raise BackendError("Engine generated past a stop ID")
            self.generated += 1
            if token >= 128:
                yield from self._emit(self.decoder.decode(self.engine._pieces[token]))
                continue
            yield from self._emit(self.decoder.decode(b"", final=True))
            self.decoder.reset()
            if token in self.prompt.settings["stops"]:
                self.stopped = True
            elif not self.prompt.chat:
                yield from self._emit(self.engine.id_to_token(token))
            elif token == 11 and self.mode == "content":
                self.mode = "reasoning_content"
            elif token == 12 and self.mode == "reasoning_content":
                self.mode = "content"
            elif token == 7 and self.mode == "content":
                self.mode = "tool"
            elif token == 8 and self.mode == "tool":
                self.mode = "content"
                yield self._call()
            else:
                raise BackendError("Unexpected ChatML control from model")
        if step.finish:
            if step.finish not in ("stop", "length"):
                raise BackendError("Unexpected engine finish reason")
            yield from self._emit(self.decoder.decode(b"", final=True))
            if self.mode == "tool" and step.finish != "length":
                raise BackendError("Incomplete model tool call")
            self.finish = "tool_calls" if self.calls and step.finish == "stop" else step.finish

    def message(self):
        result = {"role": "assistant", "content": "".join(self.parts["content"])}
        if self.parts["reasoning_content"]:
            result["reasoning_content"] = "".join(self.parts["reasoning_content"])
        if self.calls:
            result["tool_calls"] = self.calls
            result["content"] = result["content"] or None
        return result

    def usage(self):
        n = len(self.prompt.ids)
        data = {"prompt_tokens": n, "completion_tokens": self.generated, "total_tokens": n + self.generated}
        if self.cached is not None:
            data["prompt_tokens_details"] = {"cached_tokens": self.cached}
        return data

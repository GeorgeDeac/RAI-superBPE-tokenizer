"""Local OpenAI-compatible text and chat API. Tokenization stays in the RAI process."""
import argparse
import asyncio
import json
from pathlib import Path
import time
from uuid import uuid4

import aiohttp
from aiohttp import web

from .backends import BackendError, ENGINES
from .protocol import Reply, prepare


def _error(message, kind="invalid_request_error"):
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


async def _send(response, obj):
    data = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    await response.write(f"data: {data}\n\n".encode())


def create_app(tok, engine, *, context=2048, timeout=300):
    app = web.Application(client_max_size=4 * 1024**2)
    session_key = web.AppKey("session", aiohttp.ClientSession)

    async def session_context(app):
        timeout_config = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=timeout)
        async with aiohttp.ClientSession(timeout=timeout_config, read_bufsize=2**21) as session:
            app[session_key] = session
            yield

    async def health(request):
        try:
            if await engine.healthy(request.app[session_key]):
                return web.json_response({"status": "ok"})
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        return web.json_response(_error("Engine unavailable", "server_error"), status=503)

    async def models(request):
        return web.json_response({"object": "list", "data": [
            {"id": engine.model, "object": "model", "created": 0, "owned_by": "local"}]})

    async def complete(request):
        chat = request.path == "/v1/chat/completions"
        try:
            data = await request.json()
            prompt = await asyncio.to_thread(prepare, tok, data, chat=chat, model=engine.model, context=context)
        except (ValueError, TypeError, KeyError) as exc:
            return web.json_response(_error(str(exc)), status=400)

        reply = Reply(tok, prompt)
        kind = ("chat.completion.chunk" if prompt.stream else "chat.completion") if chat else "text_completion"
        base = dict(id=("chatcmpl-" if chat else "cmpl-") + uuid4().hex,
                    object=kind, created=int(time.time()), model=engine.model)

        def chunk(delta, finish=None):
            field = {"delta": delta} if chat else {"text": delta.get("content", ""), "logprobs": None}
            return dict(base, choices=[dict(index=0, finish_reason=finish, **field)])

        response = None
        try:
            async for step in engine.generate(request.app[session_key], prompt.ids, **prompt.settings):
                if prompt.stream and response is None:
                    response = web.StreamResponse(headers={
                        "Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
                    await response.prepare(request)
                    if chat:
                        await _send(response, chunk({"role": "assistant", "content": ""}))
                for delta in reply.feed(step):
                    if response is not None:
                        await _send(response, chunk(delta))
            if not reply.finish:
                raise BackendError("Engine did not finish")
            if response is None:
                field = ({"message": reply.message()} if chat else
                         {"text": reply.message()["content"], "logprobs": None})
                return web.json_response(dict(base, choices=[dict(index=0, finish_reason=reply.finish, **field)],
                                              usage=reply.usage()))
            await _send(response, chunk({}, reply.finish))
            if prompt.include_usage:
                await _send(response, dict(base, choices=[], usage=reply.usage()))
        except (BackendError, aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError) as exc:
            message = str(exc) if isinstance(exc, BackendError) else "Invalid or unavailable engine response"
            error = _error(message, "server_error")
            if response is None:
                return web.json_response(error, status=502)
            await _send(response, error)
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    app.cleanup_ctx.append(session_context)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/completions", complete)
    app.router.add_post("/v1/chat/completions", complete)
    return app


def load_checkpoint(folder, context=None):
    """Load local data with installed code. Size alone cannot establish equivalence."""
    from rai_superbpe import RAISuperBPETokenizer

    folder = Path(folder).resolve(strict=True)
    metadata = json.loads((folder / "tokenizer_config.json").read_bytes())
    if metadata.get("tokenizer_class") != "RAISuperBPETokenizer" or not metadata.get("bundle_sha256"):
        raise ValueError("Provide the complete tokenizer exported with the model checkpoint")
    tok = RAISuperBPETokenizer.from_pretrained(folder, local_files_only=True)
    cfg = json.loads((folder / "config.json").read_bytes())
    cfg = cfg.get("text_config", cfg)
    if cfg.get("vocab_size") != len(tok):
        raise ValueError("Model vocabulary size must match the tokenizer")
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        actual = cfg.get(key)
        if actual is not None and getattr(tok, key) not in (actual if isinstance(actual, list) else [actual]):
            raise ValueError(f"Checkpoint has an incompatible {key}")
    maximum = cfg.get("max_position_embeddings")
    limit = maximum if context is None else context
    if type(limit) is not int or limit < 2 or (maximum and limit > maximum):
        raise ValueError("Set --context to a valid length supported by the model")
    return tok, limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("checkpoint", type=Path, help="Local model directory containing the matching tokenizer")
    parser.add_argument("--upstream", default="http://127.0.0.1:8001", help="Token-only backend base URL")
    parser.add_argument("--model", default="rai", help="Served model name")
    parser.add_argument("--context", type=int, help="Engine context limit, including the completion")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    tok, context = load_checkpoint(args.checkpoint, args.context)
    engine = ENGINES[args.engine](args.upstream, args.model)
    web.run_app(create_app(tok, engine, context=context), host="127.0.0.1", port=args.port,
                handler_cancellation=True)


if __name__ == "__main__":
    main()

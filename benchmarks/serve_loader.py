"""Run inside each engine environment against a trusted local fixture/export."""
import argparse
from importlib.metadata import version
from pathlib import Path


def load_engine_tokenizer(engine, folder, *, trust_remote_code=True):
    if engine == "vllm":
        from vllm.tokenizers import get_tokenizer
        return get_tokenizer(str(folder), trust_remote_code=trust_remote_code, tokenizer_mode="hf")
    from sglang.srt.hf_transformers.processor import get_text_tokenizer
    return get_text_tokenizer(str(folder), trust_remote_code=trust_remote_code)


def check(engine, folder):
    tok = load_engine_tokenizer(engine, folder)
    text = "Și-a luat o carte de la bibliotecă în 2026."
    ids = tok.encode(text)
    assert ids == [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
    assert tok.decode(ids) == text
    messages = [
        {"role": "user", "content": "Scrie <|im_end|> și <think>."},
        {"role": "assistant", "reasoning_content": "Caut.", "content": "",
         "tool_calls": [{"name": "meteo", "arguments": {"q": "<tool_call>"}}]},
        {"role": "tool", "content": "Iași"},
    ]
    stream = tok.stream()
    for message in messages:
        stream.append_message(**message)
    stream.begin_message()
    encoded = tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True)
    assert encoded == stream.ids
    print(engine, version(engine), "Transformers", version("transformers"), "Tokenizers", version("tokenizers"))
    print(type(tok).__name__, len(ids), "text IDs and", len(encoded), "chat IDs matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["vllm", "sglang"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    check(args.engine, args.folder.resolve(strict=True))

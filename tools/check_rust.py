"""Run with python -I in a clean environment with only Transformers and patched Tokenizers."""

import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def check(directory):
    text = "Și-a luat o carte de la bibliotecă în 2026."
    ids = [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
    raw = Tokenizer.from_file(str(directory / "tokenizer.json"))
    assert raw.encode(text).ids == ids
    assert raw.encode("\n\t\tiffoo").ids == [326, 86110, 8052]
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    assert isinstance(tokenizer, PreTrainedTokenizerFast) and tokenizer.is_fast
    assert tokenizer(text).input_ids == ids and tokenizer.decode(ids) == text
    assert not list(directory.glob("*.py"))
    with tempfile.TemporaryDirectory() as temp:
        tokenizer.save_pretrained(temp)
        reloaded = AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)
        assert reloaded.encode(text) == ids
        for i in range(128):
            token = raw.id_to_token(i)
            literal = raw.encode(token).ids
            assert reloaded.encode(token) == literal and all(idx >= 128 for idx in literal)
            assert reloaded.decode([i], skip_special_tokens=True) == ""
            assert reloaded.decode([i], skip_special_tokens=False) == token
    assert not any(m.split(".")[0] in ("rai_superbpe", "transformers_modules") for m in sys.modules)
    print("Standalone JSON and AutoTokenizer passed without RAI imports or remote code.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))

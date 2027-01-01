"""Run with python -I in a clean environment with only Transformers and patched Tokenizers."""

import json
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def check(directory):
    text = "Și-a luat o carte de la bibliotecă în 2026."
    ids = [75751, 2782, 82522, 80002, 34338, 80089, 1841, 149, 141]
    raw = Tokenizer.from_file(str(directory / "tokenizer.json"))
    info = json.loads((directory / "rust_native.json").read_bytes())
    # Fixed independent probes for all three B profiles in learned order.
    size, sample, expected, offsets = {
        "quota-both-B-unicode": (96512, " Č", [96106], [(0, 2)]),
        "quota-both-B-reuse": (96000, " ■", [348, 50753], [(0, 1), (1, 2)]),
        "quota-both-B": (96000, " Č", [29120, 362], [(0, 2), (1, 2)]),
    }[info["model"]]
    assert not info["aligned"] and info["vocab"] == raw.get_vocab_size() == size
    assert isinstance(raw.model, models.SuperBPE) and raw.encode_special_tokens
    mode = info.get("normalization", "romanian")
    probe = "Şi a\u0306 <|im_end|> Ţară"
    expected_text = {"romanian": "Și ă <|im_end|> Țară", "literal": probe}[mode]
    probe_ids = raw.encode(probe).ids
    assert all(i >= 128 for i in probe_ids) and raw.decode(probe_ids) == expected_text
    assert raw.encode(sample).ids == raw.encode_batch_fast([sample])[0].ids == expected
    assert raw.encode(sample).offsets == offsets and raw.decode(expected) == sample
    assert raw.encode(text).ids == ids
    assert raw.encode("\n\t\tiffoo").ids == [326, 86110, 8052]
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    assert isinstance(tokenizer, PreTrainedTokenizerFast) and tokenizer.is_fast
    assert tokenizer(text).input_ids == ids and tokenizer.decode(ids) == text
    assert not list(directory.glob("*.py"))
    with tempfile.TemporaryDirectory() as temp:
        tokenizer.save_pretrained(temp)
        reloaded = AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)
        assert reloaded.encode(text) == ids and len(reloaded) == size
        assert reloaded.encode(probe) == probe_ids and reloaded.decode(probe_ids) == expected_text
        row = reloaded(sample, return_offsets_mapping=True)
        assert row.input_ids == expected and row.offset_mapping == offsets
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

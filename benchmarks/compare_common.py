"""Shared models and content-only encoding for the external comparisons."""

from pathlib import Path

from tokenizers import Tokenizer

from rai_superbpe import DEFAULT, UNICODE, SuperBPE, display_name
from rai_superbpe.names import RELEASE, label_for

from .common import ROOT
from .parallel import PARENT, RAI128, encode
from .parallel_inputs import REFS, reference
from .public import candidate
from .romanian_pairs import LOCAL

DEST = ROOT / "reports/leaderboards"
CONTROL = (
    "neurograf-80k",
    "rai-300m-bpe-32k",
    "gemma-2-256k",
    "salamandra-2b-256k",
    "eurollm-9b",
    "llama-3-8b",
    "qwen3-152k",
    "gemma4",
    "mistral-tekken-131k",
    "deepseek",
    "o200k",
)
ROSTER = (*LOCAL, *CONTROL)
SHOW = (DEFAULT, UNICODE, "ro70-both-A", RELEASE, PARENT, RAI128, *CONTROL)
__all__ = [
    "CONTROL",
    "DEST",
    "ROSTER",
    "SHOW",
    "decode",
    "encode",
    "get_tokenizer",
    "name",
    "short",
    "unknown_ids",
]


def name(key):
    if key in REFS:
        return REFS[key]["name"]
    return "RAI BPE 96k (released)" if key == RELEASE else display_name(key)


def short(key):
    """Short labels for figures. Identify different recipes even for the same merge budget."""
    if key in REFS:
        return name(key)
    if key == RELEASE:
        return "RAI BPE 96k"
    if key == PARENT:
        return "BPE 96k (matched)"
    if key == RAI128:
        return "RAI BPE 128k"
    if key == "neurograf-80k-mapped":
        return "Neurograf 80k · Romanian mapping"
    if key == "ro70-digits":
        return "BPE 96k · 70% digits"
    if key in ("early-bpe-64k-ro70", "early-bpe-128k-ro70"):
        return label_for(key).title + " · 70% standard"
    label = label_for(key)
    if key in LOCAL and key.endswith(("-A", "-B", "-C")):
        return f"{label.title} · {label.mixture.split()[0]} " + (
            "standard" if "baseline" in key else "digits + hyphens"
        )
    return label.title


def get_tokenizer(key, external_dir=ROOT / "external", inputs=ROOT / "out/parallel-inputs"):
    if key in REFS:
        return reference(key, Path(inputs))
    return candidate(key, Path(external_dir))


def decode(tok, ids):
    if isinstance(tok, (SuperBPE, Tokenizer)):
        return tok.decode(ids, skip_special_tokens=False)
    return tok.decode(ids)


def unknown_ids(tok):
    """Only declared unknown markers. Ordinary tokens in an ordinary tiktoken encoding are bytes."""
    if not isinstance(tok, (SuperBPE, Tokenizer)):
        return set()
    model = getattr(tok, "base", tok).model
    markers = {"<unk>", "[UNK]", getattr(model, "unk_token", None)}
    return {i for token in markers if token and (i := tok.token_to_id(token)) is not None}

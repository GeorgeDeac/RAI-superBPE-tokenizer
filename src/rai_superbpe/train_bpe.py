"""Fit the four RAI byte-level BPE variants and recover merge-order prefixes."""

from __future__ import annotations

import json
from collections.abc import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from .text import CEDILLA_TO_COMMA

# RAI split rule, control layout and normalization adapted from pax-k/rai (Apache-2.0).
VARIANTS = ("standard", "digits", "hyphen", "both")
N_SPECIAL = 128
MIN_VOCAB = N_SPECIAL + 256
_NAMED = (
    "<|begin_of_text|>", "<|end_of_text|>", "<|pad|>", "<|im_start|>", "<|im_end|>",
    "<tools>", "</tools>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<think>", "</think>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
)
SPECIAL_TOKENS = _NAMED + tuple(f"<|reserved_{i}|>" for i in range(N_SPECIAL - len(_NAMED)))


def split_pattern(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown BPE variant {variant!r}")
    words = r"[^\r\n\p{L}\p{N}]?\p{L}+"
    if variant in ("hyphen", "both"):
        words += r"(?:-\p{L}+)*"
    digits = r"\p{N}{1,3}" if variant in ("digits", "both") else r"\p{N}"
    return words + "|" + digits + r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def _tokenizer(variant: str) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    # Repeat NFC and cedilla mapping to handle an additional combining cedilla.
    steps = [normalizers.NFC()] + [normalizers.Replace(a, b) for a, b in CEDILLA_TO_COMMA.items()]
    tok.normalizer = normalizers.Sequence(steps * 2)
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(split_pattern(variant)), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def check_vocab(tok: Tokenizer) -> None:
    vocab = tok.get_vocab()
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("Expected contiguous token IDs")
    if any(vocab.get(token) != i for i, token in enumerate(SPECIAL_TOKENS)):
        raise ValueError("Expected RAI control IDs 0–127")
    if {t for t, i in vocab.items() if N_SPECIAL <= i < MIN_VOCAB} != set(pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError("Expected all 256 byte symbols at IDs 128–383")


def fit_bpe(texts: Iterable[str], vocab_size: int, variant: str = "standard", *,
            min_frequency: int = 2, identity_template: bool = False) -> Tokenizer:
    """Train in one pass over documents. Fail if the requested budget cannot be filled."""
    if vocab_size < MIN_VOCAB or min_frequency < 1:
        raise ValueError(f"Need vocab_size >= {MIN_VOCAB} and min_frequency >= 1")
    tok = _tokenizer(variant)
    tok.train_from_iterator(texts, trainer=trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    ))
    if tok.get_vocab_size() != vocab_size:
        raise ValueError(f"BPE reached {tok.get_vocab_size()} of {vocab_size} tokens. "
                         "Add documents, lower the vocabulary size or reduce min_frequency.")
    if identity_template:
        # Match the released BPE 96k (70% Romanian, standard), including its pair type IDs.
        tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B:1")
    check_vocab(tok)
    return tok


def prefix(parent: Tokenizer, cutoff: int) -> tuple[Tokenizer, list[tuple[int, ...]]]:
    """Return a BPE prefix and an exact parent-ID to prefix-ID expansion table."""
    check_vocab(parent)
    spec = json.loads(parent.to_str())
    model = spec["model"]
    if (model["type"] != "BPE" or model["dropout"] or model["ignore_merges"]
            or spec["padding"] or spec["truncation"] or (spec["decoder"] or {}).get("type") != "ByteLevel"):
        raise ValueError("Expected a deterministic RAI byte-level BPE without truncation or padding")
    if not any(spec["pre_tokenizer"] == json.loads(_tokenizer(v).to_str())["pre_tokenizer"] for v in VARIANTS):
        raise ValueError("Expected a supported RAI pre-tokenizer")
    if [t["content"] for t in spec["added_tokens"] if t["special"]] != list(SPECIAL_TOKENS):
        raise ValueError("Expected all RAI controls to be marked special")
    vocab, merges = model["vocab"], model["merges"]
    if len(merges) != len(vocab) - MIN_VOCAB or len(vocab) != parent.get_vocab_size():
        raise ValueError("Expected exactly one BPE merge per learned ID")
    if not MIN_VOCAB <= cutoff <= len(vocab):
        raise ValueError(f"Cutoff must be between {MIN_VOCAB} and {len(vocab)}")
    parts = [(i,) for i in range(cutoff)]
    for i, (left, right) in enumerate(merges, MIN_VOCAB):
        a, b = vocab[left], vocab[right]
        if vocab.get(left + right) != i or min(a, b) < N_SPECIAL or max(a, b) >= i:
            raise ValueError(f"Parent ID {i} does not follow BPE merge order")
        if i >= cutoff:
            parts.append(parts[a] + parts[b])
    model["vocab"] = {s: i for s, i in vocab.items() if i < cutoff}
    model["merges"] = merges[:cutoff - MIN_VOCAB]
    return Tokenizer.from_str(json.dumps(spec, ensure_ascii=False)), parts

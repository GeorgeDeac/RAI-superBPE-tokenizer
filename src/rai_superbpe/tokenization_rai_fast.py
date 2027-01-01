"""Transformers fast API with exact SuperBPE boundaries and byte offsets.

The native Encoding objects support alignment, truncation, padding and overflow.
Tokenizers cannot serialize a custom PreTokenizer. Keep the two trained stages
and reconstruct the bridge at load time, including in portable Hub exports.
"""
from collections.abc import Sequence
import json
from threading import RLock

import tokenizers
from tokenizers import AddedToken, Encoding, Token, Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import BatchEncoding, PreTrainedTokenizerFast
from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy

from .tokenization_rai import RAISuperBPETokenizer, _RAIBundle, _as_tensors


# Encoding has no public constructor for an already tokenized row. Use its
# in-memory state format only on tested versions, never with external state.
# Other versions go through the public Tokenizers callback below.
_PACKED = tokenizers.__version__ in {"0.23.2", "0.23.3", "0.23.3+superbpe.1", "0.23.3+superbpe.2"}


def _pack(engine, ids, first):
    """Construct one native alignment in bulk, in original character coordinates."""
    groups, spans = first.word_ids, engine._offsets(first)
    words, offsets = [], []
    start = word = 0
    for idx in ids:
        end = start + engine._widths[idx]
        words.append(word)
        offsets.append((spans[start][0], spans[end - 1][1]))
        if end < len(groups) and groups[end - 1] != groups[end]:
            word += 1
        start = end
    if start != len(groups):
        raise ValueError("Stage-2 length does not match stage 1")
    zeros = [0] * len(ids)
    state = dict(ids=ids, type_ids=zeros, tokens=list(map(engine._surface.__getitem__, ids)),
                 words=words, offsets=offsets, special_tokens_mask=zeros,
                 attention_mask=[1] * len(ids), overflowing=[], sequence_ranges={})
    enc = Encoding()
    enc.__setstate__(json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode())
    return enc


class _Alignments(Sequence):
    """Materialize only rows requested by BatchEncoding's fast lookup methods."""

    def __init__(self, engine, rows, lengths, limit, stride, truncate, pad, pad_id, pad_token):
        self.engine = engine
        self.rows = rows
        self.lengths = lengths
        self.limit, self.stride, self.truncate = limit, stride, truncate
        self.pad, self.pad_id, self.pad_token = pad, pad_id, pad_token

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        row = self.rows[i]
        if isinstance(row, Encoding):
            return row
        ids, source = row
        # Without offsets the fast ID-only pass keeps just the text. Reconstruct
        # stage-one spans on demand. Offset batches already have them.
        first = (self.engine._raw.encode(source, add_special_tokens=False)
                 if isinstance(source, str) else source)
        enc = _pack(self.engine, ids, first)
        if self.limit is not None and len(enc) > self.limit:
            enc.truncate(self.limit, stride=self.stride, direction=self.truncate)
            # The stock postprocessor assigns sequence IDs to overflow rows too.
            enc = processors.TemplateProcessing().process(enc)
        else:
            enc.set_sequence_id(0)
        if self.pad:
            enc.pad(self.lengths[i], direction=self.pad, pad_id=self.pad_id, pad_token=self.pad_token)
        self.rows[i] = enc
        return enc

    def __reduce__(self):
        # DataLoader workers must never pickle the tokenizer or a pending callback.
        return list, (list(self),)


def _slices(text, cuts, start, stop, origin=0):
    """Bound rescanning of UTF-8 by slicing long documents in balanced pieces."""
    if stop - start <= 64:
        left = 0
        for i in range(start, stop):
            right = cuts[i] - origin
            yield text[left:right]
            left = right
        return
    mid = (start + stop) // 2
    pivot = cuts[mid - 1]
    yield from _slices(text[:pivot - origin], cuts, start, mid, origin)
    yield from _slices(text[pivot - origin:], cuts, mid, stop, pivot)


class _TwoStage:
    """Pass the actual trained IDs to tokenizers, including split UTF-8 bytes."""

    def __init__(self, engine):
        self.engine = engine

    def pre_tokenize(self, pre):
        # The outer tokenizer has already normalized, preserving the mapping
        # to original characters. The two trained passes see normalized text.
        engine = self.engine
        groups = []

        def split(_, text):
            first = engine._normalized.encode(str(text), add_special_tokens=False)
            ids = engine._second([first])[0]
            words, offsets = first.word_ids, engine._offsets(first)
            cuts = []
            start = end = 0
            for i, idx in enumerate(ids):
                end += engine._widths[idx]
                if end < len(words) and words[end - 1] == words[end]:
                    continue
                # A cross-word merge joins the touched pre-tokenizer groups.
                # Never cut a multi-byte character at an internal byte token.
                cuts.append(offsets[end - 1][1])
                groups.append(ids[start:i + 1])
                start = i + 1
            return list(_slices(text, cuts, 0, len(cuts)))

        pre.split(split)
        rows = iter(groups)

        def emit(_):
            row = []
            offset = 0
            for idx in next(rows):
                end = offset + len(engine._pieces[idx])
                row.append(Token(idx, engine.id_to_token(idx), (offset, end)))
                offset = end
            return row

        pre.tokenize(emit)


class RAISuperBPETokenizerFast(_RAIBundle, PreTrainedTokenizerFast):
    """Fast alignment APIs over the original two-pass tokenizer."""

    slow_tokenizer_class = RAISuperBPETokenizer
    can_save_slow_tokenizer = True
    __slots__ = ("_lock", "_tokenizer")

    @classmethod
    def convert_to_native_format(cls, trust_remote_code=False, **kwargs):
        # The bundle is already in its trained format. Never infer a different
        # tokenizer from a stray tokenizer.json in a model directory.
        return kwargs

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        kwargs.setdefault("runtime_backend", "portable")
        return super().from_pretrained(*args, **kwargs)

    def _prepare_backend(self, kwargs):
        for key in ("tokenizer_object", "post_processor", "vocab", "merges"):
            if kwargs.get(key) is not None:
                raise ValueError(f"{key} cannot override the trained SuperBPE stages")
        kwargs["split_special_tokens"] = True
        kwargs["backend"] = "tokenizers"
        self._build_backend(list(kwargs["added_tokens_decoder"].values()))

    def _build_backend(self, controls):
        if self.engine.backend == "rust":
            self._tokenizer = self.engine._rust_tokenizer()
            self._lock = RLock()
            return
        # All input spans have tokens before WordLevel runs. The vocabulary
        # supplies the original surfaces, conversion between IDs and pieces,
        # and a fail-closed lookup for any accidentally unhandled span.
        backend = Tokenizer(models.WordLevel(self.engine.get_vocab()))
        backend.normalizer = self.engine.base.normalizer
        backend.decoder = decoders.ByteLevel()
        backend.add_special_tokens(controls)
        backend.encode_special_tokens = True
        backend.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(_TwoStage(self.engine))
        self._tokenizer = backend
        self._lock = RLock()

    def encode_batch_fast(self, texts):
        """Return literal IDs only, skipping native alignment object construction."""
        if isinstance(texts, str):
            raise TypeError("Pass a batch of strings")
        return self.engine.raw_batch(list(texts))

    def encode(self, text, text_pair=None, add_special_tokens=True, **kwargs):
        if isinstance(text, str) and text_pair is None and not kwargs:
            return self.engine.raw_batch([text])[0]
        return super().encode(text, text_pair=text_pair, add_special_tokens=add_special_tokens, **kwargs)

    def _plain_batch(self, text, *, padding_strategy=PaddingStrategy.DO_NOT_PAD,
                     truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
                     max_length=None, stride=0, pad_to_multiple_of=None, padding_side=None,
                     return_attention_mask=None, return_token_type_ids=None, return_tensors=None,
                     return_offsets_mapping=False, return_special_tokens_mask=False,
                     return_length=False, verbose=True, **kwargs):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        limit = max_length if truncation_strategy != TruncationStrategy.DO_NOT_TRUNCATE else None
        if limit is not None and (limit <= 0 or not 0 <= stride < limit):
            raise ValueError("max_length must be positive and greater than stride")
        if return_offsets_mapping:
            encoded = self.engine.encode_batch(texts, literal=True)
            rows = [(row.ids, row._base) for row in encoded]
        else:
            rows = list(zip(self.engine.raw_batch(texts), texts, strict=True))
        side = padding_side or self.padding_side
        windows = []
        for i, (ids, _) in enumerate(rows):
            if limit is not None and len(ids) > limit and truncation_strategy == TruncationStrategy.ONLY_SECOND:
                raise ValueError("No second sequence to truncate")
            span = slice(-limit, None) if limit and self.truncation_side == "left" else slice(limit)
            # Keep the native alignment independent of callers editing input_ids.
            item = {"input_ids": ids[span]}
            size = len(item["input_ids"])
            if return_offsets_mapping:
                item["offset_mapping"] = encoded[i].offsets[span]
            if return_token_type_ids:
                item["token_type_ids"] = [0] * size
            if return_special_tokens_mask:
                item["special_tokens_mask"] = [0] * size
            self._eventual_warn_about_too_long_sequence(item["input_ids"], max_length, verbose)
            windows.append(item)
        data = self.pad(windows, padding=padding_strategy.value, max_length=max_length,
                        pad_to_multiple_of=pad_to_multiple_of, padding_side=side,
                        return_attention_mask=return_attention_mask, verbose=False).data
        lengths = [len(seq) for seq in data["input_ids"]]
        if return_length:
            data["length"] = lengths.copy()
        if single and return_tensors is None:
            data = {k: v[0] if isinstance(v[0], list) else v for k, v in data.items()}
        pad = side if padding_strategy != PaddingStrategy.DO_NOT_PAD else None
        alignments = _Alignments(self.engine, rows, lengths, limit, stride, self.truncation_side,
                                 pad, self.pad_token_id, self.pad_token)
        batch = BatchEncoding(data, encoding=alignments, n_sequences=1)
        if return_tensors is not None:
            if return_tensors in ("tf", "jax"):
                batch.data = _as_tensors(batch, return_tensors).data
            else:
                batch.convert_to_tensors(return_tensors)
        return batch

    def _encode_plus(self, text, text_pair=None, *, is_split_into_words=False,
                     return_tensors=None, **kwargs):
        if is_split_into_words:
            raise ValueError("Pass original strings. SuperBPE merges across words and preserves whitespace.")
        if isinstance(text, (list, tuple)) and not text:
            raise ValueError("An input batch must contain at least one string")
        if kwargs.get("_rai_marker") is not None or (
                isinstance(text, (list, tuple)) and all(isinstance(i, int) for i in text)):
            # Use explicit template controls. Never retokenize a rendered chat.
            return super()._encode_plus(text, text_pair, return_tensors=return_tensors, **kwargs)
        if kwargs.get("return_overflowing_tokens") and kwargs.get("max_length") is not None:
            if not 0 <= kwargs.get("stride", 0) < kwargs["max_length"]:
                raise ValueError("stride must be smaller than max_length")
        if (self.engine.backend != "rust" and _PACKED and text_pair is None and not kwargs.get("return_overflowing_tokens")
                and (isinstance(text, str) or (isinstance(text, (list, tuple))
                                             and all(isinstance(s, str) for s in text)))):
            return self._plain_batch(text, return_tensors=return_tensors, **kwargs)
        kwargs["split_special_tokens"] = True
        kwargs.pop("sanitize_control_tokens", None)
        extra = return_tensors in ("tf", "jax")
        # Transformers mutates padding and truncation on the shared backend.
        with self._lock:
            batch = PreTrainedTokenizerFast._encode_plus(
                self, text, text_pair, return_tensors="np" if extra else return_tensors, **kwargs)
        if extra:
            batch.data = _as_tensors(batch, return_tensors).data
        return batch

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_tokenizer", None)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._build_backend([AddedToken(self.engine.id_to_token(i), normalized=False, special=True)
                             for i in range(128)])

"""Lossless single-ID transport for X positions, including ChatML controls."""
from bisect import bisect_left, bisect_right
import json
from operator import index
from pathlib import Path
from types import SimpleNamespace

from tokenizers import AddedToken
from transformers import BatchEncoding, PreTrainedTokenizer

from rai_superbpe import B96
from rai_superbpe.tokenization_rai import RAISuperBPETokenizer
from ..compositional import Position, resolve_base
from ..xcodec import XTokenizer
from ..xstream import XStream


def pack(fields, sizes):
    """Mixed radix with the base in the low digits. Works on ints or tensors."""
    b, e, s, m = fields
    vocab, endings, shapes, _ = sizes
    return b + vocab * (e + endings * (s + shapes * m))


def unpack(ids, sizes):
    """Leave the high digit unbounded so invalid IDs never wrap around."""
    vocab, endings, shapes, _ = sizes
    mods = ids // vocab
    rest = mods // endings
    return Position(ids % vocab, mods % endings, rest % shapes, rest // shapes)


def _saved_base(config, spec):
    """Verify the two HF vocabulary fields and the separately saved policy."""
    if config.get("model_type") != "rai-superbpe-x" or config.get("tokenizer_spec") != spec:
        raise ValueError("Expected an X Transformers export with its matching X specification")
    vocab = config["model"]["vocab_size"]
    base = resolve_base(config.get("base_name"), vocab)
    return resolve_base(base, config.get("vocab_size", vocab))


class _PackedEngine:
    """Expose the pieces needed by the RAI batching and marked ChatML paths."""

    def __init__(self, codec):
        self.codec = codec
        self.sizes = (len(codec.pieces), *codec.sizes)
        self.get_vocab = codec.b.get_vocab
        self.get_vocab_size = codec.b.get_vocab_size

    def _piece(self, idx):
        if 0 <= idx < 128:
            return self.codec.pieces[idx]
        return self.codec.piece(unpack(idx, self.sizes))

    def id_to_token(self, idx):
        if idx < self.sizes[0]:
            return self.codec.b.id_to_token(idx)
        self._piece(idx)
        # This delimiter is outside the ByteLevel alphabet. Equal surface
        # bytes from different compositions must remain distinct tokens.
        return f"⟨X{idx}⟩"

    def token_to_id(self, token):
        if token.startswith("⟨X") and token.endswith("⟩"):
            idx = int(token[2:-1])
            if self.id_to_token(idx) == token:
                return idx
            raise ValueError("Invalid packed X token")
        return self.codec.b.token_to_id(token)

    def decode(self, ids, skip_special_tokens=False):
        pieces = (self._piece(i) for i in ids if not (skip_special_tokens and 0 <= i < 128))
        # UTF-8 fragments can span positions. Replacement is only needed
        # when a caller slices a sequence through a code point.
        return b"".join(pieces).decode(errors="replace")

    def raw_batch(self, texts):
        return [[pack(p, self.sizes) for p in row] for row in self.codec.encode_batch(texts)]

    def encode_batch(self, texts, *, literal):
        """Use byte boundaries for offsets, including overlapping byte fragments."""
        out = []
        for text, row in zip(texts, self.codec.encode_batch(texts), strict=True):
            boundaries = [0]
            for char in text:
                boundaries.append(boundaries[-1] + len(char.encode()))
            ids, offsets, start = [], [], 0
            for pos in row:
                end = start + len(self.codec.piece(pos))
                ids.append(pack(pos, self.sizes))
                offsets.append((bisect_right(boundaries, start) - 1, bisect_left(boundaries, end)))
                start = end
            out.append(SimpleNamespace(ids=ids, offsets=offsets))
        return out


class XHFTokenizer(RAISuperBPETokenizer):
    """RAI's HF tokenizer interface with X's literal codec and a local spec."""

    _auto_class = None  # Local registration only. No copied Python modules.
    vocab_files_names = {"x_spec_file": "x_spec.json"}

    @classmethod
    def from_rai(cls, name=None, **kwargs):
        if name is not None and kwargs.setdefault("base_name", name) != name:
            raise ValueError("Conflicting X tokenizer base")
        return cls(**kwargs)

    def _codec(self, spec):
        return XTokenizer(spec, base_name=self.base_name)

    def __init__(self, spec=None, *, x_spec_file=None, base_name=None, base_vocab_size=None, chat_template=None,
                 padding_side="left", truncation_side="right", **kwargs):
        if kwargs.pop("aligned", False):
            raise ValueError("X uses the original unaligned B IDs")
        if x_spec_file:
            saved = json.loads(Path(x_spec_file).read_bytes())
            if spec is not None and spec != saved:
                raise ValueError("Conflicting X tokenizer specifications")
            spec = saved
            config = Path(x_spec_file).with_name("config.json")
            if config.is_file():
                saved_base = _saved_base(json.loads(config.read_bytes()), spec)
                if base_name is not None and saved_base != base_name:
                    raise ValueError("Conflicting X model and tokenizer bases")
                base_name = saved_base
            elif base_name is None and base_vocab_size is None and kwargs.get("name_or_path"):
                # Tokenizer-only exports predating base metadata always used B96.
                base_name = B96
        elif spec is None and kwargs.get("name_or_path"):
            raise ValueError("Missing x_spec.json in X tokenizer directory")
        self.base_name = resolve_base(base_name, base_vocab_size)
        self.engine = _PackedEngine(self._codec(spec))
        self.spec = self.engine.codec.spec
        controls = [self.engine.id_to_token(i) for i in range(128)]
        for idx, token in kwargs.pop("added_tokens_decoder", {}).items():
            if not 0 <= int(idx) < 128 or str(token) != controls[int(idx)]:
                raise ValueError("Unexpected token in fixed X vocabulary")
        for key, value in zip(("bos_token", "eos_token", "pad_token"), controls[:3], strict=True):
            if str(kwargs.pop(key, value)) != value:
                raise ValueError(f"{key} must be {value} for X")
            kwargs[key] = value
        for key in ("is_local", "local_files_only", "trust_remote_code", "auto_map"):
            kwargs.pop(key, None)
        kwargs.update(
            extra_special_tokens=controls[3:], special_tokens_pattern="none", sanitize_control_tokens=True,
            added_tokens_decoder={i: AddedToken(t, normalized=False, special=True) for i, t in enumerate(controls)},
        )
        if chat_template is None:
            from inspect import getfile
            template = Path(getfile(RAISuperBPETokenizer)).with_name("chat_template.jinja")
            chat_template = template.read_text(encoding="utf-8")
        # The parent constructor would open a second B bundle and install
        # its standalone Hub export settings. X uses the installed catalog.
        PreTrainedTokenizer.__init__(self, base_name=self.base_name, base_vocab_size=self.vocab_size,
                                    chat_template=chat_template, padding_side=padding_side,
                                    truncation_side=truncation_side, **kwargs)

    def pack(self, pos):
        """Convert one valid position, including an unmodified control, to an ID."""
        pos = Position(*map(index, pos))
        if not (0 <= pos.base < 128 and not any(pos[1:])):
            self.engine.codec.piece(pos)
        return pack(pos, self.engine.sizes)

    def unpack(self, idx):
        """Validate one transport ID and recover its four fields."""
        idx = index(idx)
        self.engine._piece(idx)
        return unpack(idx, self.engine.sizes)

    def stream(self, text=""):
        """Return the editable native position stream for literal text."""
        return XStream(self.engine.codec, text)

    def stream_inputs(self, stream, delta, cache, *, device=None):
        """Crop a single unpadded cache and pack the suffix to replay."""
        import torch

        if stream.tokenizer is not self.engine.codec:
            raise ValueError("Stream belongs to a different tokenizer")
        net = getattr(cache, "_net", None)
        if net is not None and (net.base_name != self.base_name or net.spec != self.spec):
            raise ValueError("Cache belongs to a different X tokenizer")
        row = stream.positions
        if not row:
            raise ValueError("Expected a nonempty stream")
        # Replay the last position on pure truncations to recover its logits.
        keep = min(delta.keep, cache.get_seq_length(), len(row) - 1)
        cache.crop(keep)
        suffix = [pack(p, self.engine.sizes) for p in row[keep:]]
        return BatchEncoding({"input_ids": torch.tensor([suffix], device=device),
                              "attention_mask": torch.ones((1, len(row)), dtype=torch.long, device=device)})

    save_pretrained = PreTrainedTokenizer.save_pretrained

    def _save_pretrained(self, save_directory, file_names, **kwargs):
        return (*file_names, *self.save_vocabulary(save_directory, kwargs.get("filename_prefix")))

    def save_vocabulary(self, save_directory, filename_prefix=None):
        path = Path(save_directory) / ((filename_prefix + "-" if filename_prefix else "") + "x_spec.json")
        path.write_text(json.dumps(self.spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return (str(path),)

    def __setstate__(self, state):
        vars(self).update(state)
        self.base_name = state.get("base_name", B96)
        self.engine = _PackedEngine(self._codec(self.spec))

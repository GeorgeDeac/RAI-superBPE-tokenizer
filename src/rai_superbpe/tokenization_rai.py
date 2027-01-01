"""Transformers adapter for complete RAI SuperBPE bundles.

The same module is copied by save_pretrained into standalone AutoTokenizer
exports. Only the from_rai factory needs the installed package's catalog.
"""
from importlib import import_module
import json
from pathlib import Path
import shutil

from tokenizers import AddedToken
from transformers import BatchEncoding, PreTrainedTokenizer
from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy

from .runtime import SuperBPE, _BUNDLE_FILES, _bundle_digests, _data_folder, _repair_digests, _sha
from .stream import TokenStream
from .rai_chat import RAIChatMixin, chat_batch


def _as_tensors(batch, kind):
    """Transformers 5 handles PyTorch, NumPy and MLX. Load other frameworks on demand."""
    if kind in ("tf", "jax"):
        convert = (import_module("jax.numpy").asarray if kind == "jax"
                   else import_module("tensorflow").convert_to_tensor)
        return BatchEncoding({k: convert(v) for k, v in batch.items()})
    return batch.convert_to_tensors(kind)


def _python_ids(ids):
    # Transformers' to_py_obj does not recognize all eager tensor backends.
    if hasattr(ids, "tolist"):
        return ids.tolist()
    if hasattr(ids, "numpy"):
        return ids.numpy().tolist()
    return ids


class _RAIBundle(RAIChatMixin):
    """Two-stage tokenizer with a fixed vocabulary and literal plain-text inputs."""

    # Datasets fingerprints __dict__ directly. Keep the unpickleable engine
    # in a slot and retain the bundle digests and settings in __dict__.
    __slots__ = ("engine",)
    model_input_names = ["input_ids", "attention_mask"]
    vocab_files_names = _BUNDLE_FILES
    padding_side = "left"

    @classmethod
    def from_rai(cls, name=None, *, normalization="romanian", **kwargs):
        """Open a verified SuperBPE from the installed RAI catalog."""
        from . import DEFAULT, _verified_path

        folder = _verified_path(DEFAULT if name is None else name)
        if not (_data_folder(folder) / "stage1.json").is_file():
            raise ValueError("Expected a SuperBPE bundle. Use rai_superbpe.load for single-stage BPE.")
        return cls(manifest_file=folder / "manifest.json", normalization=normalization, **kwargs)

    def __init__(self, manifest_file=None, *, aligned=False, runtime_backend="auto", bundle_sha256=None,
                 normalization="romanian", repair_boundaries=False, chat_template=None,
                 padding_side="left", truncation_side="right", **kwargs):
        if not manifest_file:
            raise ValueError("RAI SuperBPE requires manifest.json, stage1.json and rules.tsv")
        self._folder = Path(manifest_file).absolute().parent
        self.aligned = aligned
        self.runtime_backend = runtime_backend
        self.normalization = normalization
        self.engine = SuperBPE(self._folder, aligned=aligned, backend=runtime_backend, normalization=normalization,
                               repair_boundaries=repair_boundaries)
        self._digests = _bundle_digests(self._folder, bundle_sha256)
        saved_digests = self._digests
        if repair_boundaries:
            kwargs["repair_boundaries"] = True
            saved_digests = _repair_digests(self._digests)
        if chat_template is None:
            template = self._folder / "chat_template.jinja"
            if not template.exists():
                template = Path(__file__).with_name("chat_template.jinja")
            chat_template = template.read_text(encoding="utf-8")

        # The 128 control IDs belong to the vocabulary. Register them without
        # growing the embedding table or trusting markers in ordinary strings.
        controls = [self.engine.id_to_token(i) for i in range(128)]
        for idx, token in kwargs.pop("added_tokens_decoder", {}).items():
            if not 0 <= int(idx) < 128 or str(token) != controls[int(idx)]:
                raise ValueError("Unexpected added token in fixed RAI vocabulary")
        for key, value in zip(("bos_token", "eos_token", "pad_token"), controls[:3], strict=True):
            if str(kwargs.pop(key, value)) != value:
                raise ValueError(f"{key} must be {value} for RAI")
            kwargs[key] = value
        for key in (*self.vocab_files_names, "tokenizer_file", "tokenizer_config_file", "added_tokens_file",
                    "special_tokens_map_file", "is_local", "local_files_only", "trust_remote_code",
                    "auto_map", "additional_special_tokens"):
            kwargs.pop(key, None)
        kwargs["extra_special_tokens"] = controls[3:]
        kwargs["added_tokens_decoder"] = {
            i: AddedToken(t, normalized=False, special=True) for i, t in enumerate(controls)
        }
        # vLLM's text-prefix cache must preserve the tagged ChatML path.
        # Encoding a rendered string would turn trusted control IDs into text.
        kwargs["sanitize_control_tokens"] = True
        kwargs["special_tokens_pattern"] = "none"
        self._prepare_backend(kwargs)
        super().__init__(aligned=aligned, bundle_sha256=saved_digests, normalization=normalization,
                         chat_template=chat_template, padding_side=padding_side,
                         truncation_side=truncation_side, **kwargs)

    def _prepare_backend(self, kwargs):
        """Only the fast adapter needs an additional tokenizers.Tokenizer."""

    @property
    def vocab_size(self):
        return self.engine.get_vocab_size()

    def get_vocab(self):
        return self.engine.get_vocab()

    def add_special_tokens(self, special_tokens_dict, replace_extra_special_tokens=True):
        # The base method assigns special-token roles before calling _add_tokens.
        # Reject changes up front so an error cannot leave a broken pad or EOS.
        for key, value in special_tokens_dict.items():
            if key not in self.special_tokens_map or self.special_tokens_map[key] != value:
                raise ValueError("RAI has fixed special tokens")
        return 0

    def _add_tokens(self, new_tokens, special_tokens=False):
        for token in new_tokens:
            idx = self.engine.token_to_id(str(token))
            if idx is None or (special_tokens and idx >= 128):
                raise ValueError("RAI has a fixed vocabulary. Train a new bundle to add tokens.")
        return 0

    def _convert_token_to_id(self, token):
        return self.engine.token_to_id(token)

    def _convert_id_to_token(self, index):
        return self.engine.id_to_token(index)

    def convert_tokens_to_string(self, tokens):
        return self.engine.decode(self.convert_tokens_to_ids(tokens), skip_special_tokens=False)

    def decode(self, token_ids, skip_special_tokens=False, **kwargs):
        return super().decode(_python_ids(token_ids), skip_special_tokens=skip_special_tokens, **kwargs)

    def batch_decode(self, sequences, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        return super().batch_decode(_python_ids(sequences), skip_special_tokens=skip_special_tokens,
                                    clean_up_tokenization_spaces=clean_up_tokenization_spaces, **kwargs)

    def _decode(self, token_ids, skip_special_tokens=False, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self.engine.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def tokenize(self, text, pair=None, **kwargs):
        return self.convert_ids_to_tokens(self.encode(text, text_pair=pair, **kwargs))

    def encode_plus(self, text, text_pair=None, **kwargs):
        """Compatibility alias for callers using the pre-v5 Transformers API."""
        return self(text, text_pair=text_pair, **kwargs)

    def batch_encode_plus(self, batch_text_or_text_pairs, **kwargs):
        return self(batch_text_or_text_pairs, **kwargs)

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        return [int(i < 128) for i in list(token_ids_0) + list(token_ids_1 or [])]

    def stream(self, text="") -> TokenStream:
        """Share the exact append and KV rollback implementation with the native API."""
        return self.engine.stream(text)

    def stream_inputs(self, stream, delta, cache, *, device=None):
        """Crop a single full-history cache and prepare the uncached suffix for a forward pass."""
        if stream.tokenizer is not self.engine:
            raise ValueError("Stream belongs to a different tokenizer")
        torch = import_module("torch")
        suffix = stream.update_cache(delta, cache)
        start = int(cache.get_seq_length())
        end = start + len(suffix)
        return BatchEncoding({
            "input_ids": torch.tensor([suffix], dtype=torch.long, device=device),
            "attention_mask": torch.ones((1, end), dtype=torch.long, device=device),
            "position_ids": torch.arange(start, end, dtype=torch.long, device=device)[None],
        })

    def pad(self, encoded_inputs, padding=True, max_length=None, pad_to_multiple_of=None,
            padding_side=None, return_attention_mask=None, return_tensors=None, verbose=True):
        extra = return_tensors in ("tf", "jax")
        batch = super().pad(encoded_inputs, padding=padding, max_length=max_length,
                            pad_to_multiple_of=pad_to_multiple_of, padding_side=padding_side,
                            return_attention_mask=return_attention_mask, verbose=verbose,
                            return_tensors=None if extra else return_tensors)
        return _as_tensors(batch, return_tensors) if extra else batch

    def _pad(self, encoded_inputs, *args, **kwargs):
        padded = super()._pad(encoded_inputs, *args, **kwargs)
        side = kwargs.get("padding_side") or self.padding_side
        for key, value in (("offset_mapping", (0, 0)), ("assistant_masks", 0)):
            if key in padded:
                extra = [value] * (len(padded["input_ids"]) - len(padded[key]))
                padded[key] = extra + padded[key] if side == "left" else padded[key] + extra
        return padded

    def _rows(self, texts, offsets, marker, assistant_mask):
        if marker is not None:
            return chat_batch(self.engine, texts, marker, offsets, assistant_mask)
        if not all(isinstance(s, str) for s in texts):
            raise TypeError("Pass strings, a batch of strings, or a batch of string pairs")
        if offsets:
            return [{"input_ids": r.ids, "offset_mapping": r.offsets}
                    for r in self.engine.encode_batch(texts, literal=True)]
        return [{"input_ids": ids} for ids in self.engine.raw_batch(texts)]

    def _encode_plus(self, text, text_pair=None, add_special_tokens=True,
                     padding_strategy=PaddingStrategy.DO_NOT_PAD,
                     truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
                     max_length=None, stride=0, is_split_into_words=False,
                     pad_to_multiple_of=None, padding_side=None, return_tensors=None,
                     return_token_type_ids=None, return_attention_mask=None,
                     return_overflowing_tokens=False, return_special_tokens_mask=False,
                     return_offsets_mapping=False, return_length=False, verbose=True,
                     _rai_marker=None, _rai_assistant=False, **kwargs):
        # Like the released tokenizer, plain text has no implicit BOS/EOS.
        if is_split_into_words:
            raise ValueError("Pass original strings. SuperBPE merges across words and preserves whitespace.")
        batched = isinstance(text, (list, tuple))
        if batched and not text:
            raise ValueError("An input batch must contain at least one string")
        if batched and all(isinstance(x, int) for x in text):
            return self.prepare_for_model(list(text), pair_ids=text_pair, add_special_tokens=add_special_tokens,
                                          padding=padding_strategy, truncation=truncation_strategy,
                                          max_length=max_length, return_tensors=return_tensors,
                                          prepend_batch_axis=True, return_attention_mask=return_attention_mask,
                                          return_token_type_ids=return_token_type_ids,
                                          return_special_tokens_mask=return_special_tokens_mask)
        if batched and text_pair is None and all(isinstance(x, (list, tuple)) and len(x) == 2 for x in text):
            text, text_pair = zip(*text)
        left = list(text) if batched else [text]
        right = []
        if text_pair is not None:
            if batched != isinstance(text_pair, (list, tuple)) or (batched and len(text_pair) != len(left)):
                raise ValueError("text_pair must match the input batch")
            right = list(text_pair) if batched else [text_pair]
            if return_overflowing_tokens:
                raise ValueError("Overflow windows require single sequences")
        rows = self._rows(left + right, return_offsets_mapping, _rai_marker, _rai_assistant)
        windows = []
        for i, row in enumerate(rows[:len(left)]):
            other = rows[len(left) + i] if right else None
            if return_token_type_ids:
                row["token_type_ids"] = [0] * len(row["input_ids"])
                if other is not None:
                    other["token_type_ids"] = [1] * len(other["input_ids"])
            for part in self._windows(row, other, truncation_strategy, max_length,
                                      return_overflowing_tokens, stride):
                if return_special_tokens_mask:
                    part["special_tokens_mask"] = self.get_special_tokens_mask(part["input_ids"])
                if return_overflowing_tokens:
                    part["overflow_to_sample_mapping"] = i
                windows.append(part)

        result = self.pad(windows, padding=padding_strategy.value, max_length=max_length,
                          pad_to_multiple_of=pad_to_multiple_of, padding_side=padding_side,
                          return_attention_mask=return_attention_mask, verbose=verbose)
        if return_length:
            result["length"] = [len(seq) for seq in result["input_ids"]]
        if not (batched or return_overflowing_tokens or return_tensors):
            return BatchEncoding({k: v[0] for k, v in result.items()})
        return _as_tensors(result, return_tensors)

    def _windows(self, first, second, strategy, limit, overflow, stride):
        """Slice every field together so offsets and training masks track the retained tokens."""
        a = first["input_ids"]
        b = second["input_ids"] if second is not None else None
        total = len(a) + len(b or [])
        truncate = strategy != TruncationStrategy.DO_NOT_TRUNCATE and limit is not None
        if truncate and limit <= 0:
            raise ValueError("max_length must be positive")
        if truncate and total > limit and overflow:
            if not 0 <= stride < limit:
                raise ValueError("stride must be smaller than max_length")
            for start in range(0, total, limit - stride):
                stop = min(total, start + limit)
                span = slice(start, stop) if self.truncation_side == "right" else slice(total - stop, total - start)
                yield {k: v[span] for k, v in first.items()}
                if stop == total:
                    break
            return
        if truncate and total > limit:
            remove = total - limit
            if ((strategy == TruncationStrategy.ONLY_SECOND and len(b or []) < remove)
                    or (strategy == TruncationStrategy.ONLY_FIRST and len(a) < remove)):
                raise ValueError("Selected sequence is too short for the requested truncation")
            a, b, _ = self.truncate_sequences(a, b, remove, strategy)

        def take(seq, n):
            return seq[:n] if self.truncation_side == "right" else seq[len(seq) - n:]
        yield {k: take(v, len(a)) + (take(second[k], len(b or [])) if second is not None else [])
               for k, v in first.items()}

    def _file(self, name):
        return (self._folder if name == "manifest.json" else _data_folder(self._folder)) / name

    def _check_files(self):
        if any(_sha(self._file(name)) != digest for name, digest in self._digests.items()):
            raise ValueError("Tokenizer files changed since loading")

    def save_pretrained(self, save_directory, legacy_format=None, filename_prefix=None,
                        push_to_hub=False, **kwargs):
        """Export both stages, model-independent settings and the reviewed Python implementation."""
        if filename_prefix or legacy_format is False:
            raise ValueError("SuperBPE requires an unprefixed multi-file export")
        target = Path(save_directory)
        if (target / "tokenizer.json").exists():
            raise ValueError("Use a directory without a conflicting tokenizer.json")
        if any((target / name).exists() and name not in self._digests
               for name in self.vocab_files_names.values()):
            raise ValueError("Destination contains files from a different tokenizer layout")
        self._check_files()
        # register_for_auto_class resolves AutoTokenizer. Doing that at module
        # scope can trigger local registration before the fast class exists.
        type(self).register_for_auto_class("AutoTokenizer")
        return super().save_pretrained(target, push_to_hub=push_to_hub, **kwargs)

    def _save_pretrained(self, save_directory, file_names, **kwargs):
        # AutoTokenizer also requests config.json for offline Hub snapshots.
        # Supply tokenizer metadata only. Never replace a model's config.
        config = Path(save_directory) / "config.json"
        if not config.exists():
            config.write_text(json.dumps({"tokenizer_class": type(self).__name__}) + "\n", encoding="utf-8")
            file_names = (*file_names, str(config))
        # Transformers' default includes a nonexistent added_tokens.json and
        # omits the modules copied by custom_object_save.
        code = ("tokenization_rai.py", "runtime.py", "stream.py", "rai_chat.py")
        if self.is_fast:
            code += ("tokenization_rai_fast.py",)
        return (*file_names, *self.save_vocabulary(save_directory),
                *(str(Path(save_directory) / name) for name in code))

    def save_vocabulary(self, save_directory, filename_prefix=None):
        self._check_files()
        files = []
        for name in self._digests:
            src = self._file(name)
            dst = Path(save_directory) / ((filename_prefix + "-" if filename_prefix else "") + name)
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            files.append(str(dst))
        return tuple(files)

    def __getstate__(self):
        return vars(self).copy()

    def __setstate__(self, state):
        vars(self).update(state)
        self._check_files()
        self.normalization = state.get("normalization", "romanian")
        self.engine = SuperBPE(self._folder, aligned=self.aligned, backend=self.runtime_backend,
                               normalization=self.normalization,
                               repair_boundaries=self.init_kwargs.get("repair_boundaries", False))


class RAISuperBPETokenizer(_RAIBundle, PreTrainedTokenizer):
    """Python adapter with the original ID-only batch path."""

"""A local Transformers causal LM with a factorized X output distribution."""
from dataclasses import asdict

import torch
from transformers import GenerationMixin, PreTrainedConfig, PreTrainedModel
from transformers.generation.utils import GenerateDecoderOnlyOutput
from transformers.modeling_outputs import CausalLMOutputWithPast

from benchmarks.model import ModelConfig
from ..compositional import BASE_VOCABS, _nll, resolve_base
from ..xcodec import XTokenizer
from ..xmodel import XModel, load_checkpoint
from ..xstream import cached_hidden
from .tokenizer import pack, unpack


def _layout(config):
    return XTokenizer(config.tokenizer_spec, base_name=config.base_name)


class XConfig(PreTrainedConfig):
    model_type = "rai-superbpe-x"

    model: dict | None = None
    base_name: str | None = None
    tokenizer_spec: dict | None = None
    parallel: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    tie_word_embeddings: bool = True
    use_cache: bool = True

    def __post_init__(self, **kwargs):
        vocab = kwargs.pop("vocab_size", None)
        super().__post_init__(**kwargs)
        params = dict(self.model or {})
        self.base_name = resolve_base(self.base_name, params.get("vocab_size", vocab))
        resolve_base(self.base_name, vocab)
        if (self.tokenizer_spec is not None
                and self.tokenizer_spec.get("base_name", self.base_name) != self.base_name):
            raise ValueError("Conflicting X model and tokenizer bases")
        params.setdefault("vocab_size", BASE_VOCABS[self.base_name])
        cfg = ModelConfig(**params)
        self.model = asdict(cfg)
        self.vocab_size = cfg.vocab_size
        self.hidden_size = cfg.n_embd
        self.num_hidden_layers = cfg.n_layer
        self.num_attention_heads = cfg.n_head
        self.num_key_value_heads = cfg.n_kv_head
        self.max_position_embeddings = cfg.seq_len
        if not self.tie_word_embeddings or (self.bos_token_id, self.eos_token_id, self.pad_token_id) != (0, 1, 2):
            raise ValueError("X requires tied embeddings and the fixed B controls")


class XForCausalLM(PreTrainedModel, GenerationMixin):
    """Base logits for inspection and a joint, next-position training loss."""

    config_class = XConfig
    base_model_prefix = "model"
    _input_embed_layer = "tok_emb"
    _tied_weights_keys = {"model.lm_head.weight": "model.tok_emb.weight"}

    def __init__(self, config, *, native=None):
        super().__init__(config)
        if native is None:
            native = XModel(ModelConfig(**config.model), _layout(config), config.parallel)
        if (config.base_name != native.base_name or config.vocab_size != native.cfg.vocab_size
                or config.model != asdict(native.cfg) or config.parallel != native.parallel
                or config.tokenizer_spec is not None and config.tokenizer_spec != native.spec):
            raise ValueError("X config and decoder layout differ")
        self.model = native
        config.tokenizer_spec = native.spec
        self.sizes = (native.cfg.vocab_size, *native.sizes)
        # Transformers constructs the model on meta when reloading. The native
        # non-persistent masks would otherwise become uninitialized tensors.
        for key in ("allowed", "complete"):
            native.register_buffer(key, getattr(native, key), persistent=True)
        self.post_init()

    def init_weights(self):
        # XModel owns initialization, including the serial/parallel ablation.
        # from_checkpoint may already have loaded trained parameters here.
        self.tie_weights()

    def get_output_embeddings(self):
        return self.model.lm_head

    @classmethod
    def from_checkpoint(cls, directory):
        """Open a native X checkpoint, preserving its codec, weights and head type."""
        net, tok = load_checkpoint(directory)
        if not isinstance(net, XModel):
            raise ValueError("Expected a structured X checkpoint")
        config = XConfig(model=asdict(net.cfg), base_name=tok.base_name, tokenizer_spec=tok.spec, parallel=net.parallel)
        return cls(config, native=net).eval()

    def _positions(self, ids):
        if ids.ndim != 2 or ids.dtype not in (torch.long, torch.int32):
            raise ValueError("Expected packed integer X IDs [batch, length]")
        x = torch.stack(unpack(ids.long(), self.sizes), dim=-1)
        mark = x[..., 3]
        invalid = (mark < 0) | (mark >= self.sizes[3])
        forbidden = (x[..., 1:] != 0) & ~self.model.allowed[x[..., 0]]
        if invalid.any() or forbidden.any():
            raise ValueError("Invalid packed X position")
        return x

    def _hidden(self, x, mask):
        """Differentiable attention for padded batches, without a detached KV cache."""
        if mask is None or mask.all():
            return self.model.hidden(x)
        # Compact visible positions stably to the left. Causal attention cannot
        # read the padding now on the right. Scatter back to the caller's layout.
        order = mask.long().argsort(dim=1, descending=True, stable=True).unsqueeze(-1)
        h = self.model.hidden(x.gather(1, order.expand_as(x)))
        return torch.zeros_like(h).scatter(1, order.expand_as(h), h).masked_fill(~mask[..., None], 0)

    def _loss(self, h, logits, labels, mask):
        # The target is the entire next tuple. Never teach the first real
        # position of a left-padded sequence from a masked predecessor.
        target = labels[:, 1:]
        valid = target != -100
        if mask is not None:
            valid = valid & mask[:, 1:] & mask[:, :-1]
        y = self._positions(target.masked_fill(~valid, 0)).masked_fill(~valid[..., None], -100)
        base = y[..., 0]
        loss = _nll(logits[:, :-1], base)
        mods = self.model.modifiers(h[:, :-1], base.clamp_min(0), y[..., 1:])
        for i, (scores, _) in enumerate(mods, 1):
            loss = loss + _nll(scores, y[..., i])
        return loss.sum() / valid.sum().clamp_min(1)

    def forward(self, input_ids, attention_mask=None, labels=None, cache=None,
                use_cache=None, return_dict=None, logits_to_keep=0, past_key_values=None):
        """Pass only new IDs with a cache, and the full mask including the cached prefix."""
        if past_key_values is not None:
            if cache is not None:
                raise ValueError("Supply only one cache")
            cache = past_key_values
        if use_cache is None:
            use_cache = cache is not None or (
                self.config.use_cache and not self.training and labels is None and not torch.is_grad_enabled()
            )
        if use_cache and (labels is not None or self.training):
            raise ValueError("The X KV cache is for inference only")
        if cache is not None and not use_cache:
            raise ValueError("A supplied cache requires use_cache=True")
        if logits_to_keep < 0 or (labels is not None and logits_to_keep):
            raise ValueError("Loss requires all logits")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("Expected unshifted labels with the same shape as input_ids")
        mask = None if attention_mask is None else attention_mask.bool()
        x = self._positions(input_ids)
        if use_cache:
            h, cache = cached_hidden(self.model, x, cache, mask)
        else:
            if mask is not None and mask.shape != input_ids.shape:
                raise ValueError("Expected attention_mask with the same shape as input_ids")
            h = self._hidden(x, mask)
        logits = self.model.lm_head(h[:, -logits_to_keep:])
        loss = None if labels is None else self._loss(h, logits, labels, mask)
        out = CausalLMOutputWithPast(loss=loss, logits=logits, cache=cache)
        if return_dict is None:
            return_dict = self.config.return_dict
        return out if return_dict else out.to_tuple()

    @torch.no_grad()
    def generate(self, inputs=None, generation_config=None, *, input_ids=None, attention_mask=None,
                 max_new_tokens=None, max_length=None, use_cache=None, streamer=None,
                 return_dict_in_generate=None, do_sample=None, num_beams=None):
        """Greedy whole-position decoding. Base-only HF sampling would lose modifiers.

        Keep the returned cache mutable for subsequent no-grad forward calls.
        """
        cfg = generation_config or self.generation_config
        if do_sample is None:
            do_sample = cfg.do_sample
        if num_beams is None:
            num_beams = cfg.num_beams
        if do_sample or num_beams not in (None, 1) or cfg.num_return_sequences not in (None, 1):
            raise ValueError("X supports greedy generation with one sequence per prompt")
        if use_cache is None:
            use_cache = self.config.use_cache if cfg.use_cache is None else cfg.use_cache
        if return_dict_in_generate is None:
            return_dict_in_generate = cfg.return_dict_in_generate
        if inputs is not None and input_ids is not None:
            raise ValueError("Pass inputs or input_ids once")
        ids = input_ids if inputs is None else inputs
        if ids is None:
            ids = torch.tensor([[self.config.bos_token_id]], device=self.device)
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Pass a nonempty prompt, or omit it to start from BOS")
        if max_new_tokens is None and max_length is None:
            max_new_tokens, max_length = cfg.max_new_tokens, cfg.max_length
        if max_new_tokens is None:
            max_new_tokens = 20 if max_length is None else max_length - ids.size(1)
        if max_new_tokens < 0:
            raise ValueError("Expected a nonnegative generation length")

        mask = ids != self.config.pad_token_id if attention_mask is None else attention_mask.bool()
        if mask.shape != ids.shape or not mask.any(1).all():
            raise ValueError("Expected a matching mask with at least one visible position per prompt")
        # Work with left padding internally even for right-padded batches.
        order = mask.long().argsort(dim=1, stable=True)
        window = self._positions(ids.gather(1, order))
        mask = mask.gather(1, order)
        limit = self.config.max_position_embeddings
        cache = None
        chunks = [ids]
        if streamer is not None:
            streamer.put(ids.cpu())
        try:
            for _ in range(max_new_tokens):
                if window.size(1) > limit:
                    # Moving the left edge changes every retained hidden state.
                    window, mask = window[:, -limit:], mask[:, -limit:]
                    cache = None
                if use_cache:
                    suffix = window if cache is None else window[:, -1:]
                    h, cache = cached_hidden(self.model, suffix, cache, mask)
                else:
                    h = self._hidden(window, mask)
                fields = self.model.next_position(h[:, -1])
                chosen = pack(fields.unbind(-1), self.sizes)
                chunks.append(chosen[:, None])
                if streamer is not None:
                    streamer.put(chosen.cpu())
                window = torch.cat((window, fields[:, None]), dim=1)
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        finally:
            if streamer is not None:
                streamer.end()
        sequences = torch.cat(chunks, dim=1)
        if return_dict_in_generate:
            return GenerateDecoderOnlyOutput(sequences=sequences, cache=cache)
        return sequences

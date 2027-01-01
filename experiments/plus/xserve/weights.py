"""Map the X decoder onto the engines' native Qwen3 implementations."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

from safetensors.torch import save_file


ARCH = "SuperBPEXForCausalLM"


def rotate_half_order(weight, heads):
    """Split even and odd channels *within each head*, including Q/K norm scales."""
    return weight.view(heads, -1, 2, *weight.shape[1:]).transpose(1, 2).reshape_as(weight).contiguous()


def engine_weights(net):
    cfg = net.cfg
    weights = {"model.embed_tokens.weight": net.tok_emb.weight, "model.norm.weight": net.norm_f.weight}
    for i, layer in enumerate(net.blocks):
        attn = layer.attn
        gate, up = layer.mlp.w_gate_up.weight.chunk(2)
        params = {
            "input_layernorm": layer.norm1.weight,
            "post_attention_layernorm": layer.norm2.weight,
            "self_attn.q_proj": rotate_half_order(attn.wq.weight, cfg.n_head),
            "self_attn.k_proj": rotate_half_order(attn.wk.weight, cfg.n_kv_head),
            "self_attn.q_norm": rotate_half_order(attn.q_norm.weight, 1),
            "self_attn.k_norm": rotate_half_order(attn.k_norm.weight, 1),
            "self_attn.v_proj": attn.wv.weight,
            "self_attn.o_proj": attn.wo.weight,
            "mlp.gate_proj": gate,
            "mlp.up_proj": up,
            "mlp.down_proj": layer.mlp.w_down.weight,
        }
        weights.update({f"model.layers.{i}.{name}.weight": w for name, w in params.items()})
    for name in ("features", "heads", "parallel_head"):
        module = getattr(net, name, None)
        if module is not None:
            weights.update({f"x.{name}.{k}": w for k, w in module.state_dict().items()})
    return weights


def prepare(checkpoint, directory, *, normalization="romanian"):
    """Write a private, ephemeral engine model. The source checkpoint stays immutable."""
    from ..xmodel import XModel, load_checkpoint

    net, tok = load_checkpoint(Path(checkpoint), device="cpu", normalization=normalization)
    if not isinstance(net, XModel):
        raise ValueError("Expected a structured X checkpoint")
    cfg = net.cfg
    if not cfg.use_qk_norm or cfg.n_embd % (2 * cfg.n_head) or cfg.n_head % cfg.n_kv_head:
        raise ValueError("Expected Q/K normalization, even head width and integral GQA groups")
    if cfg.seq_len >= cfg.vocab_size:
        raise ValueError("Context is too long for X position handles")
    config = dict(
        model_type="qwen3", architectures=[ARCH], vocab_size=cfg.vocab_size, hidden_size=cfg.n_embd,
        intermediate_size=cfg.ffn_hidden, num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_head,
        num_key_value_heads=cfg.n_kv_head, head_dim=cfg.n_embd // cfg.n_head,
        max_position_embeddings=cfg.seq_len, hidden_act="silu", rms_norm_eps=net.norm_f.eps,
        rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
        tie_word_embeddings=True, attention_bias=False, bos_token_id=0, eos_token_id=None,
        x_model=asdict(cfg), x_base_name=tok.base_name, x_tokenizer=tok.spec, x_parallel=net.parallel,
        x_normalization=tok.normalization, x_slots=str(directory / "positions.bin"),
    )
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(engine_weights(net), str(directory / "model.safetensors"), metadata={"format": "pt"})
    return tok, cfg


def attach_heads(model):
    """Retain the actual X embedding and modifier methods, sharing the native tied weights."""
    from benchmarks.model import ModelConfig
    from ..compositional import resolve_base
    from ..xcodec import XTokenizer
    from ..xmodel import XModel
    from .transport import slots

    config = model.config
    cfg = ModelConfig(**config.x_model)
    base_name = resolve_base(getattr(config, "x_base_name", None), cfg.vocab_size)
    resolve_base(base_name, config.vocab_size)
    tok = XTokenizer(config.x_tokenizer, base_name=base_name,
                     normalization=getattr(config, "x_normalization", "romanian"))
    # Omit the decoder. Qwen3 owns its layers, final norm and embedding table.
    x = XModel(replace(cfg, n_layer=0), tok, parallel=config.x_parallel)
    del x.norm_f
    x.tok_emb = model.model.embed_tokens
    if x.tok_emb.weight.shape != x.lm_head.weight.shape:
        raise ValueError("X requires an unsharded, unpadded embedding table")
    x.lm_head.weight = x.tok_emb.weight
    model.x = x
    model.slots = slots(config.x_slots, cfg.vocab_size)

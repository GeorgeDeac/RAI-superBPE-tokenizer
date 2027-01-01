"""Local Transformers adapters for structured SuperBPE+ X checkpoints."""
from pathlib import Path

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .model import XConfig, XForCausalLM
from .tokenizer import XHFTokenizer


def register():
    """Enable the three Auto classes in this process without remote code."""
    AutoConfig.register(XConfig.model_type, XConfig, exist_ok=True)
    AutoModelForCausalLM.register(XConfig, XForCausalLM, exist_ok=True)
    AutoTokenizer.register(XConfig, tokenizer_class=XHFTokenizer, exist_ok=True)


def export_checkpoint(source, destination, *, normalization="romanian"):
    """Convert a native checkpoint to a matching HF tokenizer and causal LM."""
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Use a separate directory for the Transformers export")
    model = XForCausalLM.from_checkpoint(source)
    tok = XHFTokenizer(model.config.tokenizer_spec, base_name=model.config.base_name,
                       model_max_length=model.config.max_position_embeddings, normalization=normalization)
    model.save_pretrained(destination)
    tok.save_pretrained(destination)


register()

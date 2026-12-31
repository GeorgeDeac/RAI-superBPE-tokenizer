"""Opt into local resolution of RAI tokenizer checkpoints in Transformers 5."""
from transformers import PreTrainedConfig

from .tokenization_rai import RAISuperBPETokenizer
from .tokenization_rai_fast import RAISuperBPETokenizerFast


class RAISuperBPEConfig(PreTrainedConfig):
    """Private registration key. No causal language model is implied."""
    model_type = "rai-superbpe"


def register(auto=None):
    if auto is None:
        from transformers import AutoTokenizer
        auto = AutoTokenizer
    auto.register(
        RAISuperBPEConfig,
        tokenizer_class=RAISuperBPETokenizerFast,
        slow_tokenizer_class=RAISuperBPETokenizer,
        fast_tokenizer_class=RAISuperBPETokenizerFast,
        exist_ok=True,
    )
    return RAISuperBPETokenizerFast

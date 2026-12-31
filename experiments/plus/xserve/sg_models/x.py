"""SGLang 1.0.1 external model registry entry."""
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models.qwen3 import Qwen3ForCausalLM

from .. import transport
from ..weights import attach_heads


class SuperBPEXForCausalLM(Qwen3ForCausalLM):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        attach_heads(self)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None,
                get_embedding=False, pp_proxy_tensors=None):
        if get_embedding or input_embeds is not None:
            raise ValueError("X requires position handles and greedy generation")
        h = self.model(input_ids, positions, forward_batch,
                       input_embeds=transport.embed(self, input_ids))
        # Unchunked prefill or decode of exactly one sequence.
        return LogitsProcessorOutput(next_token_logits=transport.logits(self, h[-1:]))


EntryClass = SuperBPEXForCausalLM

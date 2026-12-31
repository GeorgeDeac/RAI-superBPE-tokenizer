"""vLLM 0.36.0 model registry entry."""
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from . import transport
from .weights import attach_heads


class SuperBPEXForCausalLM(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        attach_heads(self)

    def embed_input_ids(self, input_ids):
        return transport.embed(self, input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        return transport.logits(self, hidden_states)

    compute_logits_local = compute_logits

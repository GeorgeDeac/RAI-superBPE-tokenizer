"""Model sizes and CUDA memory limits shared by the X decoder experiments."""
from benchmarks import common
from rai_superbpe import DEFAULT
from .compositional import BASE_VOCABS, resolve_base


def configure_device(device):
    if device == "cuda":
        torch = common.require_cuda()
        # Leave headroom for CUDA libraries outside the PyTorch allocator.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., 7.5 * 2**30 / total))


def model_config(size, protocol, *, base_name=DEFAULT):
    from benchmarks.model import ModelConfig

    vocab_size = BASE_VOCABS[resolve_base(base_name)]
    if size == "large":
        return ModelConfig(vocab_size=vocab_size, n_layer=12, n_embd=640, n_head=10, n_kv_head=5, ffn_hidden=1792)
    if size == "smoke":
        return ModelConfig(vocab_size=vocab_size, seq_len=protocol.width, n_layer=1, n_embd=32, n_head=2, n_kv_head=1,
                           ffn_hidden=96)
    return ModelConfig(vocab_size=vocab_size)

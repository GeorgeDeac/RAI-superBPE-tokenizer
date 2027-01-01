"""Single-request local engine sessions for X. Import only the selected backend."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from .transport import put_prompt, slots, unpack
from .weights import ARCH, prepare


@contextmanager
def _vllm(path, cfg, fraction):
    # Use the same process as ModelRegistry, including on hosts configured for spawn.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    ModelRegistry.register_model(ARCH, f"{__package__}.vllm_model:{ARCH}")
    llm = LLM(model=str(path), skip_tokenizer_init=True, dtype="half", enforce_eager=True,
              max_model_len=cfg.seq_len, max_num_seqs=1, max_num_batched_tokens=cfg.seq_len,
              gpu_memory_utilization=fraction, enable_prefix_caching=False, async_scheduling=False,
              generation_config="vllm")
    engine = llm.llm_engine

    def stream(ids, steps):
        params = SamplingParams(temperature=0, max_tokens=steps, detokenize=False,
                                ignore_eos=True, output_kind=RequestOutputKind.DELTA)
        engine.add_request("x", {"prompt_token_ids": ids}, params)
        while engine.has_unfinished_requests():
            for result in engine.step():
                yield from result.outputs[0].token_ids

    try:
        yield stream
    finally:
        engine.engine_core.shutdown()


@contextmanager
def _sglang(path, cfg, fraction):
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = f"{__package__}.sg_models"
    from sglang import Engine

    engine = Engine(model_path=str(path), skip_tokenizer_init=True, dtype="half",
                    context_length=cfg.seq_len, max_running_requests=1, mem_fraction_static=fraction,
                    disable_radix_cache=True, disable_overlap_schedule=True, chunked_prefill_size=-1,
                    disable_prefill_cuda_graph=True, disable_decode_cuda_graph=True,
                    attention_backend="triton", sampling_backend="pytorch",
                    stream_interval=1, incremental_streaming_output=True)

    def stream(ids, steps):
        params = dict(temperature=0, max_new_tokens=steps, ignore_eos=True)
        for event in engine.generate(input_ids=ids, sampling_params=params, stream=True):
            yield from event["output_ids"]

    try:
        yield stream
    finally:
        engine.shutdown()


class Session:
    def __init__(self, tok, cfg, table, stream):
        if len(tok.pieces) != cfg.vocab_size or tuple(table.shape) != (cfg.vocab_size, 4):
            raise ValueError("X tokenizer, model and slot table must share one base vocabulary")
        self.tok, self.cfg, self.table, self.stream = tok, cfg, table, stream
        self._active = Lock()

    def generate(self, prompt, steps):
        """Take text or X positions without BOS. Yield only new positions. Close abandoned iterators."""
        if not self._active.acquire(blocking=False):
            raise RuntimeError("Only one X request may run at a time")
        try:
            ids = put_prompt(self.table, self.tok, prompt, steps, self.cfg.seq_len)
            if steps:
                handles = iter(self.stream(ids, steps))
                try:
                    yield from unpack(self.table, self.tok, len(ids), steps, handles)
                finally:
                    # No old worker may write to the next request's slots.
                    for _ in handles:
                        pass
        finally:
            self._active.release()


@contextmanager
def open_engine(engine, checkpoint, *, memory_fraction=.18, normalization="romanian"):
    """Open one local engine. Only text prompts use the selected normalization."""
    if not 0 < memory_fraction <= 1:
        raise ValueError("Expected memory_fraction in (0, 1]")
    backend = {"vllm": _vllm, "sglang": _sglang}[engine]
    with TemporaryDirectory(prefix="xserve-") as directory:
        path = Path(directory)
        tok, cfg = prepare(checkpoint, path, normalization=normalization)
        table = slots(path / "positions.bin", cfg.vocab_size)
        with backend(path, cfg, memory_fraction) as stream:
            yield Session(tok, cfg, table, stream)

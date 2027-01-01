"""Package a reviewed X Transformers export for a self-contained Hub revision.

Run python -m experiments.plus.xhf.portable SOURCE DESTINATION from the checkout.
SOURCE holds the existing Transformers files. The native checkpoints are unchanged.
No network operations are performed.
"""
import argparse
import inspect
import json
from pathlib import Path
import shutil
from textwrap import dedent

import torch
from safetensors import safe_open

from benchmarks import model as decoder
from rai_superbpe import B96, _verified_path, runtime
from .. import compositional as comp, xcodec, xmodel, xstream
from . import model, tokenizer


def _definitions(*objects):
    """Keep the original implementations, without their benchmark or CLI imports."""
    return "\n\n".join(dedent(inspect.getsource(obj)) for obj in objects)


def _emit(dest, name, *blocks):
    code = "# SPDX-License-Identifier: Apache-2.0\n# Generated from RAI SuperBPE+ X. See NOTICE.\n"
    code += "\n\n".join(part.strip() for part in blocks) + "\n"
    compile(code, name, "exec")
    (dest / name).write_text(code, encoding="utf-8", newline="\n")


def _configuration(dest, base_name):
    # A portable revision contains exactly one verified vocabulary.
    _emit(dest, "configuration_rai_x.py", """
from dataclasses import asdict, dataclass
from transformers import PreTrainedConfig
""", f"""
B96 = {B96!r}
DEFAULT = {base_name!r}
BASE_VOCABS = {{DEFAULT: {comp.BASE_VOCABS[base_name]}}}
""", _definitions(comp.resolve_base, decoder.ModelConfig, model.XConfig),
          'XConfig.register_for_auto_class("AutoConfig")')


def _tokenization(dest, manifest_sha):
    for name in ("runtime.py", "stream.py", "rai_chat.py", "tokenization_rai.py"):
        shutil.copyfile(Path(runtime.__file__).with_name(name), dest / name)
    _emit(dest, "tokenization_rai_x.py", """
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import json
from operator import index
from pathlib import Path
import re
from types import SimpleNamespace
from typing import NamedTuple
from tokenizers import AddedToken
from transformers import BatchEncoding, PreTrainedTokenizer
from .configuration_rai_x import B96, DEFAULT, resolve_base
from .runtime import SuperBPE, _sha
from .stream import _ANCHOR, _can_cut
from .tokenization_rai import RAISuperBPETokenizer
""", f"""
ENDINGS = {comp.ENDINGS!r}
SHAPES = {comp.SHAPES!r}
MARKS = {comp.MARKS!r}
MODIFIERS = (ENDINGS, SHAPES, MARKS)
WORD = re.compile({comp.WORD.pattern!r})
SUFFIX = re.compile({xcodec.SUFFIX.pattern!r})
MANIFEST_SHA256 = {manifest_sha!r}
""", """
def load(name, backend, normalization):
    raise ValueError("Supply the SuperBPE B vocabulary from the same Hub revision")
""",
          _definitions(comp.Position, comp.CompositionalTokenizer, xcodec.XTokenizer,
                       xstream.PositionDelta, xstream._common, xstream.XStream,
                       tokenizer.pack, tokenizer.unpack, tokenizer._saved_base, tokenizer._PackedEngine),
          _definitions(tokenizer.XHFTokenizer).replace("class XHFTokenizer(", "class _XAdapter("),
          _HUB_TOKENIZER)


_HUB_TOKENIZER = '''
class _BundleCodec(XTokenizer):
    def __init__(self, folder, spec, base_name, normalization):
        self._folder = folder
        super().__init__(spec, base_name=base_name, normalization=normalization)

    def _load_base(self, backend):
        return SuperBPE(self._folder, backend=backend, normalization=self.normalization)


class XHFTokenizer(_XAdapter):
    """Use only the frozen B files resolved by Transformers at the chosen revision."""
    vocab_files_names = {
        "x_spec_file": "x_spec.json", "manifest_file": "manifest.json",
        "stage1_file": "stage1.json", "rules_file": "rules.tsv",
    }

    def __init__(self, *args, manifest_file=None, stage1_file=None, rules_file=None, **kwargs):
        if not manifest_file:
            raise ValueError("Missing SuperBPE B manifest")
        self._folder = Path(manifest_file).absolute().parent
        if kwargs.get("chat_template") is None:
            kwargs["chat_template"] = (self._folder / "chat_template.jinja").read_text(encoding="utf-8")
        super().__init__(*args, **kwargs)

    def _codec(self, spec):
        if _sha(self._folder / "manifest.json") != MANIFEST_SHA256:
            raise ValueError("This X checkpoint requires its original SuperBPE B vocabulary")
        self._digests = {name: _sha(self._folder / name)
                         for name in ("stage1.json", "rules.tsv", "manifest.json")}
        return _BundleCodec(self._folder, spec, self.base_name, self.normalization)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return (super().save_vocabulary(save_directory, filename_prefix)
                + RAISuperBPETokenizer.save_vocabulary(self, save_directory, filename_prefix))

XHFTokenizer.register_for_auto_class("AutoTokenizer")
'''


def _modeling(dest):
    # The cache and decoder are colocated here, including both RoPE helpers.
    cache = _definitions(xstream.XCache, xstream.cached_hidden)
    cache = "\n".join(line for line in cache.splitlines()
                      if not line.lstrip().startswith("from benchmarks.model import "))
    _emit(dest, "modeling_rai_x.py", """
# Decoder adapted from ursuciprian/rai-lab. See NOTICE.
from dataclasses import asdict
import json
import math
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_model
from transformers import GenerationMixin, PreTrainedModel
from transformers.generation.utils import GenerateDecoderOnlyOutput
from transformers.modeling_outputs import CausalLMOutputWithPast
from .configuration_rai_x import ModelConfig, XConfig, resolve_base
from .tokenization_rai_x import MODIFIERS, Position, XHFTokenizer, pack, unpack
""",
          _definitions(decoder.RMSNorm, decoder.build_rope, decoder.apply_rope,
                       decoder.GQAAttention, decoder.SwiGLU, decoder.Block,
                       decoder.RAILanguageModel, comp._nll, comp.CompositionalLM,
                       xmodel.XModel), cache, _LAYOUT, _definitions(model.XForCausalLM),
          'XForCausalLM.register_for_auto_class("AutoModelForCausalLM")', _NATIVE)


_LAYOUT = '''
def _layout(config):
    """Allocate the shapes only. The trained checkpoint supplies both boolean masks."""
    n = config.vocab_size
    sizes = (len(config.tokenizer_spec["endings"]), len(MODIFIERS[1]), len(MODIFIERS[2]))
    return SimpleNamespace(spec=config.tokenizer_spec, sizes=sizes, pieces=range(n), base_name=config.base_name,
                           allowed=[(False, False, False)] * n, complete=[False] * n)
'''


_NATIVE = '''
def load_native(directory, *, bundle=None, normalization="romanian"):
    """Read an original two-file checkpoint using the vocabulary beside this module."""
    root = Path(bundle) if bundle is not None else Path(__file__).parent
    directory = Path(directory)
    settings = json.loads((directory / "config.json").read_bytes())
    cfg = ModelConfig(**settings["model"])
    base_name = resolve_base(settings.get("base_name"), cfg.vocab_size)
    if settings["tokenizer"] is None:
        raise ValueError("Expected a structured X checkpoint")
    tok = XHFTokenizer(spec=settings["tokenizer"], manifest_file=root / "manifest.json",
                       base_name=base_name, model_max_length=cfg.seq_len, normalization=normalization)
    net = XModel(cfg, tok.engine.codec, settings["parallel"])
    load_model(net, str(directory / "model.safetensors"))
    config = XConfig(model=asdict(cfg), base_name=base_name, tokenizer_spec=tok.spec, parallel=net.parallel)
    return XForCausalLM(config, native=net).eval(), tok


def load_checkpoint(directory, *, normalization="romanian"):
    model, tok = load_native(directory, normalization=normalization)
    return model.model, tok.engine.codec
'''


def export_portable(source, destination):
    """Copy the existing FP16 or FP32 tensors without reserializing or retraining."""
    source, dest = Path(source), Path(destination)
    cfg = json.loads((source / "config.json").read_bytes())
    spec = json.loads((source / "x_spec.json").read_bytes())
    tok = json.loads((source / "tokenizer_config.json").read_bytes())
    base_name = tokenizer._saved_base(cfg, spec)
    vocab = comp.BASE_VOCABS[base_name]
    if tok.get("base_name", base_name) != base_name or tok.get("base_vocab_size", vocab) != vocab:
        raise ValueError("Conflicting X model and tokenizer bases")
    cfg["base_name"] = tok["base_name"] = base_name
    tok["base_vocab_size"] = vocab
    codec = xcodec.XTokenizer(spec, base_name=base_name,
                              normalization=tok.setdefault("normalization", "romanian"))
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as weights:
        embedding = weights.get_slice("model.tok_emb.weight")
        if embedding.get_shape() != [vocab, cfg["model"]["n_embd"]]:
            raise ValueError("Incorrect X base embedding shape")
        for key, expected in (("model.allowed", codec.allowed), ("model.complete", codec.complete)):
            tensor = weights.get_tensor(key)
            if tensor.dtype != torch.bool or not torch.equal(tensor, torch.tensor(expected)):
                raise ValueError(f"Incorrect vocabulary mask {key}")
    base = _verified_path(base_name)
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(base / "manifest.json", dest / "manifest.json")
    for name in ("stage1.json", "rules.tsv"):
        shutil.copyfile(runtime._data_folder(base) / name, dest / name)
    for name in ("generation_config.json", "model.safetensors", "x_spec.json", "chat_template.jinja"):
        shutil.copyfile(source / name, dest / name)
    _configuration(dest, base_name)
    _tokenization(dest, runtime._sha(base / "manifest.json"))
    _modeling(dest)
    tok["auto_map"] = {"AutoTokenizer": ["tokenization_rai_x.XHFTokenizer", None]}
    cfg["auto_map"] = {
        **tok["auto_map"], "AutoConfig": "configuration_rai_x.XConfig",
        "AutoModelForCausalLM": "modeling_rai_x.XForCausalLM",
    }
    for name, value in (("config.json", cfg), ("tokenizer_config.json", tok)):
        (dest / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_portable(args.source, args.destination)

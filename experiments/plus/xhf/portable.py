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

from safetensors import safe_open

from benchmarks import model as decoder
from rai_superbpe import DEFAULT, _verified_path, runtime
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


def _configuration(dest):
    _emit(dest, "configuration_rai_x.py", """
from dataclasses import asdict, dataclass
from transformers import PreTrainedConfig
""", _definitions(decoder.ModelConfig, model.XConfig),
          'XConfig.register_for_auto_class("AutoConfig")')


def _codec_definitions():
    """Inject a revision-local vocabulary without editing the recorded training sources."""
    source = _definitions(comp.Position, comp.CompositionalTokenizer, xcodec.XTokenizer,
                          xstream.PositionDelta, xstream._common, xstream.XStream,
                          tokenizer.pack, tokenizer.unpack, tokenizer._PackedEngine)
    # Fail on changes to either constructor instead of silently exporting a
    # dependency on the installed catalog or using a different vocabulary.
    for original, replacement in (
        ('''    def __init__(self):
        self.b = load(DEFAULT, backend="portable")''',
         '''    def __init__(self, *, base=None, backend="portable"):
        self.b = base if base is not None else load(DEFAULT, backend=backend)'''),
        ('''    def __init__(self, spec=None, backend="portable"):
        super().__init__()
        if backend != "portable":
            from rai_superbpe import DEFAULT, load
            self.b = load(DEFAULT, backend=backend)''',
         '''    def __init__(self, spec=None, backend="portable", *, base=None):
        super().__init__(base=base, backend=backend)'''),
    ):
        if source.count(original) != 1:
            raise ValueError("X tokenizer constructor changed. Review the portable export.")
        source = source.replace(original, replacement)
    return source


def _tokenization(dest, manifest_sha):
    for name in ("runtime.py", "stream.py", "rai_chat.py", "tokenization_rai.py"):
        shutil.copyfile(Path(runtime.__file__).with_name(name), dest / name)
    _emit(dest, "tokenization_rai_x.py", """
from bisect import bisect_left, bisect_right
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
from .runtime import SuperBPE, _sha
from .stream import _ANCHOR, _can_cut
from .tokenization_rai import RAISuperBPETokenizer
""", f"""
DEFAULT = {DEFAULT!r}
ENDINGS = {comp.ENDINGS!r}
SHAPES = {comp.SHAPES!r}
MARKS = {comp.MARKS!r}
MODIFIERS = (ENDINGS, SHAPES, MARKS)
WORD = re.compile({comp.WORD.pattern!r})
SUFFIX = re.compile({xcodec.SUFFIX.pattern!r})
MANIFEST_SHA256 = {manifest_sha!r}
""", """
def load(name, backend):
    raise ValueError("Supply the SuperBPE B vocabulary from the same Hub revision")
""",
          _codec_definitions(),
          _definitions(tokenizer.XHFTokenizer).replace("class XHFTokenizer(", "class _XAdapter("),
          _HUB_TOKENIZER)


_HUB_TOKENIZER = '''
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
        base = SuperBPE(self._folder, backend="portable")
        self._digests = {name: _sha(self._folder / name)
                         for name in ("stage1.json", "rules.tsv", "manifest.json")}
        return XTokenizer(spec, base=base)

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
from .configuration_rai_x import ModelConfig, XConfig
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
    return SimpleNamespace(spec=config.tokenizer_spec, sizes=sizes, pieces=range(n),
                           allowed=[(False, False, False)] * n, complete=[False] * n)
'''


_NATIVE = '''
def load_native(directory, *, bundle=None):
    """Read an original two-file checkpoint using the vocabulary beside this module."""
    root = Path(bundle) if bundle is not None else Path(__file__).parent
    directory = Path(directory)
    settings = json.loads((directory / "config.json").read_bytes())
    cfg = ModelConfig(**settings["model"])
    tok = XHFTokenizer(spec=settings["tokenizer"], manifest_file=root / "manifest.json",
                       model_max_length=cfg.seq_len)
    net = XModel(cfg, tok.engine.codec, settings["parallel"])
    load_model(net, str(directory / "model.safetensors"))
    config = XConfig(model=asdict(cfg), tokenizer_spec=tok.spec, parallel=net.parallel)
    return XForCausalLM(config, native=net).eval(), tok


def load_checkpoint(directory):
    model, tok = load_native(directory)
    return model.model, tok.engine.codec
'''


def export_portable(source, destination):
    """Copy the existing FP16 or FP32 tensors without reserializing or retraining."""
    source, dest = Path(source), Path(destination)
    cfg = json.loads((source / "config.json").read_bytes())
    spec = json.loads((source / "x_spec.json").read_bytes())
    if cfg["model_type"] != model.XConfig.model_type or cfg["tokenizer_spec"] != spec:
        raise ValueError("Expected an X Transformers export with its matching X specification")
    with safe_open(source / "model.safetensors", framework="numpy") as weights:
        for key, shape in (("model.allowed", [96000, 3]), ("model.complete", [96000])):
            tensor = weights.get_slice(key)
            if tensor.get_shape() != shape or tensor.get_dtype() != "BOOL":
                raise ValueError(f"Incorrect vocabulary mask {key}")
    base = _verified_path(DEFAULT)
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("stage1.json", "rules.tsv", "manifest.json"):
        shutil.copyfile(base / name, dest / name)
    for name in ("generation_config.json", "model.safetensors", "x_spec.json", "chat_template.jinja"):
        shutil.copyfile(source / name, dest / name)
    _configuration(dest)
    _tokenization(dest, runtime._sha(base / "manifest.json"))
    _modeling(dest)
    tok = json.loads((source / "tokenizer_config.json").read_bytes())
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

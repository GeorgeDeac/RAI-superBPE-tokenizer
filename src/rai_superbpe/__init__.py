"""Romanian BPE and SuperBPE. All shipped models are local and versioned."""
import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path

from tokenizers import Tokenizer

from .names import B96, COVERAGE, REGIONAL, UNICODE, display_name
from .runtime import SuperBPE, _bundle_digests, _data_folder, _sha, _validate_normalization
from .stream import TokenStream, TokenDelta
from .text import normalize

__all__ = ["SuperBPE", "TokenStream", "TokenDelta", "normalize", "load", "available",
           "display_name", "DEFAULT", "B96", "UNICODE", "REGIONAL", "MODELS", "EXTERNAL", "load_path", "raw_batch",
           "register_transformers", "resolve_repair_boundaries"]
DEFAULT = REGIONAL
_ROOT = Path(__file__).resolve().parent
MODELS = _ROOT / "models"
EXTERNAL = json.loads((_ROOT / "external.json").read_bytes())
_CHECKS = json.loads((_ROOT / "checksums.json").read_bytes())
_NAMES = sorted({key.split("/")[0] for key in _CHECKS})


def available():
    """Names bundled in the installed package. No Internet or local cache required."""
    return _NAMES.copy()


def _local_options(path, repair_boundaries):
    config = {}
    if path is not None and Path(path).is_dir():
        file = Path(path) / "tokenizer_config.json"
        if file.is_file():
            config = json.loads(file.read_bytes())
            if not isinstance(config, dict):
                raise ValueError("Expected a JSON object in tokenizer_config.json")
    if repair_boundaries is None:
        repair_boundaries = config.get("repair_boundaries", False)
    if type(repair_boundaries) is not bool:
        raise TypeError("repair_boundaries must be a boolean")
    return repair_boundaries, config.get("bundle_sha256")


def resolve_repair_boundaries(path, repair_boundaries=None) -> bool:
    """Return the override or saved HF setting. Raw training folders default to False."""
    return _local_options(path, repair_boundaries)[0]


def load_path(path, *, aligned=False, backend="auto", normalization="romanian", repair_boundaries=None):
    """Read a training folder, HF bundle or BPE tokenizer.json. Omit repair_boundaries
    to inherit a saved setting. Repair requires 98,304 IDs with the original
    96,512-ID SuperBPE B Unicode prefix.
    """
    path = Path(path)
    repair_boundaries, digests = _local_options(path, repair_boundaries)
    if path.is_dir() and (_data_folder(path.resolve()) / "stage1.json").is_file():
        path = path.resolve()
        if digests is not None:
            _bundle_digests(path, digests)
        return SuperBPE(path, aligned=aligned, backend=backend, normalization=normalization,
                        repair_boundaries=repair_boundaries)
    _validate_normalization(normalization)
    if repair_boundaries:
        raise ValueError("Boundary repair requires SuperBPE B Unicode + regional")
    if aligned or backend != "auto":
        raise ValueError("ID alignment and selectable backends require SuperBPE")
    if path.is_dir():
        path = path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    if normalization == "literal":
        tokenizer.normalizer = None
    return tokenizer


def _verified_path(name, external_dir=None):
    if name == "bpe-96k-ro70":
        name = "ro70-baseline"
    name = name.removesuffix("-BPE")
    if name in _NAMES:
        path = MODELS / name
        prefixes = (name + "/", _data_folder(path).name + "/")
        for key, digest in _CHECKS.items():
            if key.startswith(prefixes) and _sha(MODELS / key) != digest:
                raise ValueError(f"SHA-256 mismatch for {key}")
    elif name in EXTERNAL:
        if external_dir is None:
            raise ValueError(f"Supply external_dir containing {name}/tokenizer.json")
        path = Path(external_dir) / name / "tokenizer.json"
        if _sha(path) != EXTERNAL[name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    else:
        raise KeyError(f"Unknown model {name!r}. See available() or use load_path(path).")
    return path


def load(name=DEFAULT, *, aligned=False, backend="auto", external_dir=None, normalization="romanian",
         repair_boundaries=False):
    """Open a verified tokenizer. Use normalization="literal" for byte-exact RAI text.

    On the frozen v1.4 regional model, repair_boundaries=True can change pairs
    of IDs to avoid splitting UTF-8 characters without changing token counts.
    """
    if name.removesuffix("-BPE") in EXTERNAL and normalization != "romanian":
        raise ValueError("External tokenizers retain their own normalization")
    return load_path(_verified_path(name, external_dir), aligned=aligned, backend=backend,
                     normalization=normalization, repair_boundaries=repair_boundaries)


def __getattr__(name):
    # Keep Transformers optional for installations with only tokenizers.
    if name == "RAISuperBPETokenizer":
        from .tokenization_rai import RAISuperBPETokenizer
        return RAISuperBPETokenizer
    if name == "RAISuperBPETokenizerFast":
        from .tokenization_rai_fast import RAISuperBPETokenizerFast
        return RAISuperBPETokenizerFast
    raise AttributeError(name)


def raw_batch(tokenizer, texts):
    """Encode untrusted content with either implementation, without inserted controls.

    For a plain tokenizers.Tokenizer use one instance per concurrent caller.
    SuperBPE maintains an independent literal encoder and can be shared.
    """
    if isinstance(tokenizer, SuperBPE):
        return tokenizer.raw_batch(texts)
    previous = tokenizer.encode_special_tokens
    try:
        tokenizer.encode_special_tokens = True
        return [e.ids for e in tokenizer.encode_batch_fast(texts, add_special_tokens=False)]
    finally:
        tokenizer.encode_special_tokens = previous


def register_transformers():
    """Resolve the public slow and fast class names without executing Hub code."""
    from .registration import register
    return register()


def _register_on_import(module):
    # This callback runs only after the user imports AutoTokenizer.
    from importlib.metadata import version
    from packaging.version import Version

    if Version("5.27.1") <= Version(version("transformers")) < Version("6"):
        from .registration import register
        register(module.AutoTokenizer)


if os.environ.get("RAI_SUPERBPE_AUTO_REGISTER", "1") != "0":
    _auto_module = "transformers.models.auto.tokenization_auto"
    if _auto_module in sys.modules and hasattr(sys.modules[_auto_module], "AutoTokenizer"):
        _register_on_import(sys.modules[_auto_module])
    elif find_spec("wrapt") is not None and find_spec("transformers") is not None:
        from wrapt import register_post_import_hook
        register_post_import_hook(_register_on_import, _auto_module)

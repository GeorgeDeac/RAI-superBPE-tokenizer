"""Shared identities for the structured configurations in the benchmark suite.

The parallel model changes the head, not the tokenizer. Keep this alias explicit
so its encoder can be measured once and both models have the same input counts.
"""
from rai_superbpe import DEFAULT
from rai_superbpe.names import X_KEYS
from .common import ROOT, read

X_DIR = ROOT / "reports/x2"
_ENCODINGS = dict(zip(X_KEYS, ("X", "learned", "adaptive", "adaptive"), strict=True))


def coverage_key(key):
    return _ENCODINGS[key]


def load_x(key, backend="portable", *, base_name=DEFAULT, normalization="romanian"):
    from experiments.plus.xcodec import XTokenizer

    kind = coverage_key(key)
    spec = None if kind == "X" else read(X_DIR / f"{kind}.json")
    return XTokenizer(spec, backend=backend, base_name=base_name, normalization=normalization)

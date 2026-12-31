"""Two-pass SuperBPE. Only tokenizers is required. NumPy and Cython are optional."""
from contextvars import ContextVar
import hashlib
from importlib import import_module
import json
import re
from pathlib import Path
from tokenizers import Tokenizer, models

try:
    import numpy as np
except ImportError:
    np = None

try:
    # Standalone Transformers exports ship the portable implementation only.
    RankedPairs = import_module("._native._merge", __package__).RankedPairs
except ImportError:
    RankedPairs = None

_CEDILLA = {"ş":"ș", "Ş":"Ș", "ţ":"ț", "Ţ":"Ț"}
_ROUND = [{"type":"NFC"}] + [
    {"type":"Replace", "pattern":{"String":a}, "content":b} for a,b in _CEDILLA.items()
]
_NORMALIZER = {"type":"Sequence", "normalizers":_ROUND*2}
# These two ranges contain only NFC-stable starters and no Hangul jamo.
# Everything else (including decomposed accents) goes to the saved normalizer.
_COMPLEX = re.compile(r"[^\x00-\u02ff\u2002-\u206f]")


def _quick_normalize(text):
    """Return None if we need the full Unicode normalizer."""
    if text.isascii():
        return text
    if np is not None and len(text) >= 512:
        # NumPy dispatches comparisons to the platform's SIMD implementation.
        # Surrogates in valid supplementary characters also trigger fallback.
        u = np.frombuffer(text.encode("utf-16-le"), dtype="<u2")
        if ((u >= 0x300) & ((u < 0x2002) | (u > 0x206f))).any():
            return None
        # The four legacy characters are contiguous. The target pairs aren't.
        if ((u >= 0x15e) & (u <= 0x15f) | (u >= 0x162) & (u <= 0x163)).any():
            fixed = u.copy()
            for old,new in _CEDILLA.items():
                fixed[u == ord(old)] = ord(new)
            return fixed.tobytes().decode("utf-16-le")
        return text
    if _COMPLEX.search(text):
        return None
    for old,new in _CEDILLA.items():
        text = text.replace(old,new)
    return text


def _byte_map():
    # Invert ByteLevel's printable-byte alphabet, including byte fragments.
    by_char = {chr(i):i for lo,hi in ((33,127),(161,173),(174,256)) for i in range(lo,hi)}
    hidden = [i for i in range(256) if chr(i) not in by_char]
    by_char.update({chr(256+i):b for i,b in enumerate(hidden)})
    return by_char


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Encoding:
    """IDs in the output vocabulary and character offsets in the original text."""
    def __init__(self, base, ids, widths):
        self._base = base
        self.ids = ids
        self._widths = widths

    @property
    def offsets(self):
        offsets = self._base.offsets
        spans = []
        p = 0
        for token in self.ids:
            q = p + self._widths[token]
            spans.append((offsets[p][0], offsets[q-1][1]))
            p = q
        if p != len(offsets):
            raise ValueError("Stage-2 length does not match stage 1")
        return spans


class SuperBPE:
    """Stage 1 handles text. Stage 2 treats each stage-1 ID as one atomic symbol.

    This avoids rerunning the pre-tokenizer on the second pass. Its split rules
    would otherwise prevent merges across words. For corpus text call raw_batch
    or use RAI's encode_raw functions. Explicit control tokens work in chat mode.
    """
    def __init__(self, folder, *, aligned=False, backend="auto"):
        if backend not in ("auto","portable","cython"):
            raise ValueError("Expected auto, portable or cython")
        if backend == "cython" and RankedPairs is None:
            raise ImportError("Run python -m rai_superbpe._native.build first")
        folder = Path(folder)
        self.manifest = meta = json.loads((folder/"manifest.json").read_bytes())
        stage1, rules = folder/"stage1.json", folder/"rules.tsv"
        if (_sha(stage1), _sha(rules)) != (meta["stage1_sha256"], meta["rules_sha256"]):
            raise ValueError("Damaged SuperBPE bundle")
        spec = json.loads(stage1.read_bytes())
        self.base = Tokenizer.from_file(str(stage1))
        self._raw = Tokenizer.from_file(str(stage1))
        self._raw.encode_special_tokens = True
        self._normalized = Tokenizer.from_file(str(stage1))
        self._normalized.encode_special_tokens = True
        self._normalized.normalizer = None
        self._rai_normalizer = spec["normalizer"] == _NORMALIZER
        self._literal = ContextVar("literal_controls", default=False)
        self._split_pattern = spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        if spec["decoder"]["type"] != "ByteLevel":
            raise ValueError("Expected a byte-level decoder")
        self.cutoff = n = self.base.get_vocab_size()
        if n != meta["cutoff"] or not 128 < n <= 0x20000:
            raise ValueError("Invalid stage-1 vocabulary")
        # A lossless, internal alphabet for IDs. Never passed to a text normalizer.
        surface = [self.base.id_to_token(i) for i in range(n)]
        self.parts = [(i,) for i in range(n)]
        self.rules = []
        for i, line in enumerate(rules.read_text().splitlines(), n):
            a,b,count,docs,applied = map(int,line.split())
            if not (128<=a<i and 128<=b<i and meta["min_documents"]<=docs<=applied<=count):
                raise ValueError(f"Bad rule at {i}")
            self.rules.append((a,b))
            surface.append(surface[a]+surface[b])
            self.parts.append(self.parts[a]+self.parts[b])
        size = len(surface)
        if size!=meta["vocab"] or len(set(surface))!=size:
            raise ValueError("Invalid or duplicate token")
        perm = list(range(size))
        if aligned:
            alignment = json.loads((folder/"alignment.json").read_bytes())
            path = folder/"fit_to_aligned.json"
            if alignment["rules_sha256"]!=_sha(rules) or alignment["permutation_sha256"]!=_sha(path):
                raise ValueError("Alignment for a different bundle")
            perm = json.loads(path.read_bytes())
            if sorted(perm)!=list(range(size)) or perm[:128]!=list(range(128)):
                raise ValueError("Invalid ID permutation")
        self.perm = perm
        self._vocab = dict(zip(surface,perm))
        self._surface = [""]*size
        self._expansion = [()] * size
        for i, j in enumerate(perm):
            self._surface[j] = surface[i]
            self._expansion[j] = self.parts[i]
        self._widths = list(map(len,self._expansion))
        self._merger = None
        if backend != "portable" and RankedPairs is not None:
            self._merger = RankedPairs(n,self.rules,perm)
        else:
            self._alphabet = [chr(0xf0000+i) for i in range(n)]
            symbols = self._alphabet.copy()
            merges = []
            for a,b in self.rules:
                merges.append((symbols[a],symbols[b]))
                symbols.append(symbols[a]+symbols[b])
            self.tail = Tokenizer(models.BPE(vocab=dict(zip(symbols,perm)), merges=merges, cache_capacity=0))
        self.backend = "cython" if self._merger is not None else "portable"
        byte = _byte_map()
        self._pieces = {i: (s.encode() if i<128 else bytes(map(byte.__getitem__,s)))
                        for i,s in enumerate(self._surface)}
        self._content = self._pieces.copy()
        self._content.update(dict.fromkeys(range(128), b""))

    def get_vocab_size(self):
        return len(self._vocab)

    def get_vocab(self):
        return self._vocab.copy()

    def token_to_id(self, token):
        return self._vocab.get(token)

    def id_to_token(self, idx):
        return self._surface[idx] if 0 <= idx < len(self._surface) else None

    @property
    def encode_special_tokens(self):
        return self._literal.get()

    @encode_special_tokens.setter
    def encode_special_tokens(self, value):
        self._literal.set(bool(value))

    def _symbols(self, enc):
        return "".join(map(self._alphabet.__getitem__, enc.ids))

    def _second(self, first):
        if self._merger is not None:
            return [self._merger.merge(e.ids) for e in first]
        symbols = [self._symbols(e) for e in first]
        if len(symbols)==1:
            return [self.tail.encode(symbols[0], add_special_tokens=False).ids]
        return [e.ids for e in self.tail.encode_batch_fast(symbols, add_special_tokens=False)]

    def encode(self, text, add_special_tokens=False):
        model = self._raw if self.encode_special_tokens else self.base
        base = model.encode(text, add_special_tokens=add_special_tokens)
        return Encoding(base,self._second([base])[0],self._widths)

    def encode_batch(self, texts, add_special_tokens=False, *, literal=False):
        model = self._raw if literal or self.encode_special_tokens else self.base
        first = model.encode_batch(texts, add_special_tokens=add_special_tokens)
        second = self._second(first)
        return [Encoding(e,ids,self._widths) for e,ids in zip(first,second,strict=True)]

    def raw_batch(self, texts, *, normalized=False):
        """Fast IDs without offsets. Set normalized only for already-normalized corpus text."""
        if normalized:
            return self._second(self._normalized.encode_batch_fast(texts,add_special_tokens=False))
        if not self._rai_normalizer:
            return self._second(self._raw.encode_batch_fast(texts,add_special_tokens=False))
        # Keep complex texts on the original parallel normalization path.
        fast, slow, positions = [], [], []
        for i,text in enumerate(texts):
            clean = _quick_normalize(text)
            if clean is None:
                slow.append(text)
                positions.append(i)
            else:
                fast.append(clean)
        first = self._normalized.encode_batch_fast(fast,add_special_tokens=False)
        if slow:
            other = self._raw.encode_batch_fast(slow,add_special_tokens=False)
            ordered = [None]*(len(fast)+len(slow))
            for i,enc in zip(positions,other,strict=True):
                ordered[i] = enc
            rest = iter(first)
            first = [next(rest) if enc is None else enc for enc in ordered]
        return self._second(first)

    def stream(self, text=""):
        """Start an append-only stream. Content is always literal. Emit controls explicitly."""
        from .stream import TokenStream
        return TokenStream(self,text)

    def expand(self, ids):
        result = []
        for i in ids:
            if not 0 <= i < len(self._expansion):
                raise ValueError(f"Invalid ID {i}")
            result.extend(self._expansion[i])
        return result

    def decode(self, ids, skip_special_tokens=True):
        # Decode UTF-8 once. A single token may end in the middle of a character.
        pieces = self._content if skip_special_tokens else self._pieces
        try:
            return b"".join(map(pieces.__getitem__,ids)).decode("utf-8","replace")
        except KeyError as e:
            raise ValueError(f"Invalid ID {e.args[0]}") from None

    def initialize_embeddings(self, weights):
        """Initialize new rows in-place, using the current layout and fresh random rows."""
        torch = import_module("torch")
        if weights.ndim!=2 or len(weights)!=self.get_vocab_size():
            raise ValueError("Expected one embedding row per token")
        with torch.no_grad():
            for width in sorted(set(self._widths)-{1}):
                rows = [i for i,w in enumerate(self._widths) if w==width]
                components = [[self.perm[p] for p in self._expansion[i]] for i in rows]
                for start in range(0,len(rows),1024):
                    idx = rows[start:start+1024]
                    parts = torch.tensor(components[start:start+1024], device=weights.device)
                    combined = weights[parts].float().sum(1) / width**0.5
                    weights[idx] = (.8*combined + .6*weights[idx].float()).to(weights.dtype)

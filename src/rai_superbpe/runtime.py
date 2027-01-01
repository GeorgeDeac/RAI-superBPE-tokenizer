"""Two-pass SuperBPE. Only tokenizers is required. NumPy and Cython are optional."""
from contextvars import ContextVar
from functools import cached_property
import hashlib
from importlib import import_module
from itertools import pairwise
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
_NORMALIZATIONS = ("romanian", "literal")
# These two ranges contain only NFC-stable starters and no Hangul jamo.
# Everything else (including decomposed accents) goes to the saved normalizer.
_COMPLEX = re.compile(r"[^\x00-\u02ff\u2002-\u206f]")


def _validate_normalization(normalization):
    if normalization not in _NORMALIZATIONS:
        raise ValueError("Expected normalization='romanian' or normalization='literal'")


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


def _data_folder(folder):
    """Only bundled profiles share files. Standalone exports are self-contained."""
    catalog = Path(__file__).resolve().parent / "models"
    if folder.parent == catalog and folder.name in ("quota-both-B-reuse", "quota-both-B-unicode"):
        return catalog / "quota-both-B"
    return folder


def _complete(piece):
    try:
        piece.decode("utf8")
        return True
    except UnicodeDecodeError:
        return False


def _coverage_rules(profile, surface, cutoff):
    # A rule consumes two incomplete atoms only. No ordinary token or control
    # can be touched, and the complete replacement must carry the same bytes.
    mode = profile.get("mode")
    if mode not in ("reuse", "unicode") or not profile.get("pairs"):
        raise ValueError("Invalid coverage profile")
    alphabet = _byte_map()
    seen = set()
    for row in profile["pairs"]:
        if (len(row) != (4 if mode == "reuse" else 2) or
                any(type(i) is not int or not 128 <= i < cutoff for i in row)):
            raise ValueError("Bad coverage rule")
        a, b, *out = row
        x, y, *new = [bytes(map(alphabet.__getitem__, surface[i])) for i in row]
        if ((a, b) in seen or _complete(x) or _complete(y) or not _complete(x + y)
                or b"\xef\xbf\xbd" in x + y
                or (out and (b"".join(new) != x + y or not all(map(_complete, new))))):
            raise ValueError("Invalid UTF-8 coverage replacement")
        seen.add((a, b))
        yield a, b, out


def _require_rust():
    if not hasattr(getattr(models, "SuperBPE", None), "merge_ids"):
        raise ImportError(
            "Install the SuperBPE build of tokenizers (0.23.3+superbpe.2) "
            "from docs/rust-native.md in an isolated environment."
        )


def _spans(first, shifts):
    spans = first.offsets
    if shifts:
        ids = first.ids
        for i, a in enumerate(ids[:-1]):
            if a in shifts and (move_left := shifts[a].get(ids[i + 1])) is not None:
                # ByteLevel gives both fragments the shared character. Assign
                # it to the side which now contains all of its UTF-8 bytes.
                cut = spans[i + 1][0] if move_left else spans[i][1]
                spans[i] = (spans[i][0], cut)
                spans[i + 1] = (cut, spans[i + 1][1])
    return spans


class Encoding:
    """IDs in the output vocabulary and character offsets in the original text."""
    def __init__(self, base, ids, widths, shifts=None):
        self._base = base
        self.ids = ids
        self._widths = widths
        self._shifts = shifts

    @property
    def offsets(self):
        offsets = _spans(self._base, self._shifts)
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
    The default uses the saved stage-one normalizer. Pass normalization="literal"
    to preserve the input's UTF-8 bytes independently of control recognition.
    """
    def __init__(self, folder, *, aligned=False, backend="auto", normalization="romanian"):
        _validate_normalization(normalization)
        self.normalization = normalization
        if backend not in ("auto","portable","cython","rust"):
            raise ValueError("Expected auto, portable, cython or rust")
        if backend == "rust":
            _require_rust()
        if backend == "cython" and RankedPairs is None:
            raise ImportError("Run python -m rai_superbpe._native.build first")
        folder = Path(folder)
        self.manifest = meta = json.loads((folder/"manifest.json").read_bytes())
        folder = _data_folder(folder)
        stage1, rules = folder/"stage1.json", folder/"rules.tsv"
        if (_sha(stage1), _sha(rules)) != (meta["stage1_sha256"], meta["rules_sha256"]):
            raise ValueError("Damaged SuperBPE bundle")
        spec = json.loads(stage1.read_bytes())
        self.base = Tokenizer.from_file(str(stage1))
        self._raw = Tokenizer.from_file(str(stage1))
        self._raw.encode_special_tokens = True
        if normalization == "literal":
            # Keep trusted and untrusted controls separate even without a normalizer.
            self.base.normalizer = self._raw.normalizer = None
            self._normalized = self._raw
        else:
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
        fitted = len(surface)
        self._shifts = {}
        self._repairs = {}
        profile = meta.get("coverage")
        self.coverage = None if profile is None else profile["mode"]
        if profile is not None:
            for a, b, out in _coverage_rules(profile, surface, n):
                if out:
                    self._shifts.setdefault(a, {})[b] = len(surface[out[0]]) < len(surface[a])
                else:
                    self.rules.append((a, b))
                    surface.append(surface[a] + surface[b])
                    self.parts.append((a, b))
        size = len(surface)
        if profile is not None and meta.get("rules") != len(self.rules):
            raise ValueError("Coverage rule count differs from the manifest")
        if size!=meta["vocab"] or len(set(surface))!=size:
            raise ValueError("Invalid or duplicate token")
        perm = list(range(size))
        if aligned:
            alignment = json.loads((folder/"alignment.json").read_bytes())
            path = folder/"fit_to_aligned.json"
            if alignment["rules_sha256"]!=_sha(rules) or alignment["permutation_sha256"]!=_sha(path):
                raise ValueError("Alignment for a different bundle")
            perm = json.loads(path.read_bytes())
            if sorted(perm)!=list(range(fitted)) or perm[:128]!=list(range(128)):
                raise ValueError("Invalid ID permutation")
            perm.extend(range(fitted, size))
        self.perm = perm
        if self.coverage == "reuse":
            for a, b, x, y in profile["pairs"]:
                self._repairs.setdefault(perm[a], {})[perm[b]] = (perm[x], perm[y])
        self._starts = frozenset(self._repairs)
        self._reused = frozenset(pair for table in self._repairs.values() for pair in table.values())
        self._vocab = dict(zip(surface,perm))
        self._surface = [""]*size
        self._expansion = [()] * size
        for i, j in enumerate(perm):
            self._surface[j] = surface[i]
            self._expansion[j] = self.parts[i]
        self._widths = list(map(len,self._expansion))
        self._merger = None
        if backend == "rust":
            self.backend = "rust"
            self._rust = self._rust_tokenizer()
        elif backend != "portable" and RankedPairs is not None:
            self.backend = "cython"
            self._merger = RankedPairs(n,self.rules,perm)
        else:
            self.backend = "portable"
            self._alphabet = [chr(0xf0000+i) for i in range(n)]
            symbols = self._alphabet.copy()
            merges = []
            for a,b in self.rules:
                merges.append((symbols[a],symbols[b]))
                symbols.append(symbols[a]+symbols[b])
            self.tail = Tokenizer(models.BPE(vocab=dict(zip(symbols,perm)), merges=merges, cache_capacity=0))
        byte = _byte_map()
        self._pieces = {i: (s.encode() if i<128 else bytes(map(byte.__getitem__,s)))
                        for i,s in enumerate(self._surface)}
        self._content = self._pieces.copy()
        self._content.update(dict.fromkeys(range(128), b""))

    def _rust_tokenizer(self):
        """Independent native instance. Wrapper truncation must never affect raw IDs."""
        _require_rust()
        tok = Tokenizer.from_str(self.base.to_str())
        tok.model = models.SuperBPE(
            self.base.model, self.rules, reserved=128, literal_special_tokens=True,
            id_map=self.perm if any(i != v for i, v in enumerate(self.perm)) else None,
            repairs=list(map(tuple, self.manifest["coverage"]["pairs"])) if self.coverage == "reuse" else None,
        )
        tok.encode_special_tokens = True
        return tok

    @cached_property
    def _rust_controls(self):
        tok = self._rust_tokenizer()
        tok.encode_special_tokens = False
        return tok

    @cached_property
    def _rust_normalized(self):
        tok = self._rust_tokenizer()
        tok.normalizer = None
        return tok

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
        if self.backend == "rust":
            merge = self._rust.model.merge_ids
            return [merge(e.ids) for e in first]
        if self._merger is not None:
            rows = [self._merger.merge(e.ids) for e in first]
        else:
            symbols = [self._symbols(e) for e in first]
            if len(symbols)==1:
                rows = [self.tail.encode(symbols[0], add_special_tokens=False).ids]
            else:
                rows = [e.ids for e in self.tail.encode_batch_fast(symbols, add_special_tokens=False)]
        if self._repairs:
            for row in rows:
                self._repair(row)
        return rows

    def _repair(self, row):
        if not self._starts.isdisjoint(row):
            for i in range(len(row) - 1):
                right = self._repairs.get(row[i])
                if right and (replacement := right.get(row[i + 1])):
                    row[i], row[i + 1] = replacement
        return row

    def _offsets(self, first):
        return _spans(first, self._shifts)

    def encode(self, text, add_special_tokens=False):
        if self.backend == "rust":
            model = self._rust if self.encode_special_tokens else self._rust_controls
            return model.encode(text, add_special_tokens=add_special_tokens)
        model = self._raw if self.encode_special_tokens else self.base
        base = model.encode(text, add_special_tokens=add_special_tokens)
        return Encoding(base,self._second([base])[0],self._widths,self._shifts)

    def encode_batch(self, texts, add_special_tokens=False, *, literal=False):
        """Set literal=True to treat control spellings as text in either normalization mode."""
        if self.backend == "rust":
            model = self._rust if literal or self.encode_special_tokens else self._rust_controls
            return model.encode_batch(texts, add_special_tokens=add_special_tokens)
        model = self._raw if literal or self.encode_special_tokens else self.base
        first = model.encode_batch(texts, add_special_tokens=add_special_tokens)
        second = self._second(first)
        return [Encoding(e,ids,self._widths,self._shifts) for e,ids in zip(first,second,strict=True)]

    def raw_batch(self, texts, *, normalized=False):
        """Fast IDs without offsets. Set normalized only for already-normalized corpus text."""
        if self.backend == "rust":
            model = self._rust_normalized if normalized and self.normalization != "literal" else self._rust
            return [row.ids for row in model.encode_batch_fast(texts, add_special_tokens=False)]
        if normalized or self.normalization == "literal":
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
        # Reuse moves a byte boundary without creating a new ID. The original
        # stage-one segmentation can only be recovered from the complete text.
        if self._reused:
            ids = list(ids)
            if not self._reused.isdisjoint(pairwise(ids)) and all(0 <= i < len(self._expansion) for i in ids):
                result, chunk = [], bytearray()
                for i in [*ids, None]:
                    if i is not None and i >= 128:
                        chunk.extend(self._pieces[i])
                        continue
                    if chunk:
                        try:
                            text = chunk.decode("utf8")
                        except UnicodeDecodeError:
                            break  # Fragmentary input: preserve its raw bytes below.
                        result.extend(self._normalized.encode(text, add_special_tokens=False).ids)
                        chunk.clear()
                    if i is not None:
                        result.append(i)
                else:
                    return result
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

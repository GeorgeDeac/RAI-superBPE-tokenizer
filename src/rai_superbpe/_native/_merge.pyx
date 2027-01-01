"""Ranked BPE and an ID-only path for verified RAI byte-level models."""
import os
import unicodedata

from cpython.unicode cimport PyUnicode_DATA, PyUnicode_KIND
from cython.parallel cimport prange
from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
from libcpp.vector cimport vector
from libcpp.queue cimport priority_queue

cdef struct Entry:
    uint32_t a
    uint32_t b
    uint32_t rank

cdef struct Node:
    uint32_t token
    uint32_t prev
    uint32_t next


cdef class RankedPairs:
    cdef vector[Entry] table
    cdef vector[uint32_t] output
    cdef uint32_t cutoff, mask

    def __init__(self, cutoff, rules, permutation):
        cdef uint32_t a, b, slot, rank, capacity = 1
        if self.cutoff:
            raise RuntimeError("Cannot replace a shared merge table")
        if not (128 < cutoff and cutoff + len(rules) == len(permutation) < 1<<24):
            raise ValueError("Invalid vocabulary size")
        self.cutoff = cutoff
        self.output = permutation
        while capacity < 4*len(rules):
            capacity *= 2
        self.mask = capacity - 1
        self.table.assign(capacity, Entry(0,0,0))
        for rank, (a,b) in enumerate(rules, cutoff):
            if a >= rank or b >= rank or a < 128 or b < 128:
                raise ValueError("Invalid merge order")
            slot = self.slot(a,b)
            if self.table[slot].rank:
                raise ValueError("Duplicate merge")
            self.table[slot] = Entry(a,b,rank)

    cdef inline uint32_t slot(self, uint32_t a, uint32_t b) noexcept nogil:
        cdef uint32_t i = (a * <uint32_t>2654435761 ^ b * <uint32_t>2246822519) & self.mask
        while self.table[i].rank and (self.table[i].a != a or self.table[i].b != b):
            i = (i+1) & self.mask
        return i

    cdef inline int add(self, priority_queue[uint64_t]& q, Node* x, uint32_t i) except -1 nogil:
        cdef uint32_t rank = self.table[self.slot(x[i].token,x[x[i].next].token)].rank
        # Invert the key for a min queue. Lower ranks win, then lower positions.
        if rank:
            q.push(~((<uint64_t>rank<<32) | i))
        return 0

    cdef uint32_t reduce(self, Node* x, uint32_t n, priority_queue[uint64_t]& q) except? 0 nogil:
        cdef uint64_t item
        cdef uint32_t i,j,k,rank,remaining=n
        # Position zero is the sentinel. Reuse the now-empty queue between splits.
        for i in range(1,n+1):
            x[i].prev = i-1
            x[i].next = i+1
        x[n].next = 0
        for i in range(1,n):
            self.add(q,x,i)
        while not q.empty():
            item = ~q.top()
            q.pop()
            rank = <uint32_t>(item>>32)
            i = <uint32_t>item
            j = x[i].next
            if j == 0 or self.table[self.slot(x[i].token,x[j].token)].rank != rank:
                continue  # stale neighbor
            k = x[j].next
            x[i].token = rank
            x[i].next = k
            x[j].next = 0
            remaining -= 1
            if k:
                x[k].prev = i
                self.add(q,x,i)
            if x[i].prev:
                self.add(q,x,x[i].prev)
        return remaining

    def merge(self, list tokens):
        cdef uint32_t i,n,t,size
        cdef vector[Node] x
        cdef priority_queue[uint64_t] q
        if not tokens:
            return []
        if len(tokens) >= (1<<32)-1:
            raise OverflowError("Document too large")
        n = <uint32_t>len(tokens)
        x.resize(n+1)
        for i in range(1,n+1):
            t = tokens[i-1]
            if t >= self.cutoff:
                raise ValueError("Expected stage-one IDs")
            x[i].token = t
        with nogil:
            size = self.reduce(&x[0],n,q)
        return self.unpack(&x[0], size)

    cdef list unpack(self, Node* x, uint32_t size):
        cdef list out = [None]*size
        cdef uint32_t i = 1, t
        for t in range(size):
            out[t] = self.output[x[i].token]
            i = x[i].next
        return out

    def batch_encoder(self, spec, byte):
        """Compile only fully recognized stage-one models, in learned ID order."""
        from rai_superbpe.train_bpe import SPECIAL_TOKENS

        model = spec["model"]
        vocab, merges = model.get("vocab", {}), model.get("merges", [])
        if (spec.get("version") != "1.0" or spec.get("truncation") is not None
                or spec.get("padding") is not None or spec.get("post_processor") is not None
                or model != dict(type="BPE", dropout=None, unk_token=None,
                                 continuing_subword_prefix=None, end_of_word_suffix=None,
                                 fuse_unk=False, byte_fallback=False, ignore_merges=False,
                                 vocab=vocab, merges=merges)
                or len(vocab) != self.cutoff or len(merges) + 384 != self.cutoff):
            return None
        # The scanner below implements exactly these two isolated split patterns.
        words = r"[^\r\n\p{L}\p{N}]?\p{L}+"
        tail = r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        for both, middle in ((False, r"|\p{N}"), (True, r"(?:-\p{L}+)*|\p{N}{1,3}")):
            if spec["pre_tokenizer"] == dict(type="Sequence", pretokenizers=[
                dict(type="Split", pattern={"Regex": words + middle + tail},
                     behavior="Isolated", invert=False),
                dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=False),
            ]):
                break
        else:
            return None
        if len(spec["added_tokens"]) != 128:
            return None
        for i, token in enumerate(SPECIAL_TOKENS):
            if (vocab.get(token) != i or spec["added_tokens"][i] !=
                    dict(id=i, content=token, special=True, normalized=False,
                         lstrip=False, rstrip=False, single_word=False)):
                return None
        alphabet = [0]*256
        for symbol, b in byte.items():
            alphabet[b] = vocab.get(symbol, -1)
        if sorted(alphabet) != list(range(128, 384)):
            return None
        pairs = []
        for rank, (left, right) in enumerate(merges, 384):
            a, b = vocab.get(left, -1), vocab.get(right, -1)
            if not (128 <= a < rank and 128 <= b < rank and vocab.get(left + right) == rank):
                return None
            pairs.append((a, b))
        first = RankedPairs(384, pairs, range(self.cutoff))
        return _BatchEncoder(first, self, both, alphabet)


cdef enum Kind:
    UNSUPPORTED = 0
    LETTER
    NUMBER
    NEWLINE
    SPACE
    WHITESPACE
    HYPHEN
    OTHER


cdef struct Symbol:
    uint8_t kind
    uint8_t width
    uint32_t ids[3]


cdef struct Text:
    const void* data
    uint32_t size
    bint wide


cdef inline uint32_t codepoint(Text text, uint32_t i) noexcept nogil:
    if text.wide:
        return (<const uint16_t*>text.data)[i]
    return (<const uint8_t*>text.data)[i]


cdef inline uint32_t split_end(const uint8_t* k, uint32_t i, uint32_t n, bint both) noexcept nogil:
    # k[n] is a zero sentinel. Match alternatives in the saved regex's order.
    cdef uint32_t j = i + 1, line = 0
    if k[i] == NUMBER:
        if both and k[j] == NUMBER:
            j += 1
            if k[j] == NUMBER:
                j += 1
        return j
    if k[i] == LETTER or (k[i] != NEWLINE and k[j] == LETTER):
        while k[j] == LETTER:
            j += 1
        while both and k[j] == HYPHEN and k[j+1] == LETTER:
            j += 1
            while k[j] == LETTER:
                j += 1
        return j
    if k[i] >= HYPHEN or (k[i] == SPACE and k[j] >= HYPHEN):
        while k[j] >= HYPHEN:
            j += 1
        while k[j] == NEWLINE:
            j += 1
        return j
    j = i
    while NEWLINE <= k[j] <= WHITESPACE:
        if k[j] == NEWLINE:
            line = j + 1
        j += 1
    if line:
        return line
    # \s+(?!\S) backtracks one space before a non-space, then \s+ handles one.
    return j-1 if j < n and j > i+1 else j


def _workers():
    if os.environ.get("TOKENIZERS_PARALLELISM", "true").lower() in ("", "0", "false", "off", "no", "f", "n"):
        return 1
    limit = min(6, os.cpu_count() or 1)
    for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(key, "").partition(",")[0].strip()
        if len(value) < 10 and value.isdecimal() and int(value):
            limit = min(limit, int(value))
    return limit


cdef class _BatchEncoder:
    cdef RankedPairs first, second
    cdef bint both
    cdef Symbol symbols[0x2070]

    def __cinit__(self, RankedPairs first not None, RankedPairs second not None, both, alphabet):
        alphabet = tuple(alphabet)
        if (first.cutoff != 384 or first.output.size() != second.cutoff
                or sorted(alphabet) != list(range(128, 384))):
            raise ValueError("Mismatched byte alphabet or merge tables")
        self.first, self.second, self.both = first, second, both
        # Restrict to NFC-stable starters. No composition pair ends in a starter
        # in these ranges. All other characters defer the entire row to Tokenizers.
        for cp in range(0x2070):
            ch = chr(cp)
            category = unicodedata.category(ch)
            if not (cp < 0x300 or 0x2002 <= cp <= 0x206f or
                    (0x370 <= cp < 0x600 and category.startswith("L")
                     and unicodedata.normalize("NFC", ch) == ch)):
                continue
            if category.startswith("L"):
                kind = LETTER
            elif category.startswith("N"):
                kind = NUMBER
            elif ch in "\r\n":
                kind = NEWLINE
            elif ch == " ":
                kind = SPACE
            elif category.startswith("Z") or ch in "\t\v\f\x85":
                kind = WHITESPACE
            elif ch == "-":
                kind = HYPHEN
            else:
                kind = OTHER
            self.symbols[cp].kind = kind
            encoded = ch.encode()
            self.symbols[cp].width = <uint8_t>len(encoded)
            for i, b in enumerate(encoded):
                self.symbols[cp].ids[i] = alphabet[b]

    cdef uint32_t encode(self, Text text, bint normalize, vector[Node]& nodes) except 0xffffffff nogil:
        cdef vector[uint8_t] kinds
        cdef priority_queue[uint64_t] q
        cdef uint32_t cp, i, j, start, end, offset, n, pos
        cdef Symbol* symbol
        cdef Node* part
        if not text.size:
            return 0
        kinds.resize(text.size + 1)
        for i in range(text.size):
            cp = codepoint(text, i)
            if cp >= 0x2070 or not self.symbols[cp].kind:
                return 0
            kinds[i] = self.symbols[cp].kind
        nodes.reserve(text.size // 3 + 1)
        nodes.resize(1)
        start = 0
        while start < text.size:
            end = split_end(kinds.data(), start, text.size, self.both)
            offset = <uint32_t>nodes.size() - 1
            for i in range(start, end):
                cp = codepoint(text, i)
                if normalize:
                    if 0x15e <= cp <= 0x15f:
                        cp += 0x218 - 0x15e
                    elif 0x162 <= cp <= 0x163:
                        cp += 0x21a - 0x162
                symbol = &self.symbols[cp]
                for j in range(symbol.width):
                    nodes.push_back(Node(symbol.ids[j], 0, 0))
            # Use the tail as scratch space, compacting each split in place.
            # Index 0 of part belongs to the previous split and is never written.
            n = <uint32_t>nodes.size() - offset - 1
            if n > 1:
                part = nodes.data() + offset
                n = self.first.reduce(part, n, q)
                pos = 1
                for j in range(1, n+1):
                    part[j].token = part[pos].token
                    pos = part[pos].next
                nodes.resize(offset + n + 1)
            start = end
        return self.second.reduce(nodes.data(), <uint32_t>nodes.size() - 1, q)

    def encode_batch(self, tuple texts, bint normalize):
        # The tuple owns the immutable input buffers until all workers finish.
        cdef Py_ssize_t i, count = len(texts), total = 0
        cdef int workers = 1
        cdef vector[Text] inputs
        cdef vector[vector[Node]] nodes
        cdef vector[uint32_t] sizes
        cdef list rows = [None] * count
        inputs.resize(count)
        nodes.resize(count)
        sizes.resize(count)
        for i in range(count):
            text = texts[i]
            if type(text) is str and PyUnicode_KIND(text) <= 2 and len(text) < ((1<<32)-2)//3:
                if not text:
                    rows[i] = []
                else:
                    inputs[i] = Text(PyUnicode_DATA(text), <uint32_t>len(text), PyUnicode_KIND(text) == 2)
                    total += len(text)
        if count > 1 and total >= 16384:
            workers = min(count, _workers())
        if workers == 1:
            with nogil:
                for i in range(count):
                    sizes[i] = self.encode(inputs[i], normalize, nodes[i])
        else:
            for i in prange(count, nogil=True, num_threads=workers, schedule="dynamic"):
                sizes[i] = self.encode(inputs[i], normalize, nodes[i])
        for i in range(count):
            if sizes[i]:
                rows[i] = self.second.unpack(nodes[i].data(), sizes[i])
        return rows

"""Verify stage-two IDs independently and attribute savings on public documents."""
import re
from array import array
from collections import Counter
from heapq import heappop, heappush
from itertools import chain

from rai_superbpe import load, raw_batch
from rai_superbpe.runtime import _complete
from rai_superbpe.train_bpe import prefix
from rai_superbpe.train_stage2 import allowed

BRIDGE = re.compile(r"[^\W\d_]\s+[^\W\d_]")


def replay(ids, ranks):
    """Heap oracle for lowest-rank, leftmost merges on a stage-one ID stream."""
    ids = list(ids)
    n = len(ids)
    prev, nxt = list(range(-1, n - 1)), list(range(1, n + 1))
    queue = []

    def offer(i):
        if i >= 0 and nxt[i] < n:
            rank = ranks.get((ids[i], ids[nxt[i]]))
            if rank is not None:
                heappush(queue, (rank, i))

    for i in range(n):
        offer(i)
    while queue:
        rank, i = heappop(queue)
        j = nxt[i]
        # Ignore stale pairs after either neighbour participates in another merge.
        if ids[i] is None or j == n or ranks.get((ids[i], ids[j])) != rank:
            continue
        ids[i], ids[j] = rank, None
        nxt[i] = nxt[j]
        if nxt[i] < n:
            prev[nxt[i]] = i
        offer(prev[i])
        offer(i)
    return [token for token in ids if token is not None]


def parent_ids(name, data):
    """Cache one full-budget parent at a time for the three stage-one cutoffs."""
    parent = load(name)
    rows = {}
    for domain, docs in data.items():
        rows[domain] = []
        for offset in range(0, len(docs), 32):
            batch = raw_batch(parent, docs[offset:offset + 32])
            rows[domain].extend(array("I", ids) for ids in batch)
    return parent, rows


def phrase_rules(tok):
    """Audit the Unicode ranks separately from the learned and regional text pairs."""
    upgrade = tok.manifest.get("unicode_upgrade")
    if upgrade:
        coverage = upgrade["source_coverage"]
        end = upgrade["source_vocab"]
        regional = tok.manifest["regional"]
        stop = regional["source_vocab"]
        if (end + upgrade["extra"] != stop or stop + regional["extra"] != tok.get_vocab_size()
                or upgrade["zero_counts_from_id"] + len(coverage["pairs"]) != end):
            raise ValueError("Inconsistent Unicode and regional rule ranges")
    elif tok.coverage == "unicode":
        coverage = tok.manifest["coverage"]
        stop = end = tok.get_vocab_size()
    else:
        return tok.rules

    start = end - len(coverage["pairs"])
    if tok.rules[start - tok.cutoff:end - tok.cutoff] != list(map(tuple, coverage["pairs"])):
        raise ValueError("Unicode ranks differ from the original profile")
    pending = set()
    for rank in range(start, stop):
        a, b = tok.rules[rank - tok.cutoff]
        if any(_complete(tok._pieces[i]) for i in (a, b)):
            raise ValueError(f"Non-fragment operand in Unicode merge {rank}")
        pending.discard(a)
        try:
            text = (tok._pieces[a] + tok._pieces[b]).decode()
        except UnicodeDecodeError as error:
            # The extension shares UTF-8 prefixes across several scalar completions.
            if rank < end or error.reason != "unexpected end of data":
                raise ValueError(f"Invalid Unicode merge {rank}") from error
            pending.add(rank)
        else:
            if "\ufffd" in text or (rank >= end and len(text.removeprefix(" ")) != 1):
                raise ValueError(f"Invalid Unicode completion {rank}")
    if pending:
        raise ValueError("Unused Unicode prefix")
    for rank in range(stop, tok.get_vocab_size()):
        if not allowed(rank, tok.decode([rank], False)):
            raise ValueError(f"Forbidden regional text at rank {rank}")
    return tok.rules[:start - tok.cutoff] + tok.rules[stop - tok.cutoff:]


class Audit:
    """Consumes the same batches used by the gate. Use unaligned fitted IDs."""

    def __init__(self, tok, parent, rows):
        self.tok, self.rows = tok, rows
        _, self.parts = prefix(parent, tok.cutoff)
        self.ranks = {pair: rank for rank, pair in enumerate(tok.rules, tok.cutoff)}
        self.hist = Counter()
        self.replays = self.documents = self.stage1_tokens = 0
        self.repairs = {}
        if tok.coverage == "reuse":
            coverage = tok.manifest["coverage"]
            self.repairs = {(a, b): [x, y] for a, b, x, y in coverage["pairs"]}
        for i in set(chain.from_iterable(phrase_rules(tok))):
            if i < tok.cutoff and not allowed(i, tok.base.decode([i], False)):
                raise ValueError(f"Forbidden stage-one symbol {i} in stage-two rules")

    def observe(self, domain, offset, batch, encoded):
        first = raw_batch(self.tok.base, batch)
        for j, (a, b) in enumerate(zip(first, encoded, strict=True)):
            parent = self.rows[domain][offset + j]
            expected = [x for token in parent for x in self.parts[token]]
            if self.tok.expand(b) != a or expected != a:
                raise ValueError(f"Stage-one expansion mismatch on {domain} document {offset + j}")
            if offset + j < 32:
                oracle = replay(a, self.ranks)
                if self.repairs:
                    for i in range(len(oracle) - 1):
                        pair = tuple(oracle[i:i + 2])
                        if pair in self.repairs:
                            oracle[i:i + 2] = self.repairs[pair]
                if oracle != b:
                    raise ValueError(f"Rank replay failed on {domain} document {offset + j}")
                self.replays += 1
            self.hist.update(b)
            self.documents += 1
            self.stage1_tokens += len(a)

    def result(self):
        tok = self.tok
        tail = Counter({i: n for i, n in self.hist.items() if i >= tok.cutoff})
        savings = {"letters_across_whitespace": 0, "other": 0}
        for i, n in tail.items():
            group = "letters_across_whitespace" if BRIDGE.search(tok.decode([i], False)) else "other"
            savings[group] += n * (len(tok.parts[i]) - 1)
        if self.hist.total() + sum(savings.values()) != self.stage1_tokens:
            raise ValueError("Savings do not reconcile with stage-one token count")
        return {
            "parent": tok.manifest["parent"], "cutoff": tok.cutoff,
            "rules": len(tok.rules), "types_used": len(tail),
            "stage2_occurrences": tail.total(), "max_width": max(map(len, tok.parts)),
            "stage1_tokens": self.stage1_tokens, "final_tokens": self.hist.total(),
            "verified_documents": self.documents, "rank_replays": self.replays,
            "savings": savings,
            "most_used": [{"text": tok.decode([i], False), "n": n} for i, n in tail.most_common(30)],
        }

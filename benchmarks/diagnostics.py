"""Verify stage-two IDs independently and attribute savings on public documents."""
import re
from array import array
from collections import Counter
from heapq import heappop, heappush
from itertools import chain

from rai_superbpe import load, raw_batch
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


class Audit:
    """Consumes the same batches used by the gate. Use unaligned fitted IDs."""

    def __init__(self, tok, parent, rows):
        self.tok, self.rows = tok, rows
        _, self.parts = prefix(parent, tok.cutoff)
        self.ranks = {pair: rank for rank, pair in enumerate(tok.rules, tok.cutoff)}
        self.hist = Counter()
        self.replays = self.documents = self.stage1_tokens = 0
        # The learned 16k phrase rules exclude partial bytes. Optional coverage
        # rules are a separate final set and must only complete UTF-8 fragments.
        coverage = tok.manifest.get("coverage", {})
        self.repairs = {}
        learned = tok.rules
        if tok.coverage == "unicode":
            learned = tok.rules[:-len(coverage["pairs"])]
            for a, b in coverage["pairs"]:
                if any("\ufffd" not in tok.decode([i]) for i in (a, b)) or "\ufffd" in tok.decode([a, b]):
                    raise ValueError("Invalid Unicode merge")
        elif tok.coverage == "reuse":
            self.repairs = {(a, b): [x, y] for a, b, x, y in coverage["pairs"]}
        for i in set(chain.from_iterable(learned)):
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
                    for j in range(len(oracle) - 1):
                        pair = tuple(oracle[j:j + 2])
                        if pair in self.repairs:
                            oracle[j:j + 2] = self.repairs[pair]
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

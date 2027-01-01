"""Acyclic boundary transducer for local SuperBPE merge conflicts.

A decision consumes one trained vocabulary surface, checks bounded left and
right context and emits a cut on each side. Compilation interns equivalent
states and lowers them to one stock Tokenizers Split expression. No code
from this module is required to load the result.
"""

from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer


def closure(engine, backend, *, contextual_whitespace=False):
    """Complete valid ranked routes across the *whole* byte alphabet and vocabulary."""
    spec = json.loads(backend.to_str())
    model = spec["model"]
    merges, vocab = model["merges"], model["vocab"]
    ranks = {idx: rank for rank, idx in enumerate(engine.perm)}
    ordered = [engine.id_to_token(idx) for idx in engine.perm[128:]]
    known = set(map(tuple, merges))
    original = len(merges)

    def safe_route(word):
        # A whitespace entry may only be produced before another token.
        # A global route must also work on the isolated whitespace run.
        idx = vocab.get(word, -1)
        if idx < 128:
            return False
        text = engine._pieces[idx].decode(errors="replace")
        if not text.isspace() or engine.raw_batch([text])[0] == [idx]:
            return True
        # A domain-specific fit can also learn vetoes for trailing whitespace.
        # Require a positive witness before making that route available.
        return contextual_whitespace and engine.raw_batch([text + "0"])[0][0] == idx

    def missing():
        bpe = backend.model
        for word in ordered:
            tokens = bpe.tokenize(word)
            if len(tokens) != 1 or tokens[0].id != vocab[word]:
                yield [t.value for t in tokens]

    before = None
    for _ in range(12):
        failed = list(missing())
        if before is None:
            before = len(failed)
        extra = {
            (a, b)
            for row in failed
            for a, b in itertools.pairwise(row)
            if (a, b) not in known and safe_route(a + b)
        }
        if not extra:
            if backend.get_vocab() != engine.get_vocab():
                raise ValueError("Completion changed the vocabulary")
            return backend, {
                "unreachable_before": before,
                "unreachable_after": len(failed),
                "completion_merges": len(merges) - original,
            }
        known.update(extra)
        merges.extend(sorted(extra, key=lambda p: (ranks[vocab["".join(p)]], p)))
        backend = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
        backend.encode_special_tokens = True
    raise ValueError("Vocabulary completion did not converge")


def _escape(s):
    return (
        re.escape(s)
        .replace(r"\ ", " ")
        .replace("\\\n", r"\n")
        .replace("\\\t", r"\t")
        .replace("\\\r", r"\r")
    )


def _union(parts):
    if len(parts) == 1:
        return parts[0]
    return "(?:" + "|".join(parts) + ")"


def _render(root):
    """Minimize a finite dictionary bottom up. Terminal outputs carry context guards."""
    registry = {}
    codes = []

    def visit(node):
        edges = tuple(
            (letter, visit(next_node))
            for letter, next_node in sorted(((k, v) for k, v in node.items() if k is not None))
        )
        key = edges, tuple(sorted(node.get(None, ())))
        if key in registry:
            return registry[key]
        groups = defaultdict(list)
        for letter, index in edges:
            groups[index].append(_escape(letter))
        paths = []
        for index, letters in groups.items():
            label = letters[0] if len(letters) == 1 else "[" + "".join(letters) + "]"
            paths.append(label + codes[index])
        paths.extend(key[1])
        index = len(codes)
        codes.append(_union(paths))
        registry[key] = index
        return index

    if not root:
        return "", 0
    return codes[visit(root)], len(codes)


def expression(engine, decisions):
    """Lower bounded decisions to a greedy regular language with one action (isolate)."""
    groups = defaultdict(set)
    for rank, left, right, at_start, at_end in decisions:
        if not 128 <= rank < len(engine.perm):
            raise ValueError("Invalid learned rank")
        body = engine._pieces[engine.perm[rank]].decode()
        if not body or len(left) > 6 or len(right) > 6:
            raise ValueError("Invalid boundary rule")
        groups[(body, left, at_start)].add((right, at_end))
    root = {}
    for (body, left, at_start), rights in sorted(groups.items()):
        node = root
        for c in body:
            node = node.setdefault(c, {})
        prefix = (r"\A" if at_start else "") + _escape(left)
        check = "(?<=" + prefix + _escape(body) + ")" if prefix else ""
        following = {}
        for right, at_end in sorted(rights):
            child = following
            for c in right:
                child = child.setdefault(c, {})
            child.setdefault(None, set()).add(r"\z" if at_end else "")
        suffix, _ = _render(following)
        if suffix:
            check += "(?=" + suffix + ")"
        node.setdefault(None, set()).add(check)
    return _render(root)


def apply_boundaries(engine, backend, decisions, original):
    """Replace the boundary pass in place. Subsequent passes would split protected tokens."""
    from tokenizers import Regex, pre_tokenizers

    rules, states = expression(engine, decisions)
    pattern = rules + "|" + original if rules else original
    boundary = pre_tokenizers.Split(Regex(pattern), behavior="isolated")
    # Keep the original numeric grouping and ByteLevel transformation unchanged.
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [boundary, backend.pre_tokenizer[1], backend.pre_tokenizer[2]]
    )
    return {"decisions": len(decisions), "states": states, "regex_chars": len(pattern)}


DEFAULT_PROGRAM = Path(__file__).with_name("native_rules.json")


def saved_program(engine, path=DEFAULT_PROGRAM):
    catalog = json.loads(Path(path).read_bytes())
    match = catalog["models"].get(engine.manifest["rules_sha256"])
    if match is None or match["stage1"] != engine.manifest["stage1_sha256"]:
        raise ValueError("No matching boundary program for this model")
    return match

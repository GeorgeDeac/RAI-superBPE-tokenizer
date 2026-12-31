"""The extended prompt set used to compare B and X prefix reuse."""
import random
import re

from benchmarks.common import PUBLIC


def word_pairs(data):
    """Same 14,633 continuations as the original SuperBPE streaming experiment."""
    docs = [doc for k in (*PUBLIC, "web") for doc in data[k]]
    random.Random(77).shuffle(docs)
    rng = random.Random(222)
    pairs = []
    for doc in docs:
        if len(doc) < 300:
            continue
        choices = [m.start() for m in re.finditer(r"(?<=\w)(?= [^\W\d_])", doc)
                   if 128 <= m.start() < len(doc) - 80]
        for p in rng.sample(choices, min(4, len(choices))):
            pairs.append((doc[max(0, p - 256):p], doc[p:p + 80]))
    return pairs

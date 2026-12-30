"""Literal controls, number grouping and append stability on Romanian text."""
import random
import re

from rai_superbpe import SuperBPE, raw_batch
from rai_superbpe.train_bpe import N_SPECIAL, SPECIAL_TOKENS


def prompt_pairs(data):
    patterns = {
        "word": r"(?<=\w)(?= [^\W\d_])",
        "inside": r"(?<=[^\W\d_])(?=[^\W\d_])",
        "sentence": r"(?<=[.!?])(?= [^\W\d_])",
        "colon": r"(?<=:)(?= [^\W\d_])",
        "newline": r"(?<=\n)(?=[^\W\d_])",
    }
    docs = [text for domain in ("wiki", "books", "legal") for text in data[domain]]
    random.Random(77).shuffle(docs)
    pairs = {}
    for name, regex in patterns.items():
        pattern = re.compile(regex)
        rows = pairs[name] = []
        for doc in docs:
            if match := pattern.search(doc, 32, len(doc) - 40):
                p = match.start()
                start = max(0, p - 120)
                rows.append((doc[start:p], doc[start:p + 40]))
                if len(rows) == 500:
                    break
    return pairs


def rollback(before, after):
    common = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b),
                  min(len(before), len(after)))
    return len(before) - common


def numeric():
    rng = random.Random(30)
    texts = []
    for _ in range(500):
        a = str(rng.randrange(10**8)).zfill(8)
        b = str(rng.randrange(10**6)).zfill(6)
        texts.extend([f"Codul este {a}, repet: {a}.", f"{a} + {b} = {int(a) + int(b)}"])
    return texts


def digit_pieces(tok, ids):
    return [s for i in ids if (s := tok.id_to_token(i)).isdigit()]


def evaluate(tok, pairs):
    literal = " | ".join(SPECIAL_TOKENS)
    ids = raw_batch(tok, [literal])[0]
    if min(ids) < N_SPECIAL or tok.decode(ids, False) != literal:
        raise ValueError("Control string changed or emitted a reserved ID")
    numbers = numeric()
    encoded = raw_batch(tok, numbers)
    if any(tok.decode(ids, False) != text for ids, text in zip(encoded, numbers, strict=True)):
        raise ValueError("Numeric round trip failed")
    if isinstance(tok, SuperBPE):
        reference = raw_batch(tok.base, numbers)
        for a, b in zip(reference, encoded, strict=True):
            if digit_pieces(tok.base, a) != digit_pieces(tok, b):
                raise ValueError("Stage two changed a numeric group")

    prompts = {}
    for key, rows in pairs.items():
        prefixes = raw_batch(tok, [p for p, _ in rows])
        full = raw_batch(tok, [text for _, text in rows])
        edits = [rollback(a, b) for a, b in zip(prefixes, full, strict=True)]
        prompts[key] = {
            "n": len(rows), "changed": sum(n > 0 for n in edits),
            "max_rollback": max(edits, default=0), "rolled_back_ids": sum(edits),
            "previous_ids": sum(map(len, prefixes)),
        }
    return {
        "prompts": prompts, "literal_controls": len(SPECIAL_TOKENS),
        "numeric_templates": len(numbers), "numeric_tokens": sum(map(len, encoded)),
        "numeric_roundtrip_failures": 0, "stage2_grouping_checked": isinstance(tok, SuperBPE),
    }

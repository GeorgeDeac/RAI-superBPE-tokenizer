"""Content-only Romanian G2 probes. Adapted from RAI Lab (Apache-2.0).

The probe set, provenance and license are in data/g2. Compare the same forms
in isolation and in sentences without disturbing the paragraph benchmark.
"""
import json
import re
import unicodedata
from pathlib import Path

PROBES = Path(__file__).resolve().parents[1] / "data/g2/probes.json"
CEDILLA = str.maketrans("șȘțȚ", "şŞţŢ")
PLAIN = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")


def load_probes():
    return json.loads(PROBES.read_bytes())


def span_ids(encoding, start, end):
    """Include every overlapping piece, even repeated byte fallback offsets."""
    ids = []
    covered = start
    for token, (left, right) in zip(encoding.ids, encoding.offsets, strict=True):
        if max(left, start) < min(right, end):
            if left > covered:
                break
            ids.append(token)
            covered = max(covered, right)
    if covered < end or not ids:
        raise ValueError(f"Incomplete token coverage for [{start}, {end})")
    return ids


def form_metrics(ids, clitics, groups):
    lengths = [len(ids[f]) for f in clitics]
    inflected = [len(ids[f]) for _, forms in groups for f in forms]
    shared = sum(len({ids[f][0] for f in forms}) <= 2 for _, forms in groups)
    return {
        "clitics_tok_per_form": round(sum(lengths) / len(lengths), 2),
        "clitics_le2_tok_pct": round(100 * sum(n <= 2 for n in lengths) / len(lengths), 1),
        "inflection_tok_per_form": round(sum(inflected) / len(inflected), 2),
        "first_id_sharing_pct": round(100 * shared / len(groups), 1),
    }


def compression(tokens, plain_tokens, words, nbytes):
    return {
        "tokens": tokens, "plain_tokens": plain_tokens, "words": words, "bytes": nbytes,
        "tok_per_word": round(tokens / words, 4),
        "bytes_per_tok": round(nbytes / tokens, 3),
        "strip_diac_inflation_pct": round(100 * (plain_tokens - tokens) / tokens, 2),
    }


def evaluate(tok, probes):
    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    domains = {}
    for domain, paragraphs in probes["domain_corpus"].items():
        text = "\n".join(paragraphs)
        domains[domain] = compression(
            len(encode(text).ids), len(encode(text.translate(PLAIN)).ids),
            len(text.split()), len(text.encode("utf-8")),
        )
    overall = compression(*(sum(d[k] for d in domains.values())
                            for k in ("tokens", "plain_tokens", "words", "bytes")))

    cedilla_matches = nfd_matches = modern_count = old_count = 0
    sentences = probes["cedilla_sentences"]
    for sentence in sentences:
        modern = encode(sentence).ids
        legacy = encode(sentence.translate(CEDILLA)).ids
        modern_count += len(modern)
        old_count += len(legacy)
        cedilla_matches += modern == legacy
        nfd_matches += modern == encode(unicodedata.normalize("NFD", sentence)).ids

    clitics = probes["clitics_30"]
    groups = probes["inflection_paradigms"]
    forms = clitics + [f for _, group in groups for f in group]
    isolated = {form: encode(form).ids for form in forms}
    context = {}
    for sentence in probes["context_sentences"]:
        encoding = encode(sentence)
        for word in re.finditer(r"[\w-]+", sentence):
            form = word.group()
            if form in isolated:
                if form in context:
                    raise ValueError(f"Duplicate context for {form}")
                context[form] = span_ids(encoding, *word.span())
    if context.keys() != isolated.keys() or len(context) != len(forms):
        raise ValueError("Every probe form needs exactly one context")

    pairs = probes["minimal_pairs_20"]
    distinct = sum(encode(a).ids != encode(b).ids for a, b in pairs)
    return {
        "vocab_size": tok.get_vocab_size(),
        "overall": overall,
        "by_domain": domains,
        "words_per_1000_tok": round(1000 * overall["words"] / overall["tokens"], 1),
        "cedilla_exact_id_match_pct": round(100 * cedilla_matches / len(sentences), 1),
        "cedilla_token_inflation_pct": round(100 * (old_count - modern_count) / modern_count, 2),
        "nfd_exact_id_match_pct": round(100 * nfd_matches / len(sentences), 1),
        "minimal_pair_distinct_pct": round(100 * distinct / len(pairs), 1),
        "isolated": form_metrics(isolated, clitics, groups),
        "in_sentence": form_metrics(context, clitics, groups),
    }

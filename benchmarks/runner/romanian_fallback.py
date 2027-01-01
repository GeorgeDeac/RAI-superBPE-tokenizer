"""Replay G2 v0 from corpus files alone, without importing code from the input directory."""

import csv
import hashlib
import json
import re
from collections import Counter

import numpy as np

from rai_superbpe import normalize

from .. import compare_noise, g2, g2_audit
from ..common import read, sha
from ..compare_common import name
from ..coverage_g2 import MANIFEST, REGISTRY
from ..parallel import read_counts
from ..romanian_pairs import WORDS

DOMAINS = ("wiki", "books", "legal", "news", "forums")
FORMS = ("normalised", "original", "cedilla", "stripped", "upper", "title")
# bakeoff/variants.py at coverage_g2.REVISION (Apache-2.0). str.title() would lowercase acronyms.
_INITIAL = re.compile(r"(?<![^\W\d_])[^\W\d_]")
_FIELDS = {
    "G2 byte fallback (%)": "macro_fallback_pct",
    "G2 tokens/word": "macro_fr",
    "G2 characters/token": "macro_cr",
    "G2 stripped overhead (%)": "macro_to_stripped_pct",
    "G2 cedilla overhead (%)": "macro_to_cedilla_pct",
    "G2 tokens": "normalised",
    "G2 original fallback (%)": "macro_original_fallback_pct",
    "G2 partial tokens": "partial_normalised",
    "G2 unknown tokens": "unk_normalised",
    "G2 inexact normalized documents": "inexact_docs",
    "G2 lossy original documents": "lossy_docs",
}


def sources(root, inputs):
    """Accept the checkout, its corpus directory, or the manifest with data alongside."""
    location = inputs.get("g2", root.parent / "upstream/tokenizer-bakeoff/corpus")
    if location.is_dir():
        if (location / "corpus").is_dir():
            location = location / "corpus"
        elif location.name == "data" and (location.parent / "manifest.jsonl").is_file():
            location = location.parent
        location = location / "manifest.jsonl"
    if not location.is_file():
        raise FileNotFoundError("G2 requires the pinned corpus/manifest.jsonl and five corpus/data JSONL files")
    return [location, *(location.parent / "data" / f"{d}.jsonl" for d in DOMAINS)]


def _documents(files, profile):
    manifest, *paths = files
    if sha(manifest) != MANIFEST:
        raise ValueError("G2 manifest differs from the pinned v0 corpus")
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    if [r["domain"] for r in rows] != profile["domains"]:
        raise ValueError("G2 domains differ from the archive")
    by_id = {}
    for domain, path in zip(DOMAINS, paths, strict=True):
        if not path.is_file():
            raise FileNotFoundError(f"G2 requires corpus/data/{domain}.jsonl")
        for line in path.read_bytes().splitlines():
            item = json.loads(line)
            if item["id"] in by_id:
                raise ValueError("Duplicate G2 document")
            by_id[item["id"]] = domain, item["text"]
    if set(by_id) != {r["id"] for r in rows}:
        raise ValueError("G2 document IDs differ from the manifest")
    docs = []
    for i, row in enumerate(rows):
        domain, raw = by_id[row["id"]]
        clean = normalize(raw)
        if (domain != row["domain"] or hashlib.sha256(raw.encode()).hexdigest() != row["sha256"]
                or hashlib.sha256(clean.encode()).hexdigest() != row["sha256_normalised"]
                or len(clean) != profile["chars"][i] or len(WORDS.findall(clean)) != profile["words"][i]):
            raise ValueError(f"G2 document {i} or its shared denominators differ from the archive")
        docs.append((raw, clean))
    return docs


def _variant(raw, clean, form):
    if form == "original":
        return raw
    if form == "normalised":
        return clean
    if form == "upper":
        return clean.upper()
    if form == "title":
        return _INITIAL.sub(lambda m: m[0].upper(), clean)
    return clean.translate({"cedilla": g2.CEDILLA, "stripped": g2.PLAIN}[form])


def _measure(tok, docs, domains):
    # G2 excludes only the model's declared unknown ID from isolated U+FFFD counts.
    model = json.loads(getattr(tok, "base", tok).to_str())["model"]
    unk = tok.token_to_id(model["unk_token"]) if model.get("unk_token") else model.get("unk_id")
    unknown = set() if unk is None else {unk}
    fragments = {}
    counts = np.empty((len(docs), len(FORMS), 2), dtype=np.int64)
    details = {}
    for j, form in enumerate(FORMS):
        total, groups = Counter(), {}
        for domain in sorted(set(domains)):
            indices = np.flatnonzero(domains == domain)
            group = Counter(docs=len(indices))
            for start in range(0, len(indices), 32):
                batch = indices[start:start + 32]
                texts = [_variant(*docs[i], form) for i in batch]
                row = compare_noise.score(tok, texts, fragments, unknown)
                counts[batch, j] = np.column_stack((row["tokens"], row["partial"]))
                group.update(tokens=sum(row["tokens"]), partial=sum(row["partial"]),
                             affected_docs=sum(x > 0 for x in row["partial"]),
                             unknown=row["unk"], inexact=row["changed"], lossy=row["failures"])
            groups[domain] = dict(group)
            total.update(group)
        details[form] = {**total, "domains": groups}
    return counts, details


def _rates(counts, forms, profile, bootstrap):
    """Match bakeoff.bootstrap's sorted strata, paired multinomial draws and CSV precision."""
    domains = np.asarray(profile["domains"])
    rng = np.random.default_rng(bootstrap["seed"])
    data = np.column_stack((profile["words"], profile["chars"], counts.reshape(len(domains), -1)))
    sums = []
    order = sorted(set(domains))
    for domain in order:
        rows = data[domains == domain]
        n = len(rows)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=bootstrap["replicates"])
        sums.append(np.vstack((rows.sum(axis=0), weights.astype(float) @ rows)))
    # First row per domain is the observed count. The rest are paired replicates.
    words, chars, *columns = np.moveaxis(np.asarray(sums), -1, 0)
    normalised = columns[0]
    for j, form in enumerate(FORMS):
        tokens, partial = columns[2 * j:2 * j + 2]
        for i, domain in enumerate(order):
            forms[form]["domains"][domain]["words"] = int(words[i, 0])
        for field, a, b in (("fr", tokens, words), ("fallback_pct", partial, tokens),
                            ("overhead_pct", tokens, normalised), ("cr", chars, tokens)):
            if field == "cr" and form != "normalised":
                continue
            ratios = a / b
            for key, rate in (("macro", ratios.mean(axis=0)), ("pooled", a.sum(axis=0) / b.sum(axis=0))):
                values = [rate[0], *np.percentile(rate[1:], [2.5, 97.5])]
                if field.endswith("_pct"):
                    values = [100 * (v - int(field == "overhead_pct")) for v in values]
                forms[form][f"{key}_{field}"] = [round(float(v), 8 if field.endswith("_pct") else 7)
                                                for v in values]


def _label(key):
    if key in g2_audit.PROFILES or key.startswith("rai-superbpe-") or key == g2_audit.RELEASE:
        return name(g2_audit.local_name(key))
    return key


def _references(directory, profile):
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = {r["tokenizer"]: r for r in csv.DictReader(stream)}
    if rows.keys() != profile["models"].keys():
        raise ValueError("G2 archive roster mismatch")
    refs = {}
    for key, row in rows.items():
        if (int(row["words"]) != sum(profile["words"]) or int(row["characters"]) != sum(profile["chars"])
                or any(sum(v) != int(row[k]) for k, v in profile["models"][key].items())):
            raise ValueError("G2 archive totals disagree with the paired counts")
        refs[_label(key)] = {label: float(row[field]) for label, field in _FIELDS.items()}
    return refs


def fallback(ctx):
    directory = ctx.root / "reports/g2-bakeoff"
    profile = read_counts(directory / "paired-counts.json.gz")
    bootstrap = read(directory / "paired.json")
    if profile["corpus"] != MANIFEST or profile["registry"] != REGISTRY or bootstrap["corpus"] != MANIFEST:
        raise ValueError("Expected the pinned G2 corpus and registry")
    docs = _documents(sources(ctx.root, ctx.inputs), profile)
    refs = _references(directory, profile)
    counts, forms = _measure(ctx.tok, docs, np.asarray(profile["domains"]))
    _rates(counts, forms, profile, bootstrap)
    norm, raw = forms["normalised"], forms["original"]
    row = {
        "macro_fallback_pct": norm["macro_fallback_pct"][0], "macro_fr": norm["macro_fr"][0],
        "macro_cr": norm["macro_cr"][0], "normalised": norm["tokens"], "partial_normalised": norm["partial"],
        "unk_normalised": norm["unknown"], "inexact_docs": norm["inexact"], "lossy_docs": raw["lossy"],
        "macro_original_fallback_pct": raw["macro_fallback_pct"][0],
        "macro_to_stripped_pct": forms["stripped"]["macro_overhead_pct"][0],
        "macro_to_cedilla_pct": forms["cedilla"]["macro_overhead_pct"][0],
    }
    metrics = {label: row[field] for label, field in _FIELDS.items()}
    for form in ("upper", "title"):
        metrics[f"G2 {form} overhead (%)"] = forms[form]["macro_overhead_pct"][0]
    errors = []
    for form, result in forms.items():
        failures = result["inexact"] if form == "normalised" else result["lossy"]
        if failures or result["unknown"]:
            errors.append(f"G2 {form} had {failures} failed round trips and {result['unknown']} unknown tokens")
    digest = hashlib.sha256(counts[:, 0].astype("<u4").tobytes()).hexdigest()
    return {
        "metrics": metrics,
        "lower": [k for k in metrics if k != "G2 characters/token"],
        "references": refs,
        "details": {
            "documents": len(docs), "words": sum(profile["words"]), "characters": sum(profile["chars"]),
            "corpus": MANIFEST, "registry": REGISTRY, "document_counts_sha256": digest, "forms": forms,
            "bootstrap": {k: bootstrap[k] for k in ("seed", "replicates")},
        },
        "notes": [
            "G2 rates weight five domains equally. All six forms share the normalized G2 word counts.",
            "Rate arrays give the estimate and 95% limits from paired resampling within each domain.",
            "Fallback counts isolated U+FFFD decodes, excluding unknown IDs. Check lossy rows before comparing.",
            "Uppercase and title case have no rankings in the published G2 summary.",
        ],
        "errors": errors,
    }

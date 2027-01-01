"""Measure a loaded checkpoint on the public Romanian corpus and language probes."""

from importlib.util import find_spec
from itertools import islice
from pathlib import Path
from statistics import mean

from rai_superbpe import normalize

from .. import compare_features, g2, public, supplement, syntax
from ..common import read, sha, texts
from ..compare_common import name, unknown_ids
from ..parallel import ALL, read_counts


def fallback(ctx):
    from . import romanian_fallback

    return romanian_fallback.fallback(ctx)


def dependencies(suite, root, inputs) -> list[Path]:
    """Include the measured inputs and the archived evidence used for comparisons."""
    data = root / "data"
    reports = root / "reports"
    modules = {"common", "compare_common", "public", "parallel", "parallel_inputs", "g2",
               "romanian_pairs", "romanian_pairs_data", "romanian_pairs_review"}
    files = [
        root / "benchmarks/runner/romanian.py", data / "controls/checksums.json", data / "parallel.json",
        *(root / "src/rai_superbpe" / f for f in (
            "__init__.py", "names.py", "runtime.py", "text.py", "stream.py", "checksums.json", "external.json"
        )),
    ]
    native = find_spec("rai_superbpe._native._merge")
    if native and native.origin:
        files.append(Path(native.origin))
    if suite == "compression":
        files.extend(data / "public" / f"{d}.jsonl" for d in public.DOMAINS)
        files.extend((reports / "public.json", reports / "parallel/spacing.json.gz"))
    elif suite == "fallback":
        from . import romanian_fallback

        modules.update(("coverage_g2", "g2_audit", "compare_noise", "sensitivity_noise"))
        files.append(root / "benchmarks/runner/romanian_fallback.py")
        files.extend(romanian_fallback.sources(root, inputs))
        files.extend(reports / "g2-bakeoff" / f for f in ("summary.csv", "paired-counts.json.gz", "paired.json"))
    elif suite == "linguistic":
        modules.update(("syntax", "supplement", "compare_features"))
        files.extend(data / f for f in ("g2/probes.json", "rai108/test.jsonl", "domain/proxy.json", "domain/holdout.json"))
        files.extend(data / "ud" / f"{f}.gz" for f in syntax.SHA256)
        files.extend(reports / f for f in (
            "linguistic/g2.json", "linguistic/syntax.json", "leaderboards/features-counts.json.gz"
        ))
    else:
        raise ValueError(f"Unknown Romanian suite {suite}")
    return files + [root / "benchmarks" / f"{m}.py" for m in sorted(modules)]


def _public_metrics(size, tokens, collapsed, failures=None):
    row = {
        "Public characters/token": size["chars"] / tokens,
        "Public tokens/word": tokens / size["words"],
        "Public tokens": tokens,
        "Public bytes/token": size["bytes"] / tokens,
        "Public collapsed tokens": collapsed,
    }
    if failures is not None:
        row["Public round-trip failures"] = failures
    return row


def _public_comparisons(root, meta, size, scored):
    archive = read(root / "reports/public.json")
    spacing = read_counts(root / "reports/parallel/spacing.json.gz")
    if (meta != spacing["inputs"] or meta != archive["corpus"] or set(spacing["models"]) != set(ALL)
            or not archive["models"].keys() <= spacing["models"].keys()):
        raise ValueError("Public corpus or comparison roster differs from the archives")
    refs, paired = {}, {}
    for key, counts in spacing["models"].items():
        before, after = counts["before"], counts["after"]
        if len(before) != size["docs"] or len(after) != size["docs"]:
            raise ValueError("Incomplete public document counts")
        # The spacing archive keeps per-document lengths for the full comparison panel.
        domains = {}
        start = 0
        for domain in public.DOMAINS:
            end = start + meta[domain]["docs"]
            domains[domain] = {"counts": before[start:end]}
            start = end
        saved = archive["models"].get(key)
        if saved and (sum(after) != saved["collapsed"] or sum(before) != saved["tokens"] or any(
                saved["domains"][d]["counts"] != domains[d]["counts"] for d in domains)):
            raise ValueError("Public and spacing archives disagree on paired counts")
        label = name(key)
        refs[label] = _public_metrics(size, sum(before), sum(after), saved["failures"] if saved else None)
        paired[label] = public.paired(scored, {"domains": domains})
    return refs, paired


def compression(ctx):
    """Pooled compression with the original 1,000 paired whole-document resamples."""
    if ctx.smoke:
        docs = {d: list(islice(texts(ctx.root / "data/public" / f"{d}.jsonl"), 2)) for d in public.DOMAINS}
        meta = {d: {"docs": len(rows), "chars": sum(map(len, rows)), "words": sum(len(t.split()) for t in rows),
                    "bytes": sum(len(t.encode()) for t in rows)} for d, rows in docs.items()}
    else:
        docs, meta = public.corpus()
    size = {k: sum(row[k] for row in meta.values()) for k in ("docs", "words", "chars", "bytes")}
    scored = public.score(ctx.tok, docs)
    if any(not all(row["counts"]) for row in scored["domains"].values()):
        raise ValueError("Empty public document encoding")
    metrics = _public_metrics(size, scored["tokens"], scored["collapsed"], scored["failures"])
    refs, paired = ({}, {}) if ctx.smoke else _public_comparisons(ctx.root, meta, size, scored)
    notes = ["Smoke sample of two documents per domain. Full-corpus rankings are omitted."] if ctx.smoke else [
        "Pooled rates use normalized text and whitespace words. A positive paired saving means fewer tokens.",
        "95% intervals resample paired documents 1,000 times with seed 42. Only measured integrity rows are ranked.",
    ]
    return {
        "metrics": metrics,
        "lower": ["Public tokens/word", "Public tokens", "Public collapsed tokens", "Public round-trip failures"],
        "references": refs,
        "details": {"documents": size["docs"], "corpus": meta, "score": scored, "paired": paired},
        "notes": notes,
        "errors": [f"{scored['failures']} normalized public documents failed decoding"] if scored["failures"] else [],
    }


def _g2_metrics(row):
    return {
        "G2 probe tokens/word": row["overall"]["tok_per_word"],
        "G2 probe stripped overhead (%)": row["overall"]["strip_diac_inflation_pct"],
        "G2 probe cedilla matches (%)": row["cedilla_exact_id_match_pct"],
        "G2 probe NFD matches (%)": row["nfd_exact_id_match_pct"],
        "G2 distinct minimal pairs (%)": row["minimal_pair_distinct_pct"],
        "G2 clitic tokens/form": row["in_sentence"]["clitics_tok_per_form"],
        "G2 inflection tokens/form": row["in_sentence"]["inflection_tok_per_form"],
    }


def _ud_metrics(row):
    return {
        "UD tokens": row["tokens"],
        "UD p99 dependency distance": row["overall"]["p99"],
        "UD arcs missed at 32 tokens": row["overall"]["missed"]["32"],
    }


def _short_metrics(rows):
    before, after = (rows[k]["counts"] for k in ("rai108", "rai108_plain"))
    triples = rows["triples"]["counts"]
    return {
        "RAI108 tokens": sum(before),
        "RAI108 stripped tokens": sum(after),
        "RAI108 mean absolute change": mean(abs(x - y) for x, y in zip(before, after, strict=True)),
        "Single-token triples": triples.count(1),
        "Numeric triple tokens": sum(triples),
        "Technical tokens": sum(sum(rows[k]["counts"]) for k in compare_features.GROUPS),
    }


class _CheckedEncoder:
    """Audit the exact calls made by the two offset-based scorers without re-encoding."""

    def __init__(self, tok):
        self.tok = tok
        self.unknown = unknown_ids(tok)
        self.failures = self.unknown_inputs = 0

    def get_vocab_size(self):
        return self.tok.get_vocab_size()

    def _check(self, text, encoding):
        ids = encoding.ids
        back = self.tok.decode(ids, skip_special_tokens=False)
        self.failures += back != text and normalize(back) != normalize(text)
        self.unknown_inputs += not self.unknown.isdisjoint(ids)
        return encoding

    def encode(self, text, **kwargs):
        return self._check(text, self.tok.encode(text, **kwargs))

    def encode_batch(self, texts, **kwargs):
        batch = self.tok.encode_batch(texts, **kwargs)
        return [self._check(t, enc) for t, enc in zip(texts, batch, strict=True)]


def linguistic(ctx):
    reports = ctx.root / "reports"
    data = ctx.root / "data"
    probes = read(data / "g2/probes.json")
    paragraphs = sum(map(len, probes["domain_corpus"].values()))
    g2_ref = read(reports / "linguistic/g2.json")
    ud_ref = read(reports / "linguistic/syntax.json")
    short_ref = read_counts(reports / "leaderboards/features-counts.json.gz")
    groups = {
        **supplement.prompts(), "triples": public.TRIPLES,
        "technical": read(data / "domain/proxy.json")["technical_eval"],
        **read(data / "domain/holdout.json"),
    }
    if (g2_ref["sha256"] != sha(data / "g2/probes.json") or paragraphs != g2_ref["paragraphs"]
            or ud_ref["file_sha256"] != syntax.SHA256 or g2_ref["add_special_tokens"] or ud_ref["add_special_tokens"]
            or g2_ref["models"].keys() != ud_ref["models"].keys() or set(short_ref["models"]) != set(ALL)
            or any(short_ref["inputs"][k] != digest for k, digest in compare_features.identify(groups).items())):
        raise ValueError("Linguistic inputs or measurement settings differ from the archives")
    sentences = syntax.load_sentences(data / "ud")
    errors = []
    checked = _CheckedEncoder(ctx.tok)
    previous = ctx.tok.encode_special_tokens
    try:
        ctx.tok.encode_special_tokens = True
        probe = g2.evaluate(checked, probes)
        try:
            ud = syntax.evaluate(checked, sentences)
        except ValueError as exc:
            if not str(exc).startswith("No overlapping token for UD word"):
                raise
            ud = None
            errors.append("UD alignment failed. Dependency metrics were omitted.")
    finally:
        ctx.tok.encode_special_tokens = previous
    if checked.failures or checked.unknown_inputs:
        errors.append(f"G2 and UD had {checked.failures} lossy inputs and {checked.unknown_inputs} inputs with unknown IDs")
    short = {k: compare_features.score(ctx.tok, rows, checked.unknown) for k, rows in groups.items()}
    for key, result in short.items():
        if result["changed"] or result["unk"]:
            errors.append(f"{key} had {len(result['changed'])} decode mismatches and {len(result['unk'])} inputs with unknown IDs")
    metrics = _g2_metrics(probe) | _short_metrics(short)
    refs = {name(k): _short_metrics(row) for k, row in short_ref["models"].items()}
    if ud is not None:
        metrics.update(_ud_metrics(ud))
    for key, row in g2_ref["models"].items():
        refs[name(key)].update(_g2_metrics(row))
        if ud is not None:
            refs[name(key)].update(_ud_metrics(ud_ref["models"][key]))
    higher = {"G2 probe cedilla matches (%)", "G2 probe NFD matches (%)",
              "G2 distinct minimal pairs (%)", "Single-token triples"}
    return {
        "metrics": metrics,
        "lower": [key for key in metrics if key not in higher],
        "references": refs,
        "details": {
            "paragraphs": paragraphs, "g2": probe, "ud_sentences": len(sentences), "syntax": ud,
            "short_probes": short, "lossy_inputs": checked.failures + sum(len(r["loss"]) for r in short.values()),
            "unknown_inputs": checked.unknown_inputs + sum(len(r["unk"]) for r in short.values()),
        },
        "notes": [
            "The 24 G2 paragraphs use whitespace words. Clitic and inflection scores use sentence context.",
            "UD pools all Romanian-RRT splits. RAI108, digit triples and technical probes use the larger comparison panel.",
        ],
        "errors": errors,
    }

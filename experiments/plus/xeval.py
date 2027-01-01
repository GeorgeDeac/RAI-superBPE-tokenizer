"""Matched CPU-only coverage, linguistic probes, prompt stability and speed for X."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["RAYON_NUM_THREADS"] = "3"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import tokenizers

from benchmarks import g2, parallel, parallel_inputs, parallel_stats, public, robustness, syntax
from benchmarks.common import EXPERIMENT, PUBLIC, ROOT, read, sha, write
from rai_superbpe import B96, DEFAULT, MODELS, SuperBPE, load, normalize
from rai_superbpe.train_bpe import N_SPECIAL, SPECIAL_TOKENS
from . import evaluate, performance, xcodec

REPORTS = ROOT / "reports"
DEST = REPORTS / "structured"
SPECS = REPORTS / "x2"
PARALLEL_COUNTS = parallel.DEST / "counts.json.gz"
BATCH = 64
REPEATS = 3


def encode(tok, batch):
    """Treat controls as content and let each encoder apply its configured normalization."""
    if isinstance(tok, SuperBPE):
        return tok.raw_batch(batch)
    return tok.encode_batch(batch)


def decode(tok, row):
    return tok.decode(row, False) if isinstance(tok, SuperBPE) else tok.decode(row)


def expected_text(tok, text):
    """Keep the round-trip oracle independent of the tokenizer's own normalizer."""
    return normalize(text) if tok.normalization == "romanian" else text


def update_digest(digest, row):
    # Same framing as benchmarks.public, with four little-endian fields per X position.
    digest.update(len(row).to_bytes(4, "little"))
    fields = np.asarray(row, dtype="<u4")
    digest.update(fields.tobytes())
    return fields


def project(tok, row, ids, offsets=None):
    """Recover whole B spans from decoded byte widths, even for split code points."""
    start = end = collapsed = 0
    spans = []
    for pos in row:
        piece = tok.piece(pos)
        size = 0
        while size < len(piece) and end < len(ids):
            size += len(tok.pieces[ids[end]])
            end += 1
        if end == start or size != len(piece):
            raise ValueError("Position did not consume a whole B span")
        source = tok.pieces[ids[start]]
        if end > start + 1:
            source = b"".join(tok.pieces[i] for i in ids[start:end])
            collapsed += 1
        if source != piece:
            raise ValueError("Position and source B bytes disagree")
        if offsets is not None:
            spans.append((offsets[start][0], offsets[end - 1][1]))
        start = end
    if end != len(ids):
        raise ValueError("Unconsumed B suffix")
    return collapsed, spans


def score(models, docs, *, normalization="romanian"):
    """Feed the source strings to each encoder. Normalize only the independent reference."""
    if any(tok.normalization != normalization for tok in models.values()):
        raise ValueError(f"Expected {normalization} normalization for all encoders")
    targets = [expected_text(models["B"], t) for t in docs]
    changed = sum(a != b for a, b in zip(docs, targets, strict=True))
    lengths = {name: [] for name in models}
    digests = {name: hashlib.sha256() for name in models}
    features = {name: Counter() for name in models}
    for start in range(0, len(docs), BATCH):
        batch = docs[start:start+BATCH]
        source = encode(models["B"], batch)
        for name, tok in models.items():
            rows = source if name == "B" else encode(tok, batch)
            for text, row, ids in zip(targets[start:start+BATCH], rows, source, strict=True):
                if not row or decode(tok, row).encode() != text.encode():
                    raise ValueError(f"{name} failed byte round trip at input {len(lengths[name])}")
                lengths[name].append(len(row))
                fields = update_digest(digests[name], row)
                if name == "B":
                    if min(row) < N_SPECIAL:
                        raise ValueError("B emitted a reserved ID")
                    continue
                collapsed, _ = project(tok, row, ids)
                e, s, m = map(int, np.count_nonzero(fields[:, 1:], axis=0))
                features[name].update(endings=e, shapes=s, marks=m, collapsed_spans=collapsed,
                                      modified=int(np.count_nonzero(fields[:, 1:].any(axis=1))))
    words = sum(len(t.split()) for t in targets)
    nbytes = sum(len(t.encode()) for t in targets)
    results = {}
    for name, values in lengths.items():
        n = sum(values)
        results[name] = dict(inputs=len(docs), positions=n, utf8_bytes=nbytes, words=words,
                             positions_per_word=n / words, round_trip_failures=0,
                             ids_sha256=digests[name].hexdigest(), **features[name])
        if normalization == "romanian":
            results[name]["changed_by_normalization"] = changed
    return results, lengths


def both_views(models, literal_models, docs, expected):
    rows, lengths = score(models, docs)
    if lengths["B"] != expected:
        raise ValueError("Normalized B counts differ from the archive")
    literal, literal_lengths = score(literal_models, docs, normalization="literal")
    for name, row in rows.items():
        if not row["changed_by_normalization"] and row["ids_sha256"] != literal[name]["ids_sha256"]:
            raise ValueError(f"{name} produced different IDs on identical inputs")
        row["literal"] = literal[name]
    return rows, lengths, literal_lengths


def compare(rows, lengths):
    refs = {k: lengths[k] for k in ("B", "X")}
    for name, row in rows.items():
        for ref, stats in evaluate.paired(lengths[name], refs).items():
            row["vs_" + ref] = stats


def public_totals(domains, lengths):
    pooled, vectors = {}, {}
    for name in domains["wiki"]:
        rows = [domains[d][name] for d in PUBLIC]
        totals = Counter()
        for row in rows:
            totals.update({k: v for k, v in row.items() if isinstance(v, int)})
        pooled[name] = dict(totals, positions_per_word=totals["positions"] / totals["words"])
        vectors[name] = [n for domain in PUBLIC for n in lengths[domain][name]]
    compare(pooled, vectors)
    return pooled


def parallel_summary(lengths, articles):
    vectors = {name: {s: lengths[s][name] for s in lengths} for name in lengths["ro"]}
    stats, means = parallel_stats.paired(vectors, articles)
    result = {}
    for name in vectors:
        gap, *ci = stats[name]["gap"]
        row = result[name] = dict(gap_pct=gap, gap_ci95=ci)
        for ref in ("B", "X"):
            paired = parallel_stats.comparison(means[name], means[ref])
            row["vs_" + ref] = {lang: paired[lang]["saved"] for lang in lengths}
    return result


def parallel_scores(models, literal_models, pairs, archive):
    sides, lengths, literal_lengths = {}, {}, {}
    for lang in parallel_stats.LANGS:
        sides[lang], lengths[lang], literal_lengths[lang] = both_views(
            models, literal_models, getattr(pairs, lang), archive[lang]["counts"])
    result = parallel_summary(lengths, pairs.articles)
    literal = parallel_summary(literal_lengths, pairs.articles)
    for name, row in result.items():
        row.update(articles=len(set(pairs.articles)), literal=literal[name])
        for lang in sides:
            row[lang] = sides[lang][name]
    return result


class OffsetView:
    """Verify public encodings and offsets against the original probe and its B spans."""

    def __init__(self, tok):
        self.tok = tok
        self.b = tok if isinstance(tok, SuperBPE) else tok.b
        self.inputs = self.changed = 0

    def get_vocab_size(self):
        return self.b.get_vocab_size()

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("Content-only probes")
        if self.tok is self.b:
            return self.encode_batch([text])[0]
        row = self.tok.encode(text)
        encoded = self.tok.encode_with_offsets(text)
        return self._check([text], [row], [encoded])[0]

    def encode_batch(self, texts, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("Content-only probes")
        rows = encode(self.tok, texts)
        encoded = None if self.tok is self.b else self.tok.encode_batch_with_offsets(texts)
        return self._check(texts, rows, encoded)

    def _check(self, texts, rows, encoded):
        # B's literal flag treats control strings as content. The tokenizer mode
        # independently selects whether to normalize Romanian spelling.
        source = self.b.encode_batch(texts, literal=True)
        if self.tok is self.b:
            encoded = [(base.ids, base.offsets) for base in source]
        out = []
        for raw, row, (ids, offsets), base in zip(texts, rows, encoded, source, strict=True):
            text = expected_text(self.tok, raw)
            if decode(self.tok, row) != text:
                raise ValueError("Probe round trip failed")
            if row != ids:
                raise ValueError("Probe IDs differ with offsets enabled")
            if self.tok is not self.b:
                _, projected = project(self.tok, row, base.ids, base.offsets)
                if offsets != projected:
                    raise ValueError("X offsets differ from original B spans")
            self.inputs += 1
            self.changed += raw != text
            out.append(SimpleNamespace(ids=ids, offsets=offsets))
        return out


def linguistic(tok, literal_tok, probes, sentences):
    results = {}
    for encoder in (tok, literal_tok):
        for topic, evaluate_probe, data in (("g2", g2.evaluate, probes), ("syntax", syntax.evaluate, sentences)):
            view = OffsetView(encoder)
            result = evaluate_probe(view, data)
            if encoder.normalization == "literal":
                # Only expose changed metrics, with normalized keys as the baseline.
                changed = {k: v for k, v in result.items() if v != results[topic][k]}
                results[topic]["literal_changes"] = changed
                results[topic]["literal_round_trip_failures"] = 0
            else:
                results[topic] = dict(result, inputs=view.inputs, changed_by_normalization=view.changed,
                                      round_trip_failures=0)
    return results


def checked_rows(tok, texts):
    for start in range(0, len(texts), BATCH):
        batch = texts[start:start+BATCH]
        for text, row in zip(batch, encode(tok, batch), strict=True):
            if decode(tok, row) != expected_text(tok, text):
                raise ValueError("Probe round trip failed")
            yield row


def stability(tok, pairs):
    histogram = Counter()
    before = 0
    for start in range(0, len(pairs), BATCH):
        prefixes, full = zip(*pairs[start:start+BATCH], strict=True)
        for a, b in zip(checked_rows(tok, list(prefixes)), checked_rows(tok, list(full)), strict=True):
            histogram[robustness.rollback(a, b)] += 1
            before += len(a)
    removed = sum(k * n for k, n in histogram.items())
    return dict(n=len(pairs), changed=len(pairs) - histogram[0], max_rollback=max(histogram),
                rolled_back_positions=removed, previous_positions=before,
                reused_pct=100 * (before - removed) / before,
                rollback={str(k): histogram[k] for k in sorted(histogram)}, round_trip_failures=0)


def numbers(tok):
    flat = isinstance(tok, SuperBPE)
    b = tok if flat else tok.b

    def bases(row):
        return row if flat else [p.base for p in row]

    controls, = checked_rows(tok, [" | ".join(SPECIAL_TOKENS)])
    if min(bases(controls)) < N_SPECIAL:
        raise ValueError("Reserved ID emitted for literal controls")
    triples = sum(len(row) == 1 for row in checked_rows(tok, public.TRIPLES))
    examples = robustness.numeric()
    total = 0
    for ref, row in zip(b.raw_batch(examples), checked_rows(tok, examples), strict=True):
        if robustness.digit_pieces(b, ref) != robustness.digit_pieces(b, bases(row)):
            raise ValueError("Digit grouping changed")
        total += len(row)
    return dict(triples=triples, isolated=len(public.TRIPLES), templates=len(examples),
                template_positions=total, digit_grouping_changes=0, literal_controls=len(SPECIAL_TOKENS),
                round_trip_failures=0)


def check_diagnostics(row, old):
    for topic in ("g2", "syntax"):
        if any(row[topic][k] != v for k, v in old[topic].items()):
            raise ValueError(f"B {topic} differs from the archive")
    if (row["numbers"]["triples"] != old["public"]["triples"] or
            row["numbers"]["template_positions"] != old["diagnostics"]["numeric_tokens"]):
        raise ValueError("B numeric probes differ from the archive")
    for key, ref in old["diagnostics"]["prompts"].items():
        if any(row["prompts"][key][k.replace("_ids", "_positions")] != v for k, v in ref.items()):
            raise ValueError("B prompt rollback differs from the archive")


def speed(models, docs, domains):
    """Time whole public passes. Recheck all timed output outside the intervals."""
    times = {name: {"encode": [], "decode": []} for name in models}
    order = list(models)
    rng = random.Random(42)
    for tok in models.values():
        list(checked_rows(tok, docs["wiki"][:BATCH]))
    for _ in range(REPEATS):
        rng.shuffle(order)
        for name in order:
            tok = models[name]
            enc = dec = 0
            for domain in PUBLIC:
                digest = hashlib.sha256()
                for start in range(0, len(docs[domain]), BATCH):
                    texts = docs[domain][start:start+BATCH]
                    t0 = perf_counter_ns()
                    rows = encode(tok, texts)
                    t1 = perf_counter_ns()
                    output = [decode(tok, row) for row in rows]
                    t2 = perf_counter_ns()
                    enc += t1 - t0
                    dec += t2 - t1
                    if output != texts:
                        raise ValueError("Timed decode failed")
                    for row in rows:
                        update_digest(digest, row)
                    del rows, output
                if digest.hexdigest() != domains[domain][name]["ids_sha256"]:
                    raise ValueError("Timed IDs differ from coverage")
            times[name]["encode"].append(enc)
            times[name]["decode"].append(dec)
            print("Timed", name, round(enc / 1e9, 3), round(dec / 1e9, 3), flush=True)
    nbytes = sum(len(t.encode()) for d in PUBLIC for t in docs[d])
    return {name: dict(utf8_bytes=nbytes, nanoseconds=measurements,
                       **{k + "_MB_s": 1000 * nbytes / median(v) for k, v in measurements.items()})
            for name, measurements in times.items()}


def reference():
    """Read the Unicode baseline from the flat reports, independently of any X run."""
    public_data = read(REPORTS / "public.json")
    probes = {topic: read(REPORTS / f"linguistic/{topic}.json") for topic in ("g2", "syntax", "diagnostics")}
    hashes = read(EXPERIMENT / "input_hashes.json")
    pins = dict(public=public_data["corpus"], supplement={k: hashes[k] for k in ("rai108", *evaluate.EXTRA)},
                g2=probes["g2"]["sha256"], ud=probes["syntax"]["file_sha256"],
                parallel={k: v["sha256"] for k, v in parallel_inputs.LOCK["archives"].items()},
                parallel_counts=sha(PARALLEL_COUNTS), b_scores=sha(evaluate.HELDOUT))
    base = {k: v["models"][DEFAULT] for k, v in probes.items()}
    base["public"] = public_data["models"][DEFAULT]
    return pins, base


def bundle_hashes():
    """The Unicode manifest extends the original B bundle in place."""
    expected = read(REPORTS / "coverage/domains.json")["files_sha256"]
    bundle = {k: sha(MODELS / k) for k in expected if k.startswith((DEFAULT + "/", B96 + "/"))}
    if any(v != expected[k] for k, v in bundle.items()) or DEFAULT + "/manifest.json" not in bundle:
        raise ValueError("Expected the frozen B Unicode bundle")
    return bundle


def inputs(extra, archives, pins):
    paths = {d: ROOT / f"data/public/{d}.jsonl" for d in PUBLIC}
    paths.update({d: extra / f"{d}.jsonl" for d in evaluate.EXTRA})
    paths["rai108"] = ROOT / "data/rai108/test.jsonl"
    docs = {}
    for domain, path in paths.items():
        expected = pins["public"][domain]["sha256"] if domain in PUBLIC else pins["supplement"][domain]
        if sha(path) != expected:
            raise ValueError(f"{domain} checksum mismatch")
        # common.texts() normalizes while reading. Retain the source for the literal pass.
        rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        if domain == "rai108":
            docs[domain] = [r["passage"] + "\n" + r["question"] for r in rows]
        else:
            docs[domain] = [r.get("text", r.get("t")) for r in rows]
    docs["rai108_plain"] = [normalize(t).translate(g2.PLAIN) for t in docs["rai108"]]
    if sha(g2.PROBES) != pins["g2"] or syntax.SHA256 != pins["ud"]:
        raise ValueError("Linguistic inputs changed")
    pairs = parallel_inputs.corpora(archives)
    reference = parallel.read_counts(PARALLEL_COUNTS)
    if (reference["inputs"] != {k: parallel.identify(p) for k, p in pairs.items()}
            or reference["archives"] != pins["parallel"]):
        raise ValueError("Parallel inputs or article order changed")
    return docs, pairs, reference["models"][DEFAULT]


def provenance():
    files = [Path(__file__), Path(xcodec.__file__), SPECS / "learned.json", SPECS / "adaptive.json",
             EXPERIMENT / "input_hashes.json", ROOT / "data/parallel.json", PARALLEL_COUNTS, evaluate.HELDOUT]
    files += [REPORTS / f"{name}.json" for name in (
        "public", "rai108", "coverage/domains", "linguistic/g2", "linguistic/syntax", "linguistic/diagnostics")]
    files += [ROOT / f"experiments/plus/{name}.py" for name in ("compositional", "evaluate", "performance")]
    files += [ROOT / f"benchmarks/{name}.py" for name in (
        "common", "coverage_domains", "g2", "parallel", "parallel_inputs", "parallel_stats", "public", "robustness", "syntax")]
    files += [ROOT / f"src/rai_superbpe/{name}.py" for name in ("__init__", "runtime", "text", "train_bpe")]
    return {path.resolve().relative_to(ROOT).as_posix(): sha(path) for path in files}


def load_models(*, literal=False):
    """Exercise the shipped default without overriding it, plus an explicit literal control."""
    options = {"normalization": "literal"} if literal else {}
    models = {"B": load(DEFAULT, backend="portable", **options), "X": xcodec.XTokenizer(**options)}
    for name in ("learned", "adaptive"):
        models[name] = xcodec.XTokenizer(read(SPECS / f"{name}.json"), **options)
        if models[name].mode != name:
            raise ValueError(f"Incorrect specification for {name}")
    return models


def run(extra, archives):
    source = provenance()
    pins, base = reference()
    bundle = bundle_hashes()
    docs, pairs, archived = inputs(extra, archives, pins)
    models = load_models()
    literal_models = load_models(literal=True)
    counts = evaluate.control_counts(DEFAULT)
    counts.update(evaluate.heldout_counts(DEFAULT, models["B"], docs))
    domains, lengths = {}, {}
    for domain, texts in docs.items():
        print("Measuring", domain, len(texts), flush=True)
        rows, vectors, _ = both_views(models, literal_models, texts, counts[domain])
        if domain in PUBLIC and rows["B"]["ids_sha256"] != base["public"]["domains"][domain]["ids_sha256"]:
            raise ValueError(f"B IDs changed in {domain}")
        compare(rows, vectors)
        domains[domain], lengths[domain] = rows, vectors
    pooled = public_totals(domains, lengths)
    print("Public positions", {k: v["positions"] for k, v in pooled.items()}, flush=True)
    results = {name: dict(public=pooled[name], domains={k: v[name] for k, v in domains.items()},
                          parallel={}, modifier_sizes=list(getattr(tok, "sizes", ())))
               for name, tok in models.items()}
    for key, data in pairs.items():
        print("Measuring", key, len(data.ro), flush=True)
        for name, record in parallel_scores(models, literal_models, data, archived[key]).items():
            results[name]["parallel"][key] = record

    canonical = {k: [normalize(t) for t in docs[k]] for k in (*PUBLIC, "web")}
    prompts = robustness.prompt_pairs(canonical)
    prompts["extended"] = [(a, a+b) for a, b in performance.word_pairs(canonical)]
    probes, sentences = g2.load_probes(), syntax.load_sentences()
    for name, tok in models.items():
        print("Checking probes and prompts", name, flush=True)
        row = results[name]
        row.update(linguistic(tok, literal_models[name], probes, sentences), numbers=numbers(tok),
                   prompts={k: stability(tok, p) for k, p in prompts.items()})
        if name == "B":
            check_diagnostics(row, base)
    for name, timing in speed(models, canonical, domains).items():
        results[name]["speed"] = timing
    if source != provenance() or bundle != bundle_hashes():
        raise ValueError("Inputs or implementation changed during evaluation")
    return dict(schema=2, tokenizer=DEFAULT, backend="portable", models=results,
                inputs=pins,
                source_sha256=source, bundle_sha256=bundle,
                environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 tokenizers=tokenizers.__version__, processor=platform.processor(),
                                 system=platform.system(), rayon_threads=int(os.environ["RAYON_NUM_THREADS"])),
                protocol=dict(normalization="romanian", batch_size=BATCH, timing_passes=REPEATS, timing_order_seed=42,
                              document_draws=evaluate.DRAWS, document_seed=evaluate.SEED,
                              article_draws=parallel_stats.DRAWS, article_seed=parallel_stats.SEED),
                notes=[
                    "B counts flat content IDs. X variants count four-field positions with additional predictions.",
                    "Primary results use default Romanian normalization. Literal controls preserve source bytes.",
                    "Parallel sides and paired statistics each nest their literal results under literal.",
                    "FLORES raw and stripped share sentences. Parallel intervals resample paired articles.",
                    "Only aggregate metrics and hashes. See docs/x-eval.md for units and methods.",
                ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path, default=ROOT.parent / "results/audit/recovery/eval")
    parser.add_argument("--archives", type=Path, default=ROOT.parent / "rai-superbpe/out/parallel-inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "out/x-eval/coverage.json")
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(SPECS.resolve()):
        parser.error("Keep the 96k archive intact. Use reports/structured/coverage.json for B Unicode.")
    write(args.output, run(args.extra, args.archives))
    print("Wrote", args.output)


if __name__ == "__main__":
    main()

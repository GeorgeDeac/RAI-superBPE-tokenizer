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
from benchmarks.common import PUBLIC, ROOT, read, sha, write
from rai_superbpe import DEFAULT, MODELS, SuperBPE, load, normalize
from rai_superbpe.runtime import Encoding
from rai_superbpe.train_bpe import N_SPECIAL, SPECIAL_TOKENS
from . import evaluate, performance, xcodec

DEST = ROOT / "reports/x2"
ARCHIVE = ROOT / "reports/plus"
BATCH = 64
REPEATS = 3


def encode(tok, batch):
    """All callers supply the desired bytes. B's normalized flag skips normalization."""
    if isinstance(tok, SuperBPE):
        return tok.raw_batch(batch, normalized=True)
    return tok.encode_batch(batch)


def decode(tok, row):
    return tok.decode(row, False) if isinstance(tok, SuperBPE) else tok.decode(row)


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


def score(models, docs):
    """Audit actual batch encodings on one view. Return aggregate rows and matched lengths."""
    lengths = {name: [] for name in models}
    digests = {name: hashlib.sha256() for name in models}
    features = {name: Counter() for name in models}
    for start in range(0, len(docs), BATCH):
        batch = docs[start:start+BATCH]
        source = encode(models["B"], batch)
        for name, tok in models.items():
            rows = source if name == "B" else encode(tok, batch)
            for text, row, ids in zip(batch, rows, source, strict=True):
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
    words = sum(len(t.split()) for t in docs)
    nbytes = sum(len(t.encode()) for t in docs)
    results = {}
    for name, values in lengths.items():
        n = sum(values)
        results[name] = dict(inputs=len(docs), positions=n, utf8_bytes=nbytes, words=words,
                             positions_per_word=n / words, round_trip_failures=0,
                             ids_sha256=digests[name].hexdigest(), **features[name])
    return results, lengths


def both_views(models, docs, expected, *, literal_first=False):
    clean = [normalize(t) for t in docs]
    changed = sum(a != b for a, b in zip(docs, clean, strict=True))
    normalized = score(models, clean)
    if normalized[1]["B"] != expected:
        raise ValueError("Normalized B counts differ from the archive")
    literal = score(models, docs) if changed else normalized
    if changed:
        original = models["B"].raw_batch(docs)
        if list(map(len, original)) != expected or any(
            decode(models["B"], ids) != t for ids, t in zip(original, clean, strict=True)
        ):
            raise ValueError("Default B normalization disagrees with the matched view")
    (main, lengths), (other, _) = (literal, normalized) if literal_first else (normalized, literal)
    rows = {}
    for name, row in main.items():
        alt = {k: other[name][k] for k in ("positions", "utf8_bytes", "round_trip_failures", "ids_sha256")}
        rows[name] = dict(row, changed_by_normalization=changed)
        rows[name]["normalized" if literal_first else "literal"] = alt
    return rows, lengths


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


def check_x(rows, old, *, parallel_view=False):
    """The original parallel archive used normalized B alongside literal X."""
    b, x = rows["B"], rows["X"]
    default, literal = (b["normalized"], b) if parallel_view else (b, b["literal"])
    expected = dict(b_positions=default["positions"], b_literal_positions=literal["positions"],
                    x_positions=x["positions"], b_changed=b["changed_by_normalization"] if parallel_view else 0)
    for key in ("inputs", "utf8_bytes", "modified", "collapsed_spans", "endings", "shapes", "marks"):
        expected[key] = x[key]
    if any(old[key] != value for key, value in expected.items()):
        raise ValueError("Original X coverage differs from the archive")


def parallel_scores(models, pairs, archive, old):
    sides, lengths = {}, {}
    for lang in parallel_stats.LANGS:
        sides[lang], lengths[lang] = both_views(
            models, getattr(pairs, lang), archive[lang]["counts"], literal_first=True)
        check_x(sides[lang], old[lang], parallel_view=True)
    vectors = {name: {s: lengths[s][name] for s in sides} for name in models}
    stats, means = parallel_stats.paired(vectors, pairs.articles)
    result = {}
    for name in models:
        gap, *ci = stats[name]["gap"]
        row = result[name] = dict(gap_pct=gap, gap_ci95=ci, articles=len(set(pairs.articles)))
        for lang in sides:
            row[lang] = sides[lang][name]
        for ref in ("B", "X"):
            paired = parallel_stats.comparison(means[name], means[ref])
            row["vs_" + ref] = {lang: paired[lang]["saved"] for lang in sides}
    return result


class OffsetView:
    """Expose B or tuple IDs with character offsets in the original probe sentence."""

    def __init__(self, tok, *, literal=False):
        self.tok = tok
        self.b = tok if isinstance(tok, SuperBPE) else tok.b
        self.literal = literal
        self.inputs = self.changed = 0

    def get_vocab_size(self):
        return self.b.get_vocab_size()

    def encode(self, text, add_special_tokens=False):
        return self.encode_batch([text], add_special_tokens)[0]

    def encode_batch(self, texts, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("Content-only probes")
        if self.literal:
            first = self.b._normalized.encode_batch(texts, add_special_tokens=False)
            source = [Encoding(e, ids, self.b._widths)
                      for e, ids in zip(first, self.b._second(first), strict=True)]
            target = texts
        else:
            source = self.b.encode_batch(texts, literal=True)
            target = [normalize(t) for t in texts]
        rows = encode(self.tok, target)
        out = []
        for raw, text, base, row in zip(texts, target, source, rows, strict=True):
            if decode(self.tok, row) != text:
                raise ValueError("Probe round trip failed")
            self.inputs += 1
            self.changed += raw != text
            if self.tok is self.b:
                if row != base.ids:
                    raise ValueError("B probe ID mismatch")
                out.append(base)
            else:
                _, offsets = project(self.tok, row, base.ids, base.offsets)
                out.append(SimpleNamespace(ids=row, offsets=offsets))
        return out


def linguistic(tok, probes, sentences):
    results = {}
    for literal in (False, True):
        for topic, evaluate_probe, data in (("g2", g2.evaluate, probes), ("syntax", syntax.evaluate, sentences)):
            view = OffsetView(tok, literal=literal)
            result = evaluate_probe(view, data)
            if literal:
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
            if decode(tok, row) != text:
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


def check_diagnostics(row, old, stream):
    for topic in ("g2", "syntax"):
        if any(row[topic][k] != v for k, v in old[topic].items()):
            raise ValueError(f"B {topic} differs from the archive")
    if (row["numbers"]["triples"] != old["public"]["triples"] or
            row["numbers"]["template_positions"] != old["diagnostics"]["numeric_tokens"]):
        raise ValueError("B numeric probes differ from the archive")
    for key, ref in old["diagnostics"]["prompts"].items():
        if any(row["prompts"][key][k.replace("_ids", "_positions")] != v for k, v in ref.items()):
            raise ValueError("B prompt rollback differs from the archive")
    extended = row["prompts"]["extended"]
    if (extended["previous_positions"] != stream["prefix_tokens"] or
            extended["rollback"] != stream["rollback"]):
        raise ValueError("B extended rollback differs from the archive")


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
    counts, digest = evaluate.control_counts(DEFAULT)
    if digest != pins["control_scores"][DEFAULT] or sha(g2.PROBES) != pins["g2"] or syntax.SHA256 != pins["ud"]:
        raise ValueError("Reference counts or linguistic inputs changed")
    pairs = parallel_inputs.corpora(archives)
    path = parallel.DEST / "counts.json.gz"
    if sha(path) != pins["parallel_counts"]:
        raise ValueError("Parallel reference counts changed")
    reference = parallel.read_counts(path)
    if (reference["inputs"] != {k: parallel.identify(p) for k, p in pairs.items()} or
            reference["archives"] != pins["parallel"] or
            pins["parallel"] != {k: v["sha256"] for k, v in parallel_inputs.LOCK["archives"].items()}):
        raise ValueError("Parallel inputs or article order changed")
    return docs, counts, pairs, reference["models"][DEFAULT]


def provenance():
    files = [Path(__file__), Path(xcodec.__file__), ARCHIVE / "x-coverage.json",
             ARCHIVE / f"eval-{DEFAULT}.json", ARCHIVE / f"verify-{DEFAULT}.json",
             DEST / "learned.json", DEST / "adaptive.json"]
    files += [ROOT / f"experiments/plus/{name}.py" for name in ("compositional", "evaluate", "performance")]
    files += [ROOT / f"benchmarks/{name}.py" for name in (
        "common", "g2", "parallel", "parallel_inputs", "parallel_stats", "public", "robustness", "syntax")]
    files += [ROOT / f"src/rai_superbpe/{name}.py" for name in ("runtime", "text", "train_bpe")]
    return {path.resolve().relative_to(ROOT).as_posix(): sha(path) for path in files}


def run(extra, archives):
    source = provenance()
    old_b = read(ARCHIVE / f"eval-{DEFAULT}.json")
    old_x = read(ARCHIVE / "x-coverage.json")
    stream = read(ARCHIVE / f"verify-{DEFAULT}.json")["stream"]
    pins = old_b["metadata"]["inputs"]
    bundle = {f: sha(MODELS / DEFAULT / f) for f in old_b["metadata"]["model_sha256"]}
    if bundle != old_b["metadata"]["model_sha256"]:
        raise ValueError("Expected the frozen B bundle")
    docs, counts, pairs, reference = inputs(extra, archives, pins)
    models = {"B": load(DEFAULT, backend="portable"), "X": xcodec.XTokenizer()}
    for name in ("learned", "adaptive"):
        models[name] = xcodec.XTokenizer(read(DEST / f"{name}.json"))
        if models[name].mode != name:
            raise ValueError(f"Incorrect specification for {name}")
    domains, lengths = {}, {}
    for domain, texts in docs.items():
        print("Measuring", domain, len(texts), flush=True)
        rows, vectors = both_views(models, texts, counts[domain])
        if domain in PUBLIC:
            check_x(rows, old_x["domains"][domain])
            if rows["B"]["ids_sha256"] != old_b["public"]["domains"][domain]["ids_sha256"]:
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
        for name, record in parallel_scores(models, data, reference[key], old_x["parallel"][key]).items():
            results[name]["parallel"][key] = record

    canonical = {k: [normalize(t) for t in docs[k]] for k in (*PUBLIC, "web")}
    prompts = robustness.prompt_pairs(canonical)
    prompts["extended"] = [(a, a+b) for a, b in performance.word_pairs(canonical)]
    probes, sentences = g2.load_probes(), syntax.load_sentences()
    for name, tok in models.items():
        print("Checking probes and prompts", name, flush=True)
        row = results[name]
        row.update(linguistic(tok, probes, sentences), numbers=numbers(tok),
                   prompts={k: stability(tok, p) for k, p in prompts.items()})
        if name == "B":
            check_diagnostics(row, old_b, stream)
    for name, timing in speed(models, canonical, domains).items():
        results[name]["speed"] = timing
    if source != provenance():
        raise ValueError("Inputs or implementation changed during evaluation")
    return dict(schema=1, tokenizer=DEFAULT, backend="portable", models=results,
                inputs={**{k: pins[k] for k in ("public", "supplement", "g2", "ud", "parallel", "parallel_counts")},
                        "b_scores": pins["control_scores"][DEFAULT]},
                source_sha256=source, bundle_sha256=bundle,
                environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 tokenizers=tokenizers.__version__, processor=platform.processor(),
                                 system=platform.system(), rayon_threads=int(os.environ["RAYON_NUM_THREADS"])),
                protocol=dict(batch_size=BATCH, timing_passes=REPEATS, timing_order_seed=42,
                              document_draws=evaluate.DRAWS, document_seed=evaluate.SEED,
                              article_draws=parallel_stats.DRAWS, article_seed=parallel_stats.SEED),
                notes=[
                    "B counts flat content IDs. X variants count four-field positions with additional predictions.",
                    "Domains, G2, UD, speed and prompts use normalized inputs. Parallel totals use literal bytes.",
                    "FLORES raw and stripped share sentences. Parallel intervals resample paired articles.",
                    "Only aggregate metrics and hashes. See docs/x-eval.md for units and methods.",
                ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path, default=ROOT.parent / "results/audit/recovery/eval")
    parser.add_argument("--archives", type=Path, default=ROOT.parent / "rai-superbpe/out/parallel-inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "out/x-eval/coverage.json")
    args = parser.parse_args(argv)
    write(args.output, run(args.extra, args.archives))
    print("Wrote", args.output)


if __name__ == "__main__":
    main()

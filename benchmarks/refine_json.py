"""Learn bounded boundary decisions from counterexamples. Evaluation is separate.

Use learned-order IDs only. Calibration is offline and never runs at inference.
"""

from __future__ import annotations

import argparse
import json
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rai_superbpe import MODELS, load
from rai_superbpe.boundary_fst import apply_boundaries, closure
from rai_superbpe.native_json import compile_json

from .common import ROOT, texts, write


def disagreements(engine, gold, trial):
    """Locate minimal aligned byte ranges, including tokens that split a UTF-8 character."""
    pieces = engine._pieces
    p = q = left = right = 0
    while p < len(gold):
        if gold[p] == trial[q]:
            left += len(pieces[gold[p]])
            right = left
            p += 1
            q += 1
            continue
        a, b, lo = p, q, left
        while left != right or left == lo:
            if left <= right:
                left += len(pieces[gold[p]])
                p += 1
            else:
                right += len(pieces[trial[q]])
                q += 1
        yield lo, left, gold[a:p], trial[b:q]


def surfaces(engine, gold, trial):
    """Candidate isolate actions. Never allow a boundary inside a code point."""
    text = engine.decode(gold, skip_special_tokens=False)
    raw = text.encode()
    if raw != b"".join(engine._pieces[i] for i in trial):
        raise ValueError("A boundary decision cannot repair changed bytes")
    for start, stop, want, have in disagreements(engine, gold, trial):
        pos = start
        for i in want:
            end = pos + len(engine._pieces[i])
            if (not pos or raw[pos] & 192 != 128) and (end == len(raw) or raw[end] & 192 != 128):
                l = raw[max(0, pos - 24) : pos].decode(errors="ignore")[-6:]
                r = raw[end : end + 24].decode(errors="ignore")[:6]
                yield i, l, r
            pos = end


def decision(rank, left, right, width):
    return (rank, left[-width:], right[:width], len(left) < width, len(right) < width)


def fit(engine, backend, pairs, *, rounds=6, verbose=False):
    """Correct a mismatch only if a vocabulary entry is available to isolate.

    Match at most six code points of context on each side. Widen a guard if
    it conflicts with another observed segmentation. Stop at a fixed point.
    """
    if engine.perm != list(range(len(engine.perm))):
        raise ValueError("Fit the decision program in learned order")
    original = json.loads(backend.pre_tokenizer[0].__getstate__())["pattern"]["Regex"]
    rules = set()
    history = []
    rejected = set()
    positive = set()
    best = None
    for iteration in range(rounds + 1):
        info = apply_boundaries(engine, backend, rules, original)
        wrong = []
        for j in range(0, len(pairs), 96):
            sub = pairs[j : j + 96]
            out = backend.encode_batch_fast([x for x, _ in sub], add_special_tokens=False)
            for (text, ref), enc in zip(sub, out, strict=True):
                ids = enc.ids
                if ref != ids:
                    wrong.append((ref, ids))
        history.append(len(wrong))
        if best is None or len(wrong) < len(best[1]):
            best = sorted(rules), wrong
        if verbose:
            print(iteration, info, len(wrong), flush=True)
        if not wrong or iteration == rounds:
            break
        bad = set()
        for ref, ids in wrong:
            for rank, left, right in surfaces(engine, ids, ref):
                for w in range(4, 7):
                    key = decision(rank, left, right, w)
                    if key in rules:
                        bad.add(key)
            if not iteration:
                positive.update(surfaces(engine, ref, ids))
        rejected.update(bad)
        update = rules - bad
        for rank, left, right in sorted(positive):
            for w in range(4, 7):
                candidate = decision(rank, left, right, w)
                if candidate not in rejected:
                    update.add(candidate)
                    break
        if update == rules:
            break
        rules = update
    chosen, wrong = best
    apply_boundaries(engine, backend, chosen, original)
    return chosen, history, wrong


def probes(engine):
    """Derive short conflicts from this checkpoint's vocabulary, without corpus text."""
    for i in range(engine.cutoff, len(engine.perm)):
        word = engine._pieces[engine.perm[i]].decode(errors="replace")
        if "\ufffd" in word:
            continue
        yield word
        if word.startswith(("  ", "\t\t")) and word.strip():
            for suffix in ("x", "()", "1", "e", "_", ":", " la", " a", "\n"):
                yield word + suffix
        if word.endswith("-") and word[:-1].isalpha():
            for suffix in ("a", "3", " ", "\n"):
                yield word + suffix


def failing(engine, backend, samples, cache=None):
    for j in range(0, len(samples), 128):
        batch = samples[j : j + 128]
        if cache is None or j == len(cache):
            gold = engine.raw_batch(batch)
            if cache is not None:
                cache.extend(array("I", row) for row in gold)
        else:
            gold = [row.tolist() for row in cache[j : j + len(batch)]]
        out = backend.encode_batch_fast(batch, add_special_tokens=False)
        for text, ref, trial in zip(batch, gold, out, strict=True):
            if ref != trial.ids:
                yield text, ref


def calibrate(name, samples):
    engine = load(name)
    backend, _ = compile_json(engine, refine=False)
    backend, stats = closure(engine, backend, contextual_whitespace=bool(samples))
    original = json.loads(backend.pre_tokenizer[0].__getstate__())["pattern"]["Regex"]
    synthetic = list(probes(engine))
    errors = list(failing(engine, backend, synthetic))
    stats["probe_errors"] = len(errors)
    stats["probes"] = len(synthetic)
    cache = []
    errors.extend(failing(engine, backend, samples, cache))
    stats["calibration_errors"] = len(errors) - stats["probe_errors"]
    rounds = []
    for _ in range(6):
        # A local rule can introduce a new cut inside a formerly correct token.
        # Keep such negative witnesses when widening ambiguous guards.
        rules, history, _ = fit(engine, backend, errors)
        seen = {text for text, _ in errors}
        unseen = [pair for pair in failing(engine, backend, synthetic) if pair[0] not in seen]
        errors_after = list(failing(engine, backend, samples, cache))
        unseen.extend(pair for pair in errors_after if pair[0] not in seen)
        rounds.append({"errors": history, "new": len(unseen)})
        if not unseen:
            break
        errors.extend(unseen)
        apply_boundaries(engine, backend, [], original)
    else:
        raise ValueError(f"{name} boundary refinement did not converge")
    stats.update(
        rounds=rounds,
        decisions=len(rules),
        calibration_errors_after=len(errors_after),
        probe_errors_after=sum(1 for _ in failing(engine, backend, synthetic)),
    )
    print(name, stats, flush=True)
    program = {"stage1": engine.manifest["stage1_sha256"], "decisions": rules}
    if samples:
        program["contextual_whitespace"] = True
    return engine.manifest["rules_sha256"], program, stats


def save(path, programs):
    path.parent.mkdir(parents=True, exist_ok=True)
    # One record per fit. Keep the file independent of input order and thread count.
    records = [
        json.dumps(k) + ":" + json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        for k, v in sorted(programs.items())
    ]
    path.write_bytes(('{"models":{\n' + ",\n".join(records) + "\n}}\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--calibration-jsonl", type=Path, help="Local development data with a text field")
    source.add_argument(
        "--regression",
        action="store_true",
        help="Include historical regression samples as calibration data",
    )
    parser.add_argument("--extra-domains", type=Path)
    parser.add_argument("--lab-wiki", type=Path)
    parser.add_argument("--parallel-dir", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "out/native-json/fit")
    args = parser.parse_args()
    samples = []
    if args.regression:
        from .json_compiler import datasets

        groups, _ = datasets(args)
        samples = [text for group in groups.values() for text in group]
    elif any((args.extra_domains, args.lab_wiki, args.parallel_dir)):
        parser.error("Use --regression to opt in to fitting on historical data")
    elif args.calibration_jsonl:
        samples = list(texts(args.calibration_jsonl))
        if not samples:
            parser.error("Provide a nonempty calibration corpus")
    names = sorted(p.parent.name for p in MODELS.glob("*/stage1.json"))
    report = {"calibration_rows": len(samples), "models": {}}
    programs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {n: pool.submit(calibrate, n, samples) for n in names}
        for n, job in jobs.items():
            key, program, stats = job.result()
            programs[key] = program
            report["models"][n] = stats
    save(args.out / "native_rules.json", programs)
    write(args.out / "calibration.json", report)


if __name__ == "__main__":
    main()

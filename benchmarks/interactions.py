"""Cross the two extension choices with repair, then compare the matched 96k refits."""
from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from rai_superbpe import B96, DEFAULT, MODELS, UNICODE, load, load_path, raw_batch
from rai_superbpe.names import RELEASE
from training import optimized_unicode

from . import common, coverage_domains, proxy, public
from .common import ROOT, write
from .runner import engine, panels, romanian, store

REPORT = ROOT / "reports/interactions"
WORK = ROOT / "out/research/interactions"
EXTENSIONS = {
    "release": "SuperBPE B Unicode + regional",
    "rotation": "SuperBPE B Unicode + new rotation",
    "shared": "SuperBPE B Unicode + shared",
    "optimized": "SuperBPE B optimized + regional",
    "reranked": "SuperBPE B optimized + new rotation",
    "joint": "SuperBPE B optimized + shared",
}
FIT_KEYS = ("frequency", "surprisal", "entropy", "combined", "seeded")
REFITS = {"rai": "RAI BPE 96k", "parent": "SuperBPE B",
          **{key: "SuperBPE B " + key.title() for key in FIT_KEYS}}
PAIRS = {arm + "-repair": arm for arm in EXTENSIONS}
LABELS = {**{k + r: name + (" + repair" if r else "") for k, name in EXTENSIONS.items()
             for r in ("", "-repair")}, **REFITS}
PACKAGED = {"release": DEFAULT, "rai": RELEASE, "parent": B96}
LANGUAGES = ("ron_Latn", *coverage_domains.REGIONAL_LANGUAGES)
SEEDS = (42, 73)


def build(out, corpus, optimized_report=optimized_unicode.REPORT):
    """Keep the original byte-ranked list and the two fresh rankings separate."""
    from training import adaptive_regional, regional, unicode_upgrade

    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        ranked = optimized_unicode.extend_checkpoint(MODELS / UNICODE, folder / "optimized", report_dir=optimized_report)
        previous = unicode_upgrade.extend_checkpoint(MODELS / UNICODE, folder / "release", extra=1280)
        data = adaptive_regional.training_sample(corpus)
        staged = folder / "models"
        staged.mkdir()
        for path, names in ((previous, ("release", "rotation", "shared")),
                            (ranked, ("optimized", "reranked", "joint"))):
            frozen = regional.extend_checkpoint(path, staged / names[0], extra=512)
            if path == previous and load_path(frozen).rules != load(DEFAULT).rules:
                raise ValueError("Frozen regional rankings did not recover the v1.4.0 rules")
            modes = ("equal", "shared")
            spec = adaptive_regional.fit(path, data, modes)
            for key, mode in zip(names[1:], modes, strict=True):
                adaptive_regional.write_checkpoint(path, staged / key, mode, spec)
        staged.rename(out)


def candidate(key, work, fits):
    stem = PAIRS.get(key, key)
    if stem in PACKAGED:
        path = MODELS / PACKAGED[stem]
        tok = load(PACKAGED[stem], repair_boundaries=key in PAIRS)
    else:
        path = (work / "models" if stem in EXTENSIONS else fits) / stem
        tok = load_path(path, repair_boundaries=key in PAIRS)
    if tok.get_vocab_size() != (96_000 if key in REFITS else 98_304):
        raise ValueError(f"Incorrect vocabulary for {key}")
    return tok, path


def exposure(rows, forbidden, limit):
    """Exclude repeat articles even if the random window would have differed."""
    seen = {text[:limit] for text in forbidden}
    for text in rows:
        prefix = text[:limit]
        if prefix not in seen:
            seen.add(prefix)
            yield text


def samples(train, heldout):
    from training.bytespan import FIT_DOCS, LIMIT, LM_DOCS, partitions

    if train.name != "ro.jsonl" or train.parent.name != "parts":
        raise ValueError("Use the locked recovery/parts/ro.jsonl for both training stages")
    lm, fit = partitions(train.parent.parent)
    corpus = common.domains(heldout, proxy=True)
    test = [text for rows in corpus.values() for text in rows]
    if set(lm + fit).intersection(text[:LIMIT] for text in test):
        raise ValueError("Byte-model or tokenizer training article in proxy evaluation")
    training = islice(common.texts(train), LM_DOCS + FIT_DOCS, None)
    return proxy.sample_inputs(corpus, exposure(training, lm + fit + test, LIMIT), proxy.Protocol())


def affected_windows(tok, alternate, inputs):
    """Find one matched window per affected G2 document, before observing decoder loss."""
    from .parallel import read_counts
    from .runner import romanian_fallback as g2

    profile = read_counts(ROOT / "reports/g2-bakeoff/paired-counts.json.gz")
    docs = g2._documents(g2.sources(ROOT, inputs), profile)
    samples = []
    width = proxy.Protocol().width
    for start in range(0, len(docs), 32):
        batch = [text for _, text in docs[start:start + 32]]
        for text, a, b in zip(batch, raw_batch(tok, batch), raw_batch(alternate, batch), strict=True):
            if a == b:
                continue
            i = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
            middle = sum(len(tok._pieces[j]) for j in a[:i])
            data = text.encode()
            first = max(0, min(middle - width // 2, len(data) - width))
            window = data[first:first + width].decode(errors="ignore")
            if raw_batch(tok, [window]) == raw_batch(alternate, [window]):
                raise ValueError("Repair disappeared after cropping")
            samples.append(window)
    if len(samples) != 29:
        raise ValueError("Unexpected count of G2 documents with changed IDs")
    return samples


def repair_exposure(ordinary, repaired, samples):
    """Count changed training targets and affected windows before looking at loss."""
    def changes(rows):
        counts = [
            sum(x != y for x, y in zip(a, b, strict=True))
            for a, b in zip(raw_batch(ordinary, rows), raw_batch(repaired, rows), strict=True)
        ]
        if any(n % 2 for n in counts):
            raise ValueError("A repair must change two IDs per boundary")
        return {"windows": sum(n > 0 for n in counts), "ids": sum(counts)}

    return {
        "train": changes(samples["train"]),
        "eval": changes([s for domain in (*common.PUBLIC, "web") for s in samples[domain]]),
    }


def text_scores(tok, key, path, work, inputs, data, docs):
    ctx = engine.Context(tok, path, key, ROOT, work, inputs, False, "cpu")
    scores = public.score(tok, docs)
    if scores["failures"]:
        raise ValueError("Invalid public round trip")
    fallback = romanian.fallback(ctx)
    perturbations = panels.sensitivity(ctx)
    for result in (fallback, perturbations):
        engine.check_result(result)
    tables = coverage_domains.piece_tables(tok)
    counts = {name: coverage_domains.score(tok, tables, rows, name)[0] for name, rows in data.items()}
    return {"public": scores["tokens"], "public_counts": {k: v["counts"] for k, v in scores["domains"].items()},
                "g2": fallback["metrics"], "domains": fallback["details"]["forms"]["normalised"]["domains"],
                "panels": counts, "stability": perturbations["metrics"]}


def measure(args):
    inputs = {"g2": args.g2, "heldout": args.heldout, "parallel": args.parallel, "train": args.train}
    if args.part == "text":
        data = coverage_domains.inputs(args.parallel / "flores.tgz", args.heldout)
        data = {k: data[k] for k in (*LANGUAGES, *coverage_domains.HELDOUT)}
        docs, _ = public.corpus()
    elif args.part == "quality":
        from .runner.systems import fit_proxy

        windows, meta = samples(args.train, args.heldout)
        if args.device == "cuda":
            common.require_cuda()
    else:
        from .morphology import score
    for key in args.arms or LABELS:
        tok, path = candidate(key, args.work, args.fits)
        print(args.part, LABELS[key], flush=True)
        if args.part == "text":
            row = text_scores(tok, key, path, args.work, inputs, data, docs)
        elif args.part == "quality":
            alternate = challenge = None
            if key == "release":
                alternate = load(DEFAULT, repair_boundaries=True)
                challenge = affected_windows(tok, alternate, inputs)
            if key in PAIRS:
                ordinary, _ = candidate(PAIRS[key], args.work, args.fits)
                exposure_counts = repair_exposure(ordinary, tok, windows)
                del ordinary
            row, values = fit_proxy(tok, windows, proxy.Protocol(), args.device, (*common.PUBLIC, "web"),
                                    SEEDS, alternate=alternate, challenge=challenge)
            if key in PAIRS:
                row["repair_exposure"] = exposure_counts
            if challenge:
                row["affected_sha256"] = store.digest(challenge)
            row.update(inputs=meta, windows=values)
        else:
            row = score(tok)
        record = {"key": key, "checkpoint": store.checkpoint(path), "repair": key in PAIRS, "result": row}
        write(args.work / args.part / (key + ".json"), record)
        print(key, "complete", flush=True)


def main(argv=None):
    inputs = store.locations()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--fits", type=Path, default=ROOT / "out/research/bytespan")
    parser.add_argument("--optimized-report", type=Path, default=optimized_unicode.REPORT,
                        help="Directory containing the fitted Unicode rules.json and training.json")
    for option in ("g2", "train", "heldout", "parallel"):
        parser.add_argument("--" + option, type=Path, default=inputs[option])
    parser.add_argument("--arms", nargs="+", choices=LABELS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--out", type=Path, default=REPORT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true")
    action.add_argument("--part", choices=("text", "morphology", "quality"))
    action.add_argument("--assemble", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)
    if args.build:
        build(args.work / "models", args.g2, args.optimized_report)
    elif args.part:
        measure(args)
    else:
        from .interaction_report import report
        report(args)


if __name__ == "__main__":
    main()

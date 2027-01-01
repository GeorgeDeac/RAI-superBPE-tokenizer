"""Measure X packing and position reductions on the curated gate documents."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from rai_superbpe import DEFAULT
from rai_superbpe.train_bpe import N_SPECIAL
from . import gate
from .common import ROOT, domains, read, sha, write
from .xvariants import X_KEYS, coverage_key, load_x

COVERAGE = ROOT / "reports/structured/coverage.json"
PUBLISHED = ROOT / "reports/linguistic/x.json"


def measure(tok, data, collapsed, refs, coverage):
    from experiments.plus.xeval import update_digest

    if tok.normalization != "romanian":
        raise ValueError("The curated gate requires default Romanian normalization")
    checks, lengths, reduced = {}, {}, {}
    packed = Counter()
    widths = Counter()
    for domain in gate.ORDER:
        docs = data[domain]
        original = lengths[domain] = []
        failures = controls = dia_in = dia_out = 0
        digest = hashlib.sha256()
        for offset in range(0, len(docs), 32):
            batch = docs[offset:offset + 32]
            rows = tok.encode_batch(batch)
            for text, ids, row in zip(batch, tok.b.raw_batch(batch), rows, strict=True):
                start = 0
                for actual, (pos, end) in zip(row, tok.spans(ids), strict=True):
                    if actual != pos:
                        raise ValueError(f"X packing differs from default encoding on {domain}")
                    if end - start > 1:
                        packed[pos] += 1
                        widths[end - start] += 1
                    start = end
                update_digest(digest, row)
                original.append(len(row))
                decoded = tok.decode(row)
                failures += decoded != text
                controls += any(pos.base < N_SPECIAL for pos in row)
                dia_in += len(gate.DIACRITIC.findall(text))
                dia_out += len(gate.DIACRITIC.findall(decoded))
        reference = coverage["domains"][domain]
        if digest.hexdigest() != reference["ids_sha256"] or sum(original) != reference["positions"]:
            raise ValueError(f"X tuple digest changed on {domain}")
        layout = reduced[domain] = original.copy()
        for offset in range(0, len(collapsed[domain]), 32):
            batch = collapsed[domain][offset:offset + 32]
            rows = tok.encode_batch([text for _, text in batch])
            for (index, _), row in zip(batch, rows, strict=True):
                layout[index] = len(row)
        checks[domain] = dict(
            docs=len(docs), positions=sum(original), collapsed_positions=sum(layout), ids_sha256=digest.hexdigest(),
            roundtrip_failures=failures, docs_with_control_ids=controls,
            diacritics_in=dia_in, diacritics_out=dia_out,
            chars_per_position=sum(map(len, docs)) / sum(original),
        )
    if packed.total() != coverage["public"]["collapsed_spans"]:
        raise ValueError("Packed span count differs from X coverage")
    # Use the gate's document order and bootstrap, without applying its flat-ID verdict.
    vs = {name: {view: gate.paired(gate.pool(counts), gate.pool(ref[view]))
                 for view, counts in (("original", lengths), ("collapsed", reduced))}
          for name, ref in refs.items()}
    return dict(
        positions=sum(gate.pool(lengths)), collapsed_positions=sum(gate.pool(reduced)),
        domains=checks, vs=vs, widths={str(k): widths[k] for k in sorted(widths)}, packed_types=len(packed),
        most_used=[dict(text=tok.piece(pos).decode(), n=n) for pos, n in packed.most_common(5)],
    )


def evaluate():
    report = read(COVERAGE)
    if report["tokenizer"] != DEFAULT or report["protocol"].get("normalization") != "romanian":
        raise ValueError(f"Expected X coverage for {DEFAULT} with default Romanian normalization")
    coverage = report["models"]
    data = domains()
    refs = gate.references(data)
    collapsed = gate.prepare(data)
    models = {}
    for name in X_KEYS:
        key = coverage_key(name)
        if key in models:
            continue
        row = models[key] = measure(load_x(name), data, collapsed, refs, coverage[key])
        saved = sum((int(width) - 1) * count for width, count in row["widths"].items())
        if saved + row["positions"] != coverage["B"]["public"]["positions"]:
            raise ValueError(f"{name} packing does not reconcile with B")
        print(f"{name}: {row['positions']:,} positions, {saved:,} saved", flush=True)
    return dict(normalization="romanian", normalized_sha256=gate.data_hashes(data),
                baseline_counts_sha256=sha(gate.FIXTURE),
                resamples=gate.RESAMPLES, seed=0, domain_order=list(gate.ORDER), models=models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/linguistic/x.json")
    parser.add_argument("--check", action="store_true", help="Compare to published X diagnostics")
    args = parser.parse_args()
    results = evaluate()
    if args.check and results != read(PUBLISHED):
        raise ValueError("X linguistic diagnostics changed")
    write(args.output, results)


if __name__ == "__main__":
    main()

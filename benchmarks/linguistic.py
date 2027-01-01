"""Reproduce the Romanian tokenizer reports from the repository root."""
import argparse
from pathlib import Path

from tokenizers import __version__

from rai_superbpe import display_name, SuperBPE, available, load
from . import diagnostics, g2, gate, linguistic_report, robustness, syntax
from .common import ROOT, domains, read, sha, write
from .public import candidate, extend, roster

REPORTS = ROOT / "reports/linguistic"


def linguistic(names, external_dir):
    probes = g2.load_probes()
    sentences = syntax.load_sentences()
    common = {"tokenizers": __version__, "add_special_tokens": False}
    results = {
        "g2": {
            **common, "sha256": sha(g2.PROBES),
            "paragraphs": sum(map(len, probes["domain_corpus"].values())),
            "contexts": len(probes["context_sentences"]),
            "clitics": len(probes["clitics_30"]),
            "groups": len(probes["inflection_paradigms"]),
            "spelling_pairs": len(probes["cedilla_sentences"]),
            "minimal_pairs": len(probes["minimal_pairs_20"]),
            "models": {},
        },
        "syntax": {
            **common, "dataset": "UD_Romanian-RRT", "file_sha256": syntax.SHA256,
            "sentences": len(sentences), "syntactic_words": sum(len(s.words) for s in sentences),
            "dependency_arcs": sum(len(s.arcs) for s in sentences), "models": {},
        },
    }
    for name in names:
        tok = candidate(name, external_dir)
        tok.encode_special_tokens = True
        probe = results["g2"]["models"][name] = g2.evaluate(tok, probes)
        ud = results["syntax"]["models"][name] = syntax.evaluate(tok, sentences)
        print(f"{display_name(name):52} G2 {probe['overall']['tokens']:5,}   UD {ud['tokens']:8,}", flush=True)
    return results


def public_checks(names):
    data = domains()
    collapsed = gate.prepare(data)
    refs = gate.references(data)
    pairs = robustness.prompt_pairs(data)
    common = {"tokenizers": __version__, "normalized_sha256": gate.data_hashes(data)}
    results = {
        "gate": {
            **common, "threshold": gate.THRESHOLD, "baseline_counts_sha256": sha(gate.FIXTURE),
            "resamples": gate.RESAMPLES, "seed": 0, "domain_order": list(gate.ORDER),
            "baselines": {name: {view: sum(gate.pool(c)) for view, c in row.items()}
                          for name, row in refs.items()},
            "models": {},
        },
        "diagnostics": {**common, "models": {}},
    }
    cached = None
    for name in names:
        tok = load(name)
        row = robustness.evaluate(tok, pairs)
        audit = None
        if isinstance(tok, SuperBPE):
            parent = tok.manifest["parent"]
            if parent != cached:
                parent_tok, rows = diagnostics.parent_ids(parent, data)
                cached = parent
            audit = diagnostics.Audit(tok, parent_tok, rows)
        counts, checks = gate.count(tok, data, collapsed, observer=audit.observe if audit else None)
        summary = gate.score(counts, checks, refs)
        results["gate"]["models"][name] = summary
        if audit:
            row["stage2"] = audit.result()
        results["diagnostics"]["models"][name] = row
        print(f"{display_name(name):52} {summary['tokens']:10,}   curated gate {summary['pass']}", flush=True)
    return results


def verify(results, reference=REPORTS):
    """Compare every selected model and the complete protocol metadata."""
    for topic, data in results.items():
        expected = read(reference / f"{topic}.json")
        for name, result in data["models"].items():
            if expected["models"].get(name) != result:
                raise ValueError(f"{topic} result changed for {name}")
        if {**data, "models": {}} != {**expected, "models": {}}:
            raise ValueError(f"{topic} metadata changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=available(), metavar="ID",
                        help="Limit to packaged tokenizer IDs from 'rai-superbpe list'")
    parser.add_argument("--external-dir", type=Path, help="Include pinned external G2 and UD references")
    parser.add_argument("--extend", type=Path, help="Complete a previous linguistic directory with new --models rows")
    parser.add_argument("--output", type=Path, default=ROOT / "out/linguistic")
    parser.add_argument("--check", action="store_true", help="Compare selected results to published JSON")
    parser.add_argument("--render-only", action="store_true", help="Read JSON in --output and regenerate Markdown")
    args = parser.parse_args()
    if args.render_only:
        if args.check or args.models or args.external_dir or args.extend:
            parser.error("--render-only only accepts --output")
        results = {k: read(args.output / f"{k}.json") for k in linguistic_report.PAGES}
    else:
        if args.models and args.external_dir:
            parser.error("Use --external-dir for the full comparison or --models for a bundled subset")
        if args.extend and not args.models:
            parser.error("--extend requires --models")
        names = args.models or roster(args.external_dir)
        results = linguistic(names, args.external_dir)
        results.update(public_checks(args.models or available()))
        if args.extend:
            results = {
                topic: extend(data, read(args.extend / f"{topic}.json"), packaged=topic in {"gate", "diagnostics"})
                for topic, data in results.items()
            }
        if args.check:
            verify(results)
            print("Selected rows and metadata match the published reports.")
        args.output.mkdir(parents=True, exist_ok=True)
        for topic, data in results.items():
            write(args.output / f"{topic}.json", data)
    linguistic_report.render(args.output, results)


if __name__ == "__main__":
    main()

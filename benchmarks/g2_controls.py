"""Separate controls for interpreting the official G2 fallback numbers."""
import argparse
from collections import Counter
from pathlib import Path

from rai_superbpe import DEFAULT, EXTERNAL, load, raw_batch

from .common import ROOT, sha, write
from .g2_audit import DEFAULT_B, MANIFEST, RELEASE, local_name

LOCAL = ("llama-3-8b", "gemma-3-4b-pt", "eurollm-9b")


def extra_registry(directory, dest):
    """Make a separate registry for the previously evaluated local JSONs."""
    import yaml

    entries = []
    for key in LOCAL:
        info = EXTERNAL[key]
        path = (directory / key / "tokenizer.json").resolve()
        if sha(path) != info["sha256"]:
            raise ValueError(f"{key} does not match the external lock")
        tok = load(key, external_dir=directory)
        entries.append({"name": "local-" + key, "kind": "tokenizers_json", "path": str(path),
                            "sha256": info["sha256"], "status": "ready", "group": "reference",
                            "licence": info["license_hint"], "vocab_size": tok.get_vocab_size(), "homepage": info["url"]})
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump({"version": 1, "tokenizers": entries}), encoding="utf-8")


def measure(tok, texts, bs):
    from bakeoff.metrics import _Flags

    flags = _Flags(tok)
    partial, tokens = [], []
    for start in range(0, len(texts), 32):
        batch = texts[start:start + 32]
        for text, ids in zip(batch, raw_batch(tok, batch), strict=True):
            count, unk = flags.count(ids)
            if unk or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("RAI control did not reproduce the text")
            partial.append(count)
            tokens.append(len(ids))
    rates = bs.ratio(partial, tokens).map(lambda r: 100 * r)
    return {"partial": sum(partial), "tokens": sum(tokens), "fallback_macro_pct": rates.macro.as_list(),
            "fallback_pooled_pct": rates.micro.as_list(),
            "domain_pct": {domain: est.as_list() for domain, est in rates.domains.items()}}


def spaces():
    from bakeoff.bootstrap import Bootstrap
    from bakeoff.metrics import corpus_key, load_docs
    from bakeoff.normalize import normalize

    if corpus_key() != MANIFEST:
        raise ValueError("Expected G2 corpus v0")
    docs = load_docs()
    bs = Bootstrap([d.domain for d in docs])
    norm = [normalize(d.text) for d in docs]
    replaced = [text.replace("\u00a0", " ") for text in norm]
    counts = Counter()
    for d, text in zip(docs, norm, strict=True):
        counts[d.domain] += text.count("\u00a0")
    b = load(DEFAULT)
    rows = {}
    for name, tok in [(RELEASE, load(local_name(RELEASE))), ("matched-bpe-96k", load(b.manifest["parent"])),
                      ("stage1-80k", b.base), (DEFAULT_B, b)]:
        rows[name] = {"normalised": measure(tok, norm, bs), "space": measure(tok, replaced, bs)}
        print(name, rows[name]["normalised"]["fallback_macro_pct"], rows[name]["space"]["fallback_macro_pct"],
              flush=True)
    return {"corpus": MANIFEST, "nbsp_by_domain": counts,
            "affected_documents": sum(x != y for x, y in zip(norm, replaced, strict=True)), "models": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/g2")
    parser.add_argument("--external-dir", type=Path, help="Run separate local JSON controls instead of the space test")
    args = parser.parse_args()
    if args.external_dir:
        from bakeoff.run import run
        registry = args.output / "local.yaml"
        extra_registry(args.external_dir, registry)
        raise SystemExit(run(registry_path=registry, results=args.output / "local"))
    write(args.output / "spaces.json", spaces())


if __name__ == "__main__":
    main()

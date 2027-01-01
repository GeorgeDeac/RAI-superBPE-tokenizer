"""Run local SuperBPE profiles, external controls or the G2 spacing experiment."""
import argparse
from collections import Counter
from pathlib import Path

from rai_superbpe import B96, EXTERNAL, MODELS, load, raw_batch

from .common import ROOT, read, sha, write
from .g2_audit import DEFAULT_B, MANIFEST, PROFILES, REGISTRY, RELEASE, local_name

LOCAL = ("llama-3-8b", "gemma-3-4b-pt", "eurollm-9b")


class ProfileAdapter:
    """G2 custom adapter with the full coverage rules and literal document encoding."""

    def __init__(self, key, manifest_sha256):
        from bakeoff.adapters import _unk_ids

        if key not in PROFILES.values() or sha(MODELS / key / "manifest.json") != manifest_sha256:
            raise ValueError(f"Unknown or changed coverage profile {key}")
        self.tok = load(key)
        self.tok.encode_special_tokens = True
        self.vocab_size = self.tok.get_vocab_size()
        self.unk_ids = _unk_ids(self.tok.base)
        self.provenance = {"files": {"manifest.json": manifest_sha256}}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def special_tokens(self):
        return [t.content for t in self.tok.base.get_added_tokens_decoder().values() if t.special]


def profile_entries():
    return [{"name": name, "kind": "custom", "entrypoint": "benchmarks.g2_controls:ProfileAdapter",
             "status": "ready", "group": "ro-native", "licence": "apache-2.0",
             "vocab_size": read(MODELS / key / "manifest.json")["vocab"],
             "options": {"key": key, "manifest_sha256": sha(MODELS / key / "manifest.json")}}
            for name, key in PROFILES.items()]


def combined_report(results, directory):
    """Rebuild the upstream tables in a separate directory, including local profiles."""
    import shutil

    import yaml
    from bakeoff import report
    from bakeoff.registry import DEFAULT_PATH, load_registry
    from bakeoff.run import load_gz

    profiles = directory / "profiles"
    corpus = results / "corpus.json.gz"
    data = load_gz(corpus)
    if (sha(DEFAULT_PATH) != REGISTRY or data["corpus"] != MANIFEST
            or load_gz(profiles / "corpus.json.gz") != data):
        raise ValueError("Both runs must use the pinned G2 corpus in the same order")
    destination = directory / "combined"
    if destination.resolve() == results.resolve():
        raise ValueError("Do not overwrite the registered run")
    registry = directory / "combined.yaml"
    spec = yaml.safe_load(DEFAULT_PATH.read_bytes())
    spec["tokenizers"].extend(profile_entries())
    registry.write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
    destination.mkdir(exist_ok=True)
    shutil.copyfile(corpus, destination / corpus.name)
    for entry in load_registry(registry).select():
        name = entry["name"]
        source = (profiles if name in PROFILES else results) / name
        folder = destination / name
        folder.mkdir(exist_ok=True)
        for file in ("counts.json.gz", "speed.json", "flores.json.gz"):
            if (source / file).is_file():
                shutil.copyfile(source / file, folder / file)
            elif file == "counts.json.gz" or (folder / file).exists():
                raise ValueError(f"{name} missing {file} in source run")
    return report.build(destination, registry)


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
    b = load(B96)
    rows = {}
    for name, tok in [(RELEASE, load(local_name(RELEASE))), ("matched-bpe-96k", load(b.manifest["parent"])),
                      ("stage1-80k", b.base), (DEFAULT_B, b),
                      *((name, load(key)) for name, key in PROFILES.items())]:
        rows[name] = {"normalised": measure(tok, norm, bs), "space": measure(tok, replaced, bs)}
        print(name, rows[name]["normalised"]["fallback_macro_pct"], rows[name]["space"]["fallback_macro_pct"],
              flush=True)
    return {"corpus": MANIFEST, "nbsp_by_domain": counts,
            "affected_documents": sum(x != y for x, y in zip(norm, replaced, strict=True)), "models": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/g2")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--external-dir", type=Path, help="Run the three separate local JSON controls")
    group.add_argument("--profiles", action="store_true", help="Run the three local profiles through the pinned G2 harness")
    group.add_argument("--combine", type=Path, help="Build the full G2 report from a registered run and --profiles")
    args = parser.parse_args()
    if args.combine:
        raise SystemExit(combined_report(args.combine, args.output))
    if args.profiles:
        import yaml
        from bakeoff.metrics import corpus_key
        from bakeoff.registry import DEFAULT_PATH
        from bakeoff.run import run

        if corpus_key() != MANIFEST or sha(DEFAULT_PATH) != REGISTRY:
            raise ValueError("Expected G2 corpus v0 and pinned registry")
        registry = args.output / "profiles.yaml"
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.write_text(yaml.safe_dump({"version": 1, "tokenizers": profile_entries()}), encoding="utf-8")
        raise SystemExit(run(registry_path=registry, results=args.output / "profiles", force=True, jobs=2))
    if args.external_dir:
        from bakeoff.run import run
        registry = args.output / "local.yaml"
        extra_registry(args.external_dir, registry)
        raise SystemExit(run(registry_path=registry, results=args.output / "local"))
    write(args.output / "spaces.json", spaces())


if __name__ == "__main__":
    main()

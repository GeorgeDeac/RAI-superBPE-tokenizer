"""Re-encode the exact PR #5 devtest pairs with G2 adapters, without writing upstream."""

import argparse
import csv
import hashlib
import json
from itertools import chain
from pathlib import Path

from rai_superbpe import EXTERNAL
from rai_superbpe.names import REGIONAL as REGIONAL_ID

from .common import ROOT, read, sha
from .parallel import read_counts, save
from .parallel_inputs import corpora

DATA = ROOT / "data/flores-plus"
OUT = ROOT / "out/flores-plus"
REPORT = ROOT / "reports/flores-plus"
PR = "4a40d7da777a967bc244943c10d3d4f4b64d755902c0450b29df9e32bea46e76"
REGISTRY = "bfd484d685b7c9c672a7e67483fbf55d3b72263dfa93d944da88a9504fc3ba1e"
EURO = "eurollm-9b"
B = "rai-superbpe-ro65-dh-b"
REUSE, UNICODE = B + "-reuse", B + "-unicode"
REGIONAL = UNICODE + "-regional"
PROFILES = {
    REUSE: ("quota-both-B-reuse", "4a3394f3f6f306adc4193bdcd5c2f1ca2eda5915eb6ff97129a69889f5f0dc1a"),
    UNICODE: ("quota-both-B-unicode", "5a066d82404099c3efbdb74ad67809da3bdb5527047e84babd3fc7932b2d669c"),
    REGIONAL: (REGIONAL_ID, "e1d47c11deee5c1463b19206bf8ffa22595da3f46c5e79a717ea08b1dcf8275d"),
}
LANGS = ("ro", "en")


def archive_path(part):
    # Keep both original evidence files intact. The v1.4 replay is a separate local addition.
    return (REPORT if part == "regional" else DATA) / f"{part}-counts.json.gz"


def reference():
    if (
        sha(DATA / "flores.json") != "d0a464d3e9f74ab3745fe1bf93317433777aaf7937263000164132497d38e450"
        or sha(DATA / "flores-parity.csv") != "5df2fb191301f269c4273ea4895f306a6efe38a578dddb049e7cb12137fec6f1"
    ):
        raise ValueError(f"PR #5 files differ from {PR}")
    with (DATA / "flores-parity.csv").open(encoding="utf-8", newline="") as src:
        rows = {r["tokenizer"]: r for r in csv.DictReader(src)}
    return read(DATA / "flores.json"), rows


def aligned(folder, manifest):
    from bakeoff.flores import pairs_sha256
    from bakeoff.normalize import normalize
    from bakeoff.words import count_words

    data = corpora(folder)["flores"]
    pairs = [(str(i), r, e) for i, (r, e) in enumerate(zip(data.ro[997:], data.en[997:], strict=True))]
    if pairs_sha256(pairs) != manifest["pairs_sha256"] or data.strata[997:] != ["devtest"] * manifest["pairs"]:
        raise ValueError("FLORES+ aligned pairs differ from the frozen devtest split")
    articles = data.articles[997:]
    index = {url: i for i, url in enumerate(sorted(set(articles)))}
    if len(index) != 281:
        raise ValueError("Unexpected article metadata")
    inputs = {
        "pairs_sha256": manifest["pairs_sha256"],
        "ids": [p[0] for p in pairs],
        "article": [index[url] for url in articles],
    }
    # Mirror bakeoff.metrics.measure_flores exactly, including its asymmetric normalization.
    for lang, texts in (("ro", [normalize(p[1]) for p in pairs]), ("en", [p[2] for p in pairs])):
        inputs[lang] = {
            "chars": list(map(len, texts)),
            "words": list(map(count_words, texts)),
            "utf8_bytes": [len(t.encode()) for t in texts],
        }
    return pairs, inputs


def adapters(rows, control_path):
    from bakeoff.adapters import load_adapter
    from bakeoff.registry import load_registry

    registry = load_registry()
    specs = [{k: v for k, v in registry.get(n).items() if k not in ("notes", "homepage")} for n in rows]
    if hashlib.sha256(json.dumps(specs, sort_keys=True).encode()).hexdigest() != REGISTRY:
        raise ValueError("The selected G2 registry entries have changed")
    local = load_registry(control_path).spec("local-" + EURO)
    if local["kind"] != "tokenizers_json" or local["sha256"] != EXTERNAL[EURO]["sha256"]:
        raise ValueError("Expected the locked local EuroLLM control")
    for name in rows:
        spec = local if name == EURO else registry.spec(name)
        if spec["status"] != "ready":
            raise ValueError(f"Missing ready adapter for {name}")
        yield name, load_adapter(spec), "local-control" if name == EURO else "registry"


def local_profiles():
    from .g2_controls import ProfileAdapter

    for name, (key, digest) in PROFILES.items():
        # ProfileAdapter checks the manifest, then load() checks its stage and merge files.
        yield name, ProfileAdapter(key, digest), "local-profile"


def measure(folder, control_path):
    from bakeoff.bootstrap import Bootstrap
    from bakeoff.metrics import measure_flores

    manifest, rows = reference()
    pairs, inputs = aligned(folder, manifest)
    bs = Bootstrap(["flores"] * len(pairs))
    frozen, extra, regional = {}, {}, {}
    original = adapters(rows, control_path) if control_path else ()
    for name, tok, source in chain(original, local_profiles()):
        counts = measure_flores(tok, pairs)
        if counts["ids"] != inputs["ids"]:
            raise ValueError(f"Pair order changed for {name}")
        totals = [sum(counts[s]) for s in LANGS]
        ratio = bs.ratio(counts["ro"], counts["en"]).micro.as_list()
        if name in rows:
            expected = rows[name]
            if totals != [int(expected[s + "_tokens"]) for s in LANGS] or ratio != [
                float(expected[k]) for k in ("ro_en", "ci95_low", "ci95_high")
            ]:
                raise ValueError(f"{name} differs from PR #5: {totals}, {ratio}")
        target = frozen if name in rows else regional if name == REGIONAL else extra
        target[name] = {
            "source": source,
            "vocab_size": tok.vocab_size,
            "files": tok.provenance["files"],
            "ro": counts["ro"],
            "en": counts["en"],
        }
        print(f"{name}  {source}  RO {totals[0]:,}  EN {totals[1]:,}  RO/EN {ratio}", flush=True)
        del tok
    results = {
        "additions": {"pairs_sha256": inputs["pairs_sha256"], "models": extra},
        "regional": {"pairs_sha256": inputs["pairs_sha256"], "models": regional},
    }
    if control_path:
        results["frozen"] = {"inputs": inputs, "models": frozen}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--controls", type=Path, help="Local G2 registry with local-eurollm-9b")
    group.add_argument("--profiles-only", action="store_true", help="Re-encode only the three local SuperBPE profiles")
    parser.add_argument("--check", action="store_true", help="Compare every count with the archived replay")
    args = parser.parse_args()
    for part, data in measure(args.inputs, args.controls).items():
        file = part + "-counts.json.gz"
        save(OUT / file, data)
        if args.check and data != read_counts(archive_path(part)):
            raise ValueError(f"Replay differs from {file}")


if __name__ == "__main__":
    main()

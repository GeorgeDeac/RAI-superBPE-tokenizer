"""Recheck the 108 Romanian questions and optional historical evaluation streams."""
import argparse
import json
from pathlib import Path
import random

from rai_superbpe import display_name, REGIONAL, normalize, raw_batch

from .common import COVERAGE, EXPERIMENT, ROOT, MATRIX, read, report_name, sha, texts, write
from .g2 import PLAIN
from .public import candidate, extend, roster


def prompts():
    rows = (json.loads(line) for line in (ROOT/"data/rai108/test.jsonl").read_bytes().splitlines())
    clean = [normalize(row["passage"]+"\n"+row["question"]) for row in rows]
    if len(clean) != 108:
        raise ValueError("RAI108 requires 108 examples")
    return {"rai108": clean, "rai108_plain": [t.translate(PLAIN) for t in clean]}


def count(tok, docs):
    lengths = []
    failures = 0
    for start in range(0, len(docs), 32):
        batch = docs[start:start+32]
        for doc, ids in zip(batch, raw_batch(tok, batch), strict=True):
            failures += tok.decode(ids, skip_special_tokens=False) != doc
            lengths.append(len(ids))
    return dict(tokens=sum(lengths), counts=lengths, failures=failures)


def verify(name, scores, summaries):
    if name not in MATRIX:
        return
    row = summaries[report_name(name)]
    base = name.removesuffix("-"+row["label"])
    original = read(EXPERIMENT/base/str(row.get("cut", 0))/"scores.json")["domains"]
    for domain, result in scores.items():
        if result["counts"] != original[domain]["tokens_by_doc"]:
            raise ValueError(f"{name} {domain} does not match the archived document counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-dir", type=Path)
    parser.add_argument("--models", nargs="+", metavar="ID", help="Tokenizer IDs from docs/model-index.md")
    parser.add_argument("--extend", type=Path, help="Complete a previous supplement JSON with new --models rows")
    parser.add_argument("--extra-domains", type=Path, help="Historical web/en/code/maths JSONL directory")
    parser.add_argument("--lab-wiki", type=Path, help="Full cleaned Wikipedia JSONL from the historical lab fit")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"out/supplement.json")
    args = parser.parse_args()
    if args.extend and not args.models:
        parser.error("--extend requires --models")
    names = args.models or roster(args.external_dir)
    data = prompts()
    extra = {}
    files = {"rai108": sha(ROOT/"data/rai108/test.jsonl")}
    if args.extra_domains:
        for domain in ("web", "en", "code", "maths"):
            path = args.extra_domains/(domain+".jsonl")
            extra[domain] = list(texts(path))
            files[domain] = sha(path)
    if args.lab_wiki:
        with args.lab_wiki.open("rb") as f:
            docs = [json.loads(line) for line in f]
        random.Random(42).shuffle(docs)
        extra["lab_wiki"] = [normalize(doc) for doc in docs[:1000]]
        files["lab_wiki"] = sha(args.lab_wiki)
    if args.check:
        expected = read(EXPERIMENT/"input_hashes.json")
        for key, digest in files.items():
            if expected[key] != digest:
                raise ValueError(f"{key} input does not match the recorded file")
    record = dict(inputs=files, models={})
    for name in names:
        tok = candidate(name, args.external_dir)
        scores = {key: count(tok, docs) for key, docs in data.items()}
        if name in MATRIX or name in COVERAGE or name == REGIONAL:
            scores.update({key: count(tok, docs) for key, docs in extra.items()})
        record["models"][name] = scores
        print(display_name(name), scores["rai108"]["tokens"], scores["rai108_plain"]["tokens"], flush=True)
    if args.extend:
        record = extend(record, read(args.extend))
    if args.check:
        archived = read(ROOT/"reports/rai108.json")["models"]
        summaries = read(EXPERIMENT/"summary.json")
        for name, scores in record["models"].items():
            if archived.get(name) != {key: scores[key] for key in data}:
                raise ValueError(f"{name} RAI108 changed")
            verify(name, scores, summaries)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write(args.output, record)


if __name__ == "__main__":
    main()

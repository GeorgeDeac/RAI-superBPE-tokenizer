"""Compare stock HF reloads against the exact two-stage encoder and the earlier split."""

import argparse
import json
import random
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers
import transformers
from transformers import AutoTokenizer

from rai_superbpe import B96, MODELS, RAISuperBPETokenizerFast, normalize
from rai_superbpe.native_json import DEFAULT_PROGRAM, check_export, export_native_json, native_chat_ids
from rai_superbpe.verified import VerifiedEncoder

from . import g2, gate, robustness, syntax
from .common import EXPERIMENT, ROOT, read, sha, texts, write
from .native_compile import digest
from .native_json import control_probe, reload_candidate
from .parallel_inputs import corpora
from .public import corpus
from .supplement import prompts


def probes():
    words = (
        "def name():",
        "class Test:",
        "self.value",
        "return True",
        "de la",
        "pentru că",
        "a fost",
        "asupra",
        "funcție",
        "if x:",
        "andrei",
        "național",
        "async def f():",
        "doar",
        "Android",
        "Adevărul",
        "new_value",
        "a) de protecție",
        "b) din oraș",
        "- Exemplu",
        "(ajutor)",
        "    /* comment */",
        "  ",
        "# note",
        "year",
        "classroom",
        "definiție",
        "    def",
        "dacă este",
        "cândva",
        "deja",
    )
    left = (
        "într",
        "s",
        "Și",
        "calitate",
        "a",
        "pre",
        "micro",
        "anti",
        "fost",
        " de",
        "de",
        "start",
        "  ",
        "Cuvânt",
        "A",
        "-",
        "test_",
        "x",
        "bla",
        "altă",
        "n",
        "E",
    )
    right = (
        "o",
        "un",
        "a",
        "b",
        "am",
        "2026",
        "3",
        "și",
        " ",
        " la",
        " se",
        " text",
        " în",
        "\n",
        "-",
        "!",
        "x",
        "Ajunge",
        "",
    )
    return {
        "indent": [" " * n + w for n in (2, 3, 4, 6, 8, 12, 16) for w in words],
        "hyphen": [a + "-" + b for a in left for b in right],
    }


def linguistic():
    p = g2.load_probes()
    rows = []
    for paragraphs in p["domain_corpus"].values():
        text = "\n".join(paragraphs)
        rows.extend([text, text.translate(g2.PLAIN)])
    for text in p["cedilla_sentences"]:
        rows.extend([text, text.translate(g2.CEDILLA), unicodedata.normalize("NFD", text)])
    rows.extend(p["clitics_30"])
    rows.extend(w for _, group in p["inflection_paradigms"] for w in group)
    rows.extend(p["context_sentences"])
    rows.extend(w for pair in p["minimal_pairs_20"] for w in pair)
    return rows


def datasets(args):
    groups, metadata = corpus()
    if metadata != read(ROOT / "reports/public.json")["corpus"]:
        raise ValueError("Public corpus drift")
    pairs = robustness.prompt_pairs(groups)
    collapsed = gate.prepare(groups)
    groups.update(prompts())
    groups.update(probes())
    groups["collapsed"] = [s for rows in collapsed.values() for _, s in rows]
    groups["g2"] = linguistic()
    groups["ud"] = [s.text for s in syntax.load_sentences()]
    groups["numeric"] = robustness.numeric()
    groups["prompts"] = [s for rows in pairs.values() for pair in rows for s in pair]
    hashes = read(EXPERIMENT / "input_hashes.json")
    if args.extra_domains:
        for name in ("web", "en", "code", "maths"):
            path = args.extra_domains / (name + ".jsonl")
            if sha(path) != hashes[name]:
                raise ValueError(f"{name} input drift")
            groups[name] = list(texts(path))
    if args.lab_wiki:
        if sha(args.lab_wiki) != hashes["lab_wiki"]:
            raise ValueError("Wikipedia input drift")
        with args.lab_wiki.open("rb") as f:
            docs = [json.loads(line) for line in f]
        random.Random(42).shuffle(docs)
        groups["lab_wiki"] = [normalize(t) for t in docs[:1000]]
    if args.parallel_dir:
        for name, parallel in corpora(args.parallel_dir).items():
            for side in ("ro", "en"):
                groups[name + "_" + side] = getattr(parallel, side)
    return groups, metadata


def controls(reference, tok, folder):
    engine = reference.engine
    raw = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    bare = control_probe(engine, raw)["literal_mismatches"]
    raw.encode_special_tokens = True
    flagged = control_probe(engine, raw)["literal_mismatches"]
    strings = [engine.id_to_token(i) for i in range(128)]
    literal = tok(strings, add_special_tokens=False).input_ids
    cases = [[{"role": "user", "content": "Salut " + c + " text."}] for c in strings]
    gold = reference.apply_chat_template(cases, add_generation_prompt=True).input_ids
    actual = [native_chat_ids(tok, msgs, add_generation_prompt=True) for msgs in cases]
    stats = {
        "cases": len(strings),
        "bare_json_errors": bare,
        "flagged_json_errors": flagged,
        "hf_literal_errors": sum(a != b for a, b in zip(literal, engine.raw_batch(strings), strict=True)),
        "skip_errors": sum(bool(tok.decode([i], skip_special_tokens=True)) for i in range(128)),
        "keep_errors": sum(tok.decode([i], skip_special_tokens=False) != s for i, s in enumerate(strings)),
        "chat_errors": sum(a != b for a, b in zip(gold, actual, strict=True)),
    }
    if any(v for k, v in stats.items() if k not in ("cases", "bare_json_errors")):
        raise ValueError(f"Control check failed {stats}")
    return stats


def compare(engine, old, new, verifier, samples, expected=None):
    rows = []
    stats = {
        "samples": len(samples),
        "before": 0,
        "after": 0,
        "newly_failing": 0,
        "offset_errors": 0,
        "decode_errors": 0,
        "compiled_tokens": 0,
        "fallback_rows": 0,
        "verified_errors": 0,
        "verified_offset_errors": 0,
    }
    for i in range(0, len(samples), 64):
        batch = samples[i : i + 64]
        ref = engine.encode_batch(batch, literal=True)
        prior = old.encode_batch_fast(batch, add_special_tokens=False)
        trial = new.encode_batch(batch, add_special_tokens=False)
        checked, rejected = verifier.verify_batch(batch, [row.ids for row in trial])
        stats["fallback_rows"] += len(rejected)
        for gold, certified in zip(ref, checked, strict=True):
            stats["verified_errors"] += gold.ids != certified.ids
            stats["verified_offset_errors"] += gold.offsets != certified.offsets
        restored = new.decode_batch([item.ids for item in trial], skip_special_tokens=False)
        for gold, earlier, current, text, decoded in zip(ref, prior, trial, batch, restored, strict=True):
            ids = current.ids
            rows.append(gold.ids)
            stats["before"] += gold.ids != earlier.ids
            stats["after"] += gold.ids != ids
            stats["newly_failing"] += gold.ids == earlier.ids and gold.ids != ids
            stats["offset_errors"] += gold.offsets != current.offsets
            stats["decode_errors"] += normalize(text) != decoded
            stats["compiled_tokens"] += len(ids)
            if any(idx < 128 for idx in ids):
                raise ValueError("Reserved token emitted in literal text")
    if expected and digest(rows) != expected:
        raise ValueError("Reference token drift")
    if (
        stats["verified_errors"]
        or stats["verified_offset_errors"]
        or stats["fallback_rows"] != stats["after"]
    ):
        raise ValueError(f"Incorrect proposal verification {stats}")
    return dict(stats, trained_tokens=sum(map(len, rows)))


def evaluate(name, folder, groups, expected, program=DEFAULT_PROGRAM):
    reference = RAISuperBPETokenizerFast.from_rai(name, runtime_backend="portable")
    engine = reference.engine
    info = check_export(folder, engine, program=program)
    if info["model"] != name or info["aligned"]:
        raise ValueError("Expected the requested tokenizer in learned order")
    old = reload_candidate(engine)
    old.encode_special_tokens = True
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if not tok.is_fast or tok.get_vocab() != engine.get_vocab() or tok.chat_template:
        raise ValueError("Expected a stock tokenizer with the trained vocabulary and no implicit template")
    result = {
        "compiler": info,
        "json_bytes": (folder / "tokenizer.json").stat().st_size,
        "controls": controls(reference, tok, folder),
        "groups": {},
    }
    verifier = VerifiedEncoder(engine, tok.backend_tokenizer)
    for key, samples in groups.items():
        row = compare(
            engine, old, tok.backend_tokenizer, verifier, samples, expected.get(key, {}).get("ids_sha256")
        )
        result["groups"][key] = row
        print(name, key, row["before"], "->", row["after"], "of", row["samples"], flush=True)
    return result


def measure(name, directory, groups, expected, program=DEFAULT_PROGRAM):
    with TemporaryDirectory() as temp:
        path = (directory or Path(temp)) / name
        if not path.exists():
            export_native_json(path, name=name, allow_approximate=True, program=program)
        return evaluate(name, path, groups, expected, program)


def check_result(name, result, saved):
    """Compare only the inputs requested. Optional corpora need not be installed."""

    def stable(row):
        # Serialized key order and Transformers version metadata vary between builds.
        ignore = {"tokenizer_sha256", "config_sha256"}
        return {k: v for k, v in row.items() if k not in ignore}

    for key in ("compiler", "controls"):
        current, reference = stable(result[key]), stable(saved[key])
        if key == "compiler":
            # Exports predating the spelling option always used the Romanian normalizer.
            current.setdefault("normalization", "romanian")
            reference.setdefault("normalization", "romanian")
        if current != reference:
            raise ValueError(f"{name} changed {key}")
    for key, row in result["groups"].items():
        if row != saved["groups"][key]:
            raise ValueError(f"{name} changed {key} results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--program", type=Path, default=DEFAULT_PROGRAM)
    parser.add_argument("--extra-domains", type=Path)
    parser.add_argument("--lab-wiki", type=Path)
    parser.add_argument("--parallel-dir", type=Path)
    parser.add_argument(
        "--exports", type=Path, help="Save or reuse research folders here. Use a fresh path after changes."
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--check", action="store_true", help="Compare selected results with the committed report"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "out/native-json/verified.json")
    args = parser.parse_args()
    groups, metadata = datasets(args)
    report = {
        "corpus": metadata,
        "tokenizers": tokenizers.__version__,
        "transformers": transformers.__version__,
        "models": {},
    }
    expected = read(ROOT / "reports/public.json")["models"]
    saved = read(ROOT / "reports/native-json/verified.json")["models"] if args.check else None
    names = sorted(p.parent.name for p in MODELS.glob("*/stage1.json")) if args.all else [B96]
    if args.workers < 1:
        parser.error("--workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = {
            name: pool.submit(measure, name, args.exports, groups, expected[name]["domains"], args.program)
            for name in sorted(names, key=lambda x: x != B96)
        }
        for name, run in runs.items():
            report["models"][name] = run.result()
            write(args.output, report)
            if saved is not None:
                check_result(name, report["models"][name], saved[name])


if __name__ == "__main__":
    main()

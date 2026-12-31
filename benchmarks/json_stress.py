"""Independent generated stress test. Never import this generator in the compiler."""

import argparse
import hashlib
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from tokenizers import Tokenizer

from rai_superbpe import DEFAULT, MODELS, load, normalize
from rai_superbpe.native_json import DEFAULT_PROGRAM, check_export, compile_json
from rai_superbpe.verified import VerifiedEncoder

from .common import ROOT, write

FAMILIES = ("romanian", "indentation", "clitics", "unicode", "code", "markup", "numbers", "controls")
WORDS = (
    "ceață",
    "Iași",
    "România",
    "miere",
    "şoarece",
    "între",
    "împreună",
    "să",
    "sunt",
    "cerul",
    "și",
    "cu",
    "vremea",
    "mâine",
    "pădure",
    "țară",
    "de la",
    "într-un",
    "dimineața",
    "cât",
    "din",
    "el",
    "spre",
    "a fost",
    "pe",
    "fata",
    "fața",
    "va fi",
    "plecat",
    "flori",
)
CODE = (
    "def",
    "is",
    "assert",
    "my_var",
    "g",
    "r",
    "print",
    "D",
    "List",
    "option",
    "xml",
    "try",
    "self",
    "case",
    "if",
    "async",
    "yield",
    "foo",
    "test",
    "tokenize",
    "file",
)
MARKS = (" ", "\t", "\u00a0", "\n", "   ", "\t\t", "\r\n", "  ", "\u2009", "     ")
UNICODE = (
    "s\u0327",
    "t\u0326",
    "a\u0306",
    "café",
    "☂️",
    "👩‍💻",
    "東京",
    "معًا",
    "🌦️",
    "ŞŢ",
    "αβγ",
    "ü",
    "🇷🇴",
    "العربية",
    "京",
    "शब्द",
    "ț",
    "День",
    "မြန်မာ",
    "中文",
    "\u200d",
)


def cases(controls, seed, count):
    """Same unique synthetic inputs for every checkpoint, balanced by family."""
    rng = random.Random(seed)
    pick = rng.choice
    seen = set()
    for i in range(count):
        family = FAMILIES[i % len(FAMILIES)]
        for _ in range(1000):
            w = pick(WORDS)
            number = str(rng.randrange(1, 10 ** rng.randint(2, 10)))
            if family == "romanian":
                text = (
                    w.capitalize() + " " + " ".join(rng.choices(WORDS, k=rng.randint(3, 10))) + pick("!?.,")
                )
            elif family == "indentation":
                text = pick(("", "\n", w + ",", "#", "\r\n", "'")) + pick((" ", " ", "\t")) * rng.randint(
                    1, 32
                )
                text += (
                    pick(CODE)
                    + pick(("_", "\t", "()", "", " ", "s", "X", "ing", " // ", " = "))
                    + pick(WORDS + CODE)
                )
            elif family == "clitics":
                text = (
                    w
                    + " "
                    + pick(
                        (
                            "s",
                            "într",
                            "dă",
                            "mi",
                            "l",
                            "n",
                            "i",
                            "te",
                            "ne",
                            "ăsta",
                            "pro",
                            "re",
                            "A",
                            "p",
                            "b",
                        )
                    )
                )
                text += pick(("-", "-", "-", "‑", "–", "--")) + pick(
                    ("a", "o", "un", "ți", "am", "i", " ", number)
                )
                text += pick(MARKS) + pick(WORDS)
            elif family == "unicode":
                text = w + pick(MARKS) + "".join(rng.choices(UNICODE, k=rng.randint(2, 8))) + pick(WORDS)
            elif family == "code":
                text = pick(CODE) + pick(("(", " = ", ".", "::", "\\", "[", "):\n", " #"))
                text += (
                    pick(MARKS)
                    + pick(CODE)
                    + pick(("()", number, "_" + w, ";", " += 1", " = '"))
                    + pick(MARKS)
                )
            elif family == "markup":
                text = (
                    pick(("<", "</", "![", "[[", "## ", chr(96) * 3, r"\frac{", "$("))
                    + pick(CODE)
                    + pick(MARKS)
                )
                text += pick(("/>", "](url)", "}", ">", "^", "|", chr(96))) + w + pick(MARKS) + pick(WORDS)
            elif family == "numbers":
                text = w + pick(MARKS) + number + pick(("-", "+", ",", ".", "/", "e-", "%", "=", ":"))
                text += str(rng.randrange(10001)) + pick((" lei", "%", "m²", w, "x"))
            else:
                text = w + pick(MARKS) + pick(controls) + pick(MARKS) + pick(WORDS)
            if text not in seen:
                seen.add(text)
                yield family, text
                break
        else:
            raise ValueError(f"Exhausted unique cases for {family}")


def measure(name, directory, seed, count, program=DEFAULT_PROGRAM):
    engine = load(name, backend="portable")
    folder = directory / name
    check_export(folder, engine, program=program)
    candidate = Tokenizer.from_file(str(folder / "tokenizer.json"))
    candidate.encode_special_tokens = True
    guard = VerifiedEncoder(engine, candidate)
    prior, _ = compile_json(engine, refine=False)
    controls = [engine.id_to_token(i) for i in range(128)]
    digest = hashlib.sha256()
    results = {
        k: {
            "samples": 0,
            "before": 0,
            "after": 0,
            "offset_errors": 0,
            "decode_errors": 0,
            "reserved_errors": 0,
            "fallback_rows": 0,
            "verified_errors": 0,
        }
        for k in FAMILIES
    }
    iterator = iter(cases(controls, seed, count))
    examples = {}
    for j in range(0, count, 512):
        batch = list(islice(iterator, 512))
        texts = [t for _, t in batch]
        gold = engine.encode_batch(texts, literal=True)
        old = prior.encode_batch_fast(texts, add_special_tokens=False)
        trial = candidate.encode_batch(texts, add_special_tokens=False)
        rows = [r.ids for r in trial]
        checked, indices = guard.verify_batch(texts, rows)
        rejected = set(indices)
        decoded = candidate.decode_batch(rows, skip_special_tokens=False)
        for i, (family, text) in enumerate(batch):
            digest.update(text.encode() + b"\0")
            r = results[family]
            ids = rows[i]
            different = gold[i].ids != ids
            spans = gold[i].offsets
            r["samples"] += 1
            r["before"] += gold[i].ids != old[i].ids
            r["after"] += different
            r["offset_errors"] += trial[i].offsets != spans
            r["decode_errors"] += decoded[i] != normalize(text)
            r["reserved_errors"] += any(x < 128 for x in ids)
            r["fallback_rows"] += i in rejected
            r["verified_errors"] += checked[i].ids != gold[i].ids or checked[i].offsets != spans
            if different and family not in examples:
                examples[family] = {"input": text, "trained": gold[i].ids, "compiled": ids}
            if (i in rejected) != different or any(
                r[k] for k in ("verified_errors", "decode_errors", "reserved_errors")
            ):
                raise ValueError(f"{name} failed {family} at input {j + i}")
    print(name, sum(r["after"] for r in results.values()), "stock mismatches of", count, flush=True)
    return {"sha256": digest.hexdigest(), "groups": results, "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--program", type=Path, default=DEFAULT_PROGRAM)
    parser.add_argument("--seed", type=int, default=742909)
    parser.add_argument("--count", type=int, default=200000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "out/native-json/stress.json")
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1:
        parser.error("Provide a positive number of workers and examples")
    names = sorted(p.parent.name for p in MODELS.glob("*/stage1.json")) if args.all else [DEFAULT]
    report = {"count": args.count, "seed": args.seed, "models": {}}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            n: pool.submit(measure, n, args.exports, args.seed, args.count, args.program) for n in names
        }
        for n, job in jobs.items():
            report["models"][n] = job.result()
            write(args.output, report)
    if len({r["sha256"] for r in report["models"].values()}) != 1:
        raise ValueError("Stress inputs changed between checkpoints")


if __name__ == "__main__":
    main()

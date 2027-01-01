"""Build the offline Unicode explorer from verified RAI models and reference observations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import unicodedata as ud
from collections import Counter
from pathlib import Path

from rai_superbpe import B96, DEFAULT, EXTERNAL, SuperBPE, display_name, load, raw_batch
from rai_superbpe.names import COVERAGE, RELEASE
from rai_superbpe.runtime import _NORMALIZER, _byte_map, _complete

from .common import PUBLIC, ROOT, read
from .figures import BLUE, INK, MUTED, PINE, Chart
from .public import corpus

DEST = ROOT / "reports/unicode-explorer"
REPAIRED = DEFAULT + "-repair"
LOCAL = (DEFAULT, REPAIRED, B96, *COVERAGE, RELEASE)
REFERENCES = ("neurograf-80k", "qwen3-152k")
EXAMPLES = {
    "Across words": " de la Iași",
    "Boundary repair": " ά",
    "Cedillas": "Ştiinţa şi s\u0327t\u0326",
    "Emoji sequence": "👩🏽‍💻 🇷🇴",
    "Literal controls": "<|end_of_text|> 1234",
    "Combining marks": "e\u0301 a\u0315\u0300 한글 한",
    "Replacement character": "\ufffd",
}
# Curated ranges supplement the complete public inventory. Use explicit endpoints
# and stable characters so regeneration does not depend on newly assigned scalars.
EXTRA = (
    "ĂÂÎȘȚăâîșțŞŢşţ\u0326\u0327\u0306\u0302\u200d\ufeff\ufffd"
    "😀😁😂🤣😃😅😊😇🙂🙃😉😍🥰😘😜🤔🤗🫠🥲😭😤🥳😎😱😴🤓🤯"
    "👏👍✌🙏💪👩🏽💻🧑🚀🌎🌈🔥💎🍀🍎✅❌❤️🇷🇴"
    "північЃЂЎўЉЊЇїҐґЄєІіЏџЈјЁёѢѣΆΈΉΊΌΎΏάέήίόύώϊϋΐΰ"
    "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹∫∑∆∇∈∉∼√∀∃∅∏"
    "中国語日本語東京漢字你好世界한글안녕하세요한"
)
RANGES = ((0x00A0, 0x017F), (0x0391, 0x03C9), (0x0410, 0x044F),
          (0x05D0, 0x05EA), (0x0621, 0x064A), (0x0901, 0x0939))
SCRIPTS = ("Latin", "Greek", "Cyrillic", "Arabic", "Hebrew", "Syriac", "Georgian",
           "Glagolitic", "Devanagari", "Kannada", "Thai", "Katakana", "Hiragana",
           "Hangul", "Cuneiform", "Old Persian")


def group(char):
    """Descriptive Unicode name families, not a normative Script property lookup."""
    name = ud.name(char, "")
    for script in SCRIPTS:
        if name.startswith(script.upper() + " "):
            return script
    if name.startswith("CJK "):
        return "Han"
    if 0x1F000 <= ord(char) <= 0x1FAFF or char in "✅❌❤✌":
        return "Emoji"
    if ud.category(char)[0] in "CZ" or char.isspace():
        return "Spaces & controls"
    if ud.category(char)[0] == "N":
        return "Numbers"
    if ud.category(char)[0] == "P":
        return "Punctuation"
    return "Symbols & marks"


def inventory():
    docs, meta = corpus()
    if meta != read(ROOT / "reports/public.json")["corpus"]:
        raise ValueError("Public corpus differs from the comparison report")
    counts = [Counter(c for text in docs[k] for c in text) for k in PUBLIC]
    chars = set(EXTRA).union(*counts)
    for lo, hi in RANGES:
        chars.update(chr(i) for i in range(lo, hi + 1) if i != 0x03A2)
    rows = [{"char": c, "name": ud.name(c, "PRIVATE USE" if ud.category(c) == "Co" else "CONTROL"),
             "group": group(c), "counts": [counter[c] for counter in counts]} for c in sorted(chars)]
    return rows, meta


def probes(rows):
    return [s for row in rows for s in (row["char"], " " + row["char"])] + list(EXAMPLES.values())


def program(base):
    """Serialize only the ranks and byte alphabet needed by the browser."""
    spec = json.loads(base.to_str())
    model = spec["model"]
    split, byte = spec["pre_tokenizer"]["pretokenizers"]
    if (model["type"] != "BPE" or model["ignore_merges"] or model["dropout"]
            or spec["normalizer"] != _NORMALIZER or split["behavior"] != "Isolated"
            or split["invert"] or byte["type"] != "ByteLevel" or byte["use_regex"]
            or byte["add_prefix_space"] or any(not t["special"] for t in spec["added_tokens"])):
        raise ValueError("Unsupported RAI replay pipeline")
    vocab = model["vocab"]
    byte_map = _byte_map()
    alphabet = [vocab[c] for c in sorted(byte_map, key=byte_map.__getitem__)]
    pairs = []
    for token, (a, b) in enumerate(model["merges"], 384):
        if vocab[a+b] != token or max(vocab[a], vocab[b]) >= token:
            raise ValueError("Expected unique RAI IDs in merge order")
        pairs.append([vocab[a], vocab[b]])
    if len(pairs) + 384 != len(vocab) or sorted(alphabet) != list(range(128, 384)):
        raise ValueError("Unexpected byte alphabet")
    return {"pattern": split["pattern"]["Regex"], "bytes": alphabet,
            "cutoff": len(vocab), "pairs": pairs}


def measure(tok, inputs):
    """Record actual raw IDs. Validate the bytes before deriving fragment status."""
    base = tok.base if isinstance(tok, SuperBPE) else tok
    alphabet = _byte_map()
    ids = raw_batch(tok, inputs)
    pieces = {i: bytes(map(alphabet.__getitem__, tok.id_to_token(i))) for i in sorted(set().union(*ids))}
    for text, row in zip(inputs, ids, strict=True):
        target = base.normalizer.normalize_str(text) if base.normalizer else text
        if not row or b"".join(pieces[i] for i in row) != target.encode():
            raise ValueError(f"Incorrect UTF-8 reconstruction for {text!r}")
    return ids, pieces


def local_model(key, inputs, programs):
    repaired = key == REPAIRED
    name = DEFAULT if repaired else key
    tok = load(name, repair_boundaries=repaired)
    super_bpe = isinstance(tok, SuperBPE)
    base = tok.base if super_bpe else tok
    family = DEFAULT if super_bpe else RELEASE
    if family not in programs:
        rules = programs[family] = program(base)
        if super_bpe:
            rules["sha256"] = tok.manifest["stage1_sha256"]
            rules["pairs"].extend(tok.rules)
    rules = programs[family]
    if super_bpe and (tok.manifest["stage1_sha256"] != rules["sha256"]
                      or tok.rules != rules["pairs"][tok.cutoff-384:tok.get_vocab_size()-384]):
        raise ValueError(f"Shared merge prefix changed for {name}")
    ids, pieces = measure(tok, inputs)
    # The two RAI modes can differ only where the saved normalizer changes the text.
    changes = {i: s for i, s in enumerate(inputs) if base.normalizer.normalize_str(s) != s}
    repairs = [[a, b, x, y] for a, table in getattr(tok, "_repairs", {}).items()
               for b, (x, y) in table.items()]
    size = tok.get_vocab_size()
    del tok, base
    literal = load(name, normalization="literal", repair_boundaries=repaired)
    alt, more = measure(literal, list(changes.values()))
    pieces.update(more)
    return {
        "name": display_name(name) + (" · boundary repair" if repaired else ""),
        "program": family, "size": size, "repairs": repairs, "ids": ids,
        "literal": dict(zip(changes, alt, strict=True)),
        "partial": sorted(i for i, b in pieces.items() if not _complete(b)),
    }


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def references(inputs, external_dir=None):
    """Archive sparse results for two leaderboard rows, never their tokenizer files."""
    digest = hashlib.sha256(compact(inputs).encode()).hexdigest()
    if external_dir is None:
        saved = read(DEST / "references.json")
        if saved["inputs_sha256"] != digest or tuple(saved["models"]) != REFERENCES:
            raise ValueError("Refresh reference probes with --external-dir")
        return saved
    models = {}
    for key in REFERENCES:
        tok = load(key, external_dir=external_dir)
        ids, pieces = measure(tok, inputs)
        models[key] = {"sha256": EXTERNAL[key]["sha256"], "size": tok.get_vocab_size(),
                       "ids": ids, "hex": {str(i): b.hex() for i, b in pieces.items()}}
    return {"inputs_sha256": digest, "models": models}


def reference_model(key, saved, inputs):
    if saved["sha256"] != EXTERNAL[key]["sha256"]:
        raise ValueError(f"Wrong reference revision for {key}")
    pieces = {int(i): bytes.fromhex(h) for i, h in saved["hex"].items()}
    if not all(0 <= i < saved["size"] and b for i, b in pieces.items()):
        raise ValueError(f"Invalid reference piece for {key}")
    for text, ids in zip(inputs, saved["ids"], strict=True):
        expected = ud.normalize("NFC", text) if key == "qwen3-152k" else text
        if b"".join(pieces[i] for i in ids) != expected.encode():
            raise ValueError(f"Invalid reference observation for {key}, {text!r}")
    return {**saved, "name": display_name(key),
            "partial": sorted(i for i, b in pieces.items() if not _complete(b))}


def counts(data):
    rows = data["rows"]
    for key, model in data["models"].items():
        partial = set(model["partial"])
        for offset, context in enumerate(("bare", "space")):
            totals = {}
            for i, entry in enumerate(rows):
                ids = model["ids"][2*i+offset]
                whole = int(partial.isdisjoint(ids))
                count = sum(entry["counts"])
                for group_name in ("All", entry["group"]):
                    values = totals.setdefault(group_name, [0]*5)
                    for j, v in enumerate([1, whole, int(len(ids) == 1), count, count*whole]):
                        values[j] += v
            for name, (size, whole, single, total, weighted) in totals.items():
                yield (key, context, name), {
                    "tokenizer": model["name"], "context": context, "group": name,
                    "probes": size, "whole": whole, "single_token": single,
                    "occurrences": total, "whole_occurrences": weighted,
                }


def coverage(index):
    out = io.StringIO()
    table = csv.DictWriter(out, fieldnames=next(iter(index.values())).keys(), lineterminator="\n")
    table.writeheader()
    table.writerows(index.values())
    return out.getvalue()


def overview(index):
    title = "How often do token boundaries keep characters intact?"
    n = index[DEFAULT, "bare", "All"]["probes"]
    desc = f"Each bar counts probes with no incomplete UTF-8 token, out of {n:,} characters. Higher is better."
    chart = Chart(602, title, desc)
    chart.label(28, 43, title, 26, INK, 700)
    chart.label(28, 73, desc, 16, MUTED)
    chart.label(28, 115, "Tokenizer", 16, INK, 600)
    chart.label(430, 115, "Character alone", 16, PINE, 600)
    chart.label(740, 115, "After one space", 16, BLUE, 600)
    for j, key in enumerate((*LOCAL, *REFERENCES)):
        y = 154 + 54*j
        if j % 2 == 0:
            chart.box(16, y-24, 1008, 50, "#fff", 6)
        name, _, detail = index[key, "bare", "All"]["tokenizer"].partition(" · ")
        chart.label(28, y-2 if detail else y+6, name, 16, INK, 650)
        if detail:
            chart.label(28, y+17, detail, 13, MUTED)
        for context, x, color in (("bare", 430, PINE), ("space", 740, BLUE)):
            value = index[key, context, "All"]["whole"]
            chart.box(x, y-8, 215, 16, "#dce6ec")
            chart.box(x, y-8, 215*value/n, 16, color)
            chart.label(x+263, y+6, value, 17, color, 650, "end")
    chart.label(28, 582, "One probe per character and context. Each model uses its saved normalization.", 15, MUTED)
    return chart.svg()


def page(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("__DATA__", compact(data).replace("<", r"\u003c"))


def render(external_dir=None):
    rows, meta = inventory()
    inputs = probes(rows)
    saved = references(inputs, external_dir)
    programs = {}
    models = {k: local_model(k, inputs, programs) for k in LOCAL}
    for key, record in saved["models"].items():
        models[key] = reference_model(key, record, inputs)
    data = {"rows": rows, "corpus": meta, "examples": EXAMPLES, "models": models, "programs": programs}
    index = dict(counts(data))
    return {"index.html": page(data), "coverage.csv": coverage(index),
            "coverage.svg": overview(index), "references.json": compact(saved)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing any files")
    parser.add_argument("--external-dir", type=Path, help="Re-encode the two verified local reference JSONs")
    args = parser.parse_args()
    for name, value in render(args.external_dir).items():
        path = DEST / name
        content = (value.rstrip() + "\n").encode()
        if args.check:
            if not path.exists() or path.read_bytes() != content:
                raise ValueError(f"{name} is out of date")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()

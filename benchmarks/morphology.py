"""Score Romanian surface boundaries and vocabulary coverage on CPU."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import struct
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from io import StringIO
from itertools import accumulate, pairwise
from pathlib import Path

from tokenizers import Tokenizer, decoders

from rai_superbpe import B96, DEFAULT, EXTERNAL, MODELS, SuperBPE, normalize, raw_batch
from rai_superbpe.names import RELEASE
from rai_superbpe.runtime import _byte_map

from .common import ROOT, read, sha
from .compare_common import decode, get_tokenizer, name, unknown_ids
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel import ALL, LOCAL, PARENT
from .parallel_inputs import REFS, verified
from .public import CONTROLS, PATCH
from .syntax import SHA256, UD

DATA = ROOT / "data/morphology/forms.tsv"
DEST = ROOT / "reports/morphology"
TEST = "ro_rrt-ud-test.conllu"
CONTEXTS = {"isolated": "", "space": " "}
ROLES = {
    "stem": ("stem",),
    "singular": ("stem+sg",),
    "plural": ("stem+pl",),
    "article": ("stem+def", "stem+pl+def"),
    "verb": ("stem+verb",),
    "derivation": ("prefix+stem", "stem+suffix", "prefix+stem+pl+def"),
    "clitic": ("host+clitic", "clitic+host"),
    "compound": ("base+base", "base+link+base", "base+base+def", "base+base+pl"),
}
LABELS = (
    "Bare stems",
    "Singular",
    "Plural",
    "Definite article",
    "Conjugation",
    "Derivation",
    "Hyphenated clitics",
    "Compounds",
)
FIELDS = ("id", "category", "word", "segments", "roles")
REVIEW = ("sha256", "id", "word", "reviewer", "segments", "note")
BYTE = _byte_map()
SURFACE = {v: k for k, v in BYTE.items()}


@dataclass(frozen=True)
class Form:
    key: str
    category: str
    word: str
    segments: tuple[str, ...]

    @property
    def targets(self):
        return set(accumulate(len(p.encode()) for p in self.segments[:-1]))


def split(word, annotation):
    parts = tuple(annotation.split("|"))
    if "".join(parts) != word or any(not part.strip("-").isalpha() for part in parts):
        raise ValueError(f"Bad segmentation of {word!r}")
    return parts


def forms(path=DATA):
    """No implicit normalization or offset correction on the reference side."""
    rows = []
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src, delimiter="\t")
        if tuple(next(reader)) != FIELDS:
            raise ValueError("Unexpected morphology columns")
        for i, (key, category, word, annotation, roles) in enumerate(reader, 1):
            parts = split(word, annotation)
            if (
                key != f"ro{i:03}"
                or normalize(word) != word
                or roles not in ROLES.get(category, ())
                or len(parts) != len(roles.split("+"))
                or not re.fullmatch(r"[a-zăâîșț]+(?:-[a-zăâîșț]+)?", word)
                or ("-" in word) != (category == "clitic")
                or (category == "clitic" and "-" not in parts[roles.split("+").index("clitic")])
            ):
                raise ValueError(f"Bad morphology row {key}")
            rows.append(Form(key, category, word, parts))
    if len({r.word for r in rows}) != len(rows) or Counter(r.category for r in rows) != dict.fromkeys(ROLES, 32):
        raise ValueError("Expected 32 distinct forms per category, with no repeats")
    return rows


def ud_forms(pilot):
    """Separate, disjoint syntactic-word check. Preserve UD's side of each hyphen."""
    data = gzip.decompress((UD / (TEST + ".gz")).read_bytes())
    if hashlib.sha256(data).hexdigest() != SHA256[TEST]:
        raise ValueError("UD test checksum mismatch")
    excluded = {r.word.casefold() for r in pilot}
    found = {}
    for sentence in data.decode().split("\n\n"):
        words = [line.split("\t") for line in sentence.splitlines() if line.partition("\t")[0].isdigit()]
        for left, right in pairwise(words):
            if "SpaceAfter=No" not in left[9].split("|"):
                continue
            tags = {left[3], right[3]}
            if "PRON" not in tags or not tags.intersection({"AUX", "VERB"}):
                continue
            pronoun = left if left[3] == "PRON" else right
            if "Strength=Weak" not in pronoun[5].split("|"):
                continue
            parts = normalize(left[1]), normalize(right[1])
            word = "".join(parts)
            if (
                word.casefold() in excluded
                or not re.fullmatch(r"[^\W\d_]+-[^\W\d_]+", word)
                or not (left[1].endswith("-") or right[1].startswith("-"))
            ):
                continue
            if found.setdefault(word, parts) != parts:
                raise ValueError(f"Conflicting UD analyses of {word}")
    return [Form(f"ud{i:03}", "ud", word, parts) for i, (word, parts) in enumerate(sorted(found.items()), 1)]


def review(path, rows, *, check):
    """Blind surface-only review. A completed file never replaces annotations."""
    if not check:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(REVIEW)
            digest = sha(DATA)
            writer.writerows((digest, r.key, r.word, "", "", "") for r in rows)
        return
    pending = {r.key: r for r in rows}
    reviewers, differences = set(), []
    digest = sha(DATA)
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src, delimiter="\t")
        if tuple(next(reader)) != REVIEW:
            raise ValueError("Unexpected review columns")
        for saved, key, word, reviewer, annotation, note in reader:
            r = pending.pop(key, None)
            if saved != digest or not r or r.word != word or not reviewer.strip():
                raise ValueError(f"Stale, duplicate or incomplete review at {key}")
            reviewers.add(reviewer.strip())
            if annotation != "EXCLUDE" and split(word, annotation) == r.segments:
                continue
            if annotation == "EXCLUDE" and not note.strip():
                raise ValueError(f"Explain exclusion at {key}")
            differences.append(key)
    if pending or len(reviewers) != 1:
        raise ValueError("Expected one reviewer and one decision per form")
    print(f"{len(differences)} disagreements for adjudication", *differences)


class Pieces:
    """Map the pinned token alphabets to bytes without decoding partial UTF-8."""

    def __init__(self, tok):
        self.tok = tok
        self.special = unknown_ids(tok)
        self.tiktoken = not isinstance(tok, (SuperBPE, Tokenizer))
        if self.tiktoken:
            return
        base = getattr(tok, "base", tok)
        self.special.update(i for i, t in base.get_added_tokens_decoder().items() if t.special)
        decoder = base.decoder
        self.bytelevel = isinstance(decoder, decoders.ByteLevel)
        if not self.bytelevel:
            if decoder is None:
                raise ValueError("Missing decoder")
            spec = json.loads(decoder.__getstate__())
            if not (spec.get("replacement") == "▁" or spec.get("decoders", [{}])[0].get("pattern") == {"String": "▁"}):
                raise ValueError(f"Unsupported decoder {decoder}")

    def piece(self, idx):
        if idx in self.special:
            raise ValueError("Unknown or special ID in content")
        if self.tiktoken:
            return self.tok.decode_single_token_bytes(idx)
        s = self.tok.id_to_token(idx)
        if self.bytelevel:
            return bytes(map(BYTE.__getitem__, s))
        if re.fullmatch("<0x[0-9A-Fa-f]{2}>", s):
            return bytes.fromhex(s[3:5])
        return s.replace("▁", " ").encode()

    def contains(self, text):
        """Existence in the vocabulary, independently of greedy encoding."""
        b = text.encode()
        if self.tiktoken:
            try:
                return self.piece(self.tok.encode_single_token(b)) == b
            except KeyError:
                return False
        if self.bytelevel:
            surfaces = ["".join(map(SURFACE.__getitem__, b))]
        else:
            surfaces = [text.replace(" ", "▁")]
            if len(b) == 1:
                surfaces.append(f"<0x{b[0]:02X}>")
        for s in surfaces:
            idx = self.tok.token_to_id(s)
            if idx is not None and idx not in self.special and self.piece(idx) == b:
                return True
        return False


def align(word, pieces):
    """Return actual space-marker width and *all* word-internal byte cuts."""
    payload = b"".join(pieces)
    n = len(payload) - len(word.encode())
    if not pieces or not all(pieces) or n not in (0, 1, 2) or payload != b" " * n + word.encode():
        raise ValueError(f"Cannot align token bytes to {word!r}")
    return n, [i - n for i in accumulate(map(len, pieces[:-1])) if i > n]


def inventory(rows):
    # EuroLLM can emit a dummy space as well as a real one.
    parts = {s for r in rows for s in r.segments}
    return sorted(parts | {" ", "  "} | {" " * n + r.segments[0] for r in rows for n in (1, 2)})


def covered(parts, n, vocab):
    """Allow marker-only tokens before an intact first segment."""
    if any(s not in vocab for s in parts[1:]):
        return False
    return any(" " * j + parts[0] in vocab and (n == j or " " * (n - j) in vocab or " " in vocab) for j in range(n + 1))


def measure(tok, rows):
    codec = Pieces(tok)
    result = {"vocab": [i for i, p in enumerate(inventory(rows)) if codec.contains(p)]}
    digest = hashlib.sha256()
    for context, space in CONTEXTS.items():
        texts = [space + r.word for r in rows]
        batches = [tok.encode_ordinary(t) for t in texts] if codec.tiktoken else raw_batch(tok, texts)
        cuts, prefixes, dropped = [], set(), []
        for i, (row, ids) in enumerate(zip(rows, batches, strict=True)):
            back = decode(tok, ids)
            if back != texts[i]:
                if not space or back != row.word:
                    raise ValueError(f"Lossy decoding at {row.key}")
                dropped.append(i)
            n, offsets = align(row.word, [codec.piece(k) for k in ids])
            prefixes.add(n)
            cuts.append(offsets)
            digest.update(struct.pack(f"<{1 + len(ids)}I", len(ids), *ids))
        if len(prefixes) != 1:
            raise ValueError("Inconsistent leading space handling")
        result[context] = {"prefix": prefixes.pop(), "dropped_space": dropped, "cuts": cuts}
    return {**result, "ids_sha256": digest.hexdigest()}


def observations(rows, model):
    pieces = inventory(rows)
    vocab = {pieces[i] for i in model["vocab"]}
    for context in CONTEXTS:
        item = model[context]
        dropped = set(item["dropped_space"])
        for i, (row, predicted) in enumerate(zip(rows, item["cuts"], strict=True)):
            pred, targets = set(predicted), row.targets
            valid = covered(row.segments, item["prefix"], vocab)
            if pred == targets and not valid:
                raise ValueError(f"An exact segmentation is missing from the vocabulary at {row.key}")
            # One split inside a multibyte letter is one false cut, even though
            # two adjacent IDs can both be incomplete when decoded in isolation.
            raw = row.word.encode()
            partial = sum(raw[j] & 0xC0 == 0x80 for j in predicted)
            hyphen = raw.find(b"-")
            joined = hyphen >= 0 and bool(pred.intersection({hyphen, hyphen + 1}))
            yield (
                row.category,
                context,
                Counter(
                    forms=1,
                    representable=int(valid),
                    exact=int(targets == pred),
                    tp=len(targets & pred),
                    fp=len(pred - targets),
                    fn=len(targets - pred),
                    partial_cuts=partial,
                    dropped_space=int(i in dropped),
                    joins=int(joined),
                ),
            )


def micro(tally):
    tp, fp, fn = tally["tp"], tally["fp"], tally["fn"]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "coverage": tally["representable"] / tally["forms"] if tally["forms"] else None,
        "forms": tally["forms"],
        "representable": tally["representable"],
    }


def score(tokenizer):
    """Full micro scores for the synthetic panel, pooling both contexts."""
    rows = forms()
    total = Counter()
    for _, _, counts in observations(rows, measure(tokenizer, rows)):
        total.update(counts)
    return micro(total)


def aggregate(rows, model):
    tallies = {
        (group, ctx, view): Counter()
        for group in ("all", *ROLES, "ud")
        for ctx in ("pooled", *CONTEXTS)
        for view in ("full", "representable")
    }
    for category, context, counts in observations(rows, model):
        for group in [category] if category == "ud" else ["all", category]:
            for ctx in ("pooled", context):
                tallies[group, ctx, "full"].update(counts)
                if counts["representable"]:
                    tallies[group, ctx, "representable"].update(counts)
    return {
        key: dict(
            **micro(t),
            exact=t["exact"],
            partial_cuts=t["partial_cuts"],
            dropped_space=t["dropped_space"],
            joins=t["joins"],
        )
        for key, t in tallies.items()
    }


def metadata(rows):
    return {
        "schema": 1,
        "review": "synthetic, awaiting independent review",
        "forms_sha256": sha(DATA),
        "ud_test_sha256": SHA256[TEST],
        "rows": [r.key for r in rows],
        "targets_sha256": hashlib.sha256("\n".join("|".join(r.segments) for r in rows).encode()).hexdigest(),
        "versions": {"tokenizers": version("tokenizers"), "tiktoken": "0.14.0"},
        "locks": {
            p.name if p.parent != CONTROLS else "controls": sha(p)
            for p in (
                MODELS.parent / "checksums.json",
                CONTROLS / "checksums.json",
                MODELS.parent / "external.json",
                ROOT / "data/parallel.json",
            )
        },
    }


def refresh(rows, args):
    data = metadata(rows)
    if version("tiktoken") != data["versions"]["tiktoken"]:
        raise ValueError("Install the pinned parallel extra")
    data["models"] = {}
    for i, key in enumerate(ALL, 1):
        print(f"{i}/{len(ALL)} {name(key)}", flush=True)
        if args.download and key in EXTERNAL:
            verified(args.external_dir / key / "tokenizer.json", EXTERNAL[key], True)
        if args.download and key in REFS:
            from .parallel_inputs import reference

            tok = reference(key, args.inputs, download=True)
        else:
            tok = get_tokenizer(key, args.external_dir, args.inputs)
        data["models"][key] = measure(tok, rows)
        del tok
    return data


def _indices(values, limit, start=0):
    return (
        isinstance(values, list)
        and all(type(v) is int and start <= v < limit for v in values)
        and values == sorted(set(values))
    )


def validate(data, rows):
    models = data["models"]
    if {k: v for k, v in data.items() if k != "models"} != metadata(rows) or list(models) != list(ALL):
        raise ValueError("Stale inputs or changed morphology roster")
    vocab_size = len(inventory(rows))
    for key, m in models.items():
        if (
            set(m) != {"vocab", "ids_sha256", *CONTEXTS}
            or not _indices(m["vocab"], vocab_size)
            or not re.fullmatch("[a-f0-9]{64}", m["ids_sha256"])
        ):
            raise ValueError(f"Bad vocabulary or ID evidence for {key}")
        for context in CONTEXTS:
            item = m[context]
            if (
                set(item) != {"prefix", "dropped_space", "cuts"}
                or type(item["prefix"]) is not int
                or item["prefix"] not in (0, 1, 2)
                or not _indices(item["dropped_space"], len(rows) if context == "space" else 0)
                or len(item["cuts"]) != len(rows)
                or any(not _indices(cuts, len(r.word.encode()), 1) for cuts, r in zip(item["cuts"], rows, strict=True))
            ):
                raise ValueError(f"Bad {context} alignment evidence for {key}")
        extra = m["space"]["prefix"] - m["isolated"]["prefix"]
        if (
            m["isolated"]["prefix"] > 1
            or extra not in (0, 1)
            or len(m["space"]["dropped_space"]) != (1 - extra) * len(rows)
        ):
            raise ValueError(f"Inconsistent space markers for {key}")


def evidence(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


RAI = (DEFAULT, B96, PARENT, RELEASE)


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def csv_table(results):
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    fields = results[DEFAULT]["all", "pooled", "full"].keys()
    writer.writerow(["id", "tokenizer", "panel", "context", "view", *fields])
    for key, stats in results.items():
        for group, row in stats.items():
            writer.writerow([key, name(key), *group, *(row[field] for field in fields)])
    return buf.getvalue()


def rank(results, keys):
    return sorted(keys, key=lambda k: (-results[k]["all", "pooled", "full"]["f1"], name(k)))


def comparison(results):
    others = rank(results, set(ALL) - set(LOCAL) - {PATCH})
    keys = [*RAI, *others[:6]]
    chart = Chart(
        740,
        "Romanian morphology · boundary F1 and vocabulary coverage",
        "Four RAI profiles and the six highest full F1 scores among unmodified external tokenizers.",
    )
    chart.label(28, 40, "Boundary alignment and vocabulary coverage", 25, INK, 700)
    chart.label(
        28,
        70,
        "Synthetic pilot awaiting review   /   256 forms × 2 contexts   /   common scales from 0 to 100%",
        16,
        MUTED,
    )
    for x, title, color in [
        (28, "RAI profiles", INK),
        (390, "Full F1", PINE),
        (608, "Covered F1", BLUE),
        (824, "Coverage", GOLD),
    ]:
        chart.label(x, 108, title, 16, color, 650)
    for i, key in enumerate(keys):
        y = 142 + i * 51
        if i >= len(RAI):
            y += 37
        if i == len(RAI):
            chart.label(28, y - 34, "External tokenizers   /   six highest full F1 scores", 16, INK, 650)
        title, _, detail = name(key).partition(" · ")
        chart.box(18, y - 23, 1004, 47, "#ffffff")
        chart.label(28, y - 2 if detail else y + 5, title, 16, INK, 600)
        if detail:
            chart.label(28, y + 16, detail, 14, MUTED)
        full = results[key]["all", "pooled", "full"]
        subset = results[key]["all", "pooled", "representable"]
        for x, v, color in [(390, full["f1"], PINE), (608, subset["f1"], BLUE), (824, full["coverage"], GOLD)]:
            chart.box(x, y - 6, 125, 12, "#e5ecf1")
            chart.box(x, y - 6, (v or 0) * 125, 12, color)
            chart.label(x + 182, y + 6, pct(v), 17, color, 650, "end")
    chart.label(
        28, 710, "Covered F1 uses each tokenizer’s own subset. Only full F1 uses every form for every model.", 16, MUTED
    )
    return chart.svg()


def categories(results):
    chart = Chart(
        734,
        "Romanian morphology · effect of a leading space",
        "Full boundary F1 by category and context. Bare stems have no target cuts and use exact match.",
    )
    chart.label(28, 40, "How does one leading space change the cuts?", 25, INK, 700)
    chart.label(
        28,
        70,
        "Full boundary F1 (%)   /   32 synthetic forms per row awaiting review   /   darker cells indicate higher values",
        16,
        MUTED,
    )
    for i, key in enumerate([DEFAULT, RELEASE]):
        x = 440 + 390 * i
        title, _, detail = name(key).partition(" · ")
        chart.label(x, 112, title, 17, INK, 700, "middle")
        chart.label(x, 134, detail or "70% Romanian · standard", 14, MUTED, 500, "middle")
        for j, label in enumerate(["Isolated", "Space", "Pooled"]):
            chart.label(x + (j - 1) * 121, 164, label, 15, MUTED, 600, "middle")
    for pos, (group, title) in enumerate([*zip(ROLES, LABELS, strict=True), ("ud", "UD clitics")]):
        y = 198 + pos * 48 + (44 if group == "ud" else 0)
        if group == "ud":
            chart.label(28, y - 37, "Separate UD Romanian-RRT test sample   /   47 clitic types", 16, INK, 600)
        chart.label(28, y + 6, title + (" *" if group == "stem" else ""), 17, INK, 600)
        for i, key in enumerate([DEFAULT, RELEASE]):
            for j, ctx in enumerate([*CONTEXTS, "pooled"]):
                x = 440 + 390 * i + (j - 1) * 121
                s = results[key][group, ctx, "full"]
                v = s["exact"] / s["forms"] if group == "stem" else s["f1"]
                rgb = tuple(round(245 + (c - 245) * v) for c in (5, 83, 80))
                chart.box(x - 58, y - 21, 116, 42, "#{:02x}{:02x}{:02x}".format(*rgb))
                chart.label(x, y + 6, pct(v), 18, "#fff" if v >= 0.6 else "#112731", 650, "middle")
    chart.label(
        28,
        696,
        "* Bare stems use exact match (% left intact). The UD sample measures syntactic-word boundaries only.",
        16,
        MUTED,
    )
    return chart.svg()


def leave_one_out(rows, model):
    """Drop both contexts of each synthetic form, keeping the UD panel separate."""
    counts = {}
    for i, row in enumerate(rows):
        if row.category == "ud":
            continue
        cuts = [set(model[c]["cuts"][i]) for c in CONTEXTS]
        hits = sum(len(pred & row.targets) for pred in cuts)
        total = sum(len(pred) + len(row.targets) for pred in cuts)
        counts[row.key] = (2 * hits, total)
    numerator = sum(n for n, _ in counts.values())
    denominator = sum(d for _, d in counts.values())
    return {key: (numerator - n) / (denominator - d) for key, (n, d) in counts.items()}


def sensitivity_table(scores):
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "tokenizer", "min_f1", "min_omitted", "max_f1", "max_omitted", "without_ro236_f1",
                     "min_gap_vs_rai_bpe", "max_gap_vs_rai_bpe"])
    for key, values in scores.items():
        low, high = min(values, key=values.get), max(values, key=values.get)
        gaps = [v - scores[RELEASE][k] for k, v in values.items()]
        writer.writerow([key, name(key), values[low], low, values[high], high, values["ro236"], min(gaps), max(gaps)])
    return buf.getvalue()


def markdown(results, digest, scores):
    def metrics(row):
        return " | ".join(pct(row[k]) for k in ("precision", "recall", "f1"))

    def panel(keys):
        out = [
            "| Tokenizer | P | R | Full F1 | Isolated F1 | Space F1 | Coverage | Covered P | Covered R | Covered F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key in keys:
            s = results[key]
            full = s["all", "pooled", "full"]
            iso, space = (s["all", c, "full"]["f1"] for c in CONTEXTS)
            covered = s["all", "pooled", "representable"]
            out.append(
                f"| {name(key)} | {metrics(full)} | {pct(iso)} | {pct(space)} | "
                f"{pct(full['coverage'])} | {metrics(covered)} |"
            )
        return "\n".join(out)

    models = [DEFAULT, RELEASE]
    a, b = [results[k]["all", "pooled", "full"] for k in models]
    gaps = [100 * (v - scores[RELEASE][k]) for k, v in scores[DEFAULT].items()]
    lines = [
        "# Romanian surface boundaries",
        "",
        (
            "**Synthetic pilot awaiting independent review.** 256 distinct forms × two contexts, with 484 target cuts. "
            "The UD clitic sample is separate. All scores below are percentages."
        ),
        "",
        (
            "[Method and review workflow](../../docs/morphology.md) · [Annotations](../../data/morphology/forms.tsv) · "
            "[All counts and scores](metrics.csv) · [Per-form evidence](evidence.json)"
        ),
        "",
        "## RAI comparison",
        "",
        (
            f"{name(DEFAULT)} recovered {a['tp']} target cuts and made {a['fp']} extra cuts. "
            f"{name(RELEASE)} recovered {b['tp']} and made {b['fp']} extra cuts. "
            f"Their full F1 scores differ by {100 * (a['f1'] - b['f1']):+.2f} percentage points. "
            "Their order reverses when each is scored only on forms its own vocabulary covers."
        ),
        "",
        panel(RAI),
        "",
        (
            "Each full score pools the cut counts. Coverage is the share of inputs whose target pieces all exist as individual "
            "tokens in context. Covered P, R and F1 use those inputs alone. These subsets vary across models."
        ),
        "",
        "![Full F1, covered F1 and vocabulary coverage](comparison.svg)",
        "",
        "### How much can one form change the comparison?",
        "",
        (
            "We omitted each synthetic form in turn, removing both contexts together. "
            f"The gap between {name(DEFAULT)} and {name(RELEASE)} ranged from "
            f"{min(gaps):+.2f} to {max(gaps):+.2f} percentage points. "
            "This range describes sensitivity to individual items. Related forms may move together. "
            "The [annotation review](../../data/morphology/REVIEW.md) flagged the rare spelling "
            "`portvoce` (`ro236`). [Results for all 68 tokenizers](sensitivity.csv) use fractions."
        ),
        "",
        "| Tokenizer | Full F1 | F1 without `portvoce` | Lowest F1 | Highest F1 |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {name(k)} | {100 * results[k]['all', 'pooled', 'full']['f1']:.2f} | "
            f"{100 * scores[k]['ro236']:.2f} | {100 * min(scores[k].values()):.2f} | "
            f"{100 * max(scores[k].values()):.2f} |"
            for k in RAI
        ],
        "",
        "## Where the cuts land",
        "",
        "![Full F1 by context and category, plus intact stems](categories.svg)",
        "",
        "### Independent clitic check",
        "",
        (
            "The [UD Romanian-RRT test split](../../data/ud/README.md) provides 47 additional surface types, "
            "each with one syntactic-word boundary. We keep its hyphen attachment. "
            "The final column counts inputs with a cut immediately before or after the hyphen, "
            "ignoring attachment and extra cuts. Both contexts contribute, for 94 inputs."
        ),
        "",
        "| Tokenizer | P | R | Full F1 | TP | FP | FN | Either side / 94 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in RAI:
        row = results[key]["ud", "pooled", "full"]
        lines.append(f"| {name(key)} | {metrics(row)} | {row['tp']} | {row['fp']} | {row['fn']} | {row['joins']} |")
    lines.extend(
        [
            "",
            "## External leaderboard",
            "",
            (
                "Ordered by full F1 on the synthetic panel. Ties use unrounded scores, then names. "
                "The Romanian normalization variant of Neurograf appears separately as a local modification."
            ),
            "",
            panel(rank(results, set(ALL) - set(LOCAL) - {PATCH})),
            "",
            panel([PATCH]),
            "",
            "## All local profiles and controls",
            "",
            panel(rank(results, LOCAL)),
            "",
            "## Alignment audit",
            "",
        ]
    )
    for key, stats in results.items():
        dropped = sum(stats[g, "pooled", "full"]["dropped_space"] for g in ("all", "ud"))
        if dropped:
            lines.append(
                f"- {name(key)} removed the requested leading space on {dropped} inputs. "
                "The word still aligned exactly."
            )
    partial = sum(s[g, "pooled", "full"]["partial_cuts"] for s in results.values() for g in ("all", "ud"))
    lines.extend(
        [
            "",
            (
                f"Across both panels there were {partial} cuts inside UTF-8 characters. "
                "Every word was reconstructed. The evidence includes vocabulary membership, "
                "ordered ID digests and every internal token cut."
            ),
            "",
            f"Evidence SHA-256 `{digest}`",
            "",
        ]
    )
    return "\n".join(lines)


def render(data, rows):
    validate(data, rows)
    results = {k: aggregate(rows, m) for k, m in data["models"].items()}
    scores = {k: leave_one_out(rows, m) for k, m in data["models"].items()}
    digest = hashlib.sha256(evidence(data).encode()).hexdigest()
    return {
        "metrics.csv": csv_table(results),
        "sensitivity.csv": sensitivity_table(scores),
        "comparison.svg": comparison(results) + "\n",
        "categories.svg": categories(results) + "\n",
        "README.md": markdown(results, digest, scores),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify inputs, evidence and rendered files offline")
    parser.add_argument("--measure", action="store_true", help="Re-encode the entire pinned comparison")
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing pinned tokenizer files during measurement"
    )
    parser.add_argument("--external-dir", type=Path, default=ROOT / "external")
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    parser.add_argument("--output", type=Path, default=DEST)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--review-sheet", type=Path, help="Create a new blind annotation sheet")
    action.add_argument("--check-review", type=Path, help="Check a completed sheet without changing the pilot")
    args = parser.parse_args(argv)
    pilot = forms()
    if args.review_sheet or args.check_review:
        if args.measure or args.check or args.download:
            parser.error("Use review commands separately from measurement")
        return review(args.review_sheet or args.check_review, pilot, check=bool(args.check_review))
    if args.download and not args.measure:
        parser.error("--download requires --measure")
    rows = pilot + ud_forms(pilot)
    path = args.output / "evidence.json"
    data = refresh(rows, args) if args.measure else read(path)
    files = render(data, rows)
    if args.measure or args.check:
        files["evidence.json"] = evidence(data)
    for filename, body in files.items():
        target = args.output / filename
        if args.check:
            if target.read_text(encoding="utf-8") != body:
                raise ValueError(f"Stale morphology report {filename}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body.encode())
    print("Verified" if args.check else "Rendered", len(ALL), "tokenizers and", len(rows), "forms in both contexts.")


if __name__ == "__main__":
    main()

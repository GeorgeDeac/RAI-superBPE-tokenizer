"""Reselect 16,000 SuperBPE merges using training-only edit and boundary evidence."""
import argparse
import gzip
import heapq
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from rai_superbpe import B96, MODELS, load_path, normalize
from rai_superbpe.train import align
from training.robust_pilot import FOLD, transpose

DATA = Path(__file__).resolve().parents[1] / "data/selection"
SOURCE = MODELS / B96
PROFILE = MODELS / (B96 + "-unicode")
POOL_SHA = "7d56a17965b48f0bc22bd2e69aa8edbe13e601cd67cb20ef836b2cf80b2cd4e5"
EVIDENCE_SHA = "26415acebbeca230414fca760b634670be606837e5321e734bead6da9d42f21b"
WORDS_SHA = "23e5ac1878bf1a17f946c20a1548afc09cde5bfd6ee37ec66654f521b6b4750e"
CUTOFF, BUDGET = 80_000, 16_000
# Coefficients multiply edit survival, inflection evidence and word cuts, respectively.
RECIPES = {
    "balanced": (0.50, 0.18, 0.12),
    "survival": (0.50, 0, 0),
    "morphology": (0, 0.18, 0),
    "prefix": (0, 0, 0.12),
    "wordforms": (0, 0, 0),
    "hybrid": (0.50, 0.18, 0.12),
    "compact": (0.50, 0.18, 0.12),
}
WORD_BUDGET = 512
WORD = re.compile("[a-zăâîșț]+")
ENDING = re.compile(r"([a-zăâîșț]{3,}?)(ului|elor|ilor|urile|ul|ele|uri|ii|ei|ile|ă|a|e|i)")
CLITIC = re.compile(r"\b(?:mi|ți|și|ne|v|s|i|te|m|l|le|într|dintr|printr)-[a-zăâîșț]+\b")
CUT = re.compile(r"(?<=[^\W\d_]) (?=[^\W\d_])")


def read(path):
    return json.loads(path.read_bytes())


def pool_bytes():
    raw = (SOURCE / "rules.tsv").read_bytes() + gzip.decompress((DATA / "pool-tail.tsv.gz").read_bytes())
    if sha256(raw).hexdigest() != POOL_SHA:
        raise ValueError("Unexpected second-stage training pool")
    return raw


def pool_tokenizer():
    raw = pool_bytes()
    with TemporaryDirectory() as td:
        folder = Path(td)
        shutil.copyfile(SOURCE / "stage1.json", folder / "stage1.json")
        (folder / "rules.tsv").write_bytes(raw)
        n = len(raw.splitlines())
        meta = dict(read(SOURCE / "manifest.json"), rules_sha256=POOL_SHA, rules=n, vocab=CUTOFF + n)
        (folder / "manifest.json").write_text(json.dumps(meta))
        return load_path(folder, normalization="literal")


def applications(tok, encoding):
    """Include child merges hidden inside longer tokens, keyed by source span."""
    result = set()
    for token, (start, end) in zip(encoding.ids, encoding.offsets, strict=True):
        if token < tok.cutoff:
            continue
        stack = [(token, start, end)]
        while stack:
            idx, left, right = stack.pop()
            result.add((idx, left, right))
            a, b = tok.rules[idx - tok.cutoff]
            if a >= tok.cutoff:
                stack.append((a, left, left + len(tok._pieces[a].decode())))
            if b >= tok.cutoff:
                stack.append((b, right - len(tok._pieces[b].decode()), right))
    return result


def word_rules(tok, words, families):
    """Reserve independent stage-one pairs for frequently split family members."""
    existing = set(tok._pieces.values())
    forms = [w for w, count in words.most_common() if count >= 3 and
             (m := ENDING.fullmatch(w)) and len(families[m[1]]) >= 3]
    candidates = []
    for form in sorted(forms, key=lambda w: (-words[w], w)):
        for spelling in (form, " " + form):
            if spelling.encode() not in existing:
                candidates.append(spelling)
    rules = []
    for form, enc in zip(candidates, tok.base.encode_batch(candidates, add_special_tokens=False), strict=True):
        if len(enc.ids) != 2 or min(enc.ids) < 128:
            continue
        left, right = enc.ids
        if tok._pieces[left] + tok._pieces[right] != form.encode():
            raise ValueError("Non-literal word candidate")
        rules.append([left, right, words[form.strip()]])
        if len(rules) == WORD_BUDGET:
            return rules
    raise ValueError("Insufficient independent word candidates")


def calibrate(sample):
    """Use a fixed training prefix. Both perturbations preserve code point offsets."""
    tok = pool_tokenizer()
    digest = sha256()
    words, seen, plain, typo = Counter(), Counter(), Counter(), Counter()
    sources = Counter()
    with sample.open("rb") as stream:
        for _ in range(64):
            batch = list(islice(stream, 128))
            if len(batch) != 128:
                raise ValueError("Expected 8192 training records")
            digest.update(b"".join(batch))
            rows = [json.loads(line) for line in batch]
            texts = [normalize(row["text"])[:1024] for row in rows]
            for row, text in zip(rows, texts, strict=True):
                sources[row["source"]] += 1
                if row["source"] == "ro_web":
                    words.update(WORD.findall(text.casefold()))
            variants = [texts, [t.translate(FOLD) for t in texts], [transpose(t) for t in texts]]
            batches = [tok.encode_batch(v, literal=True) for v in variants]
            for a, b, c in zip(*batches, strict=True):
                ref = applications(tok, a)
                seen.update(x[0] for x in ref)
                plain.update(x[0] for x in ref & applications(tok, b))
                typo.update(x[0] for x in ref & applications(tok, c))
    if digest.hexdigest() != read(PROFILE / "manifest.json")["coverage"]["prefix_sha256"]:
        raise ValueError("Wrong training prefix")
    families = defaultdict(set)
    for word, count in words.items():
        if count >= 2 and (m := ENDING.fullmatch(word)):
            families[m[1]].add(m[2])
    evidence = []
    for idx in range(CUTOFF, tok.get_vocab_size()):
        phrase = tok._pieces[idx].decode().casefold()
        family = any(words[w] >= 2 and (m := ENDING.fullmatch(w)) and len(families[m[1]]) >= 3
                     for w in WORD.findall(phrase))
        morph = int(family) + int(bool(CLITIC.search(phrase)))
        evidence.append([seen[idx], plain[idx], typo[idx], morph, len(CUT.findall(phrase))])
    return dict(pool=POOL_SHA, prefix=digest.hexdigest(), sources=dict(sources), counts=evidence,
                words=word_rules(tok, words, families))


def pack(data):
    return gzip.compress(json.dumps(data, separators=(",", ":"), sort_keys=True).encode(), mtime=0)


def utility(used, evidence, weights):
    seen, plain, typo, morph, cuts = evidence
    if not (0 <= plain <= seen and 0 <= typo <= seen and 0 <= morph <= 2 and cuts >= 0):
        raise ValueError("Invalid training evidence")
    robust, inflection, prefix = weights
    # Shrink penalties on rare rules. Keep the original merge order at inference.
    lost = (2 * seen - plain - typo) / (2 * (seen + 5))
    return math.log(used) - robust * lost + inflection * morph - prefix * cuts


def choose(rows, scores, cutoff, budget):
    """Select the best eligible rule, including both parents before their child."""
    if len(rows) != len(scores) or not 0 < budget <= len(rows):
        raise ValueError("Invalid training pool or budget")
    queue, children, needed = [], defaultdict(list), []
    for i, row in enumerate(rows):
        parents = {x - cutoff for x in row[:2] if x >= cutoff}
        if any(p >= i for p in parents) or not math.isfinite(scores[i]):
            raise ValueError("Invalid dependency or score")
        needed.append(len(parents))
        for parent in parents:
            children[parent].append(i)
        if not parents:
            heapq.heappush(queue, (-scores[i], i))
    keep = []
    for _ in range(budget):
        _, i = heapq.heappop(queue)
        keep.append(i)
        for child in children[i]:
            needed[child] -= 1
            if not needed[child]:
                heapq.heappush(queue, (-scores[child], child))
    return sorted(keep)


def refit(recipe, output):
    original = read(PROFILE / "manifest.json")
    raw = gzip.decompress((DATA / "evidence.json.gz").read_bytes())
    if sha256(raw).hexdigest() != EVIDENCE_SHA:
        raise ValueError("Unexpected selection evidence")
    evidence = json.loads(raw)
    if evidence["pool"] != POOL_SHA or evidence["prefix"] != original["coverage"]["prefix_sha256"]:
        raise ValueError("Mismatched pool or sample")
    rows = [tuple(map(int, row.split())) for row in pool_bytes().splitlines()]
    weights = RECIPES[recipe]
    scores = [utility(row[-1], features, weights)
              for row, features in zip(rows, evidence["counts"], strict=True)]
    reserve = {"wordforms": WORD_BUDGET, "hybrid": WORD_BUDGET // 2, "compact": WORD_BUDGET // 2}.get(recipe, 0)
    repairs = 256 if recipe == "compact" else 0
    keep = choose(rows, scores, CUTOFF, BUDGET - reserve - repairs)
    ids = {i + CUTOFF: j + CUTOFF for j, i in enumerate(keep)}
    graph = []
    for i in keep:
        a, b, *counts = rows[i]
        graph.append([ids.get(a, a), ids.get(b, b), *counts])
    if reserve:
        # Occurrences of a case-folded word are not pair application counts.
        # Keep word support in the evidence and mark unmeasured TSV counts as zero.
        words = gzip.decompress((DATA / "words.json.gz").read_bytes())
        if sha256(words).hexdigest() != WORDS_SHA:
            raise ValueError("Unexpected word evidence")
        graph.extend([a, b, 0, 0, 0] for a, b, _ in json.loads(words)[:reserve])
    if repairs:
        from rai_superbpe.runtime import _complete
        from training.unicode_upgrade import extension_rules

        base = load_path(PROFILE)
        pairs = ((a, b) for a, b, _ in extension_rules(base)
                 if max(a, b) < CUTOFF and _complete(base._pieces[a] + base._pieces[b]))
        graph.extend([a, b, 0, 0, 0] for a, b in islice(pairs, repairs))
    if len(graph) != BUDGET:
        raise ValueError("Insufficient rules for the requested allocation")
    rules = "".join("\t".join(map(str, row)) + "\n" for row in graph).encode()
    meta = {k: original[k] for k in ("parent", "parent_sha256", "sample_sha256", "train_sha256",
            "tokenizers", "cutoff", "min_documents", "blocked", "stage1_sha256", "documents")}
    meta.update(vocab=CUTOFF + BUDGET, rules=BUDGET, rules_sha256=sha256(rules).hexdigest(),
                selection=dict(recipe=recipe, weights=weights, pool_sha256=POOL_SHA,
                               evidence_sha256=sha256(raw).hexdigest(),
                               replacements=reserve + repairs + sum(i >= BUDGET for i in keep),
                               counts_scope="original 32,000-rule pool"))
    if reserve:
        meta["min_documents"] = 0
        meta["selection"]["word_rules"] = reserve
        meta["selection"]["word_sha256"] = WORDS_SHA
    if repairs:
        meta["selection"]["extra_repairs"] = repairs
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "bundle"
        dest.mkdir()
        shutil.copyfile(SOURCE / "stage1.json", dest / "stage1.json")
        (dest / "rules.tsv").write_bytes(rules)
        path = dest / "manifest.json"
        path.write_text(json.dumps(meta))
        align(dest, "ro70-baseline")
        meta.update(vocab=original["vocab"], rules=original["rules"], coverage=original["coverage"])
        path.write_bytes((json.dumps(meta, separators=(",", ":")) + "\n").encode())
        load_path(dest, aligned=True)
        dest.rename(output)
    return meta["selection"]


def extend(source, output):
    """Spend 1,792 additional rows on Unicode coverage and regional text."""
    from training.regional import extend_checkpoint as regional
    from training.unicode_upgrade import extend_checkpoint as unicode

    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        mid = unicode(source, Path(tmp) / "unicode", extra=1280)
        bundle = regional(mid, Path(tmp) / "bundle", extra=512)
        if load_path(bundle, aligned=True).get_vocab_size() != 98304:
            raise ValueError("Unexpected vocabulary size")
        bundle.rename(output)


def build(name, destination):
    """Build one arm independently so the benchmark runner can resume a study."""
    if name in RECIPES:
        refit(name, destination)
    elif name == "wide":
        from training.unicode_upgrade import extend_checkpoint
        extend_checkpoint(PROFILE, destination, extra=1792)
    elif name == "regional":
        from training.regional import extend_checkpoint
        extend_checkpoint(PROFILE, destination, extra=512)
    elif name in ("append", "combined", "hybrid-plus"):
        sources = {"append": PROFILE, "combined": destination.parent / "balanced",
                   "hybrid-plus": destination.parent / "hybrid"}
        extend(sources[name], destination)
    else:
        raise ValueError(f"Unknown recipe {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, help="Recompute and compare the archived training counts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipes", choices=RECIPES, nargs="+", default=list(RECIPES))
    parser.add_argument("--extensions", action="store_true",
                        help="Also build regional, Unicode-only, append-only and combined checkpoints")
    args = parser.parse_args()
    if args.extensions and "balanced" not in args.recipes:
        parser.error("--extensions requires the balanced recipe")
    if args.sample:
        counts = calibrate(args.sample)
        if (counts.pop("words") != json.loads(gzip.decompress((DATA / "words.json.gz").read_bytes()))
                or counts != json.loads(gzip.decompress((DATA / "evidence.json.gz").read_bytes()))):
            raise ValueError("Calibration changed")
    for recipe in args.recipes:
        print(recipe, refit(recipe, args.out / recipe), flush=True)
    if args.extensions:
        for name in ("regional", "wide", "append", "combined", "hybrid-plus"):
            if name == "hybrid-plus" and "hybrid" not in args.recipes:
                continue
            build(name, args.out / name)

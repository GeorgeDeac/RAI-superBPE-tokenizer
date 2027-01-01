"""Fit two small SuperBPE tails on local training text, then evaluate held-out edits."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers

from rai_superbpe import load_path, normalize
from rai_superbpe.train_bpe import N_SPECIAL, fit_bpe
from rai_superbpe.train_stage2 import allowed

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "out/domain/proxy/train.jsonl"
TRAIN_SHA = "dfa8d6938617eeceb99251693891c5ac4d9f137671c16e175944c217a19ca448"
TEST = ROOT / "data/ud/ro_rrt-ud-test.conllu.gz"
TEST_SHA = "32a2f7b9fc82c1e82d9959ce8c5ec7b7840f725177aa06b497b51f6834801989"
REPORT = ROOT / "reports/sensitivity"
CUTOFF, RULES, SUPPORT = 4096, 256, 4
CONTROL = "Frequency-only SuperBPE"
ROBUST = "Robustness-aware SuperBPE"
CLEAN, PLAIN, TYPO, BOTH = "Clean", "Diacritics removed", "One transposition", "Both edits"
GENRES = {
    "News": ("Agenda-",),
    "Legal": ("Acquis-", "JRC-"),
    "Medical": ("EMEA-", "Medical-"),
    "Fiction": ("1984Orwell-", "Literatura-"),
}
FOLD = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")
WORD = re.compile(r"[^\W\d_]+")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def training_split(path):
    if not path.is_file():
        raise FileNotFoundError(f"Prepare the local Wikipedia proxy as in docs/domain.md. Missing {path}")
    data = path.read_bytes()
    if digest(data) != TRAIN_SHA:
        raise ValueError("Unexpected proxy training file")
    rows = [json.loads(line) for line in data.splitlines()]
    wiki = [r for r in rows if r["id"].startswith("wiki-")]
    wiki.sort(key=lambda r: digest(r["id"].encode()))
    if len({r["id"] for r in wiki}) != len(wiki) or len(wiki) != 4096:
        raise ValueError("Expected 4,096 distinct Wikipedia article identifiers")
    texts = [normalize(r["text"]) for r in wiki]
    return texts[512:], texts[:512]


def held_out_genres():
    data = gzip.decompress(TEST.read_bytes())
    if digest(data) != TEST_SHA:
        raise ValueError("Unexpected Romanian Reference Trees test split")
    groups = {genre: [] for genre in GENRES}
    genre = None
    for line in data.decode().splitlines():
        if line.startswith("# newdoc id = "):
            doc = line.removeprefix("# newdoc id = ")
            genre = next((g for g, prefixes in GENRES.items() if doc.startswith(prefixes)), None)
        if genre and line.startswith("# text = "):
            groups[genre].append(normalize(line.removeprefix("# text = ")))
    if not all(groups.values()):
        raise ValueError("Missing test genre")
    return groups


def transpose(text):
    """Swap a reproducible pair of distinct interior letters without moving offsets."""
    starts = [
        i for word in WORD.finditer(text) for i in range(word.start() + 1, word.end() - 2) if text[i] != text[i + 1]
    ]
    if not starts:
        return text
    i = starts[int(digest(text.encode()), 16) % len(starts)]
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def views(texts, *, evaluate=False):
    typos = [transpose(t) for t in texts]
    result = {CLEAN: texts, PLAIN: [t.translate(FOLD) for t in texts], TYPO: typos}
    if evaluate:
        result[BOTH] = [t.translate(FOLD) for t in typos]
    return result


def spans(encoding):
    return [(i, start, end) for i, (start, end) in zip(encoding.ids, encoding.offsets, strict=True)]


def replace(row, pair, new_id):
    """Apply a ranked rule once left to right, retaining the original character spans."""
    out = []
    i = 0
    while i < len(row):
        if i + 1 < len(row) and (row[i][0], row[i + 1][0]) == pair:
            out.append((new_id, row[i][1], row[i + 1][2]))
            i += 2
        else:
            out.append(row[i])
            i += 1
    return out


def learn(documents, pieces, eligible, budget, min_documents):
    """Greedy ranked merges. Each document has a clean row and optional edited rows.

    Track every affected document, including ones with a match only in an edit.
    Re-score adjacent pairs in those documents after every accepted rule.
    """
    pieces, eligible = pieces.copy(), eligible.copy()
    known = set(pieces)
    docs = list(documents)
    owners = defaultdict(set)
    frequency, support, survival = Counter(), Counter(), Counter()

    def update(index, delta):
        clean, *edits = docs[index]
        noisy = [set(pairwise(row)) for row in edits]
        local = set()
        for left, right in pairwise(clean):
            pair = left[0], right[0]
            if eligible[pair[0]] and eligible[pair[1]]:
                local.add(pair)
                frequency[pair] += delta
                survival[pair] += delta * sum((left, right) in other for other in noisy)
        for pair in local:
            support[pair] += delta
        for other in noisy:
            local.update((a[0], b[0]) for a, b in other)
        for pair in local:
            if delta == 1:
                owners[pair].add(index)
            else:
                owners[pair].remove(index)

    for index in range(len(docs)):
        update(index, 1)
    rules = []
    for _ in range(budget):
        # With no edits this is the package's frequency learner, including its
        # overlapping counts, document floor, spelling check and ID tie break.
        candidates = (
            (-frequency[p] - survival[p], p)
            for p, count in support.items()
            if count >= min_documents and pieces[p[0]] + pieces[p[1]] not in known
        )
        best = min(candidates, default=None)
        if best is None:
            raise ValueError("Insufficient supported pairs for the full rule budget")
        _, pair = best
        a, b = pair
        count, documents_seen = frequency[pair], support[pair]
        new_id = len(pieces)
        pieces.append(pieces[a] + pieces[b])
        known.add(pieces[-1])
        eligible.append(True)
        applied = 0
        for index in list(owners[pair]):
            update(index, -1)
            before = len(docs[index][0])
            docs[index] = [replace(row, pair, new_id) for row in docs[index]]
            applied += before - len(docs[index][0])
            update(index, 1)
        rules.append((a, b, count, documents_seen, applied))
    return rules


def fit(train):
    base = fit_bpe(train, CUTOFF, "both")
    pieces = [base.id_to_token(i) for i in range(CUTOFF)]
    eligible = [allowed(i, base.decode([i], skip_special_tokens=False)) for i in range(CUTOFF)]
    stage_one = base.to_str().encode()
    base.encode_special_tokens = True
    rows = [
        [spans(e) for e in base.encode_batch(texts, add_special_tokens=False)] for texts in views(train).values()
    ]
    arms = {}
    for label, inputs in ((CONTROL, rows[:1]), (ROBUST, rows)):
        rules = learn(zip(*inputs, strict=True), pieces, eligible, RULES, SUPPORT)
        arms[label] = rules
    return stage_one, arms


def build(stage_one, rules, directory):
    """Exercise the shipped portable runtime and its rule validation in a scratch directory."""
    table = "".join("\t".join(map(str, r)) + "\n" for r in rules).encode()
    manifest = {
        "stage1_sha256": digest(stage_one),
        "rules_sha256": digest(table),
        "cutoff": CUTOFF,
        "rules": RULES,
        "vocab": CUTOFF + RULES,
        "min_documents": SUPPORT,
    }
    (directory / "stage1.json").write_bytes(stage_one)
    (directory / "rules.tsv").write_bytes(table)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return load_path(directory, backend="portable")


def measure(model, texts, original, reference=None):
    """Compare final emissions within each row. Count byte fragments sharing a character."""
    outputs = model.encode_batch(texts, literal=True)
    if reference is None:
        reference = outputs
    counts = Counter(
        rows=len(texts),
        changed_rows=0,
        bytes=0,
        tokens=0,
        first_stage_tokens=0,
        words=0,
        split_words=0,
        clean_merges=0,
        surviving_merges=0,
        split_merges=0,
    )
    for text, source, clean, output in zip(texts, original, reference, outputs, strict=True):
        if min(output.ids) < N_SPECIAL or model.decode(output.ids) != text or len(text) != len(source):
            raise ValueError("Text or alignment lost in pilot encoding")
        counts["bytes"] += len(text.encode())
        counts["changed_rows"] += text != source
        counts["tokens"] += len(output.ids)
        counts["first_stage_tokens"] += len(model.expand(output.ids))
        emitted = set(spans(output))
        starts, ends = zip(*output.offsets)

        def split(start, end, starts=starts, ends=ends):
            return bisect_left(starts, end) - bisect_right(ends, start) > 1

        for word in WORD.finditer(text):
            counts["words"] += 1
            counts["split_words"] += split(*word.span())
        for token, start, end in spans(clean):
            if token >= model.cutoff:
                counts["clean_merges"] += 1
                counts["surviving_merges"] += (token, start, end) in emitted
                counts["split_merges"] += split(start, end)
    return counts, outputs


def metrics(counts, clean):
    return dict(
        counts,
        bytes_per_token=counts["bytes"] / counts["tokens"],
        tokens_per_100_words=100 * counts["tokens"] / counts["words"],
        token_change_percent=100 * (counts["tokens"] / clean["tokens"] - 1),
        savings_percent=100 * (1 - counts["tokens"] / counts["first_stage_tokens"]),
        split_words_percent=100 * counts["split_words"] / counts["words"],
        survival_percent=100 * counts["surviving_merges"] / counts["clean_merges"],
        split_merges_percent=100 * counts["split_merges"] / counts["clean_merges"],
    )


def evaluate(model, groups):
    results = {}
    lengths = defaultdict(list)
    totals = defaultdict(Counter)
    for name, variants in groups.items():
        results[name] = {}
        clean, reference = measure(model, variants[CLEAN], variants[CLEAN])
        for edit, texts in variants.items():
            counts, outputs = (
                (clean, reference) if edit == CLEAN else measure(model, texts, variants[CLEAN], reference)
            )
            lengths[edit].extend(len(e.ids) for e in outputs)
            totals[edit].update(counts)
            results[name][edit] = metrics(counts, clean)
    results["Pooled"] = {edit: metrics(counts, totals[CLEAN]) for edit, counts in totals.items()}
    return results, lengths


def paired_changes(control, robust):
    """Resample pooled rows, using identical draws for both arms and every condition."""
    stats = {}
    for edit, before in control.items():
        rng = random.Random(42)
        after = robust[edit]
        differences = [b - a for a, b in zip(before, after, strict=True)]
        samples = []
        for _ in range(1000):
            indices = rng.choices(range(len(before)), k=len(before))
            samples.append(100 * sum(differences[i] for i in indices) / sum(before[i] for i in indices))
        samples.sort()
        stats[edit] = {
            "delta_tokens": sum(differences),
            "delta_percent": 100 * sum(differences) / sum(before),
            "lower_percent": samples[24],
            "upper_percent": samples[974],
            "fewer_rows": sum(d < 0 for d in differences),
            "more_rows": sum(d > 0 for d in differences),
        }
    return stats


def audit_split(train, groups):
    """Fail closed on case-insensitive row overlap, including all edited variants."""
    seen = {t.casefold() for texts in views(train).values() for t in texts}
    for variants in groups.values():
        current = {t.casefold() for texts in variants.values() for t in texts}
        if seen & current:
            raise ValueError("Overlap between training or held-out groups")
        seen.update(current)


def describe(texts):
    return {"rows": len(texts), "sha256": digest("\0".join(texts).encode())}


def run(path):
    train, wiki = training_split(path)
    stage_one, arms = fit(train)
    # Freeze both arms before reading external test text or constructing any test edits.
    heldout = {"Wikipedia": wiki, **held_out_genres()}
    groups = {name: views(rows, evaluate=True) for name, rows in heldout.items()}
    audit_split(train, groups)
    result = {
        "tokenizers": tokenizers.__version__,
        "training_file_sha256": TRAIN_SHA,
        "test_conllu_sha256": TEST_SHA,
        "training": describe(train),
        "held_out": {name: describe(rows) for name, rows in heldout.items()},
        "stage_one_sha256": digest(stage_one),
        "first_stage_size": CUTOFF,
        "rule_budget": RULES,
        "minimum_documents": SUPPORT,
        "models": {},
    }
    scratch = ROOT / "out/robust-pilot"
    scratch.mkdir(parents=True, exist_ok=True)
    surfaces = []
    lengths = {}
    with TemporaryDirectory(dir=scratch) as directory:
        for label, rules in arms.items():
            model = build(stage_one, rules, Path(directory))
            replaced = sum(len(model.expand(ids)) - len(ids) for ids in model.raw_batch(train))
            if replaced != sum(r[-1] for r in rules):
                raise ValueError("Portable runtime did not reproduce clean training savings")
            learned = {model.decode([i]) for i in range(CUTOFF, CUTOFF + RULES)}
            surfaces.append(learned)
            evaluation, lengths[label] = evaluate(model, groups)
            result["models"][label] = {
                "rules_sha256": model.manifest["rules_sha256"],
                "dependent_rules": sum(max(a, b) >= CUTOFF for a, b, *_ in rules),
                "cross_word_rules": sum(len([w for w in text.split() if WORD.search(w)]) > 1 for text in learned),
                "training_replacements": replaced,
                "evaluation": evaluation,
            }
    result["shared_new_spellings"] = len(surfaces[0] & surfaces[1])
    result["paired_changes"] = paired_changes(lengths[CONTROL], lengths[ROBUST])
    return result


def markdown(data):
    models = data["models"]
    control, robust = (models[label]["evaluation"] for label in (CONTROL, ROBUST))
    changes = data["paired_changes"]
    survival = robust["Pooled"][BOTH]["survival_percent"] - control["Pooled"][BOTH]["survival_percent"]
    wiki_saved = control["Wikipedia"][BOTH]["tokens"] - robust["Wikipedia"][BOTH]["tokens"]
    other_saved = -changes[BOTH]["delta_tokens"] - wiki_saved
    other_size = control["Pooled"][BOTH]["tokens"] - control["Wikipedia"][BOTH]["tokens"]
    lines = [
        "# Robustness-aware SuperBPE training pilot",
        "",
        (
            f"Across {control['Pooled'][CLEAN]['rows']:,} held-out rows, {ROBUST} used "
            f"{changes[CLEAN]['delta_tokens']:,} more tokens on clean text and "
            f"{-changes[BOTH]['delta_tokens']:,} fewer after both edits than {CONTROL}. "
            f"Exact second-stage survival under both edits rose by {survival:.2f} percentage points. "
            "The pooled split-word rate was the same for both methods in every condition."
        ),
        "",
        (
            f"**Most of the savings came from Wikipedia.** Its held-out excerpts accounted for {wiki_saved:,} "
            f"of the {-changes[BOTH]['delta_tokens']:,} tokens saved after both edits. Across news, legal, "
            f"medical and fiction text, the reduction was {other_saved:,} of {other_size:,} tokens "
            f"({100 * other_saved / other_size:.2f}%). For transpositions alone, the pooled interval includes zero."
        ),
        "",
        (
            "This exploratory CPU experiment uses two new, small vocabularies. "
            "All shipped tokenizers and defaults remain unchanged."
        ),
        "",
        "## Held-out results",
        "",
        "| Input | Training method | Tokens | Bytes per token | Saved vs first stage | Split words | Surviving merges | Survival | Split merges |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for edit in changes:
        for label, model in models.items():
            row = model["evaluation"]["Pooled"][edit]
            lines.append(
                f"| {edit} | {label} | {row['tokens']:,} | {row['bytes_per_token']:.3f} | "
                f"{row['savings_percent']:.2f}% | {row['split_words_percent']:.2f}% | "
                f"{row['surviving_merges']:,}/{row['clean_merges']:,} | {row['survival_percent']:.2f}% | "
                f"{row['split_merges_percent']:.2f}% |"
            )
    lines.extend(
        [
            "",
            (
                "A surviving merge is a final second-stage token with the same identifier and character span "
                "in the same row. Each arm uses its own clean emissions as the denominator. Internal rules "
                "absorbed into longer tokens are excluded. Split merges are clean emissions whose spans now "
                "overlap multiple output tokens. Split words are runs of letters touching multiple tokens. "
                "Savings use the shared first stage on that input. Removing diacritics changes UTF-8 byte counts."
            ),
            "",
            f"### Paired token differences ({ROBUST} minus {CONTROL})",
            "",
            "| Input | Changed inputs | Token difference | Relative difference | 95% interval | Shorter rows | Longer rows |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for edit, delta in changes.items():
        lines.append(
            f"| {edit} | {control['Pooled'][edit]['changed_rows']} | {delta['delta_tokens']:+,} | "
            f"{delta['delta_percent']:+.2f}% | {delta['lower_percent']:+.2f}% to {delta['upper_percent']:+.2f}% | "
            f"{delta['fewer_rows']} | {delta['more_rows']} |"
        )
    lines.extend(
        [
            "",
            (
                "Percentages divide by the frequency-only token count. Intervals use the 25th and 975th "
                "ordered values from 1,000 paired bootstrap draws of pooled rows with replacement (seed 42). "
                "They describe row variation conditional on this fit. Sentences within a source may be correlated."
            ),
            "",
            "### Transfer across domains",
            "",
            (
                f"Token differences again subtract {CONTROL} from {ROBUST}. Negative values favor {ROBUST}. "
                "Survival columns use both edits. The [aggregate results](pilot.json) include all domain and edit combinations."
            ),
            "",
            f"| Domain | Rows | Clean | Diacritics removed | One transposition | Both edits | {CONTROL} survival | {ROBUST} survival |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for domain, group in data["held_out"].items():
        left, right = control[domain], robust[domain]
        diff = " | ".join(f"{right[k]['tokens'] - left[k]['tokens']:+,}" for k in changes)
        lines.append(
            f"| {domain} | {group['rows']} | {diff} | {left[BOTH]['survival_percent']:.2f}% | "
            f"{right[BOTH]['survival_percent']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Training and evaluation protocol",
            "",
            (
                "Only Wikipedia excerpts from the [local proxy training split](../../docs/domain.md#reproduction) "
                "enter fitting. Sort 4,096 distinct Wikipedia article identifiers by SHA-256, reserve the "
                "first 512 for evaluation and fit on the remaining 3,584. Exclude all synthetic templates. "
                "After fitting both arms, evaluate on the reserve and four genres from the "
                "[Romanian Reference Trees test split](../../data/ud/README.md), grouped by the documented "
                "news, legal, medical and fiction document prefixes. A case-folded overlap check across groups "
                "includes generated views. No evaluation prompts, scores or labels enter either fit or rule selection."
            ),
            "",
            (
                f"Fit one {data['first_stage_size']:,}-entry Romanian byte-level BPE first stage (digits + hyphens) "
                f"on clean training rows. Both arms add exactly {data['rule_budget']} ranked rules, with at least "
                f"{data['minimum_documents']} distinct clean articles per pair. The package filter excludes control "
                "identifiers, incomplete UTF-8, numeric text and sentence boundaries. Reject duplicate spellings. "
                "Count adjacent pairs including overlaps, break ties by lowest identifier "
                "pair and replace left to right without overlap. Recount affected rows after each rule. A dependent "
                "rule consumes at least one earlier second-stage identifier. Cross-word rules contain letters in "
                "at least two whitespace-separated fields."
            ),
            "",
            (
                f"{CONTROL} ranks by clean frequency. {ROBUST} starts with that count. Each of two independently "
                "tokenized training edits adds one point for each clean occurrence that retains both adjacent "
                "identifiers at the same spans. These counts approximate token savings. The edits strip all Romanian diacritics "
                "or swap one adjacent pair of unequal interior letters, indexed by the SHA-256 of the normalized "
                "row modulo eligible positions. Rows with no possible edit stay in the sample. The combined "
                "stress test swaps first and strips second, and is used only for evaluation."
            ),
            "",
            "| Training method | Rules | Dependent rules | Cross-word rules | Clean training replacements |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, model in models.items():
        lines.append(
            f"| {label} | {data['rule_budget']} | {model['dependent_rules']} | "
            f"{model['cross_word_rules']} | {model['training_replacements']:,} |"
        )
    lines.extend(
        [
            "",
            (
                f"The arms share {data['shared_new_spellings']} new spellings. The portable SuperBPE runtime "
                "validates both tables and round-trips all evaluated inputs. The pilot has one split, a small "
                "Wikipedia-only fit and two artificial edit types. Its results cannot establish real user error "
                "rates, model quality or gains at release vocabulary sizes."
            ),
            "",
            "## Reproduction",
            "",
            (
                f"Use Python 3.12 and tokenizers {data['tokenizers']} from the repository root. Supply the verified "
                "local training file at `out/domain/proxy/train.jsonl` or pass `--train`. See the "
                "[proxy preparation instructions](../../docs/domain.md#reproduction) and "
                "[source notices](../../data/domain/NOTICE). Only the proxy preparation step needs the local "
                "Wikipedia shard and tokenizer-bakeoff corpus. No network, model checkpoint or GPU is required."
            ),
            "",
            "```powershell",
            "$env:PYTHONPATH = 'src'",
            "$env:RAYON_NUM_THREADS = '4'",
            "$python = '../.venv-audit/Scripts/python.exe'",
            "& $python training/robust_pilot.py",
            "& $python training/robust_pilot.py --check",
            "& $python -m pytest -q tests/test_robust_pilot.py",
            "```",
            "",
            (
                "The check refits both arms and compares both reports without rewriting them. Scratch bundles "
                "are temporary. The reports contain aggregate counts and hashes only."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN, help="Local hash-verified proxy train.jsonl")
    parser.add_argument("--check", action="store_true", help="Refit and verify both archived reports")
    args = parser.parse_args(argv)
    data = run(args.train)
    outputs = {"pilot.json": json.dumps(data, indent=2, allow_nan=False) + "\n", "pilot.md": markdown(data)}
    for name, contents in outputs.items():
        path = REPORT / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != contents:
                parser.error(f"Missing or stale report: {name}")
        else:
            REPORT.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8", newline="\n")
    print("Verified both pilot reports." if args.check else "Wrote both pilot reports.")


if __name__ == "__main__":
    main()

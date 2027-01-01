"""Recheck G4 results and publish scores without redistributing the prompts or generations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from statistics import mean
from pathlib import Path

from .common import read
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .g4 import (
    FILES, LIMIT, N_KEYS, QUESTION_HASH, REPORT, REVISION, RUNS, SEEDS, WIDTHS,
    grade, inputs, margin, questions, replay_reference, retrieval,
)
from .parallel import read_counts, save
from .rai_context import CHECKSUMS

GROUPS = {"pr4": 26, "equivalent": 450, "contrast": 100}
LABELS = {"released": "Released Rai-150M", "rai": "RAI BPE 96k",
          "unicode": "SuperBPE B Unicode", "domain": "SuperBPE B Domain +7"}


def label(run):
    key, _, seed = run.partition("-")
    return LABELS[key] + (f" · {seed}" if seed else "")


def archive(source, input_dir=None):
    input_dir = input_dir or source / "inputs"
    meta = read(source / "inputs.json")
    pairs = inputs(input_dir)
    if replay_reference(input_dir, pairs) != meta["reference_audit"]:
        raise ValueError("Reference audit changed")
    batch = [*questions(), *retrieval()]
    if meta["prompt_sha256"] != hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode()).hexdigest():
        raise ValueError("Prompt order or text changed")
    meta["runs"] = {}
    for name in RUNS:
        run = read_counts(source / f"{name}.json.gz")
        for result, case in zip(run["answers"], batch, strict=True):
            raw = result.pop("raw")
            reviewed = grade(raw, case["expected"], case["locale"], case["family"] == "mix-case")
            if (any(result[k] != reviewed[k] for k in reviewed)
                    or any(case[k] != result[k] for k in ("pair_id", "side", "expected", "group"))):
                raise ValueError("Mismatched answer or key")
            for key in ("answer", "expected"):
                del result[key]
            result["family"] = case["family"]
            result["complete_line"] = "\n" in raw or result["eos"]
            result["output_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        meta["runs"][name] = run
    return meta


def grammar_stats(records):
    by_id = defaultdict(dict)
    for row in records:
        if row["status"] != "valid":
            raise ValueError("Expected reviewed pairs only")
        for key in ("correct", "incorrect"):
            item = row[key]
            if (item["tokens"] != len(item["logp"]) or math.fsum(item["logp"]) != item["logp_sum"]
                    or any(x > 0 for x in item["logp"])):
                raise ValueError("Inconsistent token likelihoods")
        if any(row[k] != v for k, v in margin(row["correct"], row["incorrect"]).items()):
            raise ValueError("Inconsistent G4 margin")
        entry = by_id[row["pair_id"]]
        if row["condition"] in entry:
            raise ValueError("Duplicate G4 score")
        entry[row["condition"]] = row
    if len(by_id) != 10 or any(set(x) != {"original", "stripped"} for x in by_id.values()):
        raise ValueError("Missing G4 pairs")
    summary = {}
    for field in ("preference_sum", "preference_per_byte"):
        metric = "margin" if field == "preference_sum" else "margin_per_byte"
        versions = {}
        for condition in ("original", "stripped"):
            group = [data[condition] for data in by_id.values()]
            families = defaultdict(list)
            for x in group:
                families[x["family"]].append(x)
            if len(families) != 5 or any(len(f) != 2 or {x["correct_column"] for x in f} != {"a", "b"}
                                         for f in families.values()):
                raise ValueError("Expected five mirrored families")
            versions[condition] = dict(
                wins=sum(x[field] == "correct" for x in group), ties=sum(x[field] == "tie" for x in group),
                mean_margin=mean(x[metric] for x in group),
                both_correct=sum(all(x[field] == "correct" for x in f) for f in families.values()),
                fixed_form=sum({x[field] for x in f} == {"correct", "incorrect"} for f in families.values()),
                near_ties=[x["pair_id"] for x in group if abs(x[metric]) < .02])
        matched = {k: v for k, v in by_id.items() if not v["original"]["unchanged_without_diacritics"]}
        versions["matched"] = len(matched)
        versions["flips"] = {k: [r["original"][field], r["stripped"][field]] for k, r in matched.items()
                             if r["original"][field] != r["stripped"][field]}
        summary[field] = versions
    return summary


def qa_stats(rows):
    n = len(rows)
    accepted = sum(row["correct"] for row in rows)
    tokens = sum(row["input_tokens"] for row in rows)
    return dict(n=n, correct=accepted, strict=sum(row["strict"] for row in rows),
                completed_lines=sum(row["complete_line"] for row in rows),
                accuracy_pct=100 * accepted / n, input_tokens=tokens,
                output_tokens=sum(row["output_tokens"] for row in rows),
                accepted_per_1000_input=1000 * accepted / tokens,
                input_per_accepted=tokens / accepted if accepted else None)


def paired_answers(rows):
    scores = {side: {r["pair_id"]: r for r in rows if r["side"] == side} for side in ("standard", "variant")}
    a, b = scores.values()
    if not a or set(a) != set(b) or len(a) * 2 != len(rows):
        raise ValueError("Incomplete paired set")
    return dict(standard=qa_stats(a.values()), variant=qa_stats(b.values()),
                both=sum(a[i]["correct"] and b[i]["correct"] for i in a),
                lost=sum(a[i]["correct"] and not b[i]["correct"] for i in a),
                gained=sum(b[i]["correct"] and not a[i]["correct"] for i in a),
                both_wrong=sum(not a[i]["correct"] and not b[i]["correct"] for i in a))


def summarize(data):
    if (set(data["runs"]) != set(RUNS) or data["max_new_tokens"] != LIMIT or
            data["upstream"] != {k: v[1] for k, v in FILES.items()}):
        raise ValueError("Run list or G4 input lock changed")
    if (data["questions_sha256"] != QUESTION_HASH
            or data["prompt_sha256"] != "efc7d9aa1cfaa570002998aa9f7fb10b14f51141586e74322e9bb8f2bafcd175"
            or data["runs"]["released"]["weights"] != CHECKSUMS["model.safetensors"]
            or len({r["weights"] for r in data["runs"].values()}) != len(RUNS)):
        raise ValueError("Unexpected prompts or checkpoint")
    results = {}
    signatures = set()
    for name in RUNS:
        run = data["runs"][name]
        rows = run["answers"]
        if (run["source_revision"] != REVISION or run["name"] != name or
                run["rows"] != {"rai": 96000, "released": 96000, "unicode": 96512,
                                "domain": 96519}[name.split("-")[0]] or
                run["prompt_sha256"] != data["prompt_sha256"]):
            raise ValueError("Inconsistent model or question identity")
        signatures.add(tuple((r["pair_id"], r["side"], r["group"], r["family"], r["prompt_bytes"], r["items"])
                             for r in rows))
        if (len(signatures) != 1 or len({(r["pair_id"], r["side"]) for r in rows}) != len(rows) or
                any(not 0 < r["input_tokens"] <= 4096 - LIMIT or not 1 <= r["output_tokens"] <= LIMIT
                    or not isinstance(r["correct"], bool) or not isinstance(r["strict"], bool)
                    or r["strict"] and not r["correct"] or r["correct"] and not r["complete_line"]
                    or {"answer", "expected", "raw"}.intersection(r) for r in rows)):
            raise ValueError("Unmatched or malformed generation records")
        qa = [r for r in rows if r["group"] != "retrieval"]
        if len(rows) != len(qa) + N_KEYS * len(WIDTHS) or Counter(r["group"] for r in qa) != Counter({k: 2*v for k, v in GROUPS.items()}):
            raise ValueError("Missing questions")
        task = {k: paired_answers([r for r in qa if r["group"] == k]) for k in GROUPS}
        lookup = {}
        for width in WIDTHS:
            batch = [r for r in rows if r["group"] == "retrieval" and r["side"] == str(width)]
            if {r["pair_id"] for r in batch} != {f"key-{i:02}" for i in range(N_KEYS)}:
                raise ValueError("Missing context controls")
            lookup[str(width)] = dict(**qa_stats(batch), mean_records=mean(r["items"] for r in batch))
        results[name] = dict(grammar=grammar_stats(run["grammar"]), qa=qa_stats(qa),
                             groups=task, retrieval=lookup)
    for seed in SEEDS:
        for target, reference in [("unicode", "rai"), ("domain", "unicode")]:
            key, ref = f"{target}-{seed}", f"{reference}-{seed}"
            results[key]["equivalent_change"] = paired_shift(data["runs"][key]["answers"],
                                                              data["runs"][ref]["answers"], ref)
    return results


def paired_shift(rows, other, reference):
    """Resample whole families so templates, both wordings and both models stay paired."""
    import numpy as np

    changes = defaultdict(list)
    for row, ref in zip(rows, other, strict=True):
        if row["group"] == "equivalent":
            changes[row["family"]].append(int(row["correct"]) - int(ref["correct"]))
    if len(changes) != 90 or any(len(values) != 10 for values in changes.values()):
        raise ValueError("Invalid equivalent families")
    means = np.array([sum(changes[k]) * 10 for k in sorted(changes)])
    draws = np.random.default_rng(42).choice(means, (10000, 90)).mean(axis=1)
    return dict(reference=reference, difference_pp=round(float(means.mean()), 4),
                interval_pp=np.quantile(draws, [.025, .975]).round(4).tolist())


def table(head, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1)), *map(line, rows)])


def figure(stats):
    c = Chart(550, "What happened after 240 updates?",
              "Input tokens and accepted short answers on identical prompts across seven checkpoints.")
    c.label(32, 38, "RAI    /    DOWNSTREAM    •    1,152 PROMPTS", 15, PINE, 700)
    c.label(32, 81, "Does a shorter prompt yield more correct answers?", 30, INK, 700)
    c.label(32, 114, "Each model generated one answer per prompt. All six training runs started from Rai-150M.", 17, MUTED)
    for x, name in [(32, "Tokenizer · seed"), (290, "Mean input tokens"), (660, "Accepted answers")]:
        c.label(x, 160, name, 16, MUTED, 600)
    for i, key in enumerate(RUNS):
        y = 201 + 42*i + (8 if i else 0) + (8 if i > 3 else 0)
        row = stats[key]["qa"]
        col = {"rai": BLUE, "unicode": PINE, "domain": GOLD, "released": MUTED}[key.split("-")[0]]
        c.label(32, y, label(key), 16, INK, 600)
        for x, value, max_value, desc in [
            (290, row["input_tokens"]/row["n"], 110, f'{row["input_tokens"]/row["n"]:.1f}'),
            (660, row["accuracy_pct"], 100, f'{row["accuracy_pct"]:.1f}%')]:
            c.box(x, y-15, 260, 16, "#dee6ea")
            c.box(x, y-15, 260*value/max_value, 16, col)
            c.label(x+279, y, desc, 17, col, 700)
    c.label(32, 522, "The released model had no extra training. The other rows include vocabulary transfer where needed.", 16, MUTED)
    return c.svg()


def markdown(stats):
    changes = []
    for key in RUNS:
        if "equivalent_change" in stats[key]:
            s = stats[key]["equivalent_change"]
            low, high = s["interval_pp"]
            changes.append([label(key), label(s["reference"]), f'{s["difference_pp"]:+.2f}',
                            f"{low:+.2f} to {high:+.2f}"])
    def qa(name):
        s = stats[name]["qa"]
        value = s["input_per_accepted"]
        return [label(name), f'{s["input_tokens"]/s["n"]:.2f}', s["strict"], s["correct"],
                f'{s["accuracy_pct"]:.2f}%', f'{s["accepted_per_1000_input"]:.2f}',
                f'{value:.1f}' if value is not None else "N/A"]

    def group(name, key):
        d = stats[name]["groups"][key]
        return [label(name), d["standard"]["correct"], d["variant"]["correct"],
                d["both"], d["lost"], d["gained"], d["both_wrong"]]

    def grammar(name):
        d = stats[name]["grammar"]
        cols = []
        for k in ("preference_sum", "preference_per_byte"):
            diag = d[k]
            cols.extend([diag[c]["wins"] for c in ("original", "stripped")])
            cols.append(len(diag["flips"]))
        return [label(name), *cols]

    def context(name):
        data = stats[name]["retrieval"]
        return [label(name)] + [f'{d["correct"]} / {d["input_tokens"]/d["n"]:.0f}' for d in data.values()]

    families = [("pr4", "26 published pairs from PR #4"), ("equivalent", "450 meaning-preserving rewrites"),
                ("contrast", "100 contrasts where the correct answer changes")]
    sections = [
        "# Romanian grammar, short answers and retrieval with Rai-150M",
        "[Method and replay](../../docs/g4.md) · [Per-prompt scores](scores.json.gz) · "
        "[Summary and preference changes](summary.json) · [Adaptation experiment](../../docs/domain.md)",
        "How much correct work fits into a token budget? We measured the released Rai-150M with its own "
        "tokenizer, then compared three versions after 240 additional training steps per seed. RAI BPE "
        "retained the original vocabulary. SuperBPE B Unicode received transferred embeddings. SuperBPE B Domain +7 used the "
        "same transfer and seven extra maintenance terms. **A model trained from scratch with SuperBPE B Unicode "
        "could behave differently.**",
        "## Short answers",
        "Each run includes **1,152 prompts** from 576 answerable pairs. All models saw the same four worked "
        "examples and questions. Prompt length counts the whole input, including BOS. Strict scoring uses "
        "the first line. The accepted score also allows case variation, a final period and equivalent "
        "Romanian numeric formats. Case-sensitive identifiers retain their case.",
        "![Mean prompt length and accepted answer share by tokenizer and seed](answers.svg)",
        table(["Model · seed", "Mean input", "Strict", "Accepted", "Accuracy", "Accepted / 1k input", "Input / accepted"],
              [qa(name) for name in RUNS]),
        "SuperBPE B Unicode shortened the prompts by **7.66%**. The transferred models answered fewer questions "
        "correctly per 1,000 input tokens than the continued RAI BPE model with either seed. The seven "
        "extra terms did not shorten these prompts further.",
        "Tokens per accepted answer include the cost of unsuccessful attempts. This measures input volume. "
        "Actual serving cost also depends on generation length and runtime. These are base models, and "
        "the scorer can reject verbose answers that convey the right information.",
        "## Did the same questions stay correct?",
        "Columns count pairs. **Lost** means only the standard question passed. **Gained** means only the "
        "variant passed. The contrast set changes the intended answer, so both correct requires following "
        "the distinction. The 81 ambiguous or collapsed examples have no unique answer key and are excluded. "
        "The synthetic questions are provisional and share templates. [Inspect their families](../romanian-pairs/README.md).",
    ]
    for key, title in families:
        sections.extend(["### " + title, table(
            ["Model · seed", "Standard", "Variant", "Both correct", "Lost", "Gained", "Neither"],
            [group(name, key) for name in RUNS])])
    sections.extend([
        "### How stable was the accuracy difference?",
        "For the 900 synthetic prompts with unchanged meaning, each row subtracts the reference accuracy "
        "from the first model’s accuracy. We resampled the 90 template families together across models "
        "and wordings 10,000 times. Intervals describe variation across templates within a seed. They "
        "exclude uncertainty about training, the answer key and real-world usage.",
        table(["Model · seed", "Reference · seed", "Change (percentage points)", "95% interval"], changes),
        "## G4 minimal pairs",
        "Each value is a count out of ten reviewed pairs in five mirrored families. The model picks a sentence "
        "by summed log probability or log probability per UTF-8 byte. A flip is any change in preference, "
        "including ties, after removing diacritics. All ten pairs changed and remained valid in both conditions.",
        table(["Model · seed", "Sum", "Stripped", "Flips", "Per byte", "Stripped", "Flips"],
              [grammar(name) for name in RUNS]),
        "The archived reference audit independently recalculates all 82 token-level scoring records published "
        "in [G4 PR #8](https://github.com/Romanian-AI-Initiative/evaluation/pull/8). The seven rows here come "
        "from fresh Rai-150M runs. No Neurograf or Qwen weights were used to produce them.",
        "## Can the model retrieve a room number?",
        "We ask for the first entry in a growing list of numbered files. Each cell shows **correct answers "
        "out of 16 / mean actual input tokens**. Column headings are nominal RAI BPE budgets. Every model "
        "receives the same text at a given budget. Longer lists repeat the same keys with more distractors.",
        table(["Model · seed", *WIDTHS], [context(name) for name in RUNS]),
        "All models failed even on the shortest list. These results cannot establish an effective "
        "context length. The separate [continuation test](../efficiency/README.md#rai-150m-at-four-prompt-lengths) "
        "measures prediction of natural passages.",
    ])
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Raw run directory to validate and archive")
    parser.add_argument("--inputs", type=Path, help="Pinned G4 files for runs written outside their input folder")
    parser.add_argument("--check", action="store_true", help="Compare against checked-in scores and figures")
    args = parser.parse_args()
    saved = REPORT / "scores.json.gz"
    if args.inputs and not args.source:
        parser.error("--inputs requires --source")
    data = archive(args.source, args.inputs) if args.source else read_counts(saved)
    stats = summarize(data)
    if args.source:
        if args.check:
            if read_counts(saved) != data:
                raise ValueError("Raw records differ from the published run")
        else:
            save(saved, data)
    artifacts = {"summary.json": json.dumps(stats, indent=2, allow_nan=False) + "\n",
                 "answers.svg": figure(stats) + "\n", "README.md": markdown(stats)}
    for file, text in artifacts.items():
        path = REPORT / file
        if args.check:
            if path.read_text("utf8") != text:
                raise ValueError(f"{path} differs from saved evidence")
        else:
            path.write_bytes(text.encode())
    print(f"Verified {len(stats)} runs, {sum(r['qa']['n'] for r in stats.values())} scored answers.")


if __name__ == "__main__":
    main()

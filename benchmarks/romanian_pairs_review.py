"""Independent data checks, blinded review sheets and Inference Lab v1 export."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from .common import write
from .g2 import CEDILLA, PLAIN
from .romanian_pairs_data import (
    DATA,
    JOINED_SHA,
    KEYS,
    NUMBER,
    SIDES,
    WORK,
    encode_rows,
    generate,
    pilot,
)

RELATIONS = {"equivalent", "contrast", "ambiguous", "collision"}
PILOT_CASES = {"reg-01", "reg-02", "reg-03", "reg-04", "abbr-02", "abbr-03", "punct-01", "punct-05"}
REVIEW_FIELDS = ("reviewer", "decision", "relation", *KEYS, "comment")
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def validate(rows, include_pilot=False):
    original = list(pilot()) if include_pilot else []
    if rows[: len(original)] != original or len(rows) < 500 + len(original):
        raise ValueError("Expected the selected pilot and at least 500 new probes")
    fields = {"id", "family", "phenomenon", *SIDES, *KEYS, "origin", "relation", "locale", "note"}
    ids, pairs, families = set(), set(), {}
    collapsed = defaultdict(set)
    for i, row in enumerate(rows):
        if row.keys() != fields or any(not isinstance(v, str) or v != v.strip() for v in row.values()):
            raise ValueError(f"Bad fields on line {i + 1}")
        uid, group, topic = (row[k] for k in ("id", "family", "phenomenon"))
        a, b = (row[k] for k in SIDES)
        x, y = (row[k] for k in KEYS)
        label = row["relation"]
        if (
            not all(SLUG.fullmatch(v) for v in (uid, group, topic))
            or uid in ids
            or (i >= len(original) and (row["origin"] != "synthetic" or not uid.startswith(group + "-")))
            or families.setdefault(group, (topic, label)) != (topic, label)
        ):
            raise ValueError(f"Unexpected or duplicate identifier or mixed family at {uid}")
        ids.add(uid)
        pair = frozenset((a, b))
        if (
            not a
            or not b
            or len(pair) < 2
            or pair in pairs
            or any(c in a + b for c in ("\r", "\ufffd", "\\n", "[", "]", "{", "}", "|"))
        ):
            raise ValueError(f"Empty, duplicate or unexpanded pair at {uid}")
        pairs.add(pair)
        if label not in RELATIONS:
            raise ValueError(f"Unknown relation at {uid}")
        if label in ("equivalent", "contrast"):
            if not x or not y or (x == y) != (label == "equivalent") or "?" not in a or "?" not in b:
                raise ValueError(f"Inconsistent answer keys at {uid}")
        elif x or y or not row["note"]:
            raise ValueError(f"Unscored rows need a note and blank keys at {uid}")
        numeric = row["locale"] == "ro-RO"
        if row["locale"] not in ("", "ro-RO") or any(bool(NUMBER.fullmatch(v)) != numeric for v in (x, y)):
            raise ValueError(f"Inconsistent numeric format at {uid}")
        if topic == "cedilla" and a.translate(CEDILLA) != b:
            raise ValueError(f"Non-cedilla change at {uid}")
        if label == "collision":
            if a.translate(PLAIN) != b:
                raise ValueError(f"Not a stripped surface at {uid}")
            collapsed[group, b].add(a)
    if not collapsed or any(len(v) < 2 for v in collapsed.values()):
        raise ValueError("Each collision must have multiple distinct sources within a family")


def load_rows(include_pilot=False):
    blob = ((WORK if include_pilot else DATA) / "pairs.jsonl").read_bytes()
    rows = [json.loads(line) for line in blob.splitlines()]
    validate(rows, include_pilot)
    if include_pilot and hashlib.sha256(blob).hexdigest() != JOINED_SHA:
        raise ValueError("Unexpected joined dataset digest")
    if encode_rows(generate(include_pilot)) != blob:
        raise ValueError("Checked-in JSONL differs from the deterministic expansion")
    return rows


def review_sheet(rows):
    """Shuffle and hide family names, source IDs, keys and proposed labels."""
    counts = Counter(r["variant"] for r in rows)
    sheet = []
    for row in rows:
        digest = hashlib.sha256(encode_rows([row])).hexdigest()
        sheet.append(
            dict(
                item=digest,
                standard=row["standard"],
                variant=row["variant"],
                same_variant=counts[row["variant"]],
                **dict.fromkeys(REVIEW_FIELDS, ""),
            )
        )
    random.Random(20270101).shuffle(sheet)
    return sheet


def check_review(rows, sheet):
    """Check completeness, item identity and agreement. Do not infer reviewer identity."""
    expected = {r["item"]: r for r in review_sheet(rows)}
    gold = {hashlib.sha256(encode_rows([r])).hexdigest(): r for r in rows}
    disagreements = []
    reviewers = set()
    for item in sheet:
        digest = item.get("item")
        ref = expected.pop(digest, None)
        if (
            ref is None
            or item.keys() != ref.keys()
            or any(item[k] != ref[k] for k in ref if k not in REVIEW_FIELDS)
        ):
            raise ValueError("Unknown, stale, modified or repeated review item")
        if any(not isinstance(item[k], str) or item[k] != item[k].strip() for k in REVIEW_FIELDS):
            raise ValueError(f"Invalid review fields at {digest}")
        decision = item["decision"]
        if (
            not item["reviewer"]
            or decision not in ("usable", "revise", "exclude")
            or item["relation"] not in RELATIONS
        ):
            raise ValueError(f"Incomplete review at {digest}")
        if decision != "usable" and not item["comment"]:
            raise ValueError(f"Explain revision or exclusion at {digest}")
        if decision == "usable":
            x, y = (item[k] for k in KEYS)
            if item["relation"] in ("equivalent", "contrast"):
                if not x or not y or (x == y) != (item["relation"] == "equivalent"):
                    raise ValueError(f"Inconsistent reviewed keys at {digest}")
            elif x or y:
                raise ValueError(f"An unanswerable item cannot have keys at {digest}")
        reviewers.add(item["reviewer"])
        row = gold[digest]
        if decision != "usable" or any(item[k] != row[k] for k in ("relation", *KEYS)):
            disagreements.append(row["id"])
    if expected or len(reviewers) != 1:
        raise ValueError("Provide a complete sheet from one named reviewer")
    return {"reviewer": reviewers.pop(), "items": len(sheet), "needs_adjudication": sorted(disagreements)}


def cases(rows, pilot_only=False):
    for row in rows:
        if not row["expected"]:
            continue
        upstream = row["origin"] == "pr4"
        selected = upstream and (row["id"] in PILOT_CASES or row["phenomenon"] == "ocr")
        if pilot_only and not selected:
            continue
        # Upstream make_cases.py assigns MIT only to the 14 prompts it exports.
        license_tag = ("MIT" if selected else "NOASSERTION") if upstream else "Apache-2.0"
        for side, key in zip(SIDES, KEYS, strict=True):
            answer = row[key]
            if row["locale"]:
                value = Decimal(answer.replace(",", "."))
                grader = {
                    "type": "numeric",
                    "expected": int(value) if value == int(value) else float(value),
                    "tolerance": 0,
                    "numberLocale": "ro",
                }
            elif row["family"] == "mix-case":
                grader = {"type": "exact", "expected": answer, "caseSensitive": True}
            else:
                answers = [answer, answer + "."]
                if row["phenomenon"] == "cedilla" and answer.translate(CEDILLA) != answer:
                    answers.extend([answer.translate(CEDILLA), answer.translate(CEDILLA) + "."])
                if row["id"] == "ocr-03":
                    answers.extend(["pe " + answer, "pe " + answer + "."])
                grader = {"type": "normalized_text", "acceptedAnswers": answers, "caseInsensitive": True}
            yield {
                "schemaVersion": "1",
                "corpusVersion": "0.1",
                "caseId": f"ro-pairs-{row['id']}-{side}",
                "caseVersion": 1,
                "language": "ro",
                "title": f"Romanian pair {row['id']} ({side})",
                "category": "mathematics" if row["locale"] else "instruction_following",
                "prompt": "Răspunde doar cu valoarea cerută.\n" + row[side],
                "maxOutputTokens": 128,
                "parameters": {"temperature": 0, "topP": 1, "seed": 107},
                "gradingMode": "deterministic",
                "grader": grader,
                "tags": ["paired", row["origin"], row["phenomenon"], row["relation"]],
                "difficulty": "easy",
                "author": "Dan Stan (source prompt)" if upstream else "RAI SuperBPE synthetic probes",
                "license": license_tag,
                "reviewStatus": "draft_review",
                "createdAt": "2027-01-01",
                "updatedAt": "2027-01-01",
            }


def export(rows, folder: Path, pilot_only=False):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use an empty export directory to avoid mixing case sets")
    count = 0
    for case in cases(rows, pilot_only):
        write(folder / "ro" / (case["caseId"] + ".json"), case)
        count += 1
    return count

"""Build candidate scorecards. Only promote() can write to publication paths."""

from __future__ import annotations

import hashlib
import html

from benchmarks.common import read, sha
from rai_superbpe import DEFAULT, MODELS, display_name
from rai_superbpe.names import RELEASE

from .engine import MODULES, inspect, state_path
from .review import FALLBACK, REFERENCE, REFERENCE_TITLE, TOKENS, entry, fmt
from .store import BUNDLED, checkpoint, digest, encoded, save, valid

PRIMARY = {
    "compression": TOKENS,
    "fallback": FALLBACK,
    "linguistic": "G2 clitic tokens/form",
    "sensitivity": "Rewrites · mean absolute change (tokens)",
    "context": "Public append rollback (%)",
    "parallel": "WMT16 Romanian tokens",
    "domains": "Heldout tokens",
    "multilingual": "FLORES-200 pooled tokens",
    "runtime": "CPU encode MB/s",
    "quality": "Proxy bits/byte",
    "gpu": "150M decode c1 projected public words/s",
    "integration": "Transformers ID parity (%)",
}
LINK = "https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/reports/candidates/"
RATE_LABELS = {
    "ro_fr": "Romanian tokens/word",
    "en_fr": "English tokens/word",
    "ro_cr": "Romanian characters/token",
    "en_cr": "English characters/token",
    "gap_pct": "Romanian vs English token gap (%)",
    "to_pct": "Token overhead per word (%)",
}
START = "<!-- benchmark-candidates -->"
END = "<!-- /benchmark-candidates -->"


def leaderboard(name, result, metric):
    """Use only the references measured on this metric. Equal scores share a rank."""
    rows = {k: row[metric] for k, row in result["references"].items() if metric in row}
    if name in BUNDLED:
        label = display_name(BUNDLED[name])
        rows.pop(label, None)
        if BUNDLED[name] == RELEASE:
            rows.pop("RAI BPE 96k (released)", None)
    if name in rows:
        rows[f"{name} (published)"] = rows.pop(name)
    value = result["metrics"][metric]
    rows[name] = value
    sign = 1 if metric in result["lower"] else -1
    ordered = sorted(rows.items(), key=lambda pair: (sign * pair[1], pair[0] != name, pair[0]))
    ranking = []
    for pos, (key, score) in enumerate(ordered, 1):
        rank = pos if not ranking or ranking[-1][2] != score else ranking[-1][0]
        ranking.append((rank, key, score))
    return ranking


def chart(name, metric, rows, lower):
    """A zero-based bar chart for nonnegative measures with a matched reference field."""
    selected = [r for i, r in enumerate(rows) if i < 6 or r[1] in (name, REFERENCE, "RAI BPE 96k (released)")]
    height = 114 + 40 * len(selected) + (28 if metric == FALLBACK else 0)
    title = html.escape(metric)
    candidate = display_name(BUNDLED[name]) if name in BUNDLED else name
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" viewBox="0 0 1060 {height}" role="img">',
        f"<title>{title} for {html.escape(candidate)} and selected comparisons</title>",
        '<rect width="100%" height="100%" fill="#f7fafc" rx="14"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#162e47">',
        f'<text x="26" y="35" font-size="22" font-weight="bold">{title}</text>',
        (
            f'<text x="26" y="62" font-size="15">Top six and selected comparisons · {len(rows)} entries · '
            f"{'Lower' if lower else 'Higher'} is better · Ties share a rank</text>"
        ),
    ]
    maximum = max(x[-1] for x in selected) or 1
    for i, (rank, key, value) in enumerate(selected):
        y = 93 + 40 * i
        color = "#097762" if key == name else "#6d88ae"
        label = candidate if key == name else key
        font_size = 13 if len(label) > 55 else 14
        text = label if len(label) <= 72 else label[:71] + "…"
        svg.extend(
            [
                f'<g transform="translate(0 {y})" font-size="14"><title>{html.escape(label)}</title>',
                f'<text x="26" y="5" fill="#526982">{rank}</text>',
                f'<text x="64" y="5" font-size="{font_size}">{html.escape(text)}</text>',
                f'<rect x="588" y="-10" width="{310 * value / maximum:.3f}" height="20" rx="4" fill="{color}"/>',
                f'<text x="1032" y="5" text-anchor="end" font-weight="bold">{fmt(value)}</text></g>',
            ]
        )
    if metric == FALLBACK:
        svg.append(
            f'<text x="26" y="{height - 20}" font-size="15">Unknown IDs are excluded. '
            "Check unknown IDs and decoding losses alongside fallback.</text>"
        )
    return "\n".join([*svg, "</g></svg>", ""])


def intervals(suite, extra):
    if suite == "compression" and extra.get("paired"):
        for key in (REFERENCE, "RAI BPE 96k (released)"):
            row = extra["paired"].get(key)
            if row:
                yield f"Token savings vs {key} (%)", [row["savings_pct"], *row["ci95"]]
    elif suite == "sensitivity" and "rewrites" in extra:
        for key, label in (("rewrites", "450 pairs"), ("without_cedilla", "405 pairs")):
            row = extra[key]["intervals"]
            yield f"{label} · absolute change (tokens)", row["absolute"]
            yield f"{label} · change in tokens per word (%)", row["overhead_pp"]
    elif suite == "parallel":
        for key, row in extra.items():
            yield f"{key} · Romanian vs English token gap (%)", row["gap"]
        for key, triple in extra.get("FLORES+", {}).get("rates", {}).items():
            if key != "gap_pct":
                yield f"FLORES+ · {RATE_LABELS[key]}", triple
    elif suite == "fallback" and "forms" in extra:
        yield FALLBACK, extra["forms"]["normalised"]["macro_fallback_pct"]
    elif suite == "quality" and extra.get("paired_delta"):
        paired = extra["paired_delta"]
        yield (
            f"Bits/byte difference vs {paired['reference']}",
            [
                paired["delta_bpb"],
                *paired["paired_windows_ci95"],
            ],
        )


def scorecard(name, suite, data):
    result = data["result"]
    metrics = result["metrics"]
    metric = PRIMARY.get(suite, next(iter(metrics)))
    rows = leaderboard(name, result, metric)
    ref = result["references"].get(REFERENCE, {})
    lines = [f"# {entry(name)} · {suite}", "", *[note + "\n" for note in result.get("notes", [])]]
    files = {f"{suite}.json": encoded(data)}
    if len(rows) > 1 and min(x[-1] for x in rows) >= 0:
        files[f"{suite}.svg"] = chart(name, metric, rows, metric in result["lower"]).encode()
        lines.extend([f"![{metric}]({suite}.svg)", ""])
    lines += [f"| Metric | Candidate | Archived {REFERENCE_TITLE} | Rank |", "|---|---:|---:|---:|"]
    for key, value in metrics.items():
        field = leaderboard(name, result, key)
        rank = next(i for i, k, v in field if k == name)
        label = f"{rank} / {len(field)}" if len(field) > 1 else "—"
        arrow = "↓" if key in result["lower"] else "↑"
        lines.append(f"| {key} {arrow} | {fmt(value)} | {fmt(ref.get(key))} | {label} |")
    ci = list(intervals(suite, result.get("details", {})))
    if ci:
        lines += ["", "| Paired statistic | Estimate | 95% interval |", "|---|---:|---:|"]
        for title, (estimate, lo, hi) in ci:
            lines.append(f"| {title} | {fmt(estimate)} | {fmt(lo)} to {fmt(hi)} |")
    details = result.get("details", {})
    tests = details.get("tests") or details.get("FLORES+", {}).get("tests")
    if tests:
        first = next(iter(tests.values()))
        lines += [
            "",
            f"### Paired tests by {first['unit']}",
            "",
            (
                "Friedman compares distinct score columns across the field. Wilcoxon compares the candidate "
                f"with {REFERENCE_TITLE}. Each test family uses a separate Bonferroni correction across this table."
            ),
            "",
            "| Measure | Blocks | Distinct columns | Friedman adjusted p | Wilcoxon adjusted p |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, row in tests.items():
            test = row["friedman"]
            key = RATE_LABELS.get(key, key)
            lines.append(
                f"| {key} | {test['n']} | {test['k']} | {test['p_adj']} | {row['wilcoxon']['p_adj']} |"
            )
    if len(rows) > 1:
        lines += ["", f"## {metric}", "", f"| Rank | Entry | {metric} |", "|---:|---|---:|"]
        for rank, key, value in rows:
            text = f"**{entry(name)}**" if key == name else key
            lines.append(f"| {rank} | {text} | {fmt(value)} |")
    lines += [
        "",
        f"[Full results, comparison values and input hashes]({suite}.json) · [Summary](README.md)",
        "",
    ]
    files[f"{suite}.md"] = "\n".join(lines).encode()
    return files


def pages(name, fingerprint, results, smoke=False, missing=()):
    lines = [
        f"# {entry(name)} · {'smoke sample' if smoke else 'checkpoint evaluation'}",
        "",
        f"Checkpoint SHA-256 `{fingerprint}`",
        "",
        (
            "Ranks use the available comparisons for each metric. Ties share the same position. "
            "A dash indicates missing comparison data."
        ),
        "",
        f"| Suite | Main measure | Candidate | Archived {REFERENCE_TITLE} |",
        "|---|---|---:|---:|",
    ]
    files = {}
    for suite in MODULES:
        if suite not in results:
            continue
        data = results[suite]
        result = data["result"]
        files.update(scorecard(name, suite, data))
        metric = PRIMARY.get(suite, next(iter(result["metrics"])))
        value = result["metrics"][metric]
        ref = result["references"].get(REFERENCE, {}).get(metric)
        lines.append(f"| [{suite}]({suite}.md) | {metric} | {fmt(value)} | {fmt(ref)} |")
    if missing:
        lines += ["", "Excluded pending a successful rerun of " + ", ".join(sorted(missing)) + "."]
    files["README.md"] = ("\n".join(lines) + "\n").encode()
    return files


def report(home, name, inputs, smoke=False, changed=False):
    fingerprint, results, states = inspect(home, name, inputs, smoke)
    base = state_path(home, name, smoke).parent / ("smoke-report" if smoke else "report")
    files = pages(name, fingerprint, results, smoke, states.keys() - results.keys())
    # Remove only obsolete generated files under this experiment, e.g. after invalidation.
    for suite in MODULES:
        for ext in ("json", "md", "svg"):
            filename = f"{suite}.{ext}"
            if filename not in files:
                (base / filename).unlink(missing_ok=True)
    for filename, data in files.items():
        if save(base / filename, data) or not changed:
            print(base / filename)
    return bool(results)


def comparison(snapshots, prefix):
    lines = ["| Evaluated checkpoint | Romanian tokens ↓ | G2 byte fallback ↓ |", "|---|---:|---:|"]
    default = next(iter(snapshots.values()))["reference"]
    lines.append(f"| {REFERENCE_TITLE} | {fmt(default['tokens'])} | {fmt(default['fallback'])}% |")
    for name, row in sorted(snapshots.items(), key=lambda item: item[1]["tokens"]):
        lines.append(
            f"| [`{name}`]({prefix}{name}/README.md) | {fmt(row['tokens'])} | {fmt(row['fallback'])}% |"
        )
    return "\n".join(lines)


def promote(root, snapshot):
    """Stage a reviewed scorecard, never mutate checkpoint data or frozen study rosters."""
    name = valid(snapshot["name"])
    dest = root / "reports/candidates"
    index = dest / "index.json"
    registry = read(index) if index.is_file() else {"candidates": {}, "generated": {}}
    snapshots = registry["candidates"]
    if name.lower() in {"index.json", "readme.md"}:
        raise ValueError(f"Reserved report filename: {name}")
    if name in BUNDLED or snapshot["checkpoint"] == checkpoint(MODELS / DEFAULT):
        raise ValueError("The published tokenizer is already a reference")
    for key, row in snapshots.items():
        valid(key)
        if key != name and (key.lower() == name.lower() or row["checkpoint"] == snapshot["checkpoint"]):
            raise ValueError(f"Duplicate checkpoint or name already promoted under {key}")
        if key == name and row["checkpoint"] != snapshot["checkpoint"]:
            raise ValueError("Choose a new experiment name to retain the previous promoted checkpoint")
    results = snapshot["results"]
    scores = results["compression"]["result"]["metrics"]
    reference = {
        "tokens": results["compression"]["result"]["references"][REFERENCE][TOKENS],
        "fallback": results["fallback"]["result"]["references"][REFERENCE][FALLBACK],
    }
    if any(row["reference"] != reference for key, row in snapshots.items() if key != name):
        raise ValueError("The reference changed. Re-evaluate the promoted checkpoints together.")
    snapshots[name] = {
        "checkpoint": snapshot["checkpoint"],
        "limits": snapshot["limits"],
        "reference": reference,
        "tokens": scores[TOKENS],
        "fallback": results["fallback"]["result"]["metrics"][FALLBACK],
    }
    files = {dest / name / file: body for file, body in pages(name, snapshot["checkpoint"], results).items()}
    intro = (
        "### Additional evaluated checkpoints\n\n"
        f"These experiments use the same public Romanian documents and G2 corpus as {REFERENCE_TITLE}. "
        "The default tokenizer is unchanged.\n\n"
    )
    files[dest / "README.md"] = (intro + comparison(snapshots, "") + "\n").encode()
    # Preflight the complete change before writing. Never replace unowned Markdown.
    for path, data in files.items():
        key = path.relative_to(root).as_posix()
        if path.exists() and sha(path) != registry["generated"].get(key):
            raise ValueError(f"Preserving edits to {path}")
        registry["generated"][key] = hashlib.sha256(data).hexdigest()
    for document, prefix in (
        (root / "README.md", "reports/candidates/"),
        (root / "deployment/huggingface/model-card.md", LINK),
    ):
        text = document.read_text(encoding="utf-8")
        if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
            raise ValueError(f"Missing or ambiguous promotion section in {document}")
        before, inside = text.split(START)
        old, after = inside.split(END)
        key = document.relative_to(root).as_posix()
        if old.strip() and digest(old) != registry["generated"].get(key):
            raise ValueError(f"Preserving manual edits to {document}")
        section = "\n" + intro + comparison(snapshots, prefix) + "\n"
        registry["generated"][key] = digest(section)
        files[document] = (before + START + section + END + after).encode()
    files[index] = encoded(registry)
    for path, body in files.items():
        save(path, body)
    print(f"Wrote {dest / name} in the working tree. Review the diff before publishing.")

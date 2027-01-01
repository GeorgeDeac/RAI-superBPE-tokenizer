"""Audit vocabulary use from archived ID counts or re-encode the pinned CPU panels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from rai_superbpe import (
    B96,
    EXTERNAL,
    MODELS,
    REGIONAL,
    UNICODE,
    SuperBPE,
    load,
    load_path,
    normalize,
)
from rai_superbpe.names import COVERAGE, RELEASE, label_for

from .common import (
    EXPERIMENT,
    PUBLIC,
    ROOT,
    domains,
    read,
    report_name,
    sha,
    texts,
    write,
)
from .compare_common import decode, encode, get_tokenizer, name, short, unknown_ids
from .coverage_domains import HELDOUT, REGIONAL_LANGUAGES, flores
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel import PARENT
from .parallel_inputs import LOCK, REFS
from .proxy import Protocol, sample_inputs

REPORT = ROOT / "reports/utilization"
ALPHA = 2.5
LOCAL = (REGIONAL, UNICODE, COVERAGE[0], B96, PARENT, RELEASE)
REFERENCES = (
    "neurograf-80k",
    "rai-300m-bpe-32k",
    "salamandra-2b-256k",
    "eurollm-9b",
    "ergo",
    "gemma4",
    "o200k",
)
ROSTER = (*LOCAL, *REFERENCES)
LANGUAGES = {
    "ron_Latn": "Romanian",
    "eng_Latn": "English",
    **REGIONAL_LANGUAGES,
    "arb_Arab": "Standard Arabic",
    "hin_Deva": "Hindi",
    "zho_Hans": "Simplified Chinese",
}
DOCUMENTS = {"wiki": "Wikipedia", "books": "Books", "legal": "Legal", **HELDOUT}
POOLS = {"public": PUBLIC, "supplement": tuple(HELDOUT), "regional": tuple(REGIONAL_LANGUAGES)}
PANELS = (*DOCUMENTS, *LANGUAGES, "clean", "train", "lookups")
STAGES = {
    80000: "First stage",
    96000: "Learned pairs",
    96512: "Unicode coverage",
    97792: "Extra Unicode",
    98304: "Regional pairs",
}


def source_inputs(inputs, extra, train):
    """Match the historical windows, including the seed's evaluation draws before training."""
    locked = read(ROOT / "data/training.json")["holdout_sha256"]
    for key in DOCUMENTS:
        path = (ROOT / "data/public" if key in PUBLIC else extra) / (key + ".jsonl")
        if sha(path) != locked[path.name]:
            raise ValueError(f"Different evaluation file for {key}")
    docs = domains(extra)
    translations = flores(inputs / "flores.tgz")
    docs.update({key: translations[key] for key in LANGUAGES})
    corpus = {key: docs[key] for key in (*PUBLIC, "web")}
    windows, meta = sample_inputs(corpus, texts(train), Protocol())
    if meta != read(EXPERIMENT / "proxy.json")["inputs"]:
        raise ValueError("Wrong training or evaluation windows")
    docs["clean"] = [s for key in corpus for s in windows[key]]
    training = set(windows["train"])
    if any(normalize(s) in training for rows in docs.values() for s in rows):
        raise ValueError("A training window equals an evaluation record")
    docs["train"] = windows["train"]
    return docs


def sources(docs):
    return {
        key: {
            "n": len(rows),
            "nbytes": sum(len(s.encode()) for s in rows),
            "sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
        }
        for key, rows in docs.items()
    }


def inventory(tok):
    """Keep actual IDs, removing only the tokenizer's declared controls."""
    if isinstance(tok, (SuperBPE, Tokenizer)):
        base = getattr(tok, "base", tok)
        if base.truncation or base.padding:
            raise ValueError("Disable tokenizer truncation and padding")
        ids = set(tok.get_vocab().values())
        special = sorted(i for i, t in base.get_added_tokens_decoder().items() if t.special)
    else:
        # parallel_inputs builds an ordinary-only o200k encoding from verified ranks.
        ids = set(tok._mergeable_ranks.values())
        special = []
    if not ids or min(ids) != 0 or max(ids) + 1 != len(ids) or not set(special) <= ids:
        raise ValueError("Expected contiguous IDs with known controls")
    return len(ids), special


def checkpoint_hash(key):
    if key in REFS:
        return REFS[key]["sha256"]
    if key in EXTERNAL:
        return EXTERNAL[key]["sha256"]
    folder = MODELS / key
    return sha(folder / ("manifest.json" if (folder / "manifest.json").exists() else "tokenizer.json"))


def measure_one(tok, docs, digest):
    size, special = inventory(tok)
    counts = np.zeros((len(PANELS), size), dtype="<u4")
    unknown = unknown_ids(tok)
    diagnostics = {}
    for i, key in enumerate(PANELS[:-1]):
        rows = docs[key]
        changed = failed = unk = 0
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            sequences = encode(tok, batch)
            for doc, ids in zip(batch, sequences, strict=True):
                if not ids or min(ids) < 0 or max(ids) >= size:
                    raise ValueError(f"Invalid content IDs in {key}")
                recovered = decode(tok, ids)
                if recovered != doc:
                    changed += 1
                    failed += normalize(recovered) != normalize(doc)
                if unknown:
                    unk += sum(t in unknown for t in ids)
                # Repeated positions must accumulate, even within a single document.
                np.add.at(counts[i], ids, 1)
                if key == "train":
                    np.add.at(counts[-1], ids[:-1], 1)
        if counts[i, special].any():
            raise ValueError(f"Declared control in {key}")
        diagnostics[key] = {"changed": changed, "failures": failed, "unknown": unk}
    info = {
        "checkpoint_sha256": digest,
        "size": size,
        "controls": special,
        "diagnostics": diagnostics,
        "counts_sha256": hashlib.sha256(counts.tobytes()).hexdigest(),
    }
    return info, counts


def measure(args):
    docs = source_inputs(args.inputs, args.extra_domains, args.train)
    meta = {
        "panels": list(PANELS),
        "flores_sha256": LOCK["archives"]["flores"]["sha256"],
        "sources": sources(docs),
        "models": {},
    }
    data = {}
    if args.extra_checkpoint:
        saved, data = archive(REPORT)
        if saved["sources"] != meta["sources"]:
            raise ValueError("Extra checkpoint needs the same raw inputs as the frozen comparison")
        meta["models"] = saved["models"]
        path = args.extra_checkpoint
        tok = load_path(path)
        if path.is_dir():
            path /= "manifest.json" if isinstance(tok, SuperBPE) else "tokenizer.json"
        meta["models"]["extra"], data["extra"] = measure_one(tok, docs, sha(path))
    else:
        for index, key in enumerate(ROSTER, 1):
            print(f"{index}/{len(ROSTER)} {name(key)}", flush=True)
            tok = get_tokenizer(key, args.external_dir, args.inputs)
            meta["models"][key], data[key] = measure_one(tok, docs, checkpoint_hash(key))
            del tok
    return meta, data


def archive(folder):
    meta = read(folder / "sources.json")
    with np.load(folder / "counts.npz", allow_pickle=False) as arrays:
        return meta, dict(arrays)


def validate(meta, data):
    if (
        meta["panels"] != list(PANELS)
        or meta["flores_sha256"] != LOCK["archives"]["flores"]["sha256"]
        or set(meta["sources"]) != set(PANELS[:-1])
        or data.keys() != meta["models"].keys()
        or set(data) not in (set(ROSTER), set(ROSTER) | {"extra"})
    ):
        raise ValueError("Panel or model roster changed")
    for lang in LANGUAGES:
        if meta["sources"][lang]["n"] != 2009:
            raise ValueError(f"Incomplete FLORES panel for {lang}")
    public = read(ROOT / "reports/public.json")
    proxy = read(EXPERIMENT / "proxy.json")
    if meta["sources"]["train"] != proxy["inputs"]["train"]:
        raise ValueError("Different proxy training windows")
    if (meta["sources"]["clean"]["n"], meta["sources"]["clean"]["nbytes"]) != (256, 93176):
        raise ValueError("Different clean evaluation sample")
    runs = proxy["models"].copy()
    for part in ("default", "coverage"):
        runs.update(read(ROOT / f"reports/{part}/proxy.json")["models"])
    for key, array in data.items():
        spec = meta["models"][key]
        controls = spec["controls"]
        if (
            array.dtype != "<u4"
            or array.shape != (len(PANELS), spec["size"])
            or hashlib.sha256(array.tobytes()).hexdigest() != spec["counts_sha256"]
            or (key != "extra" and spec["checkpoint_sha256"] != checkpoint_hash(key))
            or controls != sorted(set(controls))
            or any(not 0 <= t < spec["size"] for t in controls)
            or (key in LOCAL and controls != list(range(128)))
            or array[:, controls].any()
            or not array.sum(axis=1).all()
        ):
            raise ValueError(f"Invalid ID counts or identity for {key}")
        row = dict(zip(PANELS, array, strict=True))
        train, lookups = row["train"], row["lookups"]
        if np.any(lookups > train) or int((train - lookups).sum()) != meta["sources"]["train"]["n"]:
            raise ValueError(f"Input and target counts differ by more than window endings for {key}")
        if key in LOCAL:
            if any(run["tokens"] != train.sum() for run in runs[report_name(key)]["runs"]):
                raise ValueError(f"Training target total differs for {key}")
            if any(d["failures"] or d["unknown"] for d in spec["diagnostics"].values()):
                raise ValueError(f"Invalid local round trip for {key}")
        if key in public["models"]:
            for part in PUBLIC:
                ref = public["models"][key]["domains"][part]
                if row[part].sum() != ref["tokens"] or np.count_nonzero(row[part]) != ref["active"]:
                    raise ValueError(f"Public counts differ for {key} {part}")
    with (ROOT / "reports/leaderboards/domains.csv").open(encoding="utf-8") as file:
        for record in csv.DictReader(file):
            key, panel = record["model"], record["domain"]
            if key in data and panel in PANELS:
                total = data[key][PANELS.index(panel)].sum()
                diag = meta["models"][key]["diagnostics"][panel]
                if total != int(record["tokens"]) or diag["failures"] != int(record["failures"]):
                    raise ValueError(f"Domain counts differ for {key} {panel}")


def distribution(counts):
    """Plug-in unigram entropies in bits. The caller has removed special IDs."""
    values = np.asarray(counts)
    if values.ndim != 1 or values.dtype.kind not in "ui" or np.any(values < 0) or not values.any():
        raise ValueError("Expected nonnegative integer counts with positive total")
    values = np.sort(values.astype(np.int64))
    size, total = len(values), int(values.sum())
    positive = values[values > 0]
    seen = len(positive)
    p = positive / total
    shannon = -float(np.sum(p * np.log2(p)))
    renyi = math.log2(float(np.sum(p**ALPHA))) / (1 - ALPHA)
    ranks = 2 * np.arange(1, size + 1) - size - 1
    head = math.ceil(size / 100)
    return {
        "tokens": total,
        "content_ids": size,
        "seen": seen,
        "used_pct": 100 * seen / size,
        "unseen": size - seen,
        "singletons": int((positive == 1).sum()),
        "rare_1_9": int((positive < 10).sum()),
        "rare_tokens": int(positive[positive < 10].sum()),
        "at_least_100": int((positive >= 100).sum()),
        "shannon_bits": shannon,
        "effective_shannon": 2**shannon,
        "renyi_bits": renyi,
        "effective_renyi": 2**renyi,
        "renyi_observed": renyi / math.log2(seen) if seen > 1 else None,
        "renyi_capacity": renyi / math.log2(size) if size > 1 else None,
        "gini": int(ranks @ values) / (size * total),
        "top_1pct_ids": head,
        "top_1pct_mass_pct": 100 * int(values[-head:].sum()) / total,
    }


def pooled(matrix):
    rows = dict(zip(PANELS, matrix, strict=True))
    for pool, members in POOLS.items():
        rows[pool] = np.sum([rows[key] for key in members], axis=0, dtype=np.int64)
    return rows


def metrics(meta, data):
    rows = {}
    for key, counts in data.items():
        spec = meta["models"][key]
        valid = np.ones(spec["size"], dtype=bool)
        valid[spec["controls"]] = False
        panels = pooled(counts)
        for panel, vector in panels.items():
            members = POOLS.get(panel, ("train" if panel == "lookups" else panel,))
            sources_used = [meta["sources"][part] for part in members]
            diagnostics = [spec["diagnostics"][part] for part in members]
            result = dict(
                model=key,
                tokenizer="Extra checkpoint" if key == "extra" else name(key),
                panel=panel,
                records=sum(r["n"] for r in sources_used),
                utf8_bytes=sum(r["nbytes"] for r in sources_used),
                vocabulary=spec["size"],
                controls=len(spec["controls"]),
                **distribution(vector[valid]),
            )
            for field in ("changed", "failures", "unknown"):
                result[field] = sum(r[field] for r in diagnostics)
            if panel not in ("train", "lookups"):
                for source in ("train", "lookups"):
                    exposures = panels[source]
                    result[f"zero_{source}_tokens"] = int(vector[exposures == 0].sum())
                    result[f"under_10_{source}_tokens"] = int(vector[exposures < 10].sum())
            rows[key, panel] = result
    return rows


def prefixes(counts, rules, cutoff, sizes):
    """Undo ranked binary merges from highest ID down. A pair may repeat its child."""
    current = counts.astype(np.int64)
    if current.shape[-1] != cutoff + len(rules) or min(sizes) < cutoff or max(sizes) > len(current):
        raise ValueError("Invalid nested vocabulary")
    stop = len(current)
    for size in sorted(sizes, reverse=True):
        for i in range(stop - 1, size - 1, -1):
            left, right = rules[i - cutoff]
            current[left] += current[i]
            current[right] += current[i]
        stop = size
        yield size, current[:size].copy()


def nested(data):
    """Only the fixed SuperBPE B rank order is eligible for a marginal rate."""
    tok = load(REGIONAL)
    contrasts, blocks = {}, {}
    base, unicode = pooled(data[B96]), pooled(data[UNICODE])
    for panel, counts in pooled(data[REGIONAL]).items():
        start = 128
        for end, label in STAGES.items():
            subset = counts[start:end]
            blocks[panel, end] = {
                "panel": panel,
                "block": label,
                "start": start,
                "stop": end,
                "ids": len(subset),
                "seen": int(np.count_nonzero(subset)),
                "rare_1_9": int(np.count_nonzero((subset > 0) & (subset < 10))),
                "tokens": int(subset.sum()),
            }
            start = end
        # The last content token changes with segmentation. Recover complete encodings only.
        if panel == "lookups":
            continue
        limits = (*STAGES, 84000, 88000, 92000)
        versions = dict(prefixes(counts, tok.rules, tok.cutoff, limits))
        if not (
            np.array_equal(versions[96000], base[panel]) and np.array_equal(versions[96512], unicode[panel])
        ):
            raise ValueError(f"Unmatched earlier checkpoint on {panel}")
        for lo, hi in pairwise(sorted(limits)):
            before, after = int(versions[lo].sum()), int(versions[hi].sum())
            saved = before - after
            contrasts[panel, hi] = {
                "panel": panel,
                "before_ids": lo,
                "after_ids": hi,
                "added": hi - lo,
                "before_tokens": before,
                "after_tokens": after,
                "saved": saved,
                "saved_per_1000": 1000 * saved / (hi - lo),
                "saved_pct_per_1000": 100000 * saved / ((hi - lo) * before),
                "new_ids_seen": int(np.count_nonzero(versions[hi][lo:])),
                "new_id_tokens": int(versions[hi][lo:].sum()),
            }
    return contrasts, blocks


def figure_label(key):
    if key == "extra":
        return "Extra checkpoint"
    return label_for(key).title if key == B96 else short(key)


def overview_figure(rows):
    models = [key for key, panel in rows if panel == "public"]
    bottom = 155 + 36 * len(models)
    chart = Chart(
        bottom + 76,
        "Vocabulary use on public Romanian text",
        "Share of content IDs seen, Shannon effective vocabulary and capacity-normalized Rényi efficiency.",
    )
    chart.label(30, 43, "Vocabulary use on public Romanian text", 27, INK, 700)
    chart.label(
        30, 73, "3,126 documents   /   Wikipedia, books and legal text   /   special IDs excluded", 17, MUTED
    )
    for x, label, anchor in [
        (30, "Tokenizer", "start"),
        (315, "Content IDs seen", "start"),
        (704, "Effective IDs", "end"),
        (754, "Rényi efficiency", "start"),
    ]:
        chart.label(x, 118, label, 17, INK, 650, anchor)
    for i, key in enumerate(models):
        y = 154 + 36 * i + (12 if i >= len(LOCAL) else 0)
        row = rows[key, "public"]
        if i == len(LOCAL):
            chart.box(28, y - 25, 984, 1, "#bdccd6")
        if key == REGIONAL:
            chart.box(16, y - 17, 1008, 34, "#e1f1ed", 6)
        chart.label(30, y + 6, figure_label(key), 17, INK, 650 if key == REGIONAL else 500)
        chart.label(704, y + 6, f"{row['effective_shannon']:,.0f}", 17, INK, 600, "end")
        for x, w, fraction, fmt, color in [
            (315, 172, row["used_pct"] / 100, ".1%", BLUE),
            (754, 177, row["renyi_capacity"], ".4f", PINE),
        ]:
            chart.box(x, y - 7, w, 14, "#dce6ed", 3)
            chart.box(x, y - 7, w * fraction, 14, color, 3)
            chart.label(x + w + 76, y + 6, format(fraction, fmt), 16, color, 650, "end")
    chart.label(
        30,
        bottom + 19,
        "Effective IDs use Shannon entropy. Rényi efficiency uses order 2.5 and all content IDs.",
        16,
        MUTED,
    )
    chart.label(
        30,
        bottom + 46,
        "Both bars run from zero to one. A small vocabulary can have high coverage even with uneven use.",
        16,
        MUTED,
    )
    return chart.svg()


def exposure_figure(rows, blocks):
    chart = Chart(
        638,
        "Training exposure per embedding row",
        "Rows grouped by input lookup count across 4,096 decoder training windows, without controls.",
    )
    chart.label(30, 43, "Which rows did the decoder look up?", 27, INK, 700)
    chart.label(
        30,
        73,
        "Romanian training only   /   4,096 windows   /   1,571,728 bytes   /   one pass per seed",
        17,
        MUTED,
    )
    colors = ("#d5e0e7", "#5683bc", PINE)
    for x, color, label in zip(
        (30, 295, 535), colors, ("Zero lookups", "1–9 lookups", "10+ lookups"), strict=True
    ):
        chart.box(x, 98, 18, 18, color)
        chart.label(x + 27, 113, label, 16, INK, 600)
    chart.label(1006, 113, "Rows with ≥1 lookup", 16, INK, 600, "end")

    def bar(y, label, total, seen, rare):
        chart.label(30, y + 6, label, 17, INK, 600)
        x = 326.0
        for n, color in zip((total - seen, rare, seen - rare), colors, strict=True):
            width = 431 * n / total
            if n:
                chart.box(round(x, 2), y - 10, width, 20, color, 0)
            x += width
        chart.label(1006, y + 6, f"{seen:,} / {total:,}   ·   {seen / total:.1%}", 16, INK, 600, "end")

    for i, key in enumerate(LOCAL):
        row = rows[key, "lookups"]
        bar(152 + 36 * i, figure_label(key), row["content_ids"], row["seen"], row["rare_1_9"])
    chart.box(28, 361, 984, 1, "#bdccd6")
    chart.label(30, 396, "SuperBPE B Unicode + regional by vocabulary component", 20, INK, 650)
    for i, (limit, label) in enumerate(STAGES.items()):
        row = blocks["lookups", limit]
        bar(431 + 36 * i, label, row["ids"], row["seen"], row["rare_1_9"])
    chart.label(
        30,
        617,
        "Each bar covers all content IDs in that row. The final target of each window is never fed back.",
        16,
        MUTED,
    )
    return chart.svg()


def marginal_figure(contrasts):
    groups = [
        ("public", "Romanian public"),
        ("supplement", "Four held-out domains"),
        ("regional", "Five regional languages"),
    ]
    chart = Chart(
        541,
        "Token savings per 1,000 added entries",
        "Adjacent prefixes of SuperBPE B Unicode + regional, with separate scales by corpus.",
    )
    chart.label(30, 42, "Where do extra vocabulary entries save tokens?", 26, INK, 700)
    chart.label(
        30,
        73,
        "Percent of previous tokens saved per 1,000 added entries   /   each column has its own scale",
        16,
        MUTED,
    )
    chart.label(30, 124, "Vocabulary size", 17, INK, 650)
    for i, (group, title) in enumerate(groups):
        x = 248 + 264 * i
        chart.label(x, 124, title, 17, INK, 650)
        points = [r for (panel, _), r in contrasts.items() if panel == group]
        peak = max(r["saved_pct_per_1000"] for r in points)
        for j, r in enumerate(points):
            y = 167 + j * 47
            value = r["saved_pct_per_1000"]
            color = PINE if r["after_ids"] == 98304 else GOLD if r["after_ids"] > 96000 else BLUE
            if not i:
                chart.label(30, y + 6, f"{r['before_ids']:,} → {r['after_ids']:,}", 17, INK, 500)
            chart.box(x, y - 9, 144, 18, "#dce6ed", 3)
            chart.box(x, y - 9, 144 * value / peak, 18, color, 3)
            chart.label(x + 231, y + 6, f"{value:.3f}%", 16, color, 650, "end")
    for x, color, label in [
        (30, BLUE, "Learned pairs"),
        (278, GOLD, "Unicode additions"),
        (541, PINE, "Regional pairs"),
    ]:
        chart.box(x, 478, 16, 16, color)
        chart.label(x + 24, 492, label, 16, INK, 600)
    chart.label(
        30,
        523,
        "SuperBPE B Unicode + regional   /   fixed merge order   /   normalized rates are local to each step",
        16,
        MUTED,
    )
    return chart.svg()


def csv_text(records):
    buffer = io.StringIO(newline="")
    fields = dict.fromkeys(k for row in records for k in row)
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})
    return buffer.getvalue()


def table(head, rows):
    def line(fields):
        return "| " + " | ".join(str(v) for v in fields) + " |"

    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1)), *map(line, rows)])


def summary(rows, contrasts, blocks):
    public = [r for (key, panel), r in rows.items() if panel == "public"]
    main, rai = rows[REGIONAL, "public"], rows[RELEASE, "public"]
    body = [
        "# How much of the vocabulary gets used?",
        (
            "[Method and replay](../../docs/utilization.md) · [All panels](metrics.csv) · "
            "[Components](components.csv) · [Matched prefixes](marginal.csv) · [Sources](sources.json)"
        ),
        (
            f"**SuperBPE B Unicode + regional** used {main['seen']:,} distinct content IDs on 3,126 "
            f"Romanian documents, {main['seen'] - rai['seen']:,} more than RAI BPE 96k, while emitting "
            f"{1 - main['tokens'] / rai['tokens']:.2%} fewer tokens. Its most frequent 1% of content IDs "
            f"accounted for {main['top_1pct_mass_pct']:.2f}% of tokens, compared with {rai['top_1pct_mass_pct']:.2f}% "
            "for RAI BPE 96k. The training replay below measures how often the decoder looked up each row."
        ),
        "![Public vocabulary coverage, effective size and Rényi efficiency](utilization.svg)",
        "## Romanian Wikipedia, books and legal text",
        (
            f"All rows encode the same {main['utf8_bytes']:,} UTF-8 bytes. Content IDs exclude declared controls. "
            "Unused and rare counts apply only to this sample. Rare means one through nine occurrences. "
            "The top 1% column gives the share of emitted tokens held by the most frequent 1% of content IDs."
        ),
        table(
            ["Tokenizer", "Tokens", "Content IDs", "Used", "Unused", "Rare", "Top 1%"],
            [
                [
                    r["tokenizer"],
                    f"{r['tokens']:,}",
                    f"{r['content_ids']:,}",
                    f"{r['used_pct']:.2f}%",
                    f"{r['unseen']:,}",
                    f"{r['rare_1_9']:,}",
                    f"{r['top_1pct_mass_pct']:.2f}%",
                ]
                for r in public
            ],
        ),
        "### Entropy and imbalance",
        (
            "Effective sizes are the numbers of equally likely IDs with the same entropy. Rényi order 2.5 gives "
            "more weight to frequent IDs. Both efficiency columns divide that entropy by a log vocabulary size. "
            "Observed uses the IDs seen here. Capacity uses all content IDs. Gini includes unused IDs, with zero "
            "for a uniform distribution. Different vocabulary sizes and source mixtures limit comparisons."
        ),
        table(
            ["Tokenizer", "Seen", "Effective · Shannon", "Effective · Rényi", "Observed", "Capacity", "Gini"],
            [
                [
                    r["tokenizer"],
                    f"{r['seen']:,}",
                    f"{r['effective_shannon']:,.1f}",
                    f"{r['effective_renyi']:,.1f}",
                    f"{r['renyi_observed']:.4f}",
                    f"{r['renyi_capacity']:.4f}",
                    f"{r['gini']:.4f}",
                ]
                for r in public
            ],
        ),
        "## Decoder training exposure",
        (
            "These counts replay one pass over the 4,096 FineWeb-2 training windows used in the "
            "[decoder experiments](../../docs/training-data.md#what-trained-the-small-language-models). "
            "Each content token is a target. Every window omits its last target from input lookups. "
            "The final two columns measure the share of targets in a **separate** 256-window clean evaluation "
            "whose IDs had zero or fewer than ten training lookups, respectively. The second share includes zero."
        ),
    ]
    exposure = []
    for key in LOCAL:
        train, inp, test = (rows[key, p] for p in ("train", "lookups", "clean"))
        exposure.append(
            [
                figure_label(key),
                f"{train['tokens']:,}",
                f"{inp['tokens']:,}",
                f"{inp['seen']:,}",
                f"{inp['rare_1_9']:,}",
                f"{inp['at_least_100']:,}",
                f"{test['zero_lookups_tokens'] / test['tokens']:.2%}",
                f"{test['under_10_lookups_tokens'] / test['tokens']:.2%}",
            ]
        )
    body += [
        table(
            [
                "Tokenizer",
                "Targets",
                "Lookups",
                "IDs seen as inputs",
                "1–9",
                "≥100",
                "Eval · zero",
                "Eval · <10",
            ],
            exposure,
        ),
        "![Training input exposure by tokenizer and component](exposure.svg)",
        (
            "The two BPE 96k controls use the 65% matched recipe and the released 70% recipe respectively. "
            "The earlier SuperBPE profiles use the 65% recipe with digits and hyphens. The "
            "[scratch experiment](../../docs/scratch.md) trained only a subset of these tokenizers. "
            "Tied output weights can receive gradients even for rows with zero input lookups. "
            "These counts cannot establish why early loss differs."
        ),
        "### SuperBPE B Unicode + regional by component",
        (
            "The first stage excludes 128 controls. **Targets** count final emitted IDs, so a first-stage "
            "ID consumed by a later merge contributes no direct exposure. The last two columns count distinct "
            "IDs observed on each evaluation pool. The regional pool combines five FLORES translations."
        ),
        table(
            [
                "Component",
                "Content IDs",
                "Training targets",
                "Target IDs",
                "Input IDs",
                "Public IDs",
                "Regional IDs",
            ],
            [
                [
                    label,
                    f"{blocks['train', end]['ids']:,}",
                    f"{blocks['train', end]['tokens']:,}",
                    *[f"{blocks[p, end]['seen']:,}" for p in ("train", "lookups", "public", "regional")],
                ]
                for end, label in STAGES.items()
            ],
        ),
        "## Where do extra entries help?",
        (
            "Each step adds the next ranked pairs from SuperBPE B Unicode + regional. "
            "The table gives **tokens saved per 1,000 added entries** on the same records at each step. "
            "The chart divides by the preceding token total as well. A normalized rate for a 512-entry step "
            "describes that step alone. The three pools have different sizes."
        ),
        table(
            [
                "Total vocabulary",
                "Added",
                "Romanian public",
                "Four held-out domains",
                "Five regional languages",
            ],
            [
                [
                    f"{r['before_ids']:,} → {hi:,}",
                    f"{r['added']:,}",
                    *[f"{contrasts[p, hi]['saved_per_1000']:,.1f}" for p in POOLS],
                ]
                for (panel, hi), r in contrasts.items()
                if panel == "public"
            ],
        ),
        "![Token savings per 1,000 extra entries on matched prefixes](marginal.svg)",
        "## Usage by domain and language",
        (
            "SuperBPE B Unicode + regional on each source separately. The last two columns give distinct IDs "
            "used from the extra 1,280 Unicode rows and the final 512 regional rows. "
            "The held-out pool covers Romanian web, English, code and mathematics. "
            "The regional pool covers German, Hungarian, Ukrainian, Bulgarian and Serbian Cyrillic. "
            "Each FLORES subset uses the same 2,009 sentence positions. Vocabulary coverage depends on sample size."
        ),
    ]
    for group, panels in [("Documents", DOCUMENTS), ("FLORES-200", LANGUAGES)]:
        results = []
        for panel, label in panels.items():
            r = rows[REGIONAL, panel]
            results.append(
                [
                    label,
                    f"{r['records']:,}",
                    f"{r['utf8_bytes']:,}",
                    f"{r['tokens']:,}",
                    f"{r['seen']:,}",
                    f"{r['rare_1_9']:,}",
                    f"{r['renyi_capacity']:.4f}",
                    blocks[panel, 97792]["seen"],
                    blocks[panel, 98304]["seen"],
                ]
            )
        body.append(
            table(
                [group, "Rows", "Bytes", "Tokens", "Seen", "Rare", "Capacity", "Extra Unicode", "Regional"],
                results,
            )
        )
    body += [
        "### Validation and scope",
        (
            "External training rows in the CSV simulate the same inputs. Their original model training histories "
            "are unknown. Any panel with failed round trips or unknown tokens is diagnostic only. "
            "No record was dropped. Training lookups inherit the full training sequence checks."
        ),
        table(
            ["Tokenizer", "Panel", "Records", "Round-trip failures", "Unknown tokens"],
            [
                [r["tokenizer"], p, f"{r['records']:,}", r["failures"], r["unknown"]]
                for (_, p), r in rows.items()
                if p in PANELS[:-1] and (r["failures"] or r["unknown"])
            ],
        ),
    ]
    return "\n\n".join(body) + "\n"


def render(meta, data):
    validate(meta, data)
    rows = metrics(meta, data)
    contrasts, blocks = nested(data)
    return {
        "metrics.csv": csv_text(rows.values()),
        "components.csv": csv_text(blocks.values()),
        "marginal.csv": csv_text(contrasts.values()),
        "summary.md": summary(rows, contrasts, blocks),
        "utilization.svg": overview_figure(rows) + "\n",
        "exposure.svg": exposure_figure(rows, blocks) + "\n",
        "marginal.svg": marginal_figure(contrasts) + "\n",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check all archived tables and figures without writing"
    )
    parser.add_argument(
        "--render", action="store_true", help="Rebuild published Markdown and SVGs in place from saved counts"
    )
    parser.add_argument(
        "--measure", action="store_true", help="Re-encode the pinned sources and all tokenizers"
    )
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "external")
    parser.add_argument("--extra-domains", type=Path, help="Directory of four pinned supplemental JSONLs")
    parser.add_argument("--train", type=Path, help="Romanian decoder training partition ro.jsonl")
    parser.add_argument(
        "--extra-checkpoint", type=Path, help="Evaluate a local bundle alongside frozen counts"
    )
    parser.add_argument("--out", type=Path, help="Output directory, or evidence directory for --check")
    args = parser.parse_args(argv)
    if args.render:
        if args.out or args.check or args.measure or args.extra_checkpoint or args.train or args.extra_domains:
            parser.error("--render is a standalone mode for the published report")
        for file, body in render(*archive(REPORT)).items():
            if file.endswith((".md", ".svg")):
                (REPORT / file).write_bytes(body.encode())
        print(f"Rendered Markdown and SVGs from the saved counts in {REPORT}")
        return
    out = args.out or (REPORT if args.check else ROOT / "out/utilization")
    if args.extra_checkpoint and (args.measure or args.check):
        parser.error("--extra-checkpoint is a separate measurement mode")
    raw = args.measure or args.extra_checkpoint is not None
    if raw and not (args.train and args.extra_domains):
        parser.error("Re-encoding requires --train and --extra-domains")
    if not raw and (args.train or args.extra_domains):
        parser.error("Specify --measure to re-encode inputs")
    if not args.check and out.resolve().is_relative_to(REPORT.resolve()):
        parser.error("Use a separate output directory to preserve the published evidence")
    meta, data = measure(args) if raw else archive(out if args.check else REPORT)
    files = render(meta, data)
    if args.check:
        if raw:
            reference, expected = archive(out)
            if meta != reference or any(not np.array_equal(data[k], expected[k]) for k in data):
                raise ValueError("Re-encoded ID counts or sources differ")
        for file, body in files.items():
            if (out / file).read_bytes() != body.encode():
                raise ValueError(f"Stale utilization report: {file}")
        print(f"Verified {len(data)} tokenizers and {len(PANELS)} source count vectors per tokenizer.")
    else:
        write(out / "sources.json", meta)
        np.savez_compressed(out / "counts.npz", **data)
        for file, body in files.items():
            (out / file).write_bytes(body.encode())
        print(f"Wrote {len(data)} tokenizers to {out}")


if __name__ == "__main__":
    main()

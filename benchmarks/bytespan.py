"""Reproduce the ByteSpan-inspired refits, or audit their saved evidence offline."""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

from benchmarks.common import PUBLIC, ROOT, domains, read, sha, write
from benchmarks.figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from rai_superbpe import B96, DEFAULT, MODELS, display_name, load, load_path
from training import bytespan as train
from training.robust_pilot import BOTH, CLEAN, PLAIN, TYPO, spans, views

REPORT = ROOT / "reports/bytespan"
REFERENCES = {"packaged": B96, "regional": DEFAULT}
NAMES = {**train.VARIANTS, **{key: display_name(name) for key, name in REFERENCES.items()}}
DOMAINS = {
    "web": "Romanian web",
    "wiki": "Wikipedia",
    "books": "Books",
    "legal": "Legal",
    "en": "English",
    "code": "Code",
    "maths": "Maths",
}
ROMANIAN = ("web", "wiki", "books", "legal")
EDITS = {"plain": PLAIN, "typo": TYPO, "both": BOTH}
LIMIT = train.CUTOFF + train.BUDGET


def byte_validation(lm, rows):
    predicted = lm.score(rows)
    actual = np.frombuffer(b"".join(text.encode() for text in rows), "u1")
    unigram = lm.tables[0][1][0]
    return {
        "unigram_bits": float(-np.log2(unigram[actual]).sum()),
        "surprisal_bits": float(predicted["surprisal"].sum(dtype=float)),
        "entropy_bits": float(predicted["entropy"].sum(dtype=float)),
    }


def roots(encoding):
    """Only final fitted rules. Exclude the packaged coverage and regional extensions."""
    return {(i, a, b) for i, a, b in spans(encoding) if train.CUTOFF <= i < LIMIT}


def verify(model, ids, text):
    if not ids or min(ids) < 128 or model.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("Lossy round trip or control ID")


def measure(model, key, groups, arrays):
    """Retain the per-ID histogram and paired length of each clean document."""
    edits = {name: {"changed": 0, "clean_roots": 0, "survived": 0} for name in EDITS}
    for domain, rows in groups.items():
        counts = np.zeros(model.get_vocab_size(), dtype=np.uint32)
        lengths, first = [], []
        edited = {name: [] for name in EDITS}
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            if domain == "web":
                variants = views(batch, evaluate=True)
                clean = model.encode_batch(variants[CLEAN], literal=True)
                raw = [e.ids for e in clean]
                reference = [roots(e) for e in clean]
                for name, edit in EDITS.items():
                    changed = variants[edit]
                    outputs = model.encode_batch(changed, literal=True)
                    for text, src, ref, out in zip(changed, batch, reference, outputs, strict=True):
                        verify(model, out.ids, text)
                        if len(src) != len(text):
                            raise ValueError("Edit moved character offsets")
                        edited[name].append(len(out.ids))
                        edits[name]["changed"] += text != src
                        edits[name]["clean_roots"] += len(ref)
                        edits[name]["survived"] += len(ref & roots(out))
            else:
                raw = model.raw_batch(batch, normalized=True)
            for ids, text in zip(raw, batch, strict=True):
                verify(model, ids, text)
                lengths.append(len(ids))
                first.append(len(model.expand(ids)))
            counts += np.bincount(np.concatenate(raw), minlength=len(counts)).astype(counts.dtype)
        arrays[f"{key}_{domain}_counts"] = counts
        arrays[f"{key}_{domain}"] = np.asarray(lengths, "<u4")
        stage_one = arrays.setdefault(f"first_{domain}", np.asarray(first, "<u4"))
        if not np.array_equal(stage_one, first):
            raise ValueError("Inconsistent stage-one lengths")
        if domain == "web":
            arrays.update({f"{key}_{name}": np.asarray(values, "<u4") for name, values in edited.items()})
    return edits


def replay_fit(model, rows):
    """Exercise load_path on the fit split. Every rule must fire at its saved count."""
    uses = np.zeros(LIMIT, dtype=np.int64)
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        tokens = model.raw_batch(batch, normalized=True)
        for text, ids in zip(batch, tokens, strict=True):
            verify(model, ids, text)
        uses += np.bincount(np.concatenate(tokens), minlength=LIMIT)
    for idx in reversed(range(train.CUTOFF, LIMIT)):
        a, b = model.rules[idx - train.CUTOFF]
        uses[a] += uses[idx]
        uses[b] += uses[idx]
    return uses[train.CUTOFF :]


def collect(recovery=train.RECOVERY, out=train.OUT, report=REPORT):
    report.mkdir(parents=True, exist_ok=True)
    info = read(out / "training.json")
    training, fit = train.partitions(recovery)
    if info["lm"] != train.fingerprint(training) or info["fit"] != train.fingerprint(fit):
        raise ValueError("Training input changed")
    for name, digest in read(ROOT / "data/training.json")["holdout_sha256"].items():
        folder = ROOT / "data/public" if name.split(".")[0] in PUBLIC else recovery / "eval"
        if sha(folder / name) != digest:
            raise ValueError(f"Unexpected held-out file {name}")
    groups = domains(recovery / "eval")
    if set(groups) != set(DOMAINS):
        raise ValueError("Expected the complete seven-domain corpus")
    used = set(training) | set(fit)
    if any(row[: train.LIMIT] in used for rows in groups.values() for row in rows):
        raise ValueError("Held-out prefix reappeared in training")
    lm = train.ByteLM(training)
    validation = {}
    for domain, rows in groups.items():
        validation[domain] = dict(**train.fingerprint(rows), **byte_validation(lm, rows))
        print("Scored byte model on", domain, flush=True)
    del lm
    records, arrays = {}, {}
    for key, label in NAMES.items():
        if key in REFERENCES:
            model = load(REFERENCES[key], backend="portable", normalization="literal")
        else:
            model = load_path(out / key, backend="portable", normalization="literal")
            expected = np.loadtxt(out / key / "rules.tsv", dtype=int, usecols=4)
            if not np.array_equal(replay_fit(model, fit), expected):
                raise ValueError("Training applications disagree with portable inference")
        meta = model.manifest
        counts = measure(model, key, groups, arrays)
        tail = {model._pieces[i] for i in range(train.CUTOFF, LIMIT)}
        if key == "frequency":
            control = tail
        records[key] = dict(
            name=label,
            edits=counts,
            distinct_from_frequency=len(tail - control),
            nested=sum(max(a, b) >= train.CUTOFF for a, b in model.rules[: train.BUDGET]),
            **{
                name: meta[name]
                for name in (
                    "rules_sha256",
                    "stage1_sha256",
                    "vocab",
                    "min_documents",
                    "replacements",
                    "documents",
                    "train_sha256",
                    "seed_rules",
                    "seed_votes",
                    "min_seed_votes",
                )
                if name in meta
            },
        )
        print("Verified", label, flush=True)
    archive = report / "counts.npz"
    np.savez_compressed(archive, **arrays)
    write(
        report / "evidence.json",
        {"training": info, "validation": validation, "models": records, "counts_sha256": sha(archive)},
    )


def audit(report):
    evidence = read(report / "evidence.json")
    archive = report / "counts.npz"
    if sha(archive) != evidence["counts_sha256"]:
        raise ValueError("Damaged count archive")
    with np.load(archive, allow_pickle=False) as data:
        arrays = dict(data)
    training = evidence["training"]
    models, validation = evidence["models"], evidence["validation"]
    if (
        set(models) != set(NAMES)
        or set(validation) != set(DOMAINS)
        or training["prefix_sha256"] != train.PREFIX_SHA
        or training["stage1_sha256"] != sha(MODELS / B96 / "stage1.json")
        or training["lm"]["documents"] != train.LM_DOCS
        or training["fit"]["documents"] != train.FIT_DOCS - 1
        or len(training["contexts"]) != 4
        or training["contexts"][0] != 1
        or set(training["signals"]) != {"surprisal", "entropy"}
    ):
        raise ValueError("Invalid training or evaluation split")
    splits = (training["lm"], training["fit"], *validation.values())
    if len({s["sha256"] for s in splits}) != len(splits):
        raise ValueError("Repeated split")
    for signal, stats in training["signals"].items():
        if not (0 < stats["mean_bits"] <= 8 and len(stats["sha256"]) == 64):
            raise ValueError(f"Invalid cached {signal} statistics")
    for domain, result in validation.items():
        if not (
            result["bytes"] > result["documents"] > 0
            and 0 < result["entropy_bits"] <= result["bytes"] * 8
            and 0 < result["surprisal_bits"] < math.inf
            and 0 < result["unigram_bits"] < math.inf
        ):
            raise ValueError(f"Invalid byte-model totals in {domain}")
    if len({x["rules_sha256"] for x in models.values()}) != len(models):
        raise ValueError("Identical rule tables")
    public = read(ROOT / "reports/public.json")["models"]
    for key, model in models.items():
        if (
            model["name"] != NAMES[key]
            or model["stage1_sha256"] != training["stage1_sha256"]
            or model["vocab"] != (98_304 if key == "regional" else LIMIT)
            or not 0 <= model["distinct_from_frequency"] <= train.BUDGET
            or not 0 < model["nested"] < train.BUDGET
        ):
            raise ValueError("Inconsistent checkpoint metadata")
        if key in train.VARIANTS:
            n = train.SEEDS if key == "seeded" else 0
            if (
                model["documents"] != training["fit"]["documents"]
                or model["train_sha256"] != training["fit"]["sha256"]
                or model["min_documents"] != train.SUPPORT
                or not 0 < model["replacements"] < training["stage1_tokens"]
                or model["seed_rules"] != n
                or model["seed_votes"] < n * train.SUPPORT
                or (n and model["min_seed_votes"] < train.SUPPORT)
            ):
                raise ValueError("Inconsistent refit")
        elif model["rules_sha256"] != sha(MODELS / REFERENCES[key] / "rules.tsv"):
            raise ValueError("Packaged reference changed")
        for domain, result in validation.items():
            lengths, counts = arrays[f"{key}_{domain}"], arrays[f"{key}_{domain}_counts"]
            original = arrays[f"first_{domain}"]
            if key in REFERENCES and domain in PUBLIC:
                archived = public[REFERENCES[key]]["domains"][domain]["counts"]
                if not np.array_equal(lengths, archived):
                    raise ValueError(f"Public lengths changed for {key} on {domain}")
            if (
                lengths.shape != (result["documents"],)
                or counts.shape != (model["vocab"],)
                or original.shape != lengths.shape
                or (lengths == 0).any()
                or (original < lengths).any()
                or int(counts.sum()) != int(lengths.sum())
                or counts[:128].any()
            ):
                raise ValueError(f"Inconsistent token counts for {key} on {domain}")
        for name in EDITS:
            row = model["edits"][name]
            sizes = arrays[f"{key}_{name}"]
            expected = int(arrays[f"{key}_web_counts"][train.CUTOFF : LIMIT].sum())
            if (
                sizes.shape != arrays[f"{key}_web"].shape
                or (sizes == 0).any()
                or not 0 < row["changed"] == models["frequency"]["edits"][name]["changed"] <= len(sizes)
                or not 0 <= row["survived"] <= row["clean_roots"] == expected
            ):
                raise ValueError("Edit panel does not match clean emissions")
    return evidence, arrays


def utilization(counts):
    """Content-ID Rényi efficiency at order 2.5. Include unseen content IDs in capacity."""
    content = counts[128:]
    tail = counts[train.CUTOFF : LIMIT]
    p = content[content > 0] / content.sum()
    h = math.log2(float(np.sum(p**2.5))) / -1.5
    return {
        "active_ids": int(np.count_nonzero(content)),
        "unused_ids": int((content == 0).sum()),
        "rare_ids": int(((content > 0) & (content < 10)).sum()),
        "active_rules": int(np.count_nonzero(tail)),
        "rule_tokens": int(tail.sum()),
        "effective_ids": 2**h,
        "renyi_efficiency": h / math.log2(len(content)),
    }


def paired(before, after):
    """Paired document bootstrap, preserving document counts separately in each domain."""
    rng = np.random.default_rng(42)
    totals = np.zeros((2, 1000), dtype=np.int64)
    for a, b in zip(before, after, strict=True):
        draw = rng.integers(len(a), size=(1000, len(a)))
        totals[0] += a[draw].sum(axis=1, dtype=np.int64)
        totals[1] += b[draw].sum(axis=1, dtype=np.int64)
    lower, upper = np.quantile(100 * (totals[1] / totals[0] - 1), [0.025, 0.975])
    return float(lower), float(upper)


def summarize(evidence, arrays):
    validation = {}
    for domain, label in DOMAINS.items():
        row = evidence["validation"][domain]
        validation[domain] = {
            "domain": label,
            "documents": row["documents"],
            "bytes": row["bytes"],
            "unigram_bpb": row["unigram_bits"] / row["bytes"],
            "fourgram_bpb": row["surprisal_bits"] / row["bytes"],
            "mean_entropy": row["entropy_bits"] / row["bytes"],
        }
    metrics, edits = {}, {}
    groups = {k: (k,) for k in DOMAINS}
    groups.update(romanian=ROMANIAN, all=tuple(DOMAINS))
    for key, name in NAMES.items():
        for group, parts in groups.items():
            source = [arrays[f"frequency_{part}"] for part in parts]
            target = [arrays[f"{key}_{part}"] for part in parts]
            counts = np.sum([arrays[f"{key}_{part}_counts"] for part in parts], axis=0)
            before, after = np.concatenate(source), np.concatenate(target)
            total = int(after.sum())
            size = sum(validation[part]["bytes"] for part in parts)
            first = sum(int(arrays[f"first_{part}"].sum()) for part in parts)
            metrics[key, group] = dict(
                tokenizer=name,
                domain=DOMAINS.get(group, group.title()),
                documents=len(after),
                bytes=size,
                tokens=total,
                bytes_per_token=size / total,
                stage_one_tokens=first,
                savings_percent=100 * (1 - total / first),
                delta_tokens=total - int(before.sum()),
                delta_percent=100 * (total / int(before.sum()) - 1),
                shorter=int((after < before).sum()),
                longer=int((after > before).sum()),
                **utilization(counts),
            )
            if group == "romanian":
                low, high = paired(source, target)
                metrics[key, group].update(lower_percent=low, upper_percent=high)
        for edit, label in EDITS.items():
            row = evidence["models"][key]["edits"][edit]
            tokens = int(arrays[f"{key}_{edit}"].sum())
            clean = metrics[key, "web"]["tokens"]
            matched = int(arrays[f"frequency_{edit}"].sum())
            edits[key, edit] = dict(
                tokenizer=name,
                edit=label,
                tokens=tokens,
                **row,
                survival_percent=100 * row["survived"] / row["clean_roots"],
                overhead_percent=100 * (tokens / clean - 1),
                delta_percent=100 * (tokens / matched - 1),
            )
    return metrics, edits, validation


def validation_figure(rows):
    title = "Predicting the next UTF-8 byte"
    chart = Chart(480, title, "Held-out log loss for the unigram and causal four-gram, in bits per byte.")
    chart.label(30, 43, title, 26, INK, 700)
    chart.label(
        30, 73, "The same Romanian training slice supplies both models. Lower log loss is better.", 17, MUTED
    )
    for x, label, color in [
        (30, "Held-out domain", MUTED),
        (771, "Unigram", GOLD),
        (887, "Four-gram", PINE),
        (1006, "Entropy", BLUE),
    ]:
        chart.label(x, 118, label, 15, color, 650, "start" if x == 30 else "end")
    ceiling = math.ceil(max(max(row["unigram_bpb"], row["fourgram_bpb"]) for row in rows.values()))
    for tick in range(ceiling + 1):
        x = round(192 + tick * 470 / ceiling, 2)
        chart.box(x, 131, 1, 268, "#d5dfe6")
        chart.label(x, 118, tick, 14, MUTED, 500, "middle")
    for i, row in enumerate(rows.values()):
        y = 148 + 39 * i
        chart.label(30, y + 6, row["domain"], 17, INK, 550)
        points = [round(192 + row[key] * 470 / ceiling, 2) for key in ("unigram_bpb", "fourgram_bpb")]
        chart.box(min(points), y - 2, abs(points[0] - points[1]), 4, "#afc0cc")
        for x, color in zip(points, (GOLD, PINE), strict=True):
            chart.items.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')
        for x, field, color in [
            (771, "unigram_bpb", GOLD),
            (887, "fourgram_bpb", PINE),
            (1006, "mean_entropy", BLUE),
        ]:
            chart.label(x, y + 6, f"{row[field]:.3f}", 17, color, 650, "end")
    chart.label(
        30,
        444,
        "Entropy measures uncertainty before each byte. Log loss measures surprise at the actual byte.",
        16,
        MUTED,
    )
    return chart.svg()


def comparison_figure(metrics, edits):
    title = "Token counts and resistance to spelling edits"
    chart = Chart(461, title, "Change in Romanian tokens against the frequency fit and web edit stability.")
    chart.label(30, 43, title, 26, INK, 700)
    chart.label(
        30,
        73,
        "96,000 IDs per fit   ·   95% paired bootstrap intervals   ·   negative changes mean fewer tokens",
        16,
        MUTED,
    )
    rows = [metrics[key, "romanian"] for key in train.VARIANTS]
    lo = min(0, min(r["lower_percent"] for r in rows))
    hi = max(0, max(r["upper_percent"] for r in rows))
    step = max(0.01, math.ceil((hi - lo) * 20) / 100)
    left, right = min(-1, math.floor(lo / step)), max(1, math.ceil(hi / step))

    def pos(value):
        return round(285 + 318 * (value / step - left) / (right - left), 2)

    for x, label in [
        (30, "Tokenizer"),
        (444, "Clean Romanian"),
        (724, "Change"),
        (869, "Edited web"),
        (1008, "Survival"),
    ]:
        chart.label(x, 115, label, 15, MUTED, 650, "start" if x == 30 else "middle" if x == 444 else "end")
    for tick in range(left, right + 1):
        x = pos(tick * step)
        chart.box(x, 151, 1.5, 210, MUTED if tick == 0 else "#d7e1e9")
        chart.label(x, 140, f"{tick * step:.2f}%" if tick else "0%", 13, MUTED, 500, "middle")
    for i, key in enumerate(train.VARIANTS):
        row, noisy = rows[i], edits[key, "both"]
        y = 170 + 43 * i
        chart.label(30, y + 6, NAMES[key], 17, INK, 550)
        a, b = pos(row["lower_percent"]), pos(row["upper_percent"])
        chart.box(a, y - 2, b - a, 4, BLUE)
        chart.items.append(f'<circle cx="{pos(row["delta_percent"])}" cy="{y}" r="6" fill="{BLUE}"/>')
        chart.label(724, y + 6, f"{row['delta_percent']:+.3f}%", 17, BLUE, 650, "end")
        chart.label(869, y + 6, f"{noisy['delta_percent']:+.3f}%", 17, INK, 600, "end")
        chart.label(1008, y + 6, f"{noisy['survival_percent']:.2f}%", 17, PINE, 650, "end")
    chart.label(
        30,
        399,
        "Both changes use SuperBPE B Frequency on the same inputs. Web edits remove diacritics after a letter swap.",
        15,
        MUTED,
    )
    chart.label(
        30,
        427,
        "Survival counts clean final merges that keep the same ID and character span after both edits.",
        15,
        MUTED,
    )
    return chart.svg()


def usage_figure(arrays):
    title = "Which learned rules reach the output?"
    chart = Chart(426, title, "Final emissions per learned ID, pooled over the seven clean evaluation domains.")
    chart.label(30, 43, title, 26, INK, 700)
    chart.label(
        30,
        73,
        "16,000 learned IDs in each tail   ·   7 held-out domains pooled   ·   hidden child merges excluded",
        16,
        MUTED,
    )
    legend = ((PINE, "10 or more"), (BLUE, "1 to 9"), ("#c8d6df", "Unseen"))
    for i, (color, label) in enumerate(legend):
        x = 278 + 142 * i
        chart.box(x, 105, 13, 13, color)
        chart.label(x + 21, 117, label, 15, INK, 550)
    for x, label in [(30, "Tokenizer"), (787, "10+"), (896, "1–9"), (1006, "Unseen")]:
        chart.label(x, 117, label, 15, MUTED, 650, "start" if x == 30 else "end")
    for i, key in enumerate(train.VARIANTS):
        tail = sum(arrays[f"{key}_{part}_counts"][train.CUTOFF : LIMIT] for part in DOMAINS)
        y = 154 + 44 * i
        chart.label(30, y + 6, NAMES[key], 17, INK, 550)
        start = 278.0
        values = [int((tail >= 10).sum()), int(((tail > 0) & (tail < 10)).sum()), int((tail == 0).sum())]
        for j, (n, (color, _)) in enumerate(zip(values, legend, strict=True)):
            width = 410 * n / train.BUDGET
            chart.box(round(start, 2), y - 10, width, 20, color, 0)
            chart.label((787, 896, 1006)[j], y + 6, f"{n:,}", 17, INK if j == 2 else color, 650, "end")
            start += width
    chart.label(
        30,
        389,
        "An unseen ID can still be useful as an intermediate merge or appear on another sample.",
        16,
        MUTED,
    )
    return chart.svg()


def as_csv(rows):
    rows = list(rows)
    columns = dict.fromkeys(field for row in rows for field in row)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue()


def report_text(evidence, metrics, edits, validation):
    models = evidence["models"]
    control, combined = metrics["frequency", "romanian"], metrics["combined", "romanian"]
    noisy, clean = edits["combined", "both"], edits["frequency", "both"]
    released = metrics["regional", "all"]
    lines = [
        "# Predictable bytes and Romanian SuperBPE merges",
        "",
        (
            "[Method and replay](../../docs/bytespan.md) · [Compression and utilization](metrics.csv) · "
            "[Edits](edits.csv) · [Byte model](byte-lm.csv) · [Evidence](evidence.json) · [Counts](counts.npz)"
        ),
        "",
        (
            f"**SuperBPE B Frequency used the fewest tokens on clean Romanian** among five matched 96,000-ID fits. "
            f"SuperBPE B Combined used {combined['delta_tokens']:,} more tokens "
            f"({combined['delta_percent']:+.3f}%). On Romanian web text with both spelling edits, "
            f"SuperBPE B Combined saved {clean['tokens'] - noisy['tokens']:,} tokens "
            f"({noisy['delta_percent']:+.3f}%) and retained "
            f"{noisy['survival_percent'] - clean['survival_percent']:.2f} percentage points more clean merges."
        ),
        "",
        "![Paired changes on clean Romanian and edited web text](comparison.svg)",
        "",
        "## Clean text",
        "",
        (
            f"The Romanian pool contains {control['documents']:,} documents and {control['bytes']:,} normalized UTF-8 bytes "
            "from web, Wikipedia, books and legal text. The interval resamples documents within domains, "
            "using paired draws for each comparison with SuperBPE B Frequency. Shorter and longer count documents."
        ),
        "",
        "| Tokenizer | Tokens | Bytes/token | Change | 95% interval | Shorter | Longer |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in train.VARIANTS:
        row = metrics[key, "romanian"]
        interval = f"{row['lower_percent']:+.3f}% to {row['upper_percent']:+.3f}%" if key != "frequency" else "—"
        lines.append(
            f"| {NAMES[key]} | {row['tokens']:,} | {row['bytes_per_token']:.4f} | "
            f"{row['delta_percent']:+.3f}% | {interval} | {row['shorter']:,} | {row['longer']:,} |"
        )
    lines.extend(
        [
            "",
            "### Where the comparison changes",
            "",
            (
                "The two packaged references used a larger, multilingual training mix. "
                f"The v1.4.0 default uses {released['tokens']:,} tokens across the seven domains, "
                f"{-released['delta_tokens']:,} fewer than SuperBPE B Frequency. "
                "The Romanian-only fits spend more of the vocabulary on Romanian. Their advantage there reverses "
                "on English, code and maths. Only comparisons among the five refits isolate the scoring change."
            ),
            "",
            "| Tokenizer | IDs | Romanian | English | Code | Maths | All tokens |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in NAMES.items():
        values = " | ".join(
            f"{metrics[key, field]['tokens']:,}" for field in ("romanian", "en", "code", "maths", "all")
        )
        lines.append(f"| {label} | {models[key]['vocab']:,} | {values} |")
    lines.extend(
        [
            "",
            "## Spelling edits",
            "",
            (
                f"Each edit starts from the same {validation['web']['documents']:,} web documents. "
                "Changes compare token totals with SuperBPE B Frequency after the same edit. "
                "Survival counts final learned IDs that retain their clean character span and ID after both edits. "
                "Each tokenizer has its own set of clean merges."
            ),
            "",
            "| Tokenizer | Diacritics removed | One swap | Both | Both tokens | Surviving / clean | Survival |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in train.VARIANTS:
        row = edits[key, "both"]
        values = " | ".join(f"{edits[key, edit]['delta_percent']:+.3f}%" for edit in EDITS)
        lines.append(
            f"| {NAMES[key]} | {values} | {row['tokens']:,} | "
            f"{row['survived']:,} / {row['clean_roots']:,} | {row['survival_percent']:.3f}% |"
        )
    lines.extend(
        [
            "",
            "## Vocabulary use",
            "",
            "![Final emissions for the 16,000 learned IDs in each fit](usage.svg)",
            "",
            (
                "The counts below pool all seven clean domains. Active rules appeared as final tokens. "
                "Content IDs exclude the 128 controls. Rare IDs appeared one to nine times. "
                "Both efficiency and effective vocabulary size use Rényi entropy of order 2.5."
            ),
            "",
            "| Tokenizer | Active rules | Active content IDs | Rare IDs | Unseen IDs | Efficiency | Effective IDs |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in NAMES.items():
        row = metrics[key, "all"]
        lines.append(
            f"| {label} | {row['active_rules']:,} | {row['active_ids']:,} | "
            f"{row['rare_ids']:,} | {row['unused_ids']:,} | {row['renyi_efficiency']:.5f} | "
            f"{row['effective_ids']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Training checks",
            "",
            (
                f"Each fit starts with {evidence['training']['stage1_tokens']:,} stage-one tokens. "
                "Replaying every training document through the portable tokenizer reproduced the application count "
                "of every learned rule, including children hidden by later merges. Nested rules have at least one "
                "learned parent. New pieces count distinct byte spellings absent from SuperBPE B Frequency."
            ),
            "",
            "| Tokenizer | Fit merges applied | Nested rules | New pieces |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in train.VARIANTS:
        row = models[key]
        lines.append(
            f"| {NAMES[key]} | {row['replacements']:,} | {row['nested']:,} | {row['distinct_from_frequency']:,} |"
        )
    seed = models["seeded"]
    lines.extend(
        [
            "",
            (
                f"SuperBPE B Seeded accepted {seed['seed_rules']:,} predictable rules with "
                f"{seed['seed_votes']:,} supporting occurrences across ranks "
                f"(minimum {seed['min_seed_votes']} votes), then learned {train.BUDGET - seed['seed_rules']:,} ordinary merges."
            ),
            "",
            "## Held-out byte model",
            "",
            "![Four-gram and unigram loss with mean predictive entropy by domain](validation.svg)",
            "",
            (
                "The four-gram predicts Romanian web bytes well relative to a smoothed unigram, "
                "but loses to that unigram on legal text and code. Low predictive entropy can coexist with high loss "
                "when the model is confident about the wrong bytes. This check evaluates the training signal. "
                "Downstream model quality requires a separate language-model experiment for each tokenizer."
            ),
            "",
            "| Domain | Documents | Bytes | Unigram bits/byte | Four-gram bits/byte | Mean entropy (bits) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in validation.values():
        lines.append(
            f"| {row['domain']} | {row['documents']:,} | {row['bytes']:,} | {row['unigram_bpb']:.4f} | "
            f"{row['fourgram_bpb']:.4f} | {row['mean_entropy']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def render(report, check=False):
    evidence, arrays = audit(report)
    metrics, edits, validation = summarize(evidence, arrays)
    files = {
        "metrics.csv": as_csv(metrics.values()),
        "edits.csv": as_csv(edits.values()),
        "byte-lm.csv": as_csv(validation.values()),
        "validation.svg": validation_figure(validation),
        "comparison.svg": comparison_figure(metrics, edits),
        "usage.svg": usage_figure(arrays),
        "README.md": report_text(evidence, metrics, edits, validation),
    }
    for name, text in files.items():
        path = report / name
        if check:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"Stale {name}. Run python -m benchmarks.bytespan --render")
        else:
            path.write_bytes(text.encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="Validate the saved evidence and compare every derived file"
    )
    mode.add_argument("--render", action="store_true", help="Rebuild the report from saved counts and metadata")
    mode.add_argument("--refresh", action="store_true", help="Fit on local data, evaluate and rebuild the report")
    parser.add_argument(
        "--recovery", type=Path, default=train.RECOVERY, help="Local root containing parts/ and eval/"
    )
    parser.add_argument("--work", type=Path, default=train.OUT, help="Training caches and five output folders")
    parser.add_argument("--report-dir", type=Path, default=REPORT, help="Counts, metadata, tables and figures")
    args = parser.parse_args(argv)
    if args.refresh:
        train.prepare(args.recovery, args.work)
        train.fit(args.work)
        collect(args.recovery, args.work, args.report_dir)
    render(args.report_dir, args.check)
    print("Verified" if args.check else "Wrote", args.report_dir)


if __name__ == "__main__":
    main()

"""Measure compression and UTF-8 fallback under nested edits of Romanian passages."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import tokenizers

from rai_superbpe import DEFAULT, MODELS, REGIONAL, UNICODE, load, normalize, raw_batch
from rai_superbpe.names import RELEASE, label_for
from rai_superbpe.text import CEDILLA_TO_COMMA, RO_DIACRITICS

from .common import ROOT, read
from .coverage_domains import REUSE, SIZES, B, piece_tables, score
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel import PARENT
from .public import DOMAINS, corpus

REPORT = ROOT / "reports" / "sensitivity"
LABELS = {k: label_for(k).title for k in (REGIONAL, UNICODE, REUSE, B)} | {
    RELEASE: "RAI BPE 96k",
    PARENT: "BPE 96k (matched parent)",
}
FAMILIES = {
    "legacy": "Legacy cedillas",
    "strip": "Missing diacritics",
    "space": "Double spaces",
    "latin": "Artificial Latin letters",
    "emoji": "Artificial emoji",
}
DOSES = (5, 10, 25, 50, 100)
SAMPLE_SEED, EDIT_SEED, RESAMPLE_SEED = 7241, 7242, 7243
PER_DOMAIN, WIDTH, DRAWS = 96, 768, 2000
N_DOMAINS = len(DOMAINS)
LEGACY = {v: k for k, v in CEDILLA_TO_COMMA.items()}
PLAIN = dict(zip("ăâîșțĂÂÎȘȚ", "aaistAAIST", strict=True))
LATIN = "".join(c for c in map(chr, range(0x100, 0x180)) if c not in RO_DIACRITICS and c not in CEDILLA_TO_COMMA)
EMOJI = "".join(map(chr, range(0x1F600, 0x1F650)))


def sample():
    """Choose one random, fixed-length window per sampled document, grouped by source."""
    domains, meta = corpus()
    if meta != read(ROOT / "reports/public.json")["corpus"]:
        raise ValueError("Public corpus differs from the archived input")
    rng = random.Random(SAMPLE_SEED)
    passages, sources = [], {}
    for domain in DOMAINS:
        eligible = [s for s in domains[domain] if len(s) >= WIDTH]
        sources[domain] = {"sha256": meta[domain]["sha256"], "eligible": len(eligible)}
        for doc in rng.sample(eligible, PER_DOMAIN):
            offset = rng.randrange(len(doc) - WIDTH + 1)
            passages.append(doc[offset : offset + WIDTH])
    return passages, sources


def perturb(docs, family, seed=EDIT_SEED):
    """Shuffle sites once. Each dose extends the previous edit set without redrawing replacements."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown perturbation {family}")
    rng = random.Random(seed)
    mapping = {"legacy": LEGACY, "strip": PLAIN}.get(family)
    if mapping:
        sites = [(i, j) for i, doc in enumerate(docs) for j, c in enumerate(doc) if c in mapping]
    else:
        # All three tests share positions and ranks. Keep offsets in the original coordinate system.
        sites = [(i, m.start()) for i, doc in enumerate(docs) for m in re.finditer(r"(?<=\S )[A-Za-z]", doc)]
    if not sites:
        raise ValueError(f"No eligible sites for {family}")
    rng.shuffle(sites)
    chars = list(map(list, docs))
    previous = 0
    for dose in DOSES:
        count = len(sites) * dose // 100
        for i, j in sites[previous:count]:
            if mapping:
                chars[i][j] = mapping[docs[i][j]]
            elif family == "space":
                chars[i][j] = " " + docs[i][j]
            else:
                chars[i][j] = rng.choice(LATIN if family == "latin" else EMOJI)
        yield dose, len(sites), count, ["".join(row) for row in chars]
        previous = count


def conditions(docs):
    def pack(family, dose, eligible, edits, batch):
        digest = hashlib.sha256(json.dumps(batch, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        return {
            "family": family,
            "dose_pct": dose,
            "eligible": eligible,
            "edits": edits,
            "input_sha256": digest,
        }, batch

    yield pack("clean", 0, 0, 0, docs)
    for family in FAMILIES:
        for dose, eligible, edits, batch in perturb(docs, family):
            if family == "legacy" and list(map(normalize, batch)) != docs:
                raise ValueError("Legacy spelling changed normalized input")
            yield pack(family, dose, eligible, edits, batch)


def weights(groups=N_DOMAINS, size=PER_DOMAIN, draws=DRAWS):
    """Integer document multiplicities. Row zero represents the observed corpus."""
    rng = np.random.default_rng(RESAMPLE_SEED)
    block = rng.multinomial(size, np.full(size, 1 / size), size=(draws, groups))
    return np.vstack([np.ones(groups * size, dtype=np.int64), block.reshape(draws, -1)])


def interval(values):
    lo, hi = np.percentile(values[1:], [2.5, 97.5])
    return [round(float(v), 6) for v in (values[0], lo, hi)]


def contrasts(current, clean, released, standard):
    """Compare ratios of totals using identical resamples for every model and dose."""
    tokens, partial = current
    rate = 100 * partial / tokens
    return {
        "token_change_pct": interval(100 * (tokens / clean[0] - 1)),
        "fallback_change_pp": interval(rate - 100 * clean[1] / clean[0]),
        "savings_vs_released_pct": interval(100 * (1 - tokens / released[0])),
        "savings_vs_superbpe_b_pct": interval(100 * (1 - tokens / standard[0])),
        "fallback_vs_superbpe_b_pp": interval(rate - 100 * standard[1] / standard[0]),
    }


def measure():
    docs, sources = sample()
    batches = list(conditions(docs))
    rows = [dict(meta, models={}) for meta, _ in batches]
    w = weights()
    sums = {}
    for model, label in LABELS.items():
        tok = load(model)
        if tok.get_vocab_size() != SIZES.get(model, 96000):
            raise ValueError(f"Unexpected vocabulary for {label}")
        tables = piece_tables(tok)
        unedited = raw_batch(tok, docs)
        for k, (meta, batch) in enumerate(batches):
            if meta["family"] == "legacy" and raw_batch(tok, batch) != unedited:
                raise ValueError(f"Legacy spelling changed IDs for {label}")
            row, pairs = score(tok, tables, batch, meta["family"])
            row["roundtrip_failures"] = 0  # score rejects any mismatch, including invalid UTF-8 bytes.
            if meta["family"] == "legacy":
                row["changed_id_sequences"] = 0
            rows[k]["models"][model] = row
            sums[k, model] = (w @ pairs).T
        print(f"{label} checked {len(batches) * len(docs):,} passages", flush=True)
        del tok
    for k, row in enumerate(rows):
        for model, values in row["models"].items():
            values.update(contrasts(sums[k, model], sums[0, model], sums[k, RELEASE], sums[k, B]))
    locks = read(MODELS.parent / "checksums.json")
    return {
        "tokenizers": tokenizers.__version__,
        "sources": sources,
        "labels": LABELS,
        "files_sha256": {k: v for k, v in locks.items() if k.split("/")[0] in LABELS},
        "per_domain": PER_DOMAIN,
        "width": WIDTH,
        "sample_seed": SAMPLE_SEED,
        "edit_seed": EDIT_SEED,
        "resample_seed": RESAMPLE_SEED,
        "draws": DRAWS,
        "intervals": ["estimate", "p2.5", "p97.5"],
        "conditions": rows,
    }


def figure(index):
    n = index["clean", 0]["models"][B]["docs"]
    title = "Byte fallback and token growth under artificial substitutions"
    desc = (
        f"Six tokenizers on {n} Romanian passages. Each dose replaces the same letters in both tests. "
        "Longer bars indicate more partial tokens or greater growth in token count."
    )
    chart = Chart(844, title, desc)
    chart.label(26, 36, "RAI   /   SENSITIVITY", 15, PINE, 700)
    chart.label(1014, 36, f"{n} Romanian passages    /    {len(LABELS)} tokenizers", 16, MUTED, 500, "end")
    chart.label(26, 80, title, 28, INK, 700)
    chart.label(
        26,
        112,
        "Each dose replaces a share of eligible letters. The two tests edit identical positions.",
        18,
        MUTED,
    )
    for i, family in enumerate(("latin", "emoji")):
        top = 160 + i * 316
        chart.label(26, top, FAMILIES[family], 17, INK, 700)
        for start, label, color in [(292, "Partial tokens (%)", BLUE), (666, "Extra tokens vs clean (%)", GOLD)]:
            chart.label(start + 174, top, label, 18, color, 700, "middle")
            for j, dose in enumerate((0, *DOSES)):
                chart.label(start + 58 * j + 28, top + 29, f"{dose}%", 15, MUTED, 600, "middle")
        chart.label(26, top + 29, "Dose", 15, MUTED, 600)
        for m, (model, label) in enumerate(LABELS.items()):
            y = top + 60 + m * 40
            if m % 2 == 0:
                chart.box(16, y - 21, 1008, 39, "#ffffff", 5)
            chart.label(26, y + 3, label, 16, INK, 600)
            for j, dose in enumerate((0, *DOSES)):
                row = index[family if dose else "clean", dose]["models"][model]
                for start, value, peak, color in (
                    (292, row["fallback_pct"], 50, BLUE),
                    (666, row["token_change_pct"][0], 150, GOLD),
                ):
                    if not 0 <= value <= peak:
                        raise ValueError(f"{family} outside figure scale")
                    x = start + 58 * j
                    chart.label(
                        x + 28, y, f"{value:.2f}" if color == BLUE else f"{value:.1f}", 15, color, 600, "middle"
                    )
                    chart.box(x + 2, y + 7, 52, 4, "#dce6ec", 2)
                    chart.box(x + 2, y + 7, 52 * value / peak, 4, color, 2)
    chart.label(
        26,
        796,
        "Bars span 0–50% partial tokens and 0–150% extra tokens. Each tokenizer uses its own clean count.",
        16,
        MUTED,
    )
    chart.label(
        26, 822, "The substitutions probe coverage. Their frequencies are experimental settings.", 16, MUTED
    )
    return chart.svg() + "\n"


def markdown(index):
    clean = index["clean", 0]["models"]
    latin, emoji = (index[f, 10]["models"][DEFAULT] for f in ("latin", "emoji"))
    previous = index["emoji", 10]["models"][UNICODE]
    n = clean[B]["docs"]

    def ci(values, digits=2):
        estimate, lo, hi = values
        return f"{estimate:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

    lines = [
        "# How sensitive are token counts to spelling, spacing and Unicode edits?",
        "",
        (
            f"Replacing 10% of eligible letters with emoji left **{emoji['fallback_pct']:.3f}%** of "
            f"{LABELS[DEFAULT]} tokens with incomplete UTF-8 characters, down from "
            f"**{previous['fallback_pct']:.3f}%** for {LABELS[UNICODE]}. The default used "
            f"{previous['tokens'] - emoji['tokens']:,} fewer tokens on those passages. With Latin Extended-A "
            f"letters at the same {index['emoji', 10]['edits']:,} positions, the default’s partial-token "
            f"share was **{latin['fallback_pct']:.3f}%**."
        ),
        "",
        (
            "These are synthetic edits to natural Romanian text. The doses describe the experiment only. "
            "They tell us neither how often these edits occur nor whether meaning survives or a model understands them."
        ),
        "",
        "![Two artificial substitution tests at six doses for all six tokenizers](noise.svg)",
        "",
        "## Clean Romanian passages",
        "",
        (
            f"Each tokenizer saw the same {n} normalized passages. A partial token starts or ends inside a "
            "UTF-8 code point. **Byte fallback** is the percentage of all tokens that are partial. "
            "Several partial tokens can represent one split character. Savings use total token counts on identical text."
        ),
        "",
        "| Tokenizer | Tokens | Bytes/token | Partial | Fallback | Passages with splits | Savings vs RAI BPE 96k (%) [95% interval] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, row in clean.items():
        lines.append(
            f"| {LABELS[model]} | {row['tokens']:,} | {row['bytes_per_token']:.3f} | {row['partial']:,} | "
            f"{row['fallback_pct']:.3f}% | {row['affected']} | {ci(row['savings_vs_released_pct'])} |"
        )
    lines += [
        "",
        (
            "The four SuperBPE profiles share the same 80,000-entry prefix and "
            "16,000 learned merges. SuperBPE B Reuse can resegment partial tokens with existing IDs. "
            "SuperBPE B Unicode has 512 additional entries. SuperBPE B Unicode + regional extends that vocabulary "
            "with 1,280 more Unicode rules and 512 pairs learned separately from six Wikipedia editions. "
            "The BPE 96k parent shares the 65% Romanian base "
            "training mix and digit and hyphen splitting rules. The released RAI BPE 96k uses a 70% Romanian mix "
            "and standard splitting."
        ),
        "",
        "## Artificial Unicode stress at a 10% dose",
        "",
        (
            "These comparisons use the same edited input for each tokenizer. Positive savings mean fewer tokens "
            "than SuperBPE B. A negative fallback difference means a smaller partial-token share, in percentage "
            "points. Brackets give paired 95% intervals."
        ),
        "",
        "| Test | Tokenizer | Tokens | Partial | Fallback | Savings vs SuperBPE B (%) | Fallback vs SuperBPE B (pp) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for family in ("latin", "emoji"):
        for model, row in index[family, 10]["models"].items():
            lines.append(
                f"| {FAMILIES[family]} | {LABELS[model]} | {row['tokens']:,} | {row['partial']:,} | "
                f"{row['fallback_pct']:.3f}% | {ci(row['savings_vs_superbpe_b_pct'])} | "
                f"{ci(row['fallback_vs_superbpe_b_pp'], 3)} |"
            )
    lines += [
        "",
        "### How does fallback change at other doses?",
        "",
        ("The [29-tokenizer comparison](../leaderboards/noise.md#partial-utf-8-tokens) uses the same sites "
         "for both substitutions. Read the 10% columns against the table above. The other columns show "
         "whether the pattern holds as we replace more letters."),
        "",
        "![Partial UTF-8 rates for Latin letters and emoji across 29 tokenizers](../leaderboards/noise-fallback.svg)",
        "",
        "## Spelling and spacing",
        "",
        (
            "Each cell shows the percentage change in token count from that tokenizer’s clean total. "
            "Positive values mean the input used more tokens. The denominator for each dose is the number "
            "of eligible sites for that edit."
        ),
        "",
        "| Edit | Dose | Edits | " + " | ".join(LABELS.values()) + " |",
        "|---|---:|---:|" + "---:|" * len(LABELS),
    ]
    for family in ("legacy", "strip", "space"):
        for dose in DOSES:
            case = index[family, dose]
            cells = [f"{v['token_change_pct'][0]:.2f}%" for v in case["models"].values()]
            lines.append(f"| {FAMILIES[family]} | {dose}% | {case['edits']:,} | " + " | ".join(cells) + " |")
    lines += [
        "",
        (
            f"Each tokenizer returned **the same IDs as for clean text** at every legacy spelling dose, even when all "
            f"{index['legacy', 100]['edits']:,} comma-below letters changed to cedillas. "
            "Removing half the Romanian diacritics cost more tokens than removing them all in this sample. "
            "Doubling spaces increased counts without adding partial tokens. The larger denominator alone "
            "lowered the fallback rate."
        ),
        "",
        f"## Changes from clean text for {LABELS[DEFAULT]}",
        "",
        (
            "The paired intervals below compare each edited passage with its own clean version. "
            "Token count changes include the cost of any extra spaces. The fallback difference uses "
            "the token count for each version as its denominator."
        ),
        "",
        "| Edit | Dose | Token change (%) [95% interval] | Fallback change (pp) [95% interval] |",
        "|---|---:|---:|---:|",
    ]
    for family, label in FAMILIES.items():
        for dose in (10, 100):
            row = index[family, dose]["models"][DEFAULT]
            lines.append(
                f"| {label} | {dose}% | {ci(row['token_change_pct'])} | {ci(row['fallback_change_pp'], 5)} |"
            )
    lines += [
        "",
        "## How do the same edits affect other tokenizers?",
        "",
        ("The curves show net change from each tokenizer’s clean total. Removing diacritics can shorten "
         "some encodings even when it makes others longer."),
        "",
        "![Net token change as more sites are edited across five tests](../leaderboards/noise-curves.svg)",
        "",
        ("The next chart counts only increases on individual passages and averages them over the dose range. "
         f"DeepSeek V4.1 Flash had the lowest average increase. {LABELS[DEFAULT]} used the fewest tokens "
         "across the 7,200 edited passages. [Rankings, paired intervals and decoding checks](../leaderboards/noise.md)"),
        "",
        "![Average increase by edit type and total tokens across all edited inputs](../leaderboards/noise.svg)",
        "",
        "## Sampling, edits and uncertainty",
        "",
        (
            f"We drew {PER_DOMAIN} documents without replacement from each of the [public Romanian sources]"
            f"(../../data/public/manifest.json) in order of Wikipedia, Wikisource books and Wikisource legal texts. "
            f"Each contributed one uniformly positioned window of {WIDTH} code points after NFC and Romanian "
            f"normalization (seed {SAMPLE_SEED}). Shorter documents were excluded. Windows may cut words. "
            "The sample gives the three sources equal space and results apply to these passages."
        ),
        "",
        (
            f"Each edit family starts from clean text. We shuffle all eligible positions once with seed {EDIT_SEED} "
            "and take the requested percentage rounded down to whole edits. Higher doses keep earlier positions "
            "and replacements. All tokenizers see exactly the same edits."
        ),
        "",
        "- **Legacy cedillas** replace ș and ț with ş and ţ, including uppercase. Normalization reverses these edits.",
        "- **Missing diacritics** map ă, â, î, ș and ț to a, a, i, s and t, preserving case.",
        (
            "- **Double spaces** duplicate a single ordinary space between a non-whitespace character and "
            "an ASCII letter."
        ),
        (
            "- **Artificial Latin letters** and **artificial emoji** replace the ASCII letters following those "
            "same spaces. We draw uniformly with replacement from Latin Extended-A (U+0100–U+017F) excluding Romanian diacritics "
            "and their legacy forms, or from U+1F600–U+1F64F, respectively. The Latin test deliberately probes "
            "a block targeted by the extra coverage rules. These positions and alphabets limit generalization."
        ),
        "",
        (
            f"We resampled documents within source with replacement {DRAWS:,} times (seed {RESAMPLE_SEED}). "
            "Each draw keeps all tokenizers and conditions paired. Ratios use pooled counts on that draw. "
            "Intervals are the 2.5th and 97.5th percentiles, pointwise and conditional on the fixed edits. "
            "They omit variation across edit seeds and training runs."
        ),
        "",
        (
            f"All {n * len(index) * len(LABELS):,} encodings reconstructed both the normalized text and its UTF-8 "
            "bytes exactly. We used raw content encoding and rejected empty results and reserved or invalid IDs."
        ),
        "",
        "## Reproduce offline",
        "",
        (
            "Run from the repository root with the benchmark dependencies installed. The [benchmark]"
            "(../../benchmarks/sensitivity_noise.py) checks public input metadata and model hashes. "
            "The [machine-readable results](noise.json) contain the clean condition and every dose, "
            "including counts, input hashes, paired estimates and 95% intervals. They contain no passages."
        ),
        "",
        "```sh",
        "python -m benchmarks.sensitivity_noise --check",
        "```",
        "",
        "Replace `--check` with `--output out/sensitivity` to write fresh results.",
    ]
    return "\n".join(lines) + "\n"


def render(data):
    index = {(row["family"], row["dose_pct"]): row for row in data["conditions"]}
    return {
        "noise.json": json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        "noise.md": markdown(index),
        "noise.svg": figure(index),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=ROOT / "out/sensitivity")
    mode.add_argument("--check", action="store_true", help="Replay and compare all files without writing")
    args = parser.parse_args(argv)
    for name, body in render(measure()).items():
        if args.check:
            if (REPORT / name).read_bytes() != body.encode():
                raise ValueError(f"{name} differs from the saved evidence")
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / name).write_bytes(body.encode())
    print("Matched the saved measurements." if args.check else f"Wrote {args.output}")


if __name__ == "__main__":
    main()

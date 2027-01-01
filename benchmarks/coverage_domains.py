"""Compare SuperBPE B profiles on locked translations, heldout data and synthetic probes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import tokenizers

from rai_superbpe import B96, MODELS, REGIONAL, UNICODE, load, normalize, raw_batch
from rai_superbpe.names import COVERAGE, RELEASE, label_for
from rai_superbpe.runtime import _byte_map
from rai_superbpe.train_bpe import N_SPECIAL, SPECIAL_TOKENS

from .common import EXPERIMENT, ROOT, read, sha, texts
from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .json_stress import cases
from .parallel import DEST, read_counts
from .parallel_inputs import LOCK, member, verified
from .robustness import numeric
from .supplement import verify

B, REUSE = B96, COVERAGE[0]
SIZES = {B: 96000, REUSE: 96000, UNICODE: 96512, REGIONAL: 98304, RELEASE: 96000}
LABELS = {key: label_for(key).title for key in SIZES} | {RELEASE: "RAI BPE"}
COLORS = {B: INK, REUSE: BLUE, UNICODE: "#78538d", REGIONAL: PINE, RELEASE: GOLD}
HELDOUT = {"web": "Web", "en": "English", "code": "Code", "maths": "Mathematics"}
MAIN = {"ron_Latn": "FLORES RO", "eng_Latn": "FLORES EN", **HELDOUT}
REGIONAL_LANGUAGES = {"deu_Latn": "German", "hun_Latn": "Hungarian", "ukr_Cyrl": "Ukrainian",
                      "bul_Cyrl": "Bulgarian", "srp_Cyrl": "Serbian Cyrillic"}
PROBES = {"numbers": "Numbers", "literal": "Literal controls", "stress": "Mixed stress",
          "unicode": "Unicode", "emoji": "Emoji"}
SPLITS = {"dev": 997, "devtest": 1012}
REPORT = ROOT / "reports" / "coverage"


def flores(path):
    """Scan only the pinned FLORES archive, in one pass. WMT is not needed here."""
    data = {}
    with tarfile.open(verified(path, LOCK["archives"]["flores"], False), "r|gz") as archive:
        for item in archive:
            if not item.isfile() or not item.name.endswith((".dev", ".devtest")):
                continue
            code, split = Path(item.name).name.split(".")
            rows = [s.strip() for s in member(archive, item)]
            parts = data.setdefault(code, {})
            if len(rows) != SPLITS[split] or not all(rows) or split in parts:
                raise ValueError(f"Bad FLORES rows for {code} {split}")
            parts[split] = rows
    if len(data) != 204 or any(d.keys() != SPLITS.keys() for d in data.values()):
        raise ValueError("Incomplete FLORES language or split roster")
    return {code: [s for part in SPLITS for s in data[code][part]] for code in sorted(data)}


def probes():
    # Test short strings in isolation, after a space and inside mixed text.
    unicode = [
        "Ştiinţă", "s\u0327t\u0326a\u0306", "ş\u0327", "a\u0315\u0300", "\u0301\u0308",
        "e\u0301cole", "नमस्ते", "한글 한", "မြန်မာ", "中文𠀀", "عَرَبِيّ", "א\u200fב",
        "∫₀∞ x² dx ≠ ½", "Ω→π", "€\u00a0£\u202f¥", "\u2009\u200b\u2060\ufeff",
        "\x00\t\r\n", "\u2067abc\u2069", "\u007f\u0080\u07ff\u0800", "\ue000\U00010000\U0010ffff",
        "\ufffd", "𐍈𝄞", "▁│─┐", "\u0301" * 64,
    ]
    emoji = [
        "🇷🇴", "🇪🇺🇺🇳", "1️⃣", "#️⃣", "☀︎☀️", "👩🏽‍💻", "🧑🏿‍🚀", "👨‍👩‍👧‍👦", "🫱🏾‍🫲🏻", "👩‍❤️‍💋‍👩",
        "🏳️‍🌈", "🏴‍☠️", "❤️‍🔥", "🦮", "🙂‍↔️", "🏴\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
    ]

    def contexts(items):
        return [s for x in items for s in (x, " " + x, f"Iași\t{x} 42!")]

    return {"numbers": numeric(), "literal": list(SPECIAL_TOKENS),
            "stress": [s for _, s in cases(SPECIAL_TOKENS, 742909, 8000)],
            "unicode": contexts(unicode), "emoji": contexts(emoji)}


def inputs(path, extra):
    data = flores(path)
    heldout = read(EXPERIMENT / "input_hashes.json")
    for domain in HELDOUT:
        file = extra / (domain + ".jsonl")
        if sha(file) != heldout[domain]:
            raise ValueError(f"Input digest mismatch for {domain}")
        data[domain] = list(texts(file))
    data.update(probes())
    return data


def piece_tables(tok):
    """Dropping fragments and re-encoding preserves only whole characters, including U+FFFD."""
    alphabet = _byte_map()
    pieces, partial, complete = [b""] * N_SPECIAL, [False] * N_SPECIAL, [0] * N_SPECIAL
    for i in range(N_SPECIAL, tok.get_vocab_size()):
        piece = bytes(map(alphabet.__getitem__, tok.id_to_token(i)))
        whole = piece.decode("utf-8", errors="ignore")
        pieces.append(piece)
        partial.append(whole.encode() != piece)
        complete.append(len(whole))
    return pieces, partial, complete


def score(tok, tables, docs, domain):
    """Return one row of evidence and ordered token / partial-token pairs."""
    pieces, partial, complete = tables
    rows = []
    changed = splits = size = 0
    for start in range(0, len(docs), 128):
        batch = docs[start:start + 128]
        for i, (text, ids) in enumerate(zip(batch, raw_batch(tok, batch), strict=True), start):
            if not ids or min(ids) < N_SPECIAL or max(ids) >= len(pieces):
                raise ValueError(f"Missing, reserved or invalid IDs on {domain} row {i}")
            target = normalize(text)
            raw = target.encode()
            if tok.decode(ids, skip_special_tokens=False) != target or b"".join(map(pieces.__getitem__, ids)) != raw:
                raise ValueError(f"Reconstruction failed on {domain} row {i}")
            changed += target != text
            size += len(raw)
            count = sum(map(partial.__getitem__, ids))
            if count:
                # Each code point is either complete in one piece or split across two or more.
                splits += len(target) - sum(map(complete.__getitem__, ids))
            rows.append((len(ids), count))
    if not rows:
        raise ValueError(f"Empty domain {domain}")
    pairs = np.asarray(rows, dtype=np.int64)
    tokens, fragments = map(int, pairs.sum(axis=0))
    row = {"docs": len(rows), "normalized_docs": changed, "utf8_bytes": size, "tokens": tokens, "partial": fragments,
               "splits": splits, "affected": int(np.count_nonzero(pairs[:, 1])),
               "bytes_per_token": round(size / tokens, 6), "fallback_pct": round(100 * fragments / tokens, 6),
               "document_counts_sha256": hashlib.sha256(pairs.astype("<u4").tobytes()).hexdigest()}
    return row, pairs


def compare(name, domain, pairs, base):
    """Check individual inputs. A large improvement cannot mask a regression elsewhere."""
    if pairs.shape != base.shape:
        raise ValueError("Mismatched document counts")
    delta = pairs - base
    if name in (*COVERAGE, REGIONAL) and np.any(delta > 0):
        i, column = np.argwhere(delta > 0)[0]
        raise ValueError(f"{name} increased {('tokens', 'partial tokens')[column]} on {domain} row {i}")
    # Regional merges can shorten text without removing a partial token, raising its share.
    higher = pairs[:, 1] * base[:, 0] > base[:, 1] * pairs[:, 0]
    if name in COVERAGE and np.any(higher):
        raise ValueError(f"{name} increased the fallback rate on {domain}")
    return {"shorter": int((delta[:, 0] < 0).sum()), "longer": int((delta[:, 0] > 0).sum()),
                "fewer_partial": int((delta[:, 1] < 0).sum()), "more_partial": int((delta[:, 1] > 0).sum()),
                "higher_fallback": int(higher.sum()),
                "savings_pct": round(-100 * int(delta[:, 0].sum()) / int(base[:, 0].sum()), 6)}


def measure(data):
    archived = read_counts(DEST / "counts.json.gz")["models"]
    summaries = read(EXPERIMENT / "summary.json")
    base, previous, rows = {}, {}, []
    for name, size in SIZES.items():
        tok = load(name)
        if tok.get_vocab_size() != size:
            raise ValueError(f"Unexpected vocabulary for {name}")
        tables = piece_tables(tok)
        heldout = {}
        for domain, docs in data.items():
            scorecard, pairs = score(tok, tables, docs, domain)
            if name == B:
                base[domain] = pairs
            if name == UNICODE:
                previous[domain] = pairs
            if name == REGIONAL:
                compare(name, domain, pairs, previous[domain])
            if domain in ("ron_Latn", "eng_Latn"):
                lang = "ro" if domain == "ron_Latn" else "en"
                expected = archived[name]["flores"][lang]
                if pairs[:, 0].tolist() != expected["counts"] or scorecard["normalized_docs"] != expected["changed"]:
                    raise ValueError(f"FLORES replay mismatch for {name} {domain}")
            elif name in (B, RELEASE) and domain in HELDOUT:
                heldout[domain] = {"counts": pairs[:, 0].tolist()}
            rows.append(dict(domain=domain, model=name, **scorecard, **compare(name, domain, pairs, base[domain])))
        if heldout:
            verify(name, heldout, summaries)
        print(f"{name} checked {sum(map(len, data.values())):,} rows", flush=True)
        del tok
    return rows


def summary(rows):
    """Pool within a collection only. Translations, heldout texts and probes have different units."""
    hashes = read(MODELS.parent / "checksums.json")
    extra = read(EXPERIMENT / "input_hashes.json")
    metadata = {
        "tokenizers": tokenizers.__version__,
        "vocab": SIZES,
        "files_sha256": {k: v for k, v in hashes.items() if k.split("/")[0] in SIZES},
        "inputs_sha256": {"flores": LOCK["archives"]["flores"]["sha256"], **{k: extra[k] for k in HELDOUT}},
        "probes_sha256": hashlib.sha256(
            json.dumps(probes(), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "flores_splits": SPLITS,
    }
    keys = ("docs", "normalized_docs", "utf8_bytes", "tokens", "partial", "splits", "affected",
            "shorter", "longer", "fewer_partial", "more_partial", "higher_fallback")
    languages = {r["domain"] for r in rows}.difference(HELDOUT, PROBES)
    for group, domains in (("flores", languages), ("heldout", HELDOUT), ("probes", PROBES)):
        models = metadata[group] = {}
        for name in SIZES:
            subset = [r for r in rows if r["model"] == name and r["domain"] in domains]
            row = models[name] = {k: sum(r[k] for r in subset) for k in keys}
            row["fallback_pct"] = round(100 * row["partial"] / row["tokens"], 6)
            row["bytes_per_token"] = round(row["utf8_bytes"] / row["tokens"], 6)
            row["reconstruction_failures"] = 0  # score raises before returning a row on any mismatch
    return metadata


def figure(index):
    title = "Byte fallback on translations and heldout text"
    desc = "Partial tokens as a percentage of all tokens. The two groups use different scales. Lower is better."
    chart = Chart(554, title, desc)
    chart.label(32, 42, "RAI   /   COVERAGE", 16, PINE, 700)
    chart.label(1008, 42, "2,009 translation pairs    /    2,250 heldout documents", 16, MUTED, 500, "end")
    chart.label(32, 88, title, 32, INK, 700)
    chart.label(32, 122, "Share of tokens that start or end inside a UTF-8 character. Lower is better.", 18, MUTED)
    for i, (model, color) in enumerate(COLORS.items()):
        y = 238 + 59 * i
        if i % 2 == 0:
            chart.box(18, y - 22, 1004, 56, "#ffffff", 6)
        chart.label(32, y + 9, LABELS[model], 17, color, 650)
    for j, (domain, label) in enumerate(MAIN.items()):
        x = 324 + 114 * j + (18 if j >= 3 else 0)
        peak = 0.05 if j < 3 else 2.5
        if j in (0, 3):
            chart.label(x + 161, 160, f"Scale   0 – {peak}%", 16, MUTED, 600, "middle")
            chart.box(x, 172, 322, 1, "#b3c4d2", 0)
        chart.label(x + 47, 198, label, 15, INK, 600, "middle")
        for i, (model, color) in enumerate(COLORS.items()):
            y = 238 + 59 * i
            pct = index[domain, model]["fallback_pct"]
            if pct > peak:
                raise ValueError(f"{domain} exceeds the chart scale")
            chart.label(x + 47, y, f"{pct:.4f}%", 17, color, 650, "middle")
            chart.box(x, y + 10, 94, 8, "#dce6ec")
            chart.box(x, y + 10, 94 * pct / peak, 8, color)
    chart.label(32, 533, "The scale changes after Web. All five tokenizers reconstruct every normalized input exactly.",
                16, MUTED)
    return chart.svg()


def markdown(index, info):
    def table(labels, models=SIZES):
        lines = [
            "| Dataset | Inputs | " + " | ".join(LABELS[m] for m in models) + " |",
            "|---|---:|" + "---:|" * len(models),
        ]
        for domain, title in labels.items():
            cells = [f"{index[domain, m]['tokens']:,} / {index[domain, m]['partial']:,}" for m in models]
            lines.append(f"| {title} | {index[domain, B]['docs']:,} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def total(name, field):
        return sum(info[group][name][field] for group in ("flores", "heldout", "probes"))

    def improved(model):
        return sum(row["fewer_partial"] > 0 for (domain, name), row in index.items()
                   if name == model and domain not in HELDOUT and domain not in PROBES)

    heldout = info["heldout"]
    before, after = heldout[UNICODE], heldout[REGIONAL]
    regional = {name: {metric: sum(index[d, name][metric] for d in REGIONAL_LANGUAGES)
                       for metric in ("tokens", "partial")} for name in (UNICODE, REGIONAL)}
    old, new = regional[UNICODE], regional[REGIONAL]
    lines = [
        "# Byte coverage across languages and domains",
        "",
        (f"On {before['docs']:,} heldout documents, **SuperBPE B Unicode + regional** (the v1.4.0 default) "
        f"reduced partial tokens from **{before['partial']:,} to {after['partial']:,}** compared with SuperBPE B Unicode. "
        f"It used {before['tokens'] - after['tokens']:,} fewer tokens overall "
        f"({100 * (1 - after['tokens']/before['tokens']):.3f}%). On the paired FLORES-200 translations, "
        f"the new default produced {index['ron_Latn', REGIONAL]['partial']} partial tokens for Romanian and "
        f"{index['eng_Latn', REGIONAL]['partial']} for English."),
        "",
        "![Partial-token rates for five tokenizers across six datasets](domains.svg)",
        "",
        "## Matched sentences and heldout documents",
        "",
        ("Each cell shows **total tokens / partial tokens**. A partial token starts or ends inside a UTF-8 code "
        "point. Fallback is the share of all tokens that are partial. A four-byte character can count as several "
        "partial tokens but only one split code point."),
        "",
        table(MAIN),
        "",
        "| Model | Vocabulary | FLORES RO vs EN | Heldout bytes/token | Heldout fallback | Heldout inputs with splits |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, size in SIZES.items():
        gap = 100 * (index["ron_Latn", name]["tokens"] / index["eng_Latn", name]["tokens"] - 1)
        row = heldout[name]
        lines.append(f"| {LABELS[name]} | {size:,} | {gap:+.3f}% | {row['bytes_per_token']:.4f} | "
                     f"{row['fallback_pct']:.4f}% | {row['affected']:,} |")
    lines += [
        "",
        ("The gap compares total Romanian tokens with total English tokens on the same sentences. "
        "Higher bytes per token means better compression on the same normalized text. "
        "Heldout ratios pool all four files, so longer documents contribute more."),
        "",
        "### How do other tokenizers compare on the same four domains?",
        "",
        ("The [wider comparison](../leaderboards/domains.md#held-out-documents) flags tokens that produce "
         "a replacement character when decoded alone. This also flags 184 intact replacement characters "
         "in the math text for SuperBPE B Unicode. That explains its 0.380% pooled rate below compared "
         "with 0.3684% using exact byte boundaries above."),
        "",
        "![Bytes per token and fallback estimates on 2,250 documents](../leaderboards/domains.svg)",
        "",
        "## All 204 FLORES language and script variants",
        "",
        ("Each variant has the same 997 dev and 1,012 devtest positions. The totals below include Romanian "
        "and English once. Each language contributes equally many sentences, while scripts with more tokens "
        "carry more weight in the pooled fallback rate."),
        "",
        "| Model | Tokens | Partial | Fallback | Split code points | Shorter than SuperBPE B | Longer than SuperBPE B |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in info["flores"].items():
        lines.append(f"| {LABELS[name]} | {row['tokens']:,} | {row['partial']:,} | {row['fallback_pct']:.3f}% | "
                     f"{row['splits']:,} | {row['shorter']:,} | {row['longer']:,} |")
    lines += [
        "",
        (f"Compared with SuperBPE B, SuperBPE B Reuse reduced partial tokens in {improved(REUSE)} variants, "
        f"SuperBPE B Unicode in {improved(UNICODE)} and SuperBPE B Unicode + regional in {improved(REGIONAL)}. "
        f"With the new default, {index['jpn_Jpan', REGIONAL]['fallback_pct']:.2f}% of tokens on Japanese text "
        f"were partial, compared with {index['rus_Cyrl', REGIONAL]['fallback_pct']:.2f}% on Russian."),
        "",
        "### Five languages in the regional training mix",
        "",
        (f"Across the five non-Romanian languages in the [regional fit](../../docs/regional.md), "
        f"the total fell from {old['tokens']:,} to {new['tokens']:,} tokens "
        f"(**{100 * (1 - new['tokens']/old['tokens']):.2f}% fewer**) and from {old['partial']:,} to "
        f"{new['partial']:,} partial tokens. The comparison includes both the 1,280 extra Unicode rules "
        "and the 512 regional merges. Each cell shows **total tokens / partial tokens**."),
        "",
        table(REGIONAL_LANGUAGES, regional),
        "",
        "### Which writing systems account for the difference?",
        "",
        ("The [wider comparison](../leaderboards/domains.md#flores-200-across-204-language-and-script-subsets) "
         "groups the same 204 subsets by script and separates Romanian and English from the other Latin-script texts. "
         "Compare tokenizers within each column because UTF-8 character width varies by script."),
        "",
        "![Compression and estimated fallback by script](../leaderboards/domains-languages.svg)",
        "",
        "## Robustness probes",
        "",
        table(PROBES),
        "",
        ("The mixed stress set uses 1,000 cases per family from the existing generator with seed 742909. "
        "The numeric set uses the existing seed-30 templates. Each of the 128 controls is encoded as literal "
        "text. Dedicated Unicode and emoji cases run alone, after a space and in a sentence fragment. They "
        "cover stacked marks, bidirectional text, nonbreaking spaces, a literal U+FFFD, rare code points, "
        "skin tones, joiners, flags and variation selectors. On the emoji probes, partial tokens fell from "
        f"{index['emoji', UNICODE]['partial']} with SuperBPE B Unicode to {index['emoji', REGIONAL]['partial']} "
        "with SuperBPE B Unicode + regional. These probes measure behavior on specific strings."),
        "",
        "## Per-input checks",
        "",
        (f"All five tokenizers reconstructed the normalized text and its UTF-8 bytes exactly on all "
        f"**{total(B, 'docs'):,} inputs**. No literal input emitted a reserved ID. Relative to SuperBPE B, "
        "none of the three SuperBPE variants increased any individual token count or partial-token count. "
        "The same checks passed for SuperBPE B Unicode + regional against SuperBPE B Unicode. "
        "A shorter encoding with the same number of partial tokens has a higher fallback rate. "
        "The table uses SuperBPE B as the reference."),
        "",
        "| Model | Shorter | Same length | Longer | Fewer partial tokens | More partial tokens | Higher fallback rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in (REUSE, UNICODE, REGIONAL, RELEASE):
        shorter, longer = total(name, "shorter"), total(name, "longer")
        lines.append(f"| {LABELS[name]} | {shorter:,} | {total(name, 'docs')-shorter-longer:,} | {longer:,} | "
                     f"{total(name, 'fewer_partial'):,} | {total(name, 'more_partial'):,} | "
                     f"{total(name, 'higher_fallback'):,} |")
    lines += [
        "",
        ("FLORES follows the [parallel study](../../docs/parallel.md) and trims sentence edges. The tokenizer "
        "applies NFC and maps Romanian cedillas to comma-below letters. This changes one sentence on each "
        f"of the Romanian and English sides. Across FLORES, {info['flores'][B]['normalized_docs']:,} "
        f"sentences change, including {index['tur_Latn', B]['normalized_docs']:,} in Turkish. "
        "The heldout reader normalizes before encoding. The CSV counts normalization changes "
        "relative to what the encoder received. These results concern tokenization only."),
        "",
        "## Reproduce offline",
        "",
        ("[Per-dataset CSV](domains.csv) · [Pooled counts and SHA-256 locks](domains.json) · "
        "[Benchmark source](../../benchmarks/coverage_domains.py)"),
        "",
        ("Use the repository's benchmark dependencies and a local copy of the [pinned FLORES-200 archive]"
        "(../../data/parallel.json). The heldout directory must contain the original web, en, code and maths "
        "JSONL files matching [the experiment hashes](../experiment/input_hashes.json). "
        "The report contains no corpus text."),
        "",
        "```sh",
        "python -m benchmarks.coverage_domains --flores /path/to/flores.tgz --extra-domains /path/to/heldout --check",
        "```",
        "",
        ("Run from the repository root with the local package installed. Replace `--check` with "
        "`--output out/coverage` for fresh files. The benchmark uses `load()` with the IDs below and "
        "`raw_batch()` without added controls. It checks all five tokenizers against the archived Romanian "
        "and English FLORES lengths. For SuperBPE B and RAI BPE it also checks the archived lengths "
        "on all four heldout files. Each CSV digest covers "
        "ordered pairs of token and partial-token counts as little-endian unsigned 32-bit integers. "
        "Positive savings mean fewer tokens than SuperBPE B."),
        "",
        *[f"- {label} uses `{name}`" for name, label in LABELS.items()],
    ]
    return "\n".join(lines) + "\n"


def render(rows):
    index = {(r["domain"], r["model"]): r for r in rows}
    info = summary(rows)
    stream = io.StringIO()
    table = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    return {"domains.csv": stream.getvalue(), "domains.json": json.dumps(info, indent=2) + "\n",
            "domains.svg": figure(index) + "\n", "domains.md": markdown(index, info)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flores", type=Path, default=ROOT / "out/parallel-inputs/flores.tgz")
    parser.add_argument("--extra-domains", type=Path, required=True, help="Locked web/en/code/maths JSONL directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=ROOT / "out/coverage")
    mode.add_argument("--check", action="store_true", help="Compare with reports/coverage without writing")
    args = parser.parse_args(argv)
    artifacts = render(measure(inputs(args.flores, args.extra_domains)))
    for file, text in artifacts.items():
        if args.check:
            if (REPORT / file).read_bytes() != text.encode():
                raise ValueError(f"{file} differs from the saved evidence")
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / file).write_bytes(text.encode())
    print("Matched the saved measurements." if args.check else f"Wrote {args.output}")


if __name__ == "__main__":
    main()

"""Render the production-size merge experiments from paired counts."""
from html import escape

from rai_superbpe.names import RELEASE

LABELS = {
    RELEASE: "RAI BPE 96k",
    "neurograf-80k": "Neurograf 80k",
    "superBPE-unicode": "SuperBPE B Unicode",
    **{key: "SuperBPE B " + label for key, label in [
        ("balanced", "balanced refit"), ("survival", "edit survival"), ("prefix", "word boundaries"),
        ("morphology", "suffix families"), ("wordforms", "word forms"), ("hybrid", "hybrid"),
        ("compact", "compact"), ("regional", "regional +512"), ("wide", "Unicode +1,792"),
        ("append", "Unicode + regional"), ("combined", "balanced + extensions"),
        ("hybrid-plus", "hybrid + extensions"),
    ]},
}


def figure(title, subtitle, columns, rows, highlight):
    """Horizontal small multiples, each with its own zero-based scale."""
    height = 153 + len(rows) * 40
    width = 1140
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#17334b;font-size:16px;font-variant-numeric:tabular-nums}</style>',
        '<rect width="100%" height="100%" fill="#f7fafc" rx="14"/>',
        f'<text x="24" y="39" style="font-size:25px;font-weight:700">{escape(title)}</text>',
        f'<text x="24" y="70">{escape(subtitle)}</text>',
    ]
    step = (width - 348) / len(columns)
    for i, (label, _, _) in enumerate(columns):
        svg.append(f'<text x="{332+i*step}" y="110" font-weight="600">{escape(label)}</text>')
    for i, (key, values) in enumerate(rows.items()):
        y = 143 + 40 * i
        color = "#0b837b" if key in highlight else "#517bb3"
        svg.extend(['<g>', f'<title>{escape(key)}</title>',
                    f'<text x="24" y="{y+5}" font-weight="600">{escape(key)}</text>'])
        for j, (value, (_, limit, fmt)) in enumerate(zip(values, columns, strict=True)):
            x = 332 + j * step
            if not 0 <= value <= limit:
                raise ValueError(f"{key} outside figure range")
            for w, fill in ((step-102, "#e1e9f1"), ((step-102)*value/limit, color)):
                svg.append(f'<rect x="{x}" y="{y-7}" width="{w:.3f}" height="14" rx="3" fill="{fill}"/>')
            svg.append(f'<text x="{x+step-24}" y="{y+5}" text-anchor="end">{fmt.format(value)}</text>')
        svg.append("</g>")
    return "\n".join(svg + ["</svg>", ""])


def figures(data, stats, timing, scratch):
    models = data["models"]
    ext = ("superBPE-unicode", "regional", "wide", "append", "combined", "hybrid-plus")
    base = models[ext[0]]["public"]
    coverage = figure(
        "How to spend 1,792 additional rows",
        "Public token savings versus SuperBPE B Unicode on 3,126 documents. Lower fallback is better on both tests.",
        [("Tokens saved ↑", 5500, "{:,.0f}"), ("G2 fallback ↓", .045, "{:.4f}%"),
         ("10% emoji edits ↓", 9, "{:.3f}%")],
        {LABELS[k]: [base-models[k]["public"], models[k]["fallback"], models[k]["emoji"]] for k in ext},
        {LABELS[k] for k in ("wide", "append")},
    )
    cache = figure(
        "Delaying one or two tokens reduces discarded work",
        "SuperBPE B Unicode + regional on 500 appends per cut type. Final prefill counts include any deferred tokens.",
        [("Cache rollbacks ↓", 500, "{:.0f}"), ("IDs discarded ↓", 650, "{:.0f}"), ("Final prefill IDs ↓", 6000, "{:,.0f}")],
        {f"{label} · defer {delay}": [row["rollbacks"], row["discarded"], row["prefill"]]
         for key, label in (("word", "Between words"), ("inside", "Inside a word"))
         for delay, row in sorted(models["append"]["cache"][key].items())},
        {"Between words · defer 1", "Inside a word · defer 1"},
    )
    timing_keys = {"quota-both-B": "SuperBPE B", "quota-both-B-unicode": "SuperBPE B Unicode",
                   "quota-both-B-reuse": "SuperBPE B Reuse", "salamandra-2b-256k": "Salamandra 2B",
                   "neurograf-80k": "Neurograf 80k", RELEASE: "RAI BPE 96k"}
    cpu = figure(
        "Batch encoding on 90 Romanian documents",
        "Selected rows from the 58-tokenizer replay. Five timed runs per tokenizer with six workers under concurrent CPU load.",
        [("Encode MB/s ↑", 30, "{:.2f}"), ("Decode MB/s ↑", 25, "{:.2f}")],
        {timing_keys[k]: [timing[k]["encode_MBps"], timing[k]["decode_MBps"]]
         for k in sorted(timing_keys, key=lambda k: -timing[k]["encode_MBps"])},
        {"SuperBPE B Unicode"},
    )
    morph = figure(
        "Where word-form rules help",
        "Tokens per distinct inflected form on the Romanian-RRT test split. Lower is better on both measures.",
        [("Isolated form ↓", 2.4, "{:.3f}"), ("After a space ↓", 1.25, "{:.3f}")],
        {LABELS[k]: [stats[k]["bare"], stats[k]["spaced"]]
         for k in ("superBPE-unicode", "morphology", "hybrid", "wordforms", RELEASE, "neurograf-80k")},
        {LABELS["wordforms"]},
    )
    loss = figure(
        "Early learning on identical Romanian text",
        "Rai-150M architecture after 256 updates. Mean held-out bits per byte over two seeds. Lower is better.",
        [("Original text ↓", 3, "{:.5f}"), ("Without diacritics ↓", 3, "{:.5f}")],
        {LABELS[key]: [scratch[k]["mean_bpb"], scratch[k]["mean_plain"]]
         for k, key in (("rai", RELEASE), ("unicode", "superBPE-unicode"), ("regional", "append"), ("balanced", "balanced"))},
        {LABELS[RELEASE]},
    )
    return {"coverage.svg": coverage, "prefill.svg": cache, "cpu.svg": cpu,
            "forms.svg": morph, "scratch.svg": loss}



def markdown(data, stats, arms, controls):
    rows = data["models"]
    lines = [
        "# SuperBPE merge selection at production vocabulary sizes",
        "",
        "**SuperBPE B Unicode + regional became the default in v1.4.0.** It preserved all 96,512 existing ID meanings and shortened 807 documents without lengthening any. The balanced refit reduced the public token total at the same "
        "vocabulary size. The Unicode-only extension gave the lowest G2 fallback. The balanced refit with both "
        "extensions saved the most tokens overall, but lengthened some documents and changed existing IDs.",
        "",
        "[How we trained and tested](../../docs/selection.md) · [Paired counts](counts.json) · "
        "[From-scratch model quality](../../docs/scratch.md) · [Test index](../../docs/benchmark-index.md)",
        "",
        "![Public savings, G2 fallback and the 10% emoji stress test](coverage.svg)",
        "",
        "## Compression and fallback",
        "",
        "Savings compare 3,126 paired documents against SuperBPE B Unicode. Intervals resample whole documents "
        "1,000 times. G2 weights five domains equally over 3,806 documents. Its fallback proxy counts IDs that "
        "decode individually with U+FFFD. Stripped overhead compares tokens per word without diacritics to the "
        "standard spelling. The emoji column uses 10% substitutions on 288 passages.",
        "",
        "| Tokenizer | IDs | Public tokens ↓ | Saved [95% interval] | Longer docs ↓ | G2 fallback ↓ | Stripped overhead ↓ | Emoji fallback ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in (*arms, *controls):
        r = rows[key]
        saved, longer = "—", "—"
        if key in arms:
            p = r["paired"]
            lo, hi = p["ci95"]
            saved = f'{p["savings_pct"]:+.3f}% [{lo:+.3f}, {hi:+.3f}]'
            longer = str(p["longer"])
        lines.append(f'| {LABELS[key]} | {r["vocab"]:,} | {int(r["public"]):,} | {saved} | {longer} | '
                     f'{r["fallback"]:.5f}% | {r["stripped"]:+.3f}% | {r["emoji"]:.3f}% |')
    if "against_leader" in rows["combined"]:
        paired = rows["combined"]["against_leader"]
        lo, hi = paired["ci95"]
        lines.extend(["", "Compared with the published [SuperBPE A leader](../../README.md#romanian-leaderboard), "
                      f'SuperBPE B balanced + extensions saved {paired["savings_pct"]:.3f}% of tokens '
                      f'(paired 95% interval {lo:+.3f}% to {hi:+.3f}%). The interval includes zero.'])
    lines.extend([
        "", "## Wording and prefix reuse", "",
        "For 450 synthetic rewrites, movement is the mean absolute token change and survival tracks applied "
        "rules at aligned byte spans. The separate 414-sentence Romanian-RRT test strips diacritics and attempts "
        "one adjacent transposition. It counts final fitted merges at unchanged character positions. "
        "RAI108 movement uses stripped prompts. Word rollback covers 500 cuts and prefill averages all 2,500 appends.",
        "",
        "| Tokenizer | Rewrite tokens ↓ | Movement ↓ | Rules kept ↑ | RRT roots kept ↑ | RAI108 movement ↓ | Word rollback ↓ | Prefill IDs ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key in (*arms, *controls):
        r, s = rows[key], stats[key]
        rates = f'{s["rewrites"]:.2f}% | {s["survival"]:.2f}%' if key in arms else "— | —"
        lines.append(f'| {LABELS[key]} | {r["both"]:,} | {r["absolute"]:.3f} | {rates} | '
                     f'{r["rai108"]:.3f} | {s["word_rollback"]:.1f}% | {r["prefill"]:.3f} |')
    lines.extend([
        "", "## Inflected words", "",
        "Each Romanian-RRT lemma and part of speech contributes its distinct lowercase forms. "
        "We score 2,349 forms in 869 families, alone and after one space. The interval estimates the change in "
        "tokens per isolated form against SuperBPE B Unicode with 2,000 paired family resamples. "
        "The separate G2 columns use its 48 inflected forms and its clitic probes.",
        "",
        "| Tokenizer | RRT alone ↓ | 95% change interval | RRT after space ↓ | G2 alone ↓ | G2 in context ↓ | G2 clitics ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key in (*arms, *controls):
        r, s = rows[key], stats[key]
        lo, hi = s["ci"]
        lines.append(f'| {LABELS[key]} | {s["bare"]:.3f} | [{lo:+.3f}, {hi:+.3f}] | {s["spaced"]:.3f} | '
                     f'{r["alone"]:.2f} | {r["inflection"]:.2f} | {r["clitic"]:.2f} |')
    lines.extend([
        "", "![Isolated and space-prefixed forms](forms.svg)",
        "", "## Deferred prefill", "",
        "![How delaying one or two tokens affects unfinished prompts](prefill.svg)", "",
        "Each row uses SuperBPE B Unicode + regional. The total includes initial prefill and the final update. "
        "Delaying work leaves the tokenizer output unchanged. It can reduce the work discarded and increase "
        "the work left when the final chunk arrives. These are token counts.",
        "",
        "| Deferred IDs | Rollbacks ↓ | Discarded IDs ↓ | Final prefill IDs ↓ | Total processed IDs ↓ |",
        "|---:|---:|---:|---:|---:|",
    ])
    for delay in ("0", "1", "2"):
        counts = rows["append"]["cache"].values()
        nums = [sum(v[delay][m] for v in counts) for m in ("rollbacks", "discarded", "prefill", "total")]
        lines.append(f'| {delay} | ' + " | ".join(f"{n:,}" for n in nums) + " |")
    if "extended" in rows[arms[0]]:
        lines.extend(additional(rows, arms))
    lines.extend(["", "## CPU encoding", "", "[![Selected results from the 58-tokenizer replay](cpu.svg)](cpu.md)", "",
                  "The [current 59-tokenizer ranking](../leaderboards/throughput.md) includes the regional default. "
                  "The [earlier timing study](../../docs/encoding-optimization.md) used SuperBPE B Unicode and a new "
                  "optional encoder. It includes a [58-tokenizer table](cpu.md) and a separate comparison against "
                  "the experimental Rust implementation.",
                  "", "## Interpretation", "",
                  "These exploratory intervals describe the sampled items. They do not adjust for choosing "
                  "among multiple recipes. Some candidate changes improve one set and regress on another. "
                  "The [Rai-150M screen](../../docs/scratch.md) covers both Unicode tokenizers, the balanced refit and released RAI BPE 96k. "
                  "Other refits and extensions have no equivalent downstream result.", ""])
    return "\n".join(lines)


def speed(timing):
    from .compare_common import name

    ordered = sorted(timing, key=lambda k: -timing[k]["encode_MBps"])
    decoding = sorted(timing, key=lambda k: -timing[k]["decode_MBps"])
    lines = [
        "# CPU speed with the optimized native encoder", "",
        "Five measured runs after warm-up on 90 Romanian documents, 309,695 bytes, six workers. "
        "Other CPU jobs ran concurrently. The test checks the token totals and failed round trips against "
        "the [original measurements](../throughput-58.json). For the new default, see the [59-tokenizer leaderboard](../leaderboards/throughput.md). See the [method](../../docs/encoding-optimization.md) "
        "and [all measured times](../encoding-optimization-58.json).",
        "", "![Selected encoding and decoding speeds](cpu.svg)", "",
        "| Encode rank | Tokenizer | Backend | Tokens | Encode MB/s ↑ | Decode MB/s ↑ | Decode rank | Failures |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, key in enumerate(ordered, 1):
        row = timing[key]
        lines.append(f'| {rank} | {name(key)} | {row["backend"]} | {row["tokens"]:,} | '
                     f'{row["encode_MBps"]:.2f} | {row["decode_MBps"]:.2f} | {decoding.index(key)+1} | '
                     f'{row["roundtrip_failures"]} |')
    return "\n".join(lines) + "\n"


def additional(models, arms):
    first = models[arms[0]]["extended"]
    lines = [
        "", "## Translation, held-out text and proxy training", "",
        "The same checkpoints ran through [all 12 suites](../../docs/experiments.md). "
        "Romanian totals use 2,009 FLORES-200 and 1,999 WMT16 sentences. The regional column sums German, "
        "Hungarian, Ukrainian, Serbian and Bulgarian on FLORES-200 and compares against SuperBPE B Unicode. "
        "The four held-out domains contain 2,250 documents. Positive savings mean fewer tokens.",
        "",
        "| Tokenizer | FLORES-200 ↓ | WMT16 ↓ | Regional savings ↑ | Held-out tokens ↓ | Proxy BPB 42 ↓ | Proxy BPB 73 ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in arms:
        r = models[k]["extended"]
        savings = 100 * (1 - sum(r["regional"].values()) / sum(first["regional"].values()))
        a, b = r["proxy"]
        t = r["translations"]
        lines.append(f'| {LABELS[k]} | {t["FLORES-200"]:,} | {t["WMT16"]:,} | {savings:+.3f}% | '
                     f'{r["domains"]["Heldout tokens"]:,} | {a["bpb"]:.5f} | {b["bpb"]:.5f} |')
    base = models[arms[0]]
    passed = sum(models[k]["public"] <= base["public"] and models[k]["fallback"] <= base["fallback"]
                 for k in arms[1:])
    lines.extend(["", f"**{passed} of {len(arms) - 1} candidates** met both "
                  "[v1.3.0 limits](../../docs/experiments.md#resume-check-regressions-and-promote). "
                  "Neither public token count nor G2 fallback could increase relative to SuperBPE B Unicode. "
                  "These limits do not test model quality or ID compatibility.",
                  "", "Each [small decoder](../../docs/benchmarks.md#equal-byte-language-model-proxy) "
                  "started with random embeddings. Equal input bytes leave different token counts, and changing "
                  "vocabulary size changes parameter count. The Rai-150M study is separate. "
                  "The [machine-readable results](counts.json) also include integration, CPU timing, "
                  "FLORES+, all-subset totals and GPU projections from one shared set of nine CUDA trials. "
                  "Individual CPU runs used two OpenMP workers under concurrent load. Use the matched "
                  "[six-worker comparison](../leaderboards/throughput.md) for rankings."])
    return lines

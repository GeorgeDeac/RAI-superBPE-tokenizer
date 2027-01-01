"""Generate external comparisons without importing any third-party tokenizers."""

import json

from rai_superbpe import DEFAULT, UNICODE
from rai_superbpe.names import RELEASE

from .common import ROOT, read
from .compare_common import name, short
from .compare_features import GROUPS
from .compare_features_figures import bars, scatter
from .compare_features_stats import rank, rewrites, short_probes, throughput

INDEX = "[All comparisons and reproduction instructions](README.md)"
SOURCES = "[Per-input counts and ID digests](features-counts.json.gz) · [Results](features.json)"


def table(head, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(head), line(["---:", "---", *(["---:"] * (len(head) - 2))]), *(line(r) for r in rows)])


def label(k):
    return f"**{name(k)}**" if k == DEFAULT else name(k)


def panel(models, heading):
    ranks = rank(models, "absolute")
    ratios = rank(models, "relative")
    sizes = rank(models, "both")
    main, uncertainty = [], []
    for k, place in ranks.items():
        v = models[k]
        edge = "Yes" if v.get("front") else "No" if "front" in v else "Excluded"
        main.append(
            [
                place,
                label(k),
                f"{v['both']:,}",
                sizes[k],
                f"{v['net']:+.3f}",
                f"{v['absolute']:.3f}",
                f"{v['relative']:.3f}%",
                ratios[k],
                v["p95"],
                edge,
            ]
        )
        lo, hi = v["absolute_ci"]
        rlo, rhi = v["relative_ci"]
        diff, dlo, dhi = v["default_diff_ci"]
        freq = f"{100 * v['frequency']:.1f}%" if "frequency" in v else "Excluded"
        uncertainty.append(
            [
                place,
                label(k),
                f"{lo:.3f} to {hi:.3f}",
                f"{rlo:.2f} to {rhi:.2f}",
                f"{diff:+.3f} [{dlo:+.3f}, {dhi:+.3f}]",
                freq,
                v["changed"],
                v["loss"],
                v["unk"],
            ]
        )
    return [
        f"## {heading}",
        "",
        table(
            [
                "Abs. rank",
                "Tokenizer",
                "Total IDs",
                "Size rank",
                "Net",
                "Absolute",
                "Relative",
                "Rel. rank",
                "P95",
                "Frontier",
            ],
            main,
        ),
        "",
        "<details>",
        "<summary><strong>Paired intervals, frontier frequency and decoding checks</strong></summary>",
        "",
        (
            f"The difference is the row’s mean absolute change minus that of {short(DEFAULT)}. "
            "Positive values favor the default. Intervals are pointwise. The final three columns count texts "
            "with any raw change, differences after Romanian normalization, and at least one unknown ID. "
            "These counts can overlap."
        ),
        "",
        table(
            [
                "Rank",
                "Tokenizer",
                "Absolute 95% CI",
                "Relative 95% CI (%)",
                "Difference [95% CI]",
                "Frontier draws",
                "Changed",
                "Loss",
                "UNK",
            ],
            uncertainty,
        ),
        "",
        "</details>",
        "",
    ]


def rewrite_report(full, subset):
    current, previous = full[DEFAULT], full[UNICODE]
    return "\n".join(
        [
            "# How much do Romanian rewrites change token counts?",
            "",
            (
                f"**{short(DEFAULT)}** had the smallest mean absolute change ({current['absolute']:.3f} tokens "
                f"per pair). Relative to starting length, its change was {current['relative']:.2f}% "
                f"(rank {rank(full, 'relative')[DEFAULT]} of {len(full)}). Across both versions it used {current['both']:,} "
                f"tokens, compared with {previous['both']:,} for {short(UNICODE)} and {full[RELEASE]['both']:,} "
                f"for {name(RELEASE)}. Both paired intervals for the difference in mean absolute change include zero."
            ),
            "",
            "![Selected tokenizers ranked by mean absolute change with and without cedilla spelling](rewrites.svg)",
            "",
            (
                "The 450 [synthetic pairs](../../data/romanian_pairs/README.md) have the same intended meaning "
                "and await independent review. Changes in length can cancel in the signed mean. We report three measures."
            ),
            "",
            "- **Net** averages variant minus standard tokens. **Absolute** averages the magnitudes of these differences.",
            (
                "- **Relative** divides the sum of absolute changes by the sum of standard tokens, expressed as a percentage. "
                "A short starting length can inflate this measure. P95 is the nearest-rank 95th percentile of absolute changes."
            ),
            (
                "- **Size** counts tokens across both sides. A point is on the frontier when no eligible tokenizer "
                "does at least as well on size and absolute change and strictly better on one."
            ),
            "",
            f"![All {len(full)} tokenizers on size and mean absolute change](rewrites-frontier.svg)",
            "",
            "## Why include a second ranking?",
            "",
            (
                "The default maps ş/ţ to ș/ț, so all 45 legacy-spelling controls contribute zero. "
                "Neurograf 80k preserves those spellings. They account for 397 of its 765 absolute token changes. "
                f"Omitting those pairs shifts its mean from 1.700 to 0.909 and the default’s from "
                f"{current['absolute']:.3f} to {subset[DEFAULT]['absolute']:.3f}. "
                "The separate Neurograf row with Romanian normalization is a local control."
            ),
            "",
            (
                "Lab Unigram 32,768 emitted unknown IDs and failed normalized decoding on 60 variants. "
                "Its observed lengths remain visible in the descriptive ranks, but it cannot qualify for the frontier. "
                "Ranks count strictly better rows plus one before rounding. Ties share rank."
            ),
            "",
            (
                "We resample whole families within each phenomenon 5,000 times with seed 20270101. "
                "The full set has 90 families in 14 strata. Omitting legacy spelling leaves 81 in 13 strata. "
                "All tokenizers use each draw together. Frontier frequency is the fraction of resamples in which "
                "a point qualifies. These descriptive comparisons leave the [original corrected tests](../sensitivity/README.md) intact."
            ),
            "",
            *panel(full, "All 450 pairs"),
            *panel(subset, "405 pairs without legacy spelling"),
            SOURCES + " · " + INDEX,
            "",
        ]
    )


def technical_report(technical):
    results = read(ROOT / "reports/domain/compression.json")["results"]
    controls = []
    for k, text in (
        ("unicode", "SuperBPE B Unicode"),
        ("pilot7", "SuperBPE B Unicode + 7 terms"),
        ("space7", "SuperBPE B Unicode + 7 space-prefixed terms"),
        ("domain4096", "SuperBPE B Domain + 4,096 entries"),
    ):
        values = [results[k][s]["tokens"] for s in GROUPS]
        controls.append([sum(values), text, *values])
    return "\n".join(
        [
            "# Technical Romanian across tokenizers",
            "",
            (
                "We used the [12 maintenance sentences](../../data/domain/proxy.json) and "
                "[two sets of 14 sentences](../../data/domain/holdout.json) from the vocabulary pilot. "
                "The first two groups use the target terminology. The last covers different technical terms. "
                "The rankings pool all 40 sentences, so the two larger groups carry slightly more weight."
            ),
            "",
            "![Technical tokens across the three holdouts](technical.svg)",
            "",
            (
                f"The shortest encoding used {min(r['total'] for r in technical.values())} tokens. "
                f"{short(DEFAULT)} and {short(UNICODE)} each used {technical[DEFAULT]['total']} tokens. "
                f"All {len(technical)} reproduced the inputs exactly. "
                "Romanian normalization leaves these sentences unchanged. "
                "The tiny, targeted set cannot establish a general advantage on technical text."
            ),
            "",
            "## Targeted vocabulary controls",
            "",
            (
                "These [pilot variants](../../docs/domain.md) have access to domain vocabulary and stay separate "
                "from the open comparison. The input hashes and SuperBPE B Unicode counts match the "
                "[original experiment](../domain/compression.json). The token counts measure length alone. "
                "The seven-term model actually raised prediction loss on the target sentences."
            ),
            "",
            table(["Total", "Tokenizer", "Target", "New context", "Other terms"], controls),
            "",
            "## All tokenizers",
            "",
            table(
                ["Rank", "Tokenizer", "Total", "Target", "New context", "Other terms"],
                (
                    [i, label(k), technical[k]["total"], *(technical[k][s] for s in GROUPS)]
                    for k, i in rank(technical, "total").items()
                ),
            ),
            "",
            SOURCES + " · " + INDEX,
            "",
        ]
    )


def prompt_report(prompts):
    movement = rank(prompts, "absolute")
    return "\n".join(
        [
            "# RAI108 with and without Romanian diacritics",
            "",
            (
                "For each [passage and question](../../data/rai108/test.jsonl), we joined the two with a newline, "
                "applied Romanian normalization and compared this version with the same text stripped of diacritics. "
                f"All {len(prompts)} tokenizers reproduced both inputs exactly. Removing diacritics can change meaning."
            ),
            "",
            "![Selected tokenizers ranked by length after removing diacritics](rai108.svg)",
            "",
            (
                f"{short(DEFAULT)} and {short(UNICODE)} tied for fourth by stripped length and 27th by mean "
                "absolute change. For each tokenizer, removing diacritics added 58 tokens across the 108 prompts. "
                "Counting both increases and decreases gives 84 tokens of movement. "
                "Ranks reflect length on the stripped text, with a second rank for stability. "
                "The signed change is relative to the original token total. Absolute change and its nearest-rank "
                "95th percentile are in tokens per prompt. See the [G2 spelling study](../g2-bakeoff/README.md) for longer texts."
            ),
            "",
            table(
                ["Rank", "Tokenizer", "Original", "Stripped", "Net change", "Mean absolute", "Abs. rank", "P95"],
                (
                    [
                        i,
                        label(k),
                        f"{v['before']:,}",
                        f"{v['after']:,}",
                        f"{v['growth']:+.2f}%",
                        f"{v['absolute']:.3f}",
                        movement[k],
                        v["p95"],
                    ]
                    for k, i in rank(prompts, "after").items()
                    for v in [prompts[k]]
                ),
            ),
            "",
            SOURCES + " · " + INDEX,
            "",
        ]
    )


def number_report(numbers):
    return "\n".join(
        [
            "# Three-digit strings",
            "",
            (
                "Each string from `000` through `999` was encoded alone, including leading zeros and no leading space. "
                f"All {len(numbers)} tokenizers decoded all strings exactly. "
                f"Of these, {sum(r['single'] == 1000 for r in numbers.values())} kept every triple in one token, "
                f"including {short(DEFAULT)} and {short(UNICODE)}. Thirty-seven kept none. "
                "The distribution matters when a tokenizer "
                "adds a separate word boundary or splits digits individually."
            ),
            "",
            "![Number of triples that fit in a single token alongside the total tokens for 1,000 strings](numbers.svg)",
            "",
            (
                "This exhaustive probe measures a representation choice. It says nothing about arithmetic accuracy, "
                "longer numbers or the effects of embedding a number in prose. Rank uses the number of intact triples."
            ),
            "",
            table(
                ["Rank", "Tokenizer", "One token", "Total tokens", "Longest sequence"],
                (
                    [i, label(k), v["single"], f"{v['tokens']:,}", v["longest"]]
                    for k, i in rank(numbers, "single", True).items()
                    for v in [numbers[k]]
                ),
            ),
            "",
            SOURCES + " · " + INDEX,
            "",
        ]
    )


def speed_report(timing):
    rows = timing["models"]
    encode = rank(rows, "encode_MBps", True)
    decode = rank(rows, "decode_MBps", True)
    current, previous = rows[DEFAULT], rows[UNICODE]
    return "\n".join(
        [
            "# CPU speed on the same Romanian documents",
            "",
            (
                f"All {len(rows)} tokenizers ran in one session with other CPU work running concurrently. "
                f"**{short(DEFAULT)}** reached {current['encode_MBps']:.2f} MB/s for batch encoding "
                f"(rank {encode[DEFAULT]}) and {current['decode_MBps']:.2f} MB/s for per-document decoding "
                f"(rank {decode[DEFAULT]}). {short(UNICODE)} reached "
                f"{previous['encode_MBps']:.2f} and {previous['decode_MBps']:.2f} MB/s respectively. "
                "System load, backend and token counts affect these rates. Small rank gaps can reflect timing noise."
            ),
            "",
            (
                "The [timing archive](../throughput.json) covers 90 normalized documents, with 69 from Wikipedia, "
                "13 from books and 8 from legal text. The [harness](../../benchmarks/throughput.py) takes the first "
                "documents in each source through 100,000 UTF-8 bytes. Total input is 309,695 bytes. "
                "Speeds divide input bytes by median time in decimal MB/s, using five runs after warm-up."
            ),
            "",
            "![Selected tokenizers ordered by CPU encoding speed with paired decoding speeds](throughput.svg)",
            "",
            (
                f"**{name(next(iter(encode)))}** encoded fastest. The SuperBPE rows use the two-stage Cython encoder. "
                "Lab Unigram 32,768 failed exact decoding on nine documents. Its speeds include those documents."
            ),
            "",
            (
                f"Recorded on {timing['platform']} with {timing['cpu']}, Python {timing['python']}, tokenizers "
                f"{timing['tokenizers']} and {timing['workers']} Rayon threads. "
                "The [native encoder study](../selection/cpu.md), [interleaved Rust comparison]"
                "(../../docs/encoding-optimization.md) and [eight-domain runtime study]"
                "(../coverage/README.md#runtime-and-integration) use separate measurements."
            ),
            "",
            table(
                [
                    "Encode rank",
                    "Tokenizer",
                    "Backend",
                    "IDs",
                    "Encode MB/s",
                    "Decode MB/s",
                    "Decode rank",
                    "Failures",
                ],
                (
                    [
                        i,
                        label(k),
                        r["backend"],
                        f"{r['tokens']:,}",
                        f"{r['encode_MBps']:.2f}",
                        f"{r['decode_MBps']:.2f}",
                        decode[k],
                        r["roundtrip_failures"],
                    ]
                    for k, i in encode.items()
                    for r in [rows[k]]
                ),
            ),
            "",
            INDEX,
            "",
        ]
    )


def reports(data, rows):
    models = data["models"]
    full, subset = (rewrites(models, rows, exclude) for exclude in (False, True))
    prompts, digits, technical = short_probes(models)
    timing = throughput()
    summary = {
        "versions": data["versions"],
        "inputs": data["inputs"],
        "rewrites": full,
        "without_cedilla": subset,
        "rai108": prompts,
        "triples": digits,
        "technical": technical,
    }
    combined = {k: dict(v, subset=subset[k]["absolute"]) for k, v in full.items()}
    return {
        "features.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n",
        "rewrites.md": rewrite_report(full, subset),
        "rewrites.svg": bars(
            "How much does a rewrite change the token count?",
            "Rank by mean absolute change  ·  450 pairs, then 405 without legacy spelling",
            combined,
            "absolute",
            [
                ("All pairs", "absolute", ".3f"),
                ("No cedillas", "subset", ".3f"),
                ("Relative % · all", "relative", ".2f"),
            ],
            extra=("ro70-digits", "neurograf-80k-mapped", "early-bpe-64k-ro70"),
        )
        + "\n",
        "rewrites-frontier.svg": scatter(full) + "\n",
        "technical.md": technical_report(technical),
        "technical.svg": bars(
            "Romanian technical vocabulary",
            "Rank by total tokens across 40 sentences  ·  Fewer is better",
            technical,
            "total",
            [
                ("Target · 12", "technical", ","),
                ("New context · 14", "new_context", ","),
                ("Other terms · 14", "other_technical", ","),
                ("Total", "total", ","),
            ],
            extra=("ro70-both-B",),
        )
        + "\n",
        "rai108.md": prompt_report(prompts),
        "rai108.svg": bars(
            "Removing diacritics from 108 Romanian prompts",
            "Rank by tokens after stripping  ·  Mean absolute change counts movement in either direction",
            prompts,
            "after",
            [("Original", "before", ","), ("Stripped", "after", ","), ("Mean absolute", "absolute", ".2f")],
            extra=("early-bpe-128k-ro70",),
        )
        + "\n",
        "numbers.md": number_report(digits),
        "numbers.svg": bars(
            "Which tokenizers keep three digits together?",
            "Rank by strings encoded in one token  ·  All 1,000 strings from 000 through 999",
            digits,
            "single",
            [("Intact triples · higher is better", "single", ","), ("Total IDs · lower is better", "tokens", ",")],
            highest=True,
        )
        + "\n",
        "throughput.md": speed_report(timing),
        "throughput.svg": bars(
            "CPU encoding and decoding on the same text",
            "Rank by encoding speed  ·  90 Romanian documents  ·  Median of five runs  ·  Higher is faster",
            timing["models"],
            "encode_MBps",
            [("Encode · MB/s", "encode_MBps", ".2f"), ("Decode · MB/s", "decode_MBps", ".2f")],
            highest=True,
            extra=("quota-both-C", "gemma-3-4b-pt"),
        )
        + "\n",
    }

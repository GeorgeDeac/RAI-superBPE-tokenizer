"""Build the GitHub tables, plots and offline explorer from the checked-in evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai_superbpe import DEFAULT, EXTERNAL, available
from .common import ROOT, read, report_name
from .figures import bars, quality, segments, BLUE, PINE, GOLD, MUTED
from .public import DOMAINS, EXTRA, PATCH, paired

REPORTS = ROOT / "reports"
FROZEN = "ro70-baseline"
A = "quota-both-A"
C = "quota-both-C"
SHORT = [A, DEFAULT, C, "quota-both", "ro70-both", "bpe-128k-ro70", FROZEN,
         "bpe-64k-ro70", "neurograf-80k", "rai-300m-bpe-32k",
         "eurollm-9b", "gemma-3-4b-pt", "llama-3-8b", "qwen3-152k",
         "mistral-tekken-131k", "salamandra-2b-256k"]
LABELS = {
    A: "SuperBPE A · quota", DEFAULT: "SuperBPE B · quota", C: "SuperBPE C · quota",
    FROZEN: "RAI 96k · released", "quota-both": "Quota BPE · both", "ro70-both": "RO70 BPE · both",
    "bpe-64k-ro70": "RAI 64k · RO70", "bpe-128k-ro70": "RAI 128k · RO70",
    "neurograf-80k": "Neurograf 80k", "rai-300m-bpe-32k": "RAI Lab 300M",
    "eurollm-9b": "EuroLLM 9B", "gemma-3-4b-pt": "Gemma 3 4B", "llama-3-8b": "Llama 3 8B",
    "qwen3-152k": "Qwen 3 8B", "mistral-tekken-131k": "Mistral Nemo · Tekken",
    "salamandra-2b-256k": "Salamandra 2B",
}


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [
        header, ["---"] + ["---:"]*(len(header)-1), *rows])


def metric_rows():
    snapshot = read(REPORTS / "public.json")
    g2, ud, cpu = [read(REPORTS / (s + ".json"))["models"] for s in (
        "linguistic/g2", "linguistic/syntax", "throughput")]
    experiments = read(REPORTS / "experiment/summary.json")
    questions = read(REPORTS / "rai108.json")["models"]
    rows, models = {}, snapshot["models"]
    expected = set(available()) | set(EXTRA) | set(EXTERNAL) | {PATCH}
    if not expected == set(models) == set(g2) == set(ud) == set(cpu) == set(questions):
        raise ValueError("Inconsistent tokenizer rosters")
    words, nbytes = (sum(r[k] for r in snapshot["corpus"].values()) for k in ("words", "bytes"))
    for name in sorted(models, key=lambda n: (models[n]["tokens"], n)):
        r, g, u, c = models[name], g2[name], ud[name], cpu[name]
        if g["vocab_size"] != r["vocab"] or u["vocab_size"] != r["vocab"]:
            raise ValueError(f"Vocab mismatch for {name}")
        if report_name(name) in experiments:
            original = experiments[report_name(name)]
            for domain, result in r["domains"].items():
                if original["domains"][domain] != result["tokens"]:
                    raise ValueError(f"Count drift for {name} on {domain}")
                if r["kind"] == "SuperBPE":
                    previous = original["verification"]["domains"][domain]
                    if previous["ids_sha256"] != result["ids_sha256"]:
                        raise ValueError(f"ID drift for {name} on {domain}")
        rows[name] = dict(
            label=LABELS.get(name, name), kind=r["kind"],
            group=("SuperBPE" if r["kind"] == "SuperBPE" else "Historical" if name in EXTRA else
                   "External" if name in EXTERNAL or name == PATCH else "RAI BPE"),
            vocab=r["vocab"], active=r["active"], tokens=r["tokens"], failures=r["failures"],
            **{d: r["domains"][d]["tokens"] for d in DOMAINS},
            collapsed=r["collapsed"], fertility=r["tokens"]/words, bpt=nbytes/r["tokens"],
            window=256*words/r["tokens"], triples=r["triples"],
            g2=g["overall"]["tok_per_word"], stripped=g["overall"]["strip_diac_inflation_pct"],
            rai108=questions[name]["rai108"]["tokens"], plain108=questions[name]["rai108_plain"]["tokens"],
            cedilla=g["cedilla_exact_id_match_pct"], clitics=g["in_sentence"]["clitics_tok_per_form"],
            inflections=g["in_sentence"]["inflection_tok_per_form"], syntax=u["tokens"],
            p99=u["overall"]["p99"], encode=c["encode_MBps"], decode=c["decode_MBps"],
            vs_release=100*(1-r["tokens"]/models[FROZEN]["tokens"]), default_vs_row=paired(models[DEFAULT], r))
    return rows


def leaderboard(rows, names, pretty=False):
    data = []
    for name in names:
        d = rows[name]
        label = d["label"] if pretty else f"`{name}`"
        if name in (DEFAULT, A):
            label = f"**{label}**"
        data.append([label, f"{d['vocab']:,}", f"{d['tokens']:,}", f"{d['fertility']:.3f}",
                     f"{d['bpt']:.2f}", f"{d['window']:.1f}", f"{d['g2']:.3f}", d["p99"],
                     f"{d['vs_release']:+.2f}%", d["failures"]])
    return table(["Tokenizer", "Vocab", "Public IDs ↓", "IDs/word ↓", "B/ID ↑", "W256 ↑",
                  "G2 ↓", "P99 ↓", "Saved", "Lossy docs"], data)


def extended(rows):
    contents = ["# Matched Romanian evaluation", """Every row uses the same original document boundaries, raw whitespace and RAI normalization. W256 is the number of whitespace words implied by the pooled fertility at 256 IDs. P99 measures dependency distance in tokens on Romanian RRT. G2 is tokens per word on 704 words. The saved column compares token counts with the released RAI 96k. A lossy document failed exact decoding against its normalized input.""",
                leaderboard(rows, rows),
                "## Layout sensitivity and coverage",
                """Collapsed replaces every run of at least two spaces, tabs or nonbreaking spaces by one ASCII space. Active counts distinct IDs on the original documents. Triples counts standalone ASCII strings `000`–`999` encoded as one ID.""",
                table(["Model", "Wiki", "Books", "Legal", "Collapsed", "Active", "Triples", "UD tokens"],
                      [[f"`{k}`", *[f"{v[t]:,}" for t in (*DOMAINS, "collapsed", "active", "triples", "syntax")]]
                       for k, v in rows.items()]),
                "## RAI108 and Romanian spelling",
                """The first two columns compare 108 passage and question pairs before and after removing diacritics. G2 stripped shows the percent change on a different 24-paragraph sample. Cedilla gives exact ID agreement for the G2 legacy spellings. [RAI108 counts](rai108.json) · [G2 details](linguistic/g2.md#spelling)""",
                table(["Model", "RAI108", "Stripped", "G2 stripped", "Cedilla", "Clitics", "Inflections"],
                      [[f"`{k}`", v["rai108"], v["plain108"], f"{v['stripped']:+.2f}%", f"{v['cedilla']:.1f}%",
                        f"{v['clitics']:.2f}", f"{v['inflections']:.2f}"] for k, v in rows.items()]),
                "## Paired savings for quota B",
                """The comparison uses `100 × (1 − tokens_B / tokens_row)`. Positive values mean B produced fewer tokens. Intervals resample 3,126 paired documents with replacement 1,000 times using NumPy seed 42. Each row partitions the documents by quota B's length relative to that tokenizer. These intervals describe document variation only.""",
                table(["Reference", "B savings", "95% interval", "B shorter", "Tie", "B longer"],
                      [[f"`{k}`", f"{p['savings_pct']:+.2f}%", " to ".join(f"{n:+.2f}%" for n in p["ci95"]),
                        p["shorter"], p["same"], p["longer"]]
                       for k, p in ((n, v["default_vs_row"]) for n, v in rows.items())]),
                "## CPU throughput",
                """Decimal MB/s of original UTF-8 input. Warm-up followed by five repetitions in each direction on one mixed batch. Each method uses a fresh tokenizer instance per configuration. Timing excludes loading and includes materializing all outputs. Serialization, model inference and concurrency are outside this comparison. Rows with round-trip failures may spend less time decoding. See [measurements](throughput.json) and [protocol](../docs/evaluation.md).""",
                table(["Model", "Backend", "Encode MB/s ↑", "Decode MB/s ↑", "Lossy sample docs"],
                      [[f"`{k}`", v["backend"], f"{v['encode_MBps']:.2f}", f"{v['decode_MBps']:.2f}",
                        v["roundtrip_failures"]] for k, v in sorted(
                            read(REPORTS/"throughput.json")["models"].items(), key=lambda p:-p[1]["encode_MBps"])]),
                "[G2 and UD breakdown](linguistic/README.md) · [Raw public evidence](public.json) · [All joined metrics](metrics.json)"]
    return "\n\n".join(contents)


def experiments():
    stats = read(REPORTS/"experiment/summary.json")
    proxy = read(REPORTS/"experiment/proxy.json")["models"]
    matrix = []
    for k, v in stats.items():
        name = k.removesuffix("-BPE")
        matrix.append([f"`{name}`"] + [f"{v['domains'][d]:,}" if d in v["domains"] else "—"
                                         for d in ("public", "web", "en", "code", "maths", "rai108", "rai108_plain")])
    timing, effects = [], []
    for k, v in stats.items():
        if "speed" not in v:
            continue
        s, parent = v["speed"], v["public_vs_parent"]
        timing.append([k, *[f"{s['encode'][a]:.2f}" for a in ("original", "portable", "current", "normalized")],
                       f"{s['decode']['current']:.2f}", f"{v['streaming']['speedup']:.2f}×",
                       f"{v['verification']['streaming']['reused_pct']:.3f}%"])
        effects.append([k, f"{parent['savings_pct']:.2f}%", "–".join(f"{n:.2f}" for n in parent["ci95"]),
                        parent["longer"], v["digits"]["3"]["single"], v["prompts"]["word"]["changed"],
                        f"{v['used_tail']:,}", f"{v['savings_multiword_share']:.1%}"])
    parts = ["# SuperBPE experiment record",
             """The archived experiment extends beyond the three public corpora. Each column gives pooled token counts, lower is shorter. A dash means that the original run did not include that probe. Web and English use recovered split hashes. Code and maths match published sizes, with weaker overlap protection for RO70. RAI108 pairs the passage and question, then repeats with accents stripped. Its token length is independent of task accuracy. The four single-rule controls did not undergo the full experiment.""",
             table(["Configuration", "Public", "Web", "English", "Code", "Maths", "RAI108", "Stripped"], matrix),
             "## What stage two changes",
             """Savings compare each configuration against its own 96k BPE. Longer counts documents where the parent wins. The word probe appends text to 500 prompts. Tail counts learned entries observed at least once on public data. Phrase share is the fraction of gross second-stage replacements attributable to tokens containing letters on both sides of whitespace.""",
             table(["Model", "Saved", "95% interval (%)", "Longer", "Triples", "Changed / 500", "Tail used", "Phrase share"], effects),
             "## CPU and cache behavior",
             """Same-run encoding and direct decoding in MB/s. The original implementation retains offsets. Portable and compiled paths request IDs only. Normalized skips text normalization. Append compares a batch of 512 cached prompts against full re-encoding. Reuse comes from a distinct 14,633-word-continuation test. These are CPU operations.""",
             table(["Model", "Original", "Portable", "Compiled", "Normalized", "Decode", "Append", "Reuse"], timing),
             "## Language-model screen",
             """Each pair of seeds uses the same byte windows. BPB means bits per UTF-8 byte, lower is better. The two-seed mean is descriptive. All runs had zero exact copy and addition answers. Composed rows initialize new embeddings from the first stage. Padding and token counts differ between arms.""",
             "![Loss by run](figures/quality.svg)",
             table(["Model", "Seed 42", "Seed 73", "Mean", "Stripped", "Δ vs released", "Training IDs"],
                   [[k, *[f"{r['bpb']:.4f}" for r in v["runs"]], f"{v['mean_bpb']:.4f}", f"{v['mean_plain']:.4f}",
                     f"{v['vs_released']['delta_bpb']:+.4f}", f"{v['runs'][0]['tokens']:,}"] for k, v in proxy.items()]),
             """[Detailed scores](experiment/summary.json) · [Paired comparisons](experiment/paired.json) · [Timing](experiment/runtime.json) · [GPU trials](experiment/cuda.json) · [Projections](experiment/projection.json) · [44 model results](experiment/proxy.json) · [Reproduction](../docs/benchmarks.md)"""]
    return "\n\n".join(parts)


def figures(rows):
    focused = sorted(SHORT, key=lambda n: rows[n]["tokens"])
    prompt = read(REPORTS / "experiment/summary.json")[DEFAULT]["speed"]["encode"]
    def bar_group(names, key):
        return [(rows[n]["label"], rows[n][key], PINE if n in [A, DEFAULT, C] else
                 BLUE if n == FROZEN else MUTED) for n in names]
    return {
        "segmentation": segments(),
        "public": bars("Romanian text at its original spacing",
                       "3,126 complete documents · 1,601,151 whitespace words · selected configurations",
                       bar_group(focused, "tokens"), ",", "Token count ↓"),
        "layout": bars("After collapsing repeated horizontal spaces",
                       "Same 3,126 documents · runs of spaces, tabs and NBSP reduced to one space",
                       bar_group(sorted(focused, key=lambda n: rows[n]["collapsed"]), "collapsed"),
                       ",", "Token count ↓"),
        "g2": bars("G2 · four Romanian registers", "24 paragraphs · 704 words · content only",
                   bar_group(sorted([*focused, "ro70-both-A"], key=lambda n: rows[n]["g2"]), "g2"),
                   ".3f", "IDs per word ↓"),
        "ud": bars("Romanian RRT · syntactic distance",
                   "99th percentile of dependency distances · a proxy for local coverage",
                   bar_group(sorted([*focused, "ro70-both-A"], key=lambda n: rows[n]["p99"]), "p99"), ".0f", "Tokens ↓"),
        "runtime": bars("Quota B · CPU encoding",
                        "Same 1.94 MB source batch · 6 workers · 5 measured repetitions per method",
                        [(name, prompt[k], color) for k, name, color in [
                            ("original", "Original with offsets", MUTED), ("portable", "Portable", BLUE),
                            ("current", "Cython", PINE), ("normalized", "Cython · normalized input", GOLD)]],
                        ".2f", "MB/s ↑"),
        "quality": quality(read(REPORTS / "experiment/proxy.json")["models"]),
    }


def render():
    rows = metric_rows()
    metrics = json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", metrics.replace("<", r"\u003c"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for section, content in (
        ("short", leaderboard(rows, [k for k in rows if k in SHORT], True)),
        ("all", leaderboard(rows, rows)),
    ):
        start, end = f"<!-- {section} -->", f"<!-- /{section} -->"
        before, body = readme.split(start)
        _, after = body.split(end)
        readme = before + start + "\n" + content + "\n" + end + after
    return {ROOT / "README.md": readme, REPORTS / "metrics.json": metrics, REPORTS / "index.html": page,
            REPORTS / "comparison.md": extended(rows), REPORTS / "experiments.md": experiments(),
            **{REPORTS / "figures" / (name+".svg"): svg for name, svg in figures(rows).items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale reports without overwriting them")
    args = parser.parse_args()
    for path, text in render().items():
        content = (text.rstrip() + "\n").encode()
        if args.check:
            if content != path.read_bytes():
                raise ValueError(f"{path.name} is out of date")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()

"""Build the X research tables and SVGs from aggregate evidence, without model weights."""
from __future__ import annotations

import argparse
from html import escape
from statistics import mean

from benchmarks.common import ROOT, read
from rai_superbpe import B96, DEFAULT
from rai_superbpe.names import X_KEYS, label_for

HERE = ROOT / "reports/x2"
SUITES = {"proxy":"27.7M · equal bytes", "large":"117.5M · equal bytes",
          "proxy-fixed":"27.7M · equal targets"}
LABEL = {"B": label_for(B96).title}
LABEL.update({mode: label_for(key).title for mode, key in
              zip(("X", "learned", "adaptive", "parallel"), X_KEYS, strict=True)})
DOMAINS = {"ro":"Romanian", "en":"English", "code":"Code", "maths":"Maths"}
TEAL, NAVY, GRAY = "#00796C", "#152C44", "#4A6073"


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(values) + " |"
    return "\n".join([line(columns), line(["---"]+["---:"]*(len(columns)-1)), *map(line, rows)])


def text(x, y, label, size=17, fill=NAVY, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{fill}" font-weight="{weight}">{escape(label)}</text>')


def canvas(height, title, desc, parts):
    body = "\n".join(parts)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}" role="img" aria-labelledby="heading info">
<title id="heading">{escape(title)}</title>
<desc id="info">{escape(desc)}</desc>
<rect width="1100" height="{height}" rx="16" fill="#F6F9FC"/>
<g font-family="DejaVu Sans, Arial, sans-serif">
{body}
</g>
</svg>
"""


def encoding(coverage, name):
    """Parallel heads share the adaptive tokenizer and its CPU measurements."""
    return coverage["adaptive" if name == "parallel" else name]


def savings_chart(coverage, labels=LABEL):
    title = "Positions saved relative to " + labels["B"]
    desc = "B shows the number of input positions. The bars show reductions on the same text, from 0 to 10%."
    parts = [text(34, 44, title, 28, NAVY, 700), text(34, 77, desc, 17, GRAY)]
    columns = {"public": "Romanian public", "web": "Romanian web", "en": "English",
               "code": "Code", "maths": "Maths"}
    for i, label in enumerate(columns.values()):
        parts.append(text(346 + i*160, 122, label, 16, NAVY, 700, "middle"))
    for j, (name, label) in enumerate(labels.items()):
        y = 138 + j*50
        row = encoding(coverage, name)
        parts.append(text(34, y+28, label, 18, NAVY, 600))
        for i, domain in enumerate(columns):
            x = 274 + i*160
            metrics = row["public"] if domain == "public" else row["domains"][domain]
            if name == "B":
                parts.append(text(x+72, y+28, f"{metrics['positions']:,}", 18, NAVY, 700, "middle"))
                continue
            value = metrics["vs_B"]["savings_pct"]
            color = TEAL if name == "learned" else "#416783"
            parts += [f'<rect x="{x}" y="{y}" width="144" height="41" rx="6" fill="#E0E9F0"/>',
                      f'<rect x="{x}" y="{y}" width="{value*14.4:.2f}" height="41" rx="6" fill="{color}"/>',
                      text(x+10, y+27, f"{value:.2f}%", 16, "white", 700)]
    parts.append(text(34, 418, "Adaptive and parallel share one encoder. Each X position adds three modifier predictions.", 17, GRAY))
    return canvas(447, title, desc, parts)


def loss_chart(groups, labels=LABEL, suites=SUITES):
    title = "Held-out loss relative to " + labels["B"]
    desc = "B shows bits per UTF-8 byte across seven sources. Dots show changes from B. Further left means lower loss."
    parts = [text(34, 44, title, 28, NAVY, 700), text(34, 76, desc, 17, GRAY)]
    for j, label in enumerate(labels.values()):
        parts.append(text(34, 163 + j*49, label, 18, NAVY, 600))
    for i, (tag, trial) in enumerate(suites.items()):
        right = 509 + i*271
        parts.append(text(right-100, 121, trial, 16, NAVY, 700, "middle"))
        baseline = groups[tag]["B"]["mean_bpb"]["all"]
        parts.append(text(right-100, 163, f"{baseline:.4f} BPB", 17, NAVY, 700, "middle"))
        for tick in (-.16, -.08, 0):
            x = right + 1250*tick
            color = "#8BA0B2" if tick == 0 else "#DBE4EC"
            parts += [f'<path d="M {x} 182 v 193" stroke="{color}" stroke-width="1.5"/>',
                      text(x, 399, f"{tick:g}", 14, GRAY, 400, "middle")]
        for j, key in enumerate(labels):
            if key == "B":
                continue
            y = 157 + 49*j
            score = groups[tag][key]["vs_B"]["all"]
            lo, hi = [right + 1250*v for v in score["paired_windows_ci95"]]
            delta = score["delta_bpb"]
            color = TEAL if key == "learned" else "#416783"
            parts += [f'<path d="M {lo:.1f} {y} H {hi:.1f}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>',
                      f'<circle cx="{right+1250*delta:.1f}" cy="{y}" r="6" fill="{color}"/>',
                      text(round(lo-12 if delta > -.06 else hi+12), y+5, f"{delta:+.3f}", 15,
                           color, 700, "end" if delta > -.06 else "start")]
    parts.append(text(34, 442, "Dots show two-seed means. Lines show 95% intervals from paired resampling of 448 windows.", 17, GRAY))
    return canvas(470, title, desc, parts)


def quick(coverage, groups, labels=LABEL, *, normalized=None):
    sizes = groups["large"]
    rows = []
    for key in sorted(labels,key=lambda k:sizes[k]["mean_bpb"]["all"]):
        row = encoding(coverage, key)
        public, pairs = row["public"],row["parallel"]["flores"]
        if normalized is not None:
            study = normalized[{"B": DEFAULT, "X": "x-fixed"}.get(key, f"x-{key}")]
            pairs = {side: {"positions": study[side]["tokens"]} for side in ("ro", "en")}
        name = f"**{labels[key]}**" if not rows else labels[key]
        rows.append([name, f"{public['positions']:,}",f"{public['vs_B']['savings_pct']:.2f}%" if key!="B" else "—",
                     f"{pairs['ro']['positions']:,}",f"{pairs['en']['positions']:,}",
                     *(f"{groups[s][key]['mean_bpb']['all']:.4f}" for s in ("proxy","large"))])
    return table(["Model","RO positions","Saved vs B","FLORES RO","FLORES EN","Small BPB ↓","Large BPB ↓"],rows)


def domains(models, labels=LABEL):
    return table(["Model",*DOMAINS.values(),"Pooled ↓","Seed 42","Seed 73"],[
        [labels[name],*(f"{r['mean_bpb'][k]:.4f}" for k in (*DOMAINS,"all")),
         *(f"{run['bpb']['all']:.4f}" for run in r["runs"])]
        for name,r in sorted(models.items(),key=lambda z:z[1]["mean_bpb"]["all"])])


def history(groups, historical):
    rows = []
    for suite, tag in (("x-proxy", "proxy"), ("x-proxy-large", "large")):
        old = historical["suites"][suite]
        size = SUITES[tag].split()[0]
        for name in ("B", "X"):
            runs = [r["additional_bpb"] for r in old if r["model"] == name]
            rows.append([size, "Romanian", LABEL[name],
                         *(f"{mean(r[d] for r in runs):.4f}" for d in ("en", "code", "maths"))])
        for name, label in LABEL.items():
            scores = groups[tag][name]["mean_bpb"]
            rows.append([size, "Mixed", label, *(f"{scores[d]:.4f}" for d in ("en", "code", "maths"))])
    return table(["Decoder", "Training", "Model", "English ↓", "Code ↓", "Maths ↓"], rows)


def cpu_timings(coverage, labels=LABEL):
    rows = []
    for name, label in labels.items():
        row = encoding(coverage, name)
        public = row["public"]
        modified = f"{100 * public['modified'] / public['positions']:.2f}%" if name != "B" else "—"
        speed = row["speed"]
        rows.append([label, modified, f"{speed['encode_MB_s']:.2f}", f"{speed['decode_MB_s']:.2f}",
                     f"{row['prompts']['extended']['reused_pct']:.3f}%"])
    return table(["Model", "Modified positions", "Encode MB/s", "Decode MB/s", "Prefix reuse"], rows)


def timings(runtime, labels=LABEL):
    rows = []
    for name in labels:
        row = [labels[name]]
        for tag in ("proxy","large"):
            t = runtime[tag][name][0]["timing"]
            row.extend([f"{t['median_first']:.2f}",f"{t['median_step']:.2f}",str(t["generated_bytes"])])
        rows.append(row)
    return table(["Model", "Small first (ms)", "Step (ms)", "Bytes", "Large first (ms)", "Step (ms)", "Bytes"], rows)


def archived():
    coverage = read(HERE/"coverage.json")["models"]
    groups = {tag:read(HERE/f"{tag}.json")["models"] for tag in SUITES}
    historical = read(HERE/"historical.json")
    runtime = read(HERE/"runtime.json")["suites"]
    learn = coverage["learned"]
    large = groups["large"]
    public = learn["public"]["vs_B"]
    delta = large["learned"]["vs_B"]["all"]
    low,high = delta["paired_windows_ci95"]
    tasks = [p for suite in runtime.values() for trials in suite.values() for t in trials for p in t["probes"].values()]
    probes = (f"Across all 30 checkpoints, the copy and addition probes returned "
              f"**{sum(p['exact'] for p in tasks):,} exact answers in {sum(p['examples'] for p in tasks):,} attempts**.")
    note = f"""**SuperBPE+ X learned used {public['savings_pct']:.2f}% fewer positions than SuperBPE B** on 3,126 Romanian documents. It shortened {public['shorter']:,}, tied on {public['same']} and lengthened {public['longer']}. It also shortened English by {learn['domains']['en']['vs_B']['savings_pct']:.2f}%, code by {learn['domains']['code']['vs_B']['savings_pct']:.2f}% and maths by {learn['domains']['maths']['vs_B']['savings_pct']:.2f}% on the separate evaluation sets."""
    trials = "\n\n".join(f"### [{label}]({tag}.json)\n\n{domains(groups[tag])}" for tag,label in SUITES.items())
    budgets = table(["Model","Equal-byte positions","Equal-byte padded","Fixed positions","Fixed bytes"],[
        [LABEL[k],*(f"{groups[tag][k]['train'][field]:,}" for tag,field in (
            ("proxy","positions"),("proxy","padded"),("proxy-fixed","positions"),("proxy-fixed","bytes")))]
        for k in LABEL])
    body = f"""# SuperBPE+ X on mixed training data · 96k archive

This page records the [96k B implementation](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/86030cf07c0e16095d03dc280bfd6aa0ac1a62c8). See [the B Unicode rerun](../structured/mixed/README.md) for the current checkpoints.

[Main guide](../../README.md) · [How to reproduce](../../docs/x-training.md) · [Detailed text evaluation](../../docs/x-eval.md) · [First B and X study](../../docs/plus-x.md)

{note}

{quick(coverage,groups)}

The public set contains Wikipedia, books and legislation. The two FLORES columns count literal, trimmed translations in 2,009 pairs. The model loss uses different data. See [position counts, prompt stability and CPU results](coverage.json) and the [training fold digests](data.json).

**Compute overhead.** Every X position adds an ending, a shape and a mark. All four X variants took longer to encode the public text and longer per cached 117.5M step than B. See the [CPU measurements](#cpu-encoding-and-decoding) and [GPU timings](#decoding-and-small-task-probes) before estimating a speedup or a storage budget.

![Savings by source](savings.svg)

## Loss by source

Each value is bits per UTF-8 byte, including modifier decisions. Lower is better. Romanian pools four sources. The overall score pools 448 windows across seven sources by byte count. The last two columns separate the two seeds. The JSON files contain individual source results, stripped-diacritic checks, training curves and paired comparisons.

{trials}

At 117.5M, X learned minus B is {delta['delta_bpb']:+.4f} BPB (95% paired interval {low:+.4f} to {high:+.4f}). The interval resamples windows after averaging seeds. Each seed favored X learned over B on all seven sources in all three trials. The 27.7M adaptive and parallel comparison changes direction at 117.5M. Their small difference deserves more seeds.

![Differences from B with paired intervals](loss.svg)

## What happened to English, code and maths?

The table shows mean BPB on the same English, code and maths windows. Compare each model with SuperBPE B at the same size and training mix. The earlier Romanian-only run tested just B and the original X. The mixed runs use the equal-byte budget.

{history(groups,historical)}

At 117.5M, the original X scored higher loss than B on all three sources after Romanian-only training and lower loss on all three after mixed training. At 27.7M, the earlier trial already favored X on maths, with code nearly tied. The training texts, batching and checkpoint precision also changed. The evidence supports testing the mixed recipe at larger budgets. It cannot establish how much each change contributed or rule out regressions in untested languages.

## Training budgets

{budgets}

All models in the two equal-byte trials see the same 1,556,480 bytes. Position counts depend on the encoding and stay constant across model sizes. The fixed-target trial has 393,216 padded slots for each model and takes the longest common target count up to 96 positions per window. It exposes more text to X. The extra prediction heads have a computational cost in both designs.

## CPU encoding and decoding

{cpu_timings(coverage)}

The [portable CPU benchmark](coverage.json) takes the median of three passes over the normalized public documents. Modified positions use at least one nonzero field. Prefix reuse counts unchanged positions over 14,633 continuations. SuperBPE+ X parallel uses the adaptive encoder, so both rows share one measurement. The GPU measurements below time the separate decoder heads.

## Decoding and small task probes

{timings(runtime)}

The [RTX 3090 measurements](runtime.json) use a single [Romanian prompt](../../data/toy.txt), batch size one and seed 42. The first column for each size is prefill through the first generated position in milliseconds. Step is milliseconds per subsequent position with a KV cache. Both use the median of five synchronized trials after warm-up. Bytes counts the UTF-8 output for 32 generated positions. These continuations differ, so milliseconds per position cannot determine time to solve a task. Measurements exclude tokenization and run on a shared host.

{probes} Each seed and model saw 64 four-digit copies and 64 two-digit additions. We compared the first integer after optional whitespace within six greedy positions. None of the loss scores are evidence of useful arithmetic or instruction following.

[CPU cache experiment](../../docs/x-stream.md) · [Serial measurements](cache-serial.json) · [Parallel measurements](cache-parallel.json) · [Transformers integration](../../docs/x-hf.md)

## Live engine checks

The [local adapters](../../docs/x-serving.md) stream structured positions. Each trained checkpoint generated eight positions on seven requests per engine. The controlled serial fixture forced all three modifiers on three requests. Counts show exact position matches against PyTorch.

| Checkpoint | vLLM 0.36.0 | SGLang 1.0.1 |
| --- | ---: | ---: |
| SuperBPE+ X learned | [56/56](vllm-learned.json) | [56/56](sglang-learned.json) |
| SuperBPE+ X parallel | [56/56](vllm-parallel.json) | [56/56](sglang-parallel.json) |
| Controlled fixture | [24/24](vllm-fixture.json) | [24/24](sglang-fixture.json) |

## Earlier results

The [matched Romanian leaderboard](../experiments.md#language-model-screen) adds eight new full-batch X runs to the 44 flat controls. Those new runs use the same Romanian windows as the controls. The mixed training rows above and the first B and X study each use their own protocol.

The [historical replay](historical.json) covers {len(historical["suites"]["replay-proxy"])} checkpoints from the [base comparison](../plus/replay-proxy.json) and {sum(len(historical["suites"][k]) for k in ("x-proxy", "x-proxy-large"))} from the first B and X trials at [27.7M](../plus/x-proxy.json) and [117.5M](../plus/x-proxy-large.json). After checking weight hashes and rescoring the original windows, the largest absolute difference was {max(r['max_abs_bpb_delta'] for rows in historical['suites'].values() for r in rows):.2g} BPB.

The [base tokenizer replay](replay/) includes [CPU throughput](replay/throughput.json), [extended text](replay/cpu.json), [runtime backends](replay/runtime.json), [appends](replay/streaming.json), [synthetic CUDA trials](replay/cuda.json) and [word-rate estimates](replay/projection.json). The projections assume flat IDs and exclude the cost of X modifier heads. Use the measured X timings above for comparisons.
"""
    outputs = {HERE / "README.md": body, HERE / "savings.svg": savings_chart(coverage),
               HERE / "loss.svg": loss_chart(groups)}
    return outputs


MIXED = ROOT / "reports/structured/mixed"
UNICODE_LABELS = {**LABEL, "B": label_for(DEFAULT).title}
UNICODE_SUITES = {"proxy": "27.9M · equal bytes", "large": "117.9M · equal bytes",
                  "proxy-fixed": "27.9M · equal targets"}


def files(*, include_root=True):
    outputs = archived()
    raw = read(MIXED.parent / "coverage.json")
    coverage = raw["models"]
    suites = {k: read(MIXED / f"{k}.json") for k in UNICODE_SUITES}
    if raw["tokenizer"] != DEFAULT or any(s["base_name"] != DEFAULT or s["decoder"]["vocab_size"] != 96512
                                          for s in suites.values()):
        raise ValueError("Mixed X reports require the Unicode tokenizer and checkpoint layout")
    groups = {k: v["models"] for k, v in suites.items()}
    runtime = read(MIXED / "runtime.json")["suites"]
    labels = UNICODE_LABELS
    lead = coverage["learned"]
    scores = groups["large"]
    change = scores["learned"]["vs_B"]["all"]
    lo, hi = change["paired_windows_ci95"]
    paired = read(ROOT / "reports/parallel/summary.json")["corpora"]["flores"]["models"]
    if raw["protocol"].get("normalization") != "romanian":
        raise ValueError("Use the Romanian primary evaluation for both X and B")
    spelling = []
    for key, label in labels.items():
        row = encoding(coverage, key)["parallel"]["flores"]
        study = paired[{"B": DEFAULT, "X": "x-fixed"}.get(key, f"x-{key}")]
        if any(row[s]["positions"] != study[s]["tokens"] for s in ("ro", "en")):
            raise ValueError(f"Different FLORES counts for {key}")
        spelling.append([label, *[f"{row[s]['positions']:,}" for s in ("ro", "en")],
                         *[f"{row[s]['literal']['positions']:,}" for s in ("ro", "en")]])
    spelling = table(["Model", "Default RO", "Default EN", "Literal RO", "Literal EN"], spelling)
    cache = {kind: read(MIXED / f"cache-{kind}.json") for kind in ("serial", "parallel")}
    summary = quick(coverage, groups, labels, normalized=paired)
    text_scores = "\n\n".join(f"### [{title}]({key}.json)\n\n{domains(groups[key], labels)}"
                              for key, title in UNICODE_SUITES.items())
    budgets = table(["Model", "Equal-byte positions", "Padded positions", "Fixed positions", "Fixed bytes"], [
        [label, *(f"{groups[tag][k]['train'][field]:,}" for tag, field in (
            ("proxy", "positions"), ("proxy", "padded"), ("proxy-fixed", "positions"), ("proxy-fixed", "bytes")))]
        for k, label in labels.items()])
    probes = [p for suite in runtime.values() for trials in suite.values() for t in trials for p in t["probes"].values()]
    findings = (
        f"X learned shortened English by **{lead['domains']['en']['vs_B']['savings_pct']:.2f}%**, "
        f"code by **{lead['domains']['code']['vs_B']['savings_pct']:.2f}%** and "
        f"maths by **{lead['domains']['maths']['vs_B']['savings_pct']:.2f}%** relative to B Unicode. "
        f"On the larger decoder, pooled loss fell from **{scores['B']['mean_bpb']['all']:.4f}** "
        f"to **{scores['learned']['mean_bpb']['all']:.4f}** bits per byte. "
        "These two-seed trials measure early prediction after 256 steps. They cannot establish final model quality."
    )
    body = f"""# SuperBPE+ X and B Unicode on mixed text

[Protocol and source data](../../../docs/x-training.md) · [Position counts](../coverage.json) · [Earlier 96k experiments](../../x2/README.md) · [Romanian-only runs](../../experiments.md#language-model-screen)

All 30 decoders were trained from scratch with **96,512** base IDs. We kept the ending lists and routing rules fixed across the move from 96k B. FLORES figures use the same normalized [paired inputs](../../parallel/README.md) as the leaderboard. The position-count archive also records literal text before normalization. The four X variants predict a base ID, an ending, a shape and a punctuation mark. A position in the flat control holds one ID.

{findings}

{summary}

![Positions by domain](savings.svg)

## What changes with original spelling

On the same 2,009 [FLORES pairs](../../parallel/README.md), NFC and Romanian cedilla conversion affect one sentence per side. Literal mode preserves the source and costs two more positions in Romanian and four in English. The modes agree on WMT16 and the public Romanian documents.

{spelling}

The [checkpoint replay](../replay.json) verified the original training and evaluation inputs for X. All 30 mixed-domain and eight Romanian-only checkpoints reproduced every recorded BPB value with the default normalizer. [Replay instructions](../../../docs/x-training.md#checking-existing-checkpoints)

## Training budgets and loss

Small models use four layers of width 256 and large models use twelve layers of width 640. Each uses tied input and output weights. X adds 17,442 or 43,554 parameters respectively. The equal-byte runs see 1,556,480 bytes with 65% Romanian, 20% English, 10% code and 5% maths. The equal-target run shortens each window to match the number of predictions. Padded positions count decoder slots, including padding. Additional field predictions still cost compute.

{budgets}

![Differences in joint negative log likelihood](loss.svg)

Scores include all four fields for X. We pool by UTF-8 bytes over 448 held-out windows from seven sources, then average seeds 42 and 73. The 95% paired window interval for large X learned minus B Unicode is **{lo:+.4f} to {hi:+.4f} BPB**. It describes variation across windows. Two seeds give limited evidence about training variance.

{text_scores}

## CPU encoding and decoding

{cpu_timings(coverage, labels)}

Medians over three full passes on Romanian text. Prefix reuse covers 14,633 continuations. Adaptive and parallel use the same tokenizer. The [eight-domain benchmark](../../experiments.md#cpu-and-cache-behavior) uses a separate sample and implementations.

On one CPU thread with the default normalization, cached decoding reproduced all 32 generated positions for each small model tested. It ran **{cache['serial']['speedup']:.2f}×** as fast for [fixed X](cache-serial.json) and **{cache['parallel']['speedup']:.2f}×** for [X parallel](cache-parallel.json) as recomputing the full prefix.

## Decoding and small task probes

{timings(runtime, labels)}

The [single-stream RTX 3090 run](runtime.json) uses one [prompt](../../../data/toy.txt) and seed 42. First measures time through the first position and step measures cached time per subsequent position. Both are medians of five synchronized trials after warm-up. Output bytes vary over 32 generated positions. These timings exclude tokenization. Training and CPU measurements were collected on a shared machine and should only be used as rough speed estimates.

Across 30 checkpoints, four-digit copy and two-digit addition produced **{sum(p['exact'] for p in probes):,} exact answers out of {sum(p['examples'] for p in probes):,}**. These are research models with no instruction tuning.
"""
    outputs.update({MIXED / "README.md": body, MIXED / "savings.svg": savings_chart(coverage, labels),
                    MIXED / "loss.svg": loss_chart(groups, labels, UNICODE_SUITES)})
    if include_root:
        path = ROOT / "README.md"
        before, tail = path.read_text("utf-8").split("<!-- mixed-x -->")
        _, after = tail.split("<!-- /mixed-x -->")
        outputs[path] = f"""{before}<!-- mixed-x -->
## Results on mixed training data

{findings}

{summary}

Small and large refer to roughly 28M and 118M parameters. Lower BPB means lower prediction loss. FLORES columns count positions across 2,009 normalized sentence pairs.

![X positions saved relative to B Unicode](reports/structured/mixed/savings.svg)

![X loss versus B Unicode across three training budgets](reports/structured/mixed/loss.svg)

[Scores by source, timings and uncertainty](reports/structured/mixed/README.md) · [Historical 96k comparison](reports/x2/README.md)
<!-- /mixed-x -->{after}"""
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reports-only", action="store_true", help="Leave the root README untouched")
    args = parser.parse_args()
    for path, content in files(include_root=not args.reports_only).items():
        if args.check:
            if path.read_text("utf-8") != content:
                raise ValueError(f"Stale {path}")
        else:
            path.write_bytes(content.encode("utf-8"))
        print(path.relative_to(ROOT))

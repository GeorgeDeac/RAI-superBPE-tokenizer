"""Build the X research tables and SVGs from aggregate evidence, without model weights."""
from __future__ import annotations

import argparse
from html import escape
from statistics import mean

from benchmarks.common import ROOT, read
from rai_superbpe import DEFAULT
from rai_superbpe.names import X_KEYS, label_for

HERE = ROOT / "reports/x2"
SUITES = {"proxy":"27.7M · equal bytes", "large":"117.5M · equal bytes",
          "proxy-fixed":"27.7M · equal targets"}
LABEL = {"B": label_for(DEFAULT).title}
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


def savings_chart(coverage):
    title = "Positions saved relative to SuperBPE B"
    desc = "B shows the number of input positions. The bars show reductions on the same text, from 0 to 10%."
    parts = [text(34, 44, title, 28, NAVY, 700), text(34, 77, desc, 17, GRAY)]
    columns = {"public": "Romanian public", "web": "Romanian web", "en": "English",
               "code": "Code", "maths": "Maths"}
    for i, label in enumerate(columns.values()):
        parts.append(text(346 + i*160, 122, label, 16, NAVY, 700, "middle"))
    for j, (name, label) in enumerate(LABEL.items()):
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


def loss_chart(groups):
    title = "Held-out loss relative to SuperBPE B"
    desc = "B shows bits per UTF-8 byte across seven sources. Dots show changes from B. Further left means lower loss."
    parts = [text(34, 44, title, 28, NAVY, 700), text(34, 76, desc, 17, GRAY)]
    for j, label in enumerate(LABEL.values()):
        parts.append(text(34, 163 + j*49, label, 18, NAVY, 600))
    for i, (tag, trial) in enumerate(SUITES.items()):
        right = 509 + i*271
        parts.append(text(right-100, 121, trial, 16, NAVY, 700, "middle"))
        baseline = groups[tag]["B"]["mean_bpb"]["all"]
        parts.append(text(right-100, 163, f"{baseline:.4f} BPB", 17, NAVY, 700, "middle"))
        for tick in (-.16, -.08, 0):
            x = right + 1250*tick
            color = "#8BA0B2" if tick == 0 else "#DBE4EC"
            parts += [f'<path d="M {x} 182 v 193" stroke="{color}" stroke-width="1.5"/>',
                      text(x, 399, f"{tick:g}", 14, GRAY, 400, "middle")]
        for j, key in enumerate(LABEL):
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


def quick(coverage, groups):
    sizes = groups["large"]
    rows = []
    for key in sorted(LABEL,key=lambda k:sizes[k]["mean_bpb"]["all"]):
        row = encoding(coverage, key)
        public, pairs = row["public"],row["parallel"]["flores"]
        name = f"**{LABEL[key]}**" if not rows else LABEL[key]
        rows.append([name, f"{public['positions']:,}",f"{public['vs_B']['savings_pct']:.2f}%" if key!="B" else "—",
                     f"{pairs['ro']['positions']:,}",f"{pairs['en']['positions']:,}",
                     *(f"{groups[s][key]['mean_bpb']['all']:.4f}" for s in ("proxy","large"))])
    return table(["Model","RO positions","Saved vs B","FLORES RO","FLORES EN","27.7M BPB ↓","117.5M BPB ↓"],rows)


def domains(models):
    return table(["Model",*DOMAINS.values(),"Pooled ↓","Seed 42","Seed 73"],[
        [LABEL[name],*(f"{r['mean_bpb'][k]:.4f}" for k in (*DOMAINS,"all")),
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


def cpu_timings(coverage):
    rows = []
    for name, label in LABEL.items():
        row = encoding(coverage, name)
        public = row["public"]
        modified = f"{100 * public['modified'] / public['positions']:.2f}%" if name != "B" else "—"
        speed = row["speed"]
        rows.append([label, modified, f"{speed['encode_MB_s']:.2f}", f"{speed['decode_MB_s']:.2f}",
                     f"{row['prompts']['extended']['reused_pct']:.3f}%"])
    return table(["Model", "Modified positions", "Encode MB/s", "Decode MB/s", "Prefix reuse"], rows)


def timings(runtime):
    rows = []
    for name in LABEL:
        row = [LABEL[name]]
        for tag in ("proxy","large"):
            t = runtime[tag][name][0]["timing"]
            row.extend([f"{t['median_first']:.2f}",f"{t['median_step']:.2f}",str(t["generated_bytes"])])
        rows.append(row)
    return table(["Model", "27.7M first (ms)", "Step (ms)", "Bytes", "117.5M first (ms)", "Step (ms)", "Bytes"], rows)


def files(*, include_root=True):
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
    lead = f"""### Results on mixed training data

**Does the saving carry over to other kinds of text?** Relative to B, X learned used **{learn['domains']['en']['vs_B']['savings_pct']:.2f}% fewer positions on English**, **{learn['domains']['code']['vs_B']['savings_pct']:.2f}% fewer on code** and **{learn['domains']['maths']['vs_B']['savings_pct']:.2f}% fewer on maths** in the separate evaluation samples.

For this model test we trained on 1,556,480 bytes per run, split between Romanian (65%), English (20%), Python (10%) and maths (5%). The loss columns pool 448 held-out windows from seven sources. Compare BPB **within this table**. The Romanian-only test above uses different training and evaluation windows.

{quick(coverage,groups)}

The FLORES columns count positions across 2,009 pairs with outer whitespace removed and literal Unicode preserved. That explains the small difference in B’s totals from the [translation leaderboard](#romanian-and-english-on-the-same-content).

#### Loss by source at 117.5M parameters

{domains(large)}

**X learned reduced pooled loss by {abs(delta['delta_bpb']):.4f} BPB** relative to B. The last two columns show independent training seeds. X learned also led a [separate 27.7M trial](reports/x2/proxy-fixed.json) that held the number of target positions constant. {probes}

The first figure measures context positions saved. The second shows changes in model loss under three training budgets. See [CPU and GPU timings](reports/x2/README.md#cpu-encoding-and-decoding) for the cost of the extra predictions.

[![Position savings on Romanian, English, code and maths](reports/x2/savings.svg)](reports/x2/savings.svg)

[![Pooled held-out loss relative to B with intervals for each X variant](reports/x2/loss.svg)](reports/x2/loss.svg)

[All X results and timings](reports/x2/README.md) · [Data and training](docs/x-training.md) · [FLORES, WMT16, syntax and stability](docs/x-eval.md)"""
    trials = "\n\n".join(f"### [{label}]({tag}.json)\n\n{domains(groups[tag])}" for tag,label in SUITES.items())
    budgets = table(["Model","Equal-byte positions","Equal-byte padded","Fixed positions","Fixed bytes"],[
        [LABEL[k],*(f"{groups[tag][k]['train'][field]:,}" for tag,field in (
            ("proxy","positions"),("proxy","padded"),("proxy-fixed","positions"),("proxy-fixed","bytes")))]
        for k in LABEL])
    body = f"""# SuperBPE+ X on mixed training data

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
    if include_root:
        root = ROOT/"README.md"
        start, stop = "<!-- mixed-x -->","<!-- /mixed-x -->"
        before,rest = root.read_text("utf-8").split(start)
        _,after = rest.split(stop)
        main = f"{before}{start}\n{lead}\n{stop}{after}"
        outputs[root] = main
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

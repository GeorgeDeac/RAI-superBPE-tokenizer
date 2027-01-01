"""Cross the deliberately targeted 80-emoji diagnostic with the opt-in boundary pass."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rai_superbpe import DEFAULT, UNICODE, load, load_path
from training import optimized_unicode as fit
from training import regional

from . import coverage_domains as cov
from . import sensitivity_noise as noise
from .common import ROOT, read
from .figures import GOLD, INK, MUTED, PINE, Chart
from .optimized_unicode import PROBE
from .runner import store

DEST = ROOT / "reports/repair-probe"
SEEDS = (noise.EDIT_SEED, 31017, 20844)
ARMS = {
    "release": "SuperBPE B Unicode + regional",
    "ranked": "SuperBPE B optimized + regional",
    "forced": "SuperBPE B forced emoji diagnostic",
}


def measure(optimized_report=fit.REPORT):
    training = read(optimized_report / "training.json")
    forced = fit.allocate(load(UNICODE), training, diagnostic=PROBE)
    if sum(kind == "diagnostic" for _, _, kind in forced["rules"]) != 28:
        raise ValueError("Unexpected emoji budget")
    rows = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        ranked = fit.extend_checkpoint(fit.SOURCE, folder / "ranked-prefix", report_dir=optimized_report)
        diagnostic = fit._materialize(fit.SOURCE, folder / "forced-prefix", forced)
        regional.extend_checkpoint(ranked, folder / "ranked", extra=512)
        regional.extend_checkpoint(diagnostic, folder / "forced", extra=512)
        clean, _ = noise.sample()
        batches = {"clean": clean}
        for seed in SEEDS:
            batches[str(seed)] = next(texts for dose, _, _, texts in noise.perturb(clean, "emoji", seed) if dose == 10)
        for key in ARMS:
            for repair in (False, True):
                tok = (load(DEFAULT, repair_boundaries=repair) if key == "release"
                       else load_path(folder / key, repair_boundaries=repair))
                tables = cov.piece_tables(tok)
                row = {s: cov.score(tok, tables, docs, s)[0] for s, docs in batches.items()}
                if repair:
                    for s in batches:
                        if row[s]["tokens"] != rows[key][s]["tokens"]:
                            raise ValueError("Repair changed the length")
                rows[key + ("-repair" if repair else "")] = row
    return {"inputs": {s: store.digest(docs) for s, docs in batches.items()}, "models": rows}


def render(data):
    title = "What removes the last partial tokens in the emoji test?"
    caption = "Partial tokens on 288 passages. Each seed changes 10% of eligible positions."
    chart = Chart(418, title, caption)
    chart.label(30, 43, title, 25, INK, 700)
    chart.label(30, 76, caption, 17, MUTED)
    for x, name in ((30, "98,304 IDs"), (386, "Repair"), (547, "Clean"), (690, "7,242"),
                    (835, "31,017"), (977, "20,844")):
        chart.label(x, 118, name, 16, MUTED, 600, "start" if x < 500 else "end")
    lines = ["# Emoji stress test with and without repair", "",
             ("**Diagnostic only.** The forced arm reserves 28 of 1,280 slots for the 14 missing characters "
             "in the test alphabet, bare and after a space. Each variant keeps 512 regional slots. "
             "The forced arm is discarded after scoring."), "",
             "![Partial-token counts on clean and edited passages](seeds.svg)", "",
             ("The cells below show partial tokens / all tokens. The same 288 clean passages are reused. "
             "Seeds change the edit sites and replacements. They do not add independent documents."), "",
             "| Tokenizer | Repair | Clean | Seed 7242 | Seed 31017 | Seed 20844 |", "|---|---|---:|---:|---:|---:|"]
    for i, (key, name) in enumerate(ARMS.items()):
        for repair in (False, True):
            y = 154 + i * 78 + repair * 33
            if not repair:
                chart.label(30, y + 15, name, 16, INK, 600)
            chart.label(388, y, "On" if repair else "Off", 16, PINE if repair else MUTED)
            row = data["models"][key + ("-repair" if repair else "")]
            cells = []
            for x, s in zip((547, 690, 835, 977), ("clean", *map(str, SEEDS)), strict=True):
                count = row[s]["partial"]
                chart.box(x - 93, y - 19, min(106, count / 9), 23, "#f7e3c9", 3)
                chart.label(x, y, str(count), 17, GOLD if count else PINE, 600, "end")
                cells.append(f"{count:,} / {row[s]['tokens']:,}")
            lines.append(f"| {name} | {'On' if repair else 'Off'} | " + " | ".join(cells) + " |")
    chart.label(30, 392, "The forced arm targets the test alphabet. A zero here does not imply general emoji coverage.", 16, MUTED)
    lines += ["", ("Repair handles the 22 fragments in the clean passages. The forced allocation handles the inserted "
              "emoji. See [outside-alphabet results](../optimized-unicode/README.md) for what happens on other "
              "Unicode 16 emoji and [counts and input hashes](counts.json) for each trial.")]
    return {"seeds.svg": chart.svg().encode(), "README.md": ("\n".join(lines) + "\n").encode()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--optimized-report", type=Path, default=fit.REPORT,
                        help="Directory containing the fitted Unicode rules.json and training.json")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args(argv)
    data = measure(args.optimized_report) if args.measure else read(args.out / "counts.json")
    files = render(data)
    if args.measure:
        files["counts.json"] = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    for name, body in files.items():
        dest = args.out / name
        if args.check:
            if dest.read_bytes() != body:
                raise ValueError(f"Stale {name}")
        else:
            store.save(dest, body)


if __name__ == "__main__":
    main()

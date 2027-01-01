"""Compare repeat runs with the original 44-run and 16-run BPB experiments."""
import argparse
import csv
from io import StringIO
from pathlib import Path

from .common import ROOT, read, sha

REPORT = ROOT / "reports"


def compare(study, folder):
    original = read(REPORT / study / "proxy.json")
    replay = read(folder / "proxy.json")
    if replay["inputs"] != original["inputs"] or replay["models"].keys() != original["models"].keys():
        raise ValueError(f"{study} requires the same inputs and models")
    for model, ref in original["models"].items():
        runs = replay["models"][model]["runs"]
        for before, after in zip(ref["runs"], runs, strict=True):
            if any(before[k] != after[k] for k in ("seed", "tokens", "padded_positions")):
                raise ValueError(f"{model} run differs in seed, tokens or padding")
            file = folder / after["file"]
            trial = read(file)
            if (trial["params"]["inputs"] != original["inputs"] or trial["params"]["smoke"]
                    or trial["sha256"] != sha(file.with_name("model.safetensors"))
                    or trial["sha256"] != after["sha256"] or trial["metrics"]["public_web"]["bpb"] != after["bpb"]):
                raise ValueError(f"Unverified trial for {model}")
            yield [study, model, after["seed"], after["tokens"], before["bpb"], after["bpb"],
                   after["bpb"] - before["bpb"], after["sha256"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "out/proxy-replay.csv")
    args = parser.parse_args()
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["study", "model", "seed", "tokens", "archived_bpb", "replay_bpb", "change", "replay_weights_sha256"])
    for study, folder in (("experiment", args.matrix), ("coverage", args.coverage)):
        rows = list(compare(study, folder))
        writer.writerows(rows)
        print(study, len(rows), "runs,", sum(r[-2] == 0 for r in rows), "identical BPB,",
              max(abs(r[-2]) for r in rows), "maximum absolute change")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(buf.getvalue().encode())


if __name__ == "__main__":
    main()

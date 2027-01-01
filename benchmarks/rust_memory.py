"""Measure retained process memory for the default tokenizer in fresh processes."""

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

from .common import ROOT, write


def sample(mode, directory):
    import psutil
    import tokenizers
    import transformers
    from transformers import AutoTokenizer

    from rai_superbpe import DEFAULT, RAISuperBPETokenizerFast

    from .json_speed import speed_corpus
    from .native_compile import digest

    texts, _, _ = speed_corpus()
    process = psutil.Process()
    gc.collect()
    before = process.memory_info().rss
    if mode == "portable":
        tokenizer = RAISuperBPETokenizerFast.from_rai(DEFAULT, runtime_backend="portable")
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            directory / DEFAULT, local_files_only=True, trust_remote_code=False
        )
    rows = tokenizer(texts, return_attention_mask=False).input_ids
    fingerprint = digest(rows)
    if tokenizer.batch_decode(rows) != texts or len(tokenizer) != 96_512:
        raise ValueError(f"{mode} B Unicode round trip or vocabulary failed")
    del rows
    gc.collect()
    after = process.memory_info().rss
    print(
        json.dumps(
            {
                "model": DEFAULT,
                "tokenizers": tokenizers.__version__,
                "transformers": transformers.__version__,
                "before": before,
                "after": after,
                "delta": after - before,
                "ids": fingerprint,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=ROOT / "out/rust/exports")
    parser.add_argument("--output", type=Path, default=ROOT / "out/rust/memory.json")
    parser.add_argument("--mode", choices=("portable", "rust"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Provide at least one repeat")
    if args.mode:
        return sample(args.mode, args.exports)
    rows = {"portable": [], "rust": []}
    for _ in range(args.repeats):
        for mode, samples in rows.items():
            raw = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.rust_memory",
                    "--exports",
                    str(args.exports),
                    "--mode",
                    mode,
                ]
            )
            samples.append(json.loads(raw))
    if len({s["ids"] for samples in rows.values() for s in samples}) != 1:
        raise ValueError("ID drift during memory benchmark")
    medians = {mode: median(s["delta"] for s in samples) for mode, samples in rows.items()}
    write(args.output, {"samples": rows, "median_delta_bytes": medians, "platform": sys.platform})
    print(medians)


if __name__ == "__main__":
    main()

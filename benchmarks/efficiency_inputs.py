"""Count characters and words on the exact translation and language-model evaluation inputs."""

import argparse
from pathlib import Path

from rai_superbpe import MODELS, REGIONAL, load, raw_batch
from rai_superbpe.names import COVERAGE, RELEASE

from .common import EXPERIMENT, ROOT, domains, read, write
from .parallel import DEST, PARENT, identify, read_counts
from .parallel_inputs import corpora
from .proxy import Protocol, sample_inputs
from .rai_context import WIDTHS, windows

REPORT = ROOT / "reports/efficiency"


def size(texts):
    return {
        "records": len(texts),
        "characters": sum(map(len, texts)),
        "words": sum(len(t.split()) for t in texts),
        "nbytes": sum(len(t.encode()) for t in texts),
    }


def prompt_lengths():
    """Re-encode the identical visible prompts. No changed ID enters the language model."""
    native = load(RELEASE)
    samples = windows()
    scored = read(REPORT / "rai-context.json")["documents"]
    for (meta, _, _), doc in zip(samples, scored, strict=True):
        if any(doc[k] != v for k, v in meta.items()):
            raise ValueError("Rai context targets changed")
    texts, repeated = [], {}
    for width in WIDTHS:
        repeated[str(width)] = []
        for i, (_, prompt, truth) in enumerate(samples):
            text = native.decode(prompt[-width:], False)
            texts.append(text)
            if native.decode(truth, False) in text:
                repeated[str(width)].append(i)
    result = {}
    # Keep the trained fits first, followed by coverage profiles in release order.
    fits = sorted(p.parent.name for p in MODELS.glob("*-[ABC]/stage1.json"))
    for key in [RELEASE, PARENT, *fits, *COVERAGE, REGIONAL]:
        tok = load(key)
        ids = raw_batch(tok, texts)
        if any(tok.decode(row, False) != text for row, text in zip(ids, texts, strict=True)):
            raise ValueError(f"{key} lost prompt text")
        n = len(samples)
        result[key] = {str(w): [len(row) for row in ids[j * n : (j + 1) * n]] for j, w in enumerate(WIDTHS)}
    return {"models": result, "target_in_prompt": repeated}


def build(folder, extra):
    archived = read_counts(DEST / "counts.json.gz")
    translations = {}
    for key, pairs in corpora(folder).items():
        if identify(pairs) != archived["inputs"][key]:
            raise ValueError(f"{key} translation order or text changed")
        translations[key] = {side: size(getattr(pairs, side)) for side in ("ro", "en")}
    historical = read(EXPERIMENT / "proxy.json")
    coverage = read(ROOT / "reports/coverage/proxy.json")
    texts, hashes = sample_inputs(domains(extra, proxy=True), [], Protocol(steps=0))
    hashes.pop("train")
    for run in (historical, coverage):
        if hashes != {k: v for k, v in run["inputs"].items() if k != "train"}:
            raise ValueError("Wrong language-model evaluation data")
    clean = [s for d in ("wiki", "books", "legal", "web") for s in texts[d]]
    proxy = dict(**size(clean), inputs=hashes, tokens={})
    for key in historical["models"] | coverage["models"]:
        if key.endswith("-composed"):
            continue
        tok = load(key)
        lengths = [len(ids) for ids in raw_batch(tok, clean)]
        if key in historical["models"]:
            for trial in historical["models"][key]["runs"]:
                saved = read(EXPERIMENT / trial["file"])["metrics"]
                expected = [r["tokens"] for d in ("wiki", "books", "legal", "web") for r in saved[d]["rows"]]
                if lengths != expected:
                    raise ValueError(f"Different evaluation token counts for {key}")
        proxy["tokens"][key] = sum(lengths)
    return {"translations": translations, "proxy": proxy, "prompts": prompt_lengths()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "out/parallel-inputs")
    parser.add_argument(
        "--extra-domains", type=Path, required=True, help="Directory containing the pinned web.jsonl"
    )
    parser.add_argument("--output", type=Path, default=REPORT / "denominators.json")
    args = parser.parse_args()
    write(args.output, build(args.inputs, args.extra_domains))

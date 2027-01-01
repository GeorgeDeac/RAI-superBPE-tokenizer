"""Rebuild paired estimates and projections offline from ordered counts only."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rai_superbpe import B96, DEFAULT, display_name
from rai_superbpe.names import COVERAGE, RELEASE, X_KEYS
from .common import ROOT, read, write
from .parallel import ALL, DEST, PARENT, RAI128, archived
from .parallel_inputs import LOCK, REFS
from .pruning import GRID, RAI
from .public import DOMAINS

DRAWS, SEED = 10_000, 42
LANGS = ("ro", "en")
NEURO = "neurograf-80k"
ARMS = (PARENT+"-A", B96, PARENT+"-C")
FOCUS = (*X_KEYS, *ARMS, *COVERAGE, "ro70-both-A", PARENT, RELEASE, RAI128, NEURO, "ergo", "gemma4",
         "qwen4", "o200k", "mistral5", "inkling", "glm54", "deepseek", "llama-3-8b", "kimi")


def label(name):
    return REFS[name]["name"] if name in REFS else display_name(name)


def projection(tokens, pairs, rate=1.0, window=8192):
    if min(tokens, pairs, window) <= 0 or (rate is not None and (rate < 0 or not np.isfinite(rate))):
        raise ValueError("Invalid token counts, price or window")
    mean = tokens / pairs
    price = None if rate is None else round(rate * mean, 6)
    return dict(usd_per_million_sentences=price, sentences_per_window=round(window / mean, 6))


def draws(matrix, groups, n=DRAWS):
    """Row zero is observed. Every replicate reuses article weights across all columns."""
    values = np.asarray(matrix)
    if values.ndim != 2 or len(groups) != len(values) or not len(groups) or np.any(values <= 0):
        raise ValueError("Expected matched positive token counts")
    unique, inverse = np.unique(groups, return_inverse=True)
    by_article = np.zeros((len(unique), values.shape[1]))
    np.add.at(by_article, inverse, values)
    rng = np.random.default_rng(SEED)
    probs = np.full(len(unique), 1 / len(unique))
    sizes = np.bincount(inverse)
    counts = np.empty((n + 1, values.shape[1]))
    counts[0] = values.sum(axis=0)
    lengths = np.empty(n + 1)
    lengths[0] = len(groups)
    for start in range(1, n + 1, 500):
        weights = rng.multinomial(len(unique), probs, size=min(n + 1 - start, 500)).astype(float)
        chunk = slice(start, start + len(weights))
        counts[chunk] = weights @ by_article
        lengths[chunk] = weights @ sizes
    return counts / lengths[:, None]


def estimate(series):
    lo, hi = np.percentile(series[1:], [2.5, 97.5])
    return [round(float(v), 6) for v in (series[0], lo, hi)]


def paired(rows, groups, *, structured=()):
    """Rows are keyed by configuration, each with aligned RO and EN count vectors."""
    matrix = np.column_stack([row[lang] for row in rows.values() for lang in LANGS])
    means = draws(matrix, groups).reshape(DRAWS + 1, len(rows), 2)
    result = {}
    for key, row, sample in zip(rows, rows.values(), means.transpose(1, 0, 2), strict=True):
        ro, en = sample.T
        result[key] = dict(gap=estimate(100*(ro/en - 1)))
        for j, lang in enumerate(LANGS):
            tokens = sum(row[lang])
            result[key][lang] = dict(tokens=tokens, mean=estimate(sample[:, j]),
                                     **projection(tokens, len(groups), rate=None if key in structured else 1))
    return result, dict(zip(rows, means.transpose(1, 0, 2), strict=True))


def comparison(candidate, reference):
    return {lang: dict(saved=estimate(100*(1-a/b)), capacity_gain=estimate(100*(b/a-1)))
            for lang, a, b in zip(LANGS, candidate.T, reference.T, strict=True)}


def summarize(data, key):
    meta = data["inputs"][key]
    groups = meta["groups"]
    rows = {name: {s: values[key][s]["counts"] for s in LANGS} for name, values in data["models"].items()}
    stats, means = paired(rows, groups, structured=X_KEYS)
    if len(meta["strata"]) != len(groups):
        raise ValueError("Wrong number of corpus labels")
    for name, row in stats.items():
        row["label"] = label(name)
        row["per_char_gap"] = round(100 * (row["ro"]["tokens"] * meta["en"]["chars"] /
                                          (row["en"]["tokens"] * meta["ro"]["chars"]) - 1), 6)
        for lang in LANGS:
            record = data["models"][name][key][lang]
            row[lang].update(changed=record["changed"], failures=record["failures"])
        row["vs_parent"] = comparison(means[name], means[PARENT])
        row["default_vs_row"] = comparison(means[DEFAULT], means[name])
        if name in X_KEYS:
            if any(row[s]["failures"] or row[s]["changed"] != data["models"][DEFAULT][key][s]["changed"]
                   for s in LANGS):
                raise ValueError(f"Normalized round trip failed for {name} on {key}")
            row["vs_default"] = comparison(means[name], means[DEFAULT])
        row["strata"] = {}
        for stratum in sorted(set(meta["strata"])):
            mask = np.array(meta["strata"]) == stratum
            r, e = (int(np.sum(np.asarray(rows[name][s])[mask])) for s in LANGS)
            row["strata"][stratum] = dict(n=int(mask.sum()), ro=r, en=e, gap=round(100*(r/e-1), 6))
    return dict(n=len(groups), articles=len(set(groups)), ro_chars=meta["ro"]["chars"],
                en_chars=meta["en"]["chars"], models=stats)


def matched(data, sweep):
    """Compare prefixes of the 96k fits, before any post-merge Unicode coverage."""
    if sweep["inputs"] != data["inputs"]["wmt"] or sweep["grid"] != GRID:
        raise ValueError("WMT sampling mismatch")
    if set(sweep["models"]) != {*RAI, *X_KEYS, NEURO, "ergo"}:
        raise ValueError("Unexpected sweep roster")
    rows = {}
    for name, sizes in sweep["models"].items():
        expected = {str(n) for n in GRID if name != NEURO or n <= 80174}
        if set(sizes) != expected:
            raise ValueError(f"Incomplete vocabulary curve for {name}")
        for size, by_lang in sizes.items():
            rows[name, int(size)] = by_lang
        # WMT has identical counts with and without Unicode coverage. Check
        # this property before using full-size X as a check on the B96 endpoint.
        if name in X_KEYS and data["models"][B96]["wmt"] != data["models"][DEFAULT]["wmt"]:
            raise ValueError("The WMT coverage control differs from the 96k B fit")
        if name not in ("ergo", RAI128):
            for lang in LANGS:
                if sizes[str(max(map(int, sizes)))][lang] != data["models"][name]["wmt"][lang]["counts"]:
                    raise ValueError(f"Truncation changed the full fit for {name}")
    structured = {(name, size) for name in X_KEYS for size in GRID}
    stats, means = paired(rows, sweep["inputs"]["groups"], structured=structured)
    result = {}
    for (name, size), row in stats.items():
        parent = "ro70-both" if name.startswith("ro70-both") else PARENT
        row["vs_parent"] = comparison(means[name, size], means[parent, size])
        row["reference"] = parent
        if name in X_KEYS:
            row["stage_two"] = max(0, size - 79872)
            row["vs_b96"] = comparison(means[name, size], means[B96, size])
            for lang in LANGS:
                if np.any(np.asarray(rows[name, size][lang]) > rows[B96, size][lang]):
                    raise ValueError(f"X exceeded its B prefix for {name} at {size}")
        elif name.endswith(("-A", "-B", "-C")):
            cutoff = {"A": 63872, "B": 79872, "C": 87872}[name[-1]]
            row["stage_two"] = max(0, size - cutoff)
            if not row["stage_two"] and rows[name, size] != rows[parent, size]:
                raise ValueError("A shared BPE prefix must encode identically")
        result.setdefault(name, {})[str(size)] = row
    return result


def layout(layout_data):
    public = read(ROOT / "reports" / "public.json")
    if layout_data["inputs"] != public["corpus"] or set(layout_data["models"]) != set(ALL):
        raise ValueError("Unexpected layout control")
    n = sum(r["docs"] for r in public["corpus"].values())
    rows = layout_data["models"]
    matrix = np.column_stack([row[s] for row in rows.values() for s in ("before", "after")])
    values = draws(matrix, np.arange(n)).reshape(DRAWS+1, len(rows), 2)
    result = {}
    for i, (name, row) in enumerate(rows.items()):
        before, after = values[:, i].T
        a, b = sum(row["before"]), sum(row["after"])
        if name in public["models"]:
            ref = public["models"][name]
            expected = [v for k in DOMAINS for v in ref["domains"][k]["counts"]]
            if row["before"] != expected or (a, b) != (ref["tokens"], ref["collapsed"]):
                raise ValueError(f"Layout disagreement for {name}")
        result[name] = dict(original=a, collapsed=b, saved=estimate(100*(1-after/before)))
    return dict(n=n, removed=layout_data["removed"], models=result)


def build():
    data = archived("counts.json.gz")
    if set(data["models"]) != set(ALL) or data["archives"] != {k:v["sha256"] for k,v in LOCK["archives"].items()}:
        raise ValueError("Different tokenizers or source files")
    if data["inputs"]["flores"]["groups"] != data["inputs"]["raw"]["groups"]:
        raise ValueError("Different article ordering for untrimmed FLORES")
    return dict(draws=DRAWS, seed=SEED, usd_per_million_tokens=1, window=8192, structured=list(X_KEYS),
                default=DEFAULT, sweep_base=B96,
                corpora={k: summarize(data, k) for k in ("flores", "wmt", "raw")},
                sweep=matched(data, archived("sweep.json.gz")),
                layout=layout(archived("spacing.json.gz")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=DEST / "summary.json")
    args = parser.parse_args()
    result = build()
    if args.check:
        if result != read(args.out):
            raise ValueError("Paired estimates have changed")
        print("Verified paired statistics.")
    else:
        write(args.out, result)


if __name__ == "__main__":
    main()

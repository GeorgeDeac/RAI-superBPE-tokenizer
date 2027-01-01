"""Content-only checkpoint measurements against matched, offline comparison panels."""

from __future__ import annotations

import hashlib
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from rai_superbpe import DEFAULT, EXTERNAL, normalize
from rai_superbpe.names import RELEASE

from .. import common, compare_domains, coverage_domains, parallel_inputs
from ..common import read, sha
from ..compare_common import name, unknown_ids
from ..parallel import identify, read_counts, score_side


def _folder(inputs, key):
    if not inputs.get(key):
        raise FileNotFoundError(f"Missing {key} input directory")
    return inputs[key]


def dependencies(suite, root, inputs) -> list[Path]:
    """Files consumed by a panel, in addition to the runner's checkpoint fingerprint."""
    modules = {"common", "parallel", "parallel_inputs", "public", "compare_common"}
    files = [
        root / "benchmarks/runner/panels.py",
        root / "data/parallel.json",
        root / "data/controls/checksums.json",
        *(
            root / "src/rai_superbpe" / f
            for f in (
                "__init__.py",
                "runtime.py",
                "stream.py",
                "text.py",
                "names.py",
                "checksums.json",
                "external.json",
            )
        ),
    ]
    native = find_spec("rai_superbpe._native._merge")
    if native and native.origin:
        files.append(Path(native.origin))
    boards = root / "reports/leaderboards"
    if suite in ("context", "sensitivity"):
        modules.update(
            ("g2", "romanian_pairs", "romanian_pairs_data", "romanian_pairs_review", "romanian_pairs_stats")
        )
        files += [root / "data/public" / f"{d}.jsonl" for d in common.PUBLIC]
        files += [root / "reports/public.json", root / "data/romanian_pairs/pairs.jsonl"]
    if suite in ("sensitivity", "parallel"):
        modules.add("efficiency_stats")
    if suite == "sensitivity":
        modules.update(
            (
                "compare_features",
                "compare_features_stats",
                "sensitivity_stats",
                "compare_noise",
                "sensitivity_noise",
            )
        )
        files += [boards / "features-counts.json.gz", boards / "noise.json"]
    elif suite == "context":
        modules.update(("compare_context", "rai_context", "robustness", "sensitivity_merges"))
        files += [
            boards / "context-counts.json.gz",
            root / "reports/efficiency/rai-context.json",
            root / "src/rai_superbpe/models" / RELEASE / "tokenizer.json",
        ]
    elif suite == "parallel":
        modules.update(("parallel_stats", "flores_plus", "flores_plus_stats"))
        files += [_folder(inputs, "parallel") / f"{k}.tgz" for k in parallel_inputs.LOCK["archives"]]
        files += [root / "reports/parallel/counts.json.gz", root / "reports/flores-plus/regional-counts.json.gz"]
        files += [
            root / "data/flores-plus" / f
            for f in ("flores.json", "flores-parity.csv", "frozen-counts.json.gz", "additions-counts.json.gz")
        ]
    elif suite in ("domains", "multilingual"):
        modules.update(("compare_domains", "coverage_domains"))
        files.append(boards / "domains.json")
        if suite == "domains":
            files += [_folder(inputs, "heldout") / f"{d}.jsonl" for d in coverage_domains.HELDOUT]
        else:
            files.append(_folder(inputs, "parallel") / "flores.tgz")
    else:
        raise ValueError(f"Unknown panel {suite}")
    return files + [root / "benchmarks" / f"{module}.py" for module in sorted(modules)]


def _errors(label, failures, unknown=0, *, per_input=False):
    errors = []
    if failures:
        errors.append(f"{label} had {failures} decode mismatches after Romanian normalization")
    if unknown:
        unit = "inputs with unknown IDs" if per_input else "unknown IDs"
        errors.append(f"{label} had {unknown} {unit}")
    return errors


def _result(metrics, references, details, notes, errors, higher=()):
    return {
        "metrics": metrics,
        "lower": [key for key in metrics if key not in higher],
        "references": references,
        "details": details,
        "notes": notes,
        "errors": errors,
    }


def _domain_panel(ctx, data, groups, labels, archive, section):
    """Use the same isolated-ID proxy and pooled denominators as compare_domains."""
    flags = compare_domains.Fragments(ctx.tok)
    rows = {}
    for domain, docs in data.items():
        counts, _ = compare_domains.score(flags, docs)
        row = rows[domain, "candidate"] = {
            "docs": len(docs),
            "input_bytes": sum(len(t.encode()) for t in docs),
            "literal_fffd": sum(t.count("\ufffd") for t in docs),
            **counts,
        }
        row.update(compare_domains.rates(row))
    saved = archive[section]
    pooled = {}
    for group, members in {"all": list(data), **groups}.items():
        row = compare_domains.pool(rows, members, ["candidate"])["candidate"]
        if any(row[k] != saved[group][DEFAULT][k] for k in compare_domains.INPUT):
            raise ValueError(f"Different {section} input totals for {group}")
        pooled[group] = row

    def metrics(record):
        out = {f"{labels['all']} tokens": record["all"]["tokens"]}
        for key, label in labels.items():
            out[f"{label} bytes/token"] = record[key]["bytes_per_token"]
            out[f"{label} fallback (%)"] = record[key]["fallback_pct"]
        return out

    references = {archive["names"][key]: metrics({g: saved[g][key] for g in pooled}) for key in saved["all"]}
    scores = metrics(pooled)
    total = pooled["all"]
    return _result(
        scores,
        references,
        {"groups": pooled, "subsets": {d: rows[d, "candidate"] for d in data}},
        [
            f"{total['docs']:,} inputs in {len(data)} subsets. Rates use pooled input bytes and tokens.",
            "Fallback flags isolated IDs decoding with U+FFFD. Literal replacement characters can also trigger it.",
        ],
        _errors(labels["all"], total["failures"], total["unk"]),
        higher=[k for k in scores if k.endswith("bytes/token")],
    )


def domains(ctx):
    folder = _folder(ctx.inputs, "heldout")
    archive = read(ctx.root / "reports/leaderboards/domains.json")
    data = {}
    for key in coverage_domains.HELDOUT:
        path = folder / f"{key}.jsonl"
        if sha(path) != archive["inputs_sha256"][key]:
            raise ValueError(f"Heldout input digest mismatch for {key}")
        data[key] = list(common.texts(path))
    labels = {"all": "Heldout", **{k: f"Heldout {v}" for k, v in coverage_domains.HELDOUT.items()}}
    return _domain_panel(ctx, data, {k: [k] for k in data}, labels, archive, "heldout")


def multilingual(ctx):
    path = _folder(ctx.inputs, "parallel") / "flores.tgz"
    archive = read(ctx.root / "reports/leaderboards/domains.json")
    if parallel_inputs.LOCK["archives"]["flores"]["sha256"] != archive["inputs_sha256"]["flores"]:
        raise ValueError("Different FLORES-200 archive in domain references")
    data = coverage_domains.flores(path)
    groups = compare_domains.groups(data)
    if groups != archive["subsets"]:
        raise ValueError("Different FLORES-200 language or script subsets")
    labels = {
        "all": "FLORES-200 pooled",
        "ron_Latn": "Romanian",
        "eng_Latn": "English",
        "Latn": "Other Latin",
        "Arab": "Arabic script",
        "Cyrl": "Cyrillic",
        "Deva": "Devanagari",
        "Other": "Other scripts",
    }
    return _domain_panel(ctx, data, groups, labels, archive, "flores")


def context(ctx):
    from .. import compare_context as study

    saved = read_counts(ctx.root / "reports/leaderboards" / study.COUNTS)
    prompts = study.prompts()
    rows, pairs = study.synthetic()
    groups = study.prompt_pairs(common.domains())
    appends = [item for key in study.GROUPS for item in groups[key]]
    if (
        study.digest(prompts) != saved["prompts_sha256"]
        or study.digest(appends) != saved["public_sha256"]
        or sha(study.DATA / "pairs.jsonl") != saved["synthetic_sha256"]
        or [r["id"] for r in rows] != saved["ids"]
        or list(study.WIDTHS) != saved["widths"]
        or list(study.GROUPS) != saved["groups"]
        or study.EDITS != saved["edits"]
        or study.CACHE != saved["cache"]
    ):
        raise ValueError("The context inputs or count schema differ from the archive")
    words = sum(len(p.intact) for p in pairs)
    gaps = sum(1 for p in pairs for _ in study.gaps(p))

    def summarize(row):
        windows = np.asarray(row["prompts"]).reshape(len(study.WIDTHS), study.N)
        return {
            "prompts": {
                str(w): {"total": int(v.sum()), "fit": int((v <= 4096).sum()), "mean": float(v.mean())}
                for w, v in zip(study.WIDTHS, windows, strict=True)
            },
            "edits": dict(zip(study.EDITS, np.sum(row["rewrites"], axis=0).tolist(), strict=True)),
            **{k: study.cache_totals(row[k]) for k in ("public", "branches", "rewrites")},
        }

    fit = "Longest prompts fitting 4,096 IDs (%)"

    def metrics(record):
        public, rewrites, branches = (record[k] for k in ("public", "rewrites", "branches"))
        edits = record["edits"]
        prompts = record["prompts"]
        return {
            **{f"Prompt tokens at {w} IDs": v["total"] for w, v in prompts.items()},
            fit: 100 * prompts[str(study.WIDTHS[-1])]["fit"] / study.N,
            "Public append rollback (%)": 100 * public["changed"] / public["n"],
            "Rolled back IDs per append": public["rolled_back_ids"] / public["n"],
            "P95 append rollback (IDs)": public["p95"],
            "Prefill IDs per append": public["prefill"] / public["n"],
            "Branch rollback (%)": 100 * branches["changed"] / branches["n"],
            "Rolled back IDs per branch": branches["rolled_back_ids"] / branches["n"],
            "Prefill IDs per rewrite": rewrites["prefill"] / rewrites["n"],
            "ID edits per rewrite": edits["id_edits"] / rewrites["n"],
            "Intact words retokenized (%)": 100 * edits["words_changed"] / words,
            "Aligned boundary flips (%)": 100 * edits["flips"] / gaps,
        }

    fresh = study.measure(ctx.tok, prompts, pairs, appends)
    summary = summarize(fresh)
    references = {name(k): metrics(summarize(row)) for k, row in saved["models"].items()}
    errors = []
    for label, audit in fresh["audit"].items():
        errors.extend(_errors(label, audit["lossy"], audit["unknown"]))
    by_group = np.split(np.asarray(fresh["public"]), len(study.GROUPS))
    summary.update(
        documents=study.N,
        words=words,
        gaps=gaps,
        audit=fresh["audit"],
        groups={k: study.cache_totals(v) for k, v in zip(study.GROUPS, by_group, strict=True)},
    )
    return _result(
        metrics(summary),
        references,
        summary,
        [
            f"{study.N} documents at each of {len(study.WIDTHS)} released RAI BPE widths.",
            f"{len(appends):,} appends and {len(pairs)} normalized rewrites. Prefill counts IDs after the shared prefix.",
        ],
        errors,
        higher=[fit],
    )


def _matched_tests(measures, unit):
    """Columns start with the candidate and the default, with the remaining controls after them."""
    from ..efficiency_stats import omnibus, signed_rank

    tests = {}
    for metric, values in measures.items():
        # A remeasured checkpoint and aliases must not duplicate a treatment.
        distinct = np.unique(values, axis=1)
        tests[metric] = {
            "unit": unit,
            "friedman": omnibus(distinct, len(measures)),
            "wilcoxon": signed_rank(values[:, 0] - values[:, 1], len(measures)),
        }
    return tests


def _rewrites(ctx, metrics, references, errors):
    from .. import compare_features as study
    from .. import compare_features_stats as stats
    from .. import romanian_pairs_stats as sampling
    from .. import sensitivity_stats
    from ..romanian_pairs import SIDES, WORDS

    rows = [r for r in study.load_rows() if r["origin"] == "synthetic" and r["relation"] == "equivalent"]
    groups = {s: [r[s] for r in rows] for s in SIDES}
    archive = read_counts(ctx.root / "reports/leaderboards" / study.COUNTS)
    if (
        len(rows) != 450
        or sum(r["phenomenon"] == "cedilla" for r in rows) != 45
        or study.identify(groups) != {s: archive["inputs"][s] for s in SIDES}
    ):
        raise ValueError("Different synthetic rewrite inputs")
    unknown = unknown_ids(ctx.tok)
    record = {s: study.score(ctx.tok, batch, unknown) for s, batch in groups.items()}
    # Keep DEFAULT in the combined roster, even when remeasuring that checkpoint.
    models = {**archive["models"], "candidate": record}
    details = {"draws": sampling.DRAWS, "seed": sampling.SEED}
    for key, label in (("rewrites", "Rewrites"), ("without_cedilla", "Without cedillas")):
        exclude = key == "without_cedilla"
        scores = stats.rewrites(models, rows, exclude_cedilla=exclude)
        candidate = scores.pop("candidate")
        for field, title in (
            ("absolute", "mean absolute change (tokens)"),
            ("relative", "relative change (%)"),
            ("both", "total tokens"),
            ("p95", "P95 absolute change (tokens)"),
        ):
            metric = f"{label} · {title}"
            metrics[metric] = candidate[field]
            for model, result in scores.items():
                references.setdefault(name(model), {})[metric] = result[field]

        # Additional signed and word-adjusted intervals use the original family bootstrap.
        index = [i for i, row in enumerate(rows) if not exclude or row["phenomenon"] != "cedilla"]
        family, topics = sampling.family_matrix(rows, index)
        a, b = [np.asarray(record[s]["counts"])[index, None] for s in SIDES]
        words = np.array([[len(WORDS.findall(rows[i][s])) for s in SIDES] for i in index])
        series = sensitivity_stats.quantities(a, b, words, family, sampling.resample(topics))
        if not exclude:
            order = ["candidate", DEFAULT, *(k for k in archive["models"] if k != DEFAULT)]
            change = np.column_stack(
                [np.subtract(models[k]["variant"]["counts"], models[k]["standard"]["counts"]) for k in order]
            )
            details["tests"] = _matched_tests(
                {
                    "Net change": family @ change / family.sum(axis=1, keepdims=True),
                    "Absolute change": family @ abs(change) / family.sum(axis=1, keepdims=True),
                },
                "rewrite family",
            )
        details[key] = {
            **candidate,
            "pairs": len(index),
            "families": len(family),
            "shorter": int((b < a).sum()),
            "same": int((b == a).sum()),
            "longer": int((b > a).sum()),
            "intervals": {k: sensitivity_stats.contrast(v[:, 0]) for k, v in series.items()},
        }
    full = details["rewrites"]
    errors.extend(_errors("Romanian rewrites", full["loss"], full["unk"], per_input=True))
    return details


def _noise(ctx, metrics, references, errors):
    from .. import compare_noise as study
    from .. import sensitivity_noise as noise

    saved = read(ctx.root / "reports/leaderboards/noise.json")
    docs, sources = noise.sample()
    if (
        sources != saved["sources"]
        or len(docs) != study.N
        or [(v["family"], v["dose_pct"]) for v in saved["conditions"]] != study.GRID
    ):
        raise ValueError("Different passage sample for perturbations")
    fragments, unknown = {}, unknown_ids(ctx.tok)
    rows = []
    for (meta, batch), expected in zip(noise.conditions(docs), saved["conditions"], strict=True):
        if meta != expected:
            raise ValueError("Different perturbation inputs or edit positions")
        rows.append(study.score(ctx.tok, batch, fragments, unknown))
    weights = noise.weights().astype(float)
    counts = np.asarray([r["tokens"] for r in rows])
    growth = study.growth(counts, weights)
    tokens = (weights @ counts.T).T
    rate = 100 * (weights @ np.asarray([r["partial"] for r in rows]).T).T / tokens
    cases = []
    for i, (row, meta) in enumerate(zip(rows, saved["conditions"], strict=True)):
        cases.append(
            {
                **meta,
                "tokens": sum(row["tokens"]),
                "partial": sum(row["partial"]),
                "fallback_pct": round(float(rate[i, 0]), 6),
                "token_change_pct": noise.interval(100 * (tokens[i] / tokens[0] - 1)),
                "fallback_change_pp": noise.interval(rate[i] - rate[0]),
                **{k: row[k] for k in ("changed", "failures", "missing_space", "unk")},
            }
        )
    result = {
        "passages": len(docs),
        "draws": noise.DRAWS,
        "seed": noise.RESAMPLE_SEED,
        "clean": int(counts[0].sum()),
        "edited": int(counts[1:].sum()),
        "cases": cases,
        "extra": growth["extra"],
        "saved": growth["saved"],
        "family_degradation_pct": {
            f: noise.interval(v) for f, v in zip(noise.FAMILIES, growth["family_pct"].T, strict=True)
        },
        **{k: noise.interval(growth[k]) for k in ("net_pct", "degradation_pct", "reduction_pct")},
    }

    def measures(row):
        return {
            "Perturbations · increase across doses (%)": row["degradation_pct"][0],
            "Perturbations · clean tokens": row["clean"],
            "Perturbations · edited tokens": row["edited"],
            **{
                f"{noise.FAMILIES[f]} · increase across doses (%)": row["family_degradation_pct"][f][0]
                for f in noise.FAMILIES
            },
            **{
                f"{noise.FAMILIES[f]} at {dose}% · fallback (%)": row["cases"][i]["fallback_pct"]
                for i, (f, dose) in enumerate(study.GRID)
                if f in ("latin", "emoji") and dose == 10
            },
        }

    metrics.update(measures(result))
    for model, row in saved["models"].items():
        references.setdefault(name(model), {}).update(measures(row))
    errors.extend(_errors("Perturbations", sum(r["failures"] for r in rows), sum(r["unk"] for r in rows)))
    return result


def sensitivity(ctx):
    metrics, references, errors = {}, {}, []
    paired = _rewrites(ctx, metrics, references, errors)
    noise = _noise(ctx, metrics, references, errors)
    return _result(
        metrics,
        references,
        {**paired, "perturbations": noise},
        [
            "Relative change divides summed absolute differences by standard tokens. The control omits 45 legacy spellings.",
            "Rewrite intervals resample whole families within topic. Differences compare with the archived default.",
            f"{noise['passages']} passages per condition, including clean text. Increases integrate positive changes across doses.",
            "Interval triples give the estimate and pointwise 95% bootstrap limits.",
        ],
        errors,
    )


def _flores_plus(ctx, pairs):
    """Recover the exact G2 devtest split from FLORES-200, with no bakeoff installation."""
    from .. import flores_plus_stats as study

    meta, models, _ = study.inputs_for(extended=True)
    selected = [i for i, split in enumerate(pairs.strata) if split == "devtest"]
    aligned = [(str(j), pairs.ro[i], pairs.en[i]) for j, i in enumerate(selected)]
    digest = hashlib.sha256(json.dumps(aligned, ensure_ascii=False).encode()).hexdigest()
    articles = [pairs.articles[i] for i in selected]
    article_ids = {a: i for i, a in enumerate(sorted(set(articles)))}
    if digest != meta["pairs_sha256"] or [article_ids[a] for a in articles] != meta["article"]:
        raise ValueError("FLORES+ pairs differ from the frozen devtest split")
    # G2 normalizes only the Romanian side before passing it to the encoder.
    texts = {"ro": [normalize(r) for _, r, _ in aligned], "en": [e for _, _, e in aligned]}
    for side, batch in texts.items():
        if [len(t.encode()) for t in batch] != meta[side]["utf8_bytes"]:
            raise ValueError("FLORES+ normalization differs from the frozen inputs")

    # The G2 registry has its own IDs. Merge reference rows only for identical files.
    hashes = read(ctx.root / "src/rai_superbpe/checksums.json")
    catalog = {
        v: k.split("/")[0] for k, v in hashes.items() if k.endswith(("/tokenizer.json", "/manifest.json"))
    }
    catalog.update({spec["sha256"]: k for k, spec in EXTERNAL.items()})
    refs = {}
    for model, row in models.items():
        files = row["files"]
        key = catalog.get(files.get("manifest.json", files.get("tokenizer.json")))
        label = name(key) if key else f"FLORES+ · {model}"
        if label in refs:
            raise ValueError("Duplicate FLORES+ reference label")
        refs[label] = row
    return texts, meta, refs


def parallel(ctx):
    from .. import flores_plus_stats as plus
    from .. import parallel_stats as study

    corpora = parallel_inputs.corpora(_folder(ctx.inputs, "parallel"))
    saved = read_counts(ctx.root / "reports/parallel/counts.json.gz")
    metrics, references, details, errors = {}, {}, {}, []

    def measure(label, texts, groups, refs):
        sides = {s: score_side(ctx.tok, texts[s]) for s in study.LANGS}
        fresh = {s: row.pop("counts") for s, row in sides.items()}
        for side, row in sides.items():
            errors.extend(_errors(f"{label} {side.upper()}", row["failures"]))

        def totals(row):
            ro, en = (sum(row[s]) for s in study.LANGS)
            return {
                f"{label} Romanian tokens": ro,
                f"{label} English tokens": en,
                f"{label} combined tokens": ro + en,
                f"{label} absolute RO/EN gap (%)": abs(100 * (ro / en - 1)),
            }

        metrics.update(totals(fresh))
        for model, row in refs.items():
            references.setdefault(model, {}).update(totals(row))
        scores, means = study.paired({"candidate": fresh, DEFAULT: refs[name(DEFAULT)]}, groups)
        details[label] = {
            "pairs": len(groups),
            "articles": len(set(groups)),
            "draws": study.DRAWS,
            "seed": study.SEED,
            "audit": sides,
            **scores["candidate"],
            "vs_default": study.comparison(means["candidate"], means[DEFAULT]),
        }
        return fresh

    for key, label in (("flores", "FLORES-200"), ("wmt", "WMT16")):
        pairs = corpora[key]
        meta = identify(pairs)
        if meta != saved["inputs"][key]:
            raise ValueError(f"{label} input or article alignment differs from the archive")
        refs = {
            name(model): {s: row[key][s]["counts"] for s in study.LANGS}
            for model, row in saved["models"].items()
        }
        measure(label, {"ro": pairs.ro, "en": pairs.en}, meta["groups"], refs)

    texts, meta, refs = _flores_plus(ctx, corpora["flores"])
    fresh = measure("FLORES+", texts, meta["article"], refs)
    matrix = np.column_stack(
        [meta[s][field] for field in ("words", "chars") for s in study.LANGS]
        + [fresh[s] for s in study.LANGS]
    )
    rates = plus.rates(study.draws(matrix, meta["article"]))
    ordered = [refs[name(DEFAULT)], *(r for key, r in refs.items() if key != name(DEFAULT))]
    joined = np.column_stack([matrix, *(row[side] for row in ordered for side in study.LANGS)])
    article_rates = plus.rates(plus.article_sums(joined, meta["article"]))
    details["FLORES+"].update(
        tests=_matched_tests(article_rates, "FLORES+ article"),
        pair_ro_en=study.estimate(plus.pair_ratios(matrix)[:, 0]),
        pair_draws=plus.PAIR_DRAWS,
        pair_seed=plus.PAIR_SEED,
        rates={k: study.estimate(v[:, 0]) for k, v in rates.items()},
    )
    return _result(
        metrics,
        references,
        details,
        [
            "FLORES+ uses the same verified devtest pairs as FLORES-200, with G2 Romanian normalization.",
            "Gap ranks use distance from equal totals. Signed gaps and paired 95% article intervals are in the details.",
        ],
        errors,
    )

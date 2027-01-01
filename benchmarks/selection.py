"""Compare fixed-size refits and extensions using the same checkpoint runner."""
import argparse
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from rai_superbpe import MODELS, REGIONAL, UNICODE, SuperBPE, display_name, normalize, raw_batch
from rai_superbpe.names import RELEASE
from rai_superbpe.prefill import plan_prefill
from training import robust_pilot as pilot
from training import selection as fit

from .common import ROOT, domains, read, sha
from .compare_common import get_tokenizer, name
from .compare_context import cache, synthetic
from .robustness import prompt_pairs
from .runner import engine, store
from .sensitivity_merges import learned, occurrences, spans

REPORT = ROOT / "reports/selection"
DEFAULT_RUN = "superBPE-unicode"
EXTERNAL = (RELEASE, "neurograf-80k")
ARMS = (DEFAULT_RUN, *fit.RECIPES, "regional", "wide", "append", "combined", "hybrid-plus")
SUITES = ("compression", "linguistic", "fallback", "sensitivity", "context")
FIELDS = {
    "compression": {"public": "Public tokens"},
    "linguistic": {"clitic": "G2 clitic tokens/form", "inflection": "G2 inflection tokens/form",
                   "rai108": "RAI108 mean absolute change"},
    "fallback": {"fallback": "G2 byte fallback (%)", "stripped": "G2 stripped overhead (%)",
                 "partial": "G2 partial tokens", "g2_tokens": "G2 tokens"},
    "sensitivity": {"absolute": "Rewrites · mean absolute change (tokens)",
                    "both": "Rewrites · total tokens", "noise": "Perturbations · increase across doses (%)",
                    "emoji": "Artificial emoji at 10% · fallback (%)"},
    "context": {"prefill": "Prefill IDs per append", "rollback": "Public append rollback (%)"},
}


def families():
    """Distinct lower-case surface forms per UD lemma and part of speech."""
    raw = gzip.decompress(pilot.TEST.read_bytes())
    if pilot.digest(raw) != pilot.TEST_SHA:
        raise ValueError("Unexpected Romanian-RRT test split")
    groups = defaultdict(set)
    for line in raw.decode().splitlines():
        cols = line.split("\t")
        if cols[0].isdigit() and cols[3] in ("NOUN", "VERB", "ADJ") and cols[2] != "_":
            form, lemma = (normalize(c.casefold()) for c in cols[1:3])
            if form.isalpha():
                groups[lemma, cols[3]].add(form)
    return [sorted(words) for _, words in sorted(groups.items()) if len(words) >= 2]


def word_scores(tok, groups):
    words = [word for group in groups for word in group]
    rows = []
    for prefix in ("", " "):
        texts = [prefix + word for word in words]
        ids = raw_batch(tok, texts)
        if any(tok.decode(row, skip_special_tokens=False) != s for s, row in zip(texts, ids, strict=True)):
            raise ValueError("Lossy RRT form")
        rows.append(list(map(len, ids)))
    cuts = np.cumsum([len(g) for g in groups])[:-1]
    return [[int(sum(v)) for v in np.split(np.asarray(side), cuts)] for side in rows]


def survival(tok, clean, pairs):
    """Only fitted IDs count. Additional Unicode and regional IDs cannot score as survivors."""
    limit = fit.CUTOFF + fit.BUDGET - tok.manifest.get("selection", {}).get("extra_repairs", 0)

    def roots(texts):
        return [{(idx, *offset) for idx, offset in zip(enc.ids, enc.offsets, strict=True)
                 if tok.cutoff <= idx < limit} for enc in tok.encode_batch(texts, literal=True)]

    both = pilot.views(clean, evaluate=True)[pilot.BOTH]
    standard, edited = roots(clean), roots(both)
    same = sum(len(a & b) for a, b in zip(standard, edited, strict=True))
    counts = dict(merge_roots=sum(map(len, standard)), same_roots=same, rules=0, kept=0)
    sides = [raw_batch(tok, [getattr(p, side) for p in pairs]) for side in ("standard", "variant")]
    for pair, before, after in zip(pairs, *sides, strict=True):
        old = learned(tok, spans(tok, before, pair.standard), limit)
        new = learned(tok, spans(tok, after, pair.variant), limit)
        row = occurrences(pair, old, new)
        counts["rules"] += row["standard"]
        counts["kept"] += row["survived"]
    return counts


def deferred(tok, groups):
    """Delay only prefill. Validate the entire sequence after the final append."""
    results = {}
    for key, pairs in groups.items():
        starts, ends = zip(*pairs, strict=True)
        a, b = raw_batch(tok, list(starts)), raw_batch(tok, list(ends))
        cases = [cache(x, y) for x, y in zip(a, b, strict=True)]
        results[key] = {}
        sealed = [0] * len(pairs)
        if isinstance(tok, SuperBPE):
            from rai_superbpe.stream import TokenStream
            states = [tok.stream() for _ in pairs]
            changes = TokenStream.append_batch(states, starts)
            sealed = [s.committed for s in states]
            if any(state.ids != seq for state, seq in zip(states, a, strict=True)):
                raise ValueError(f"Incorrect streaming prefix for {key}")
        for delay in (0, 1, 2):
            held = [max(s, n - delay) for s, (n, _, _) in zip(sealed, cases, strict=True)]
            if isinstance(tok, SuperBPE):
                actual = [len(plan_prefill(s, c, 0, defer=delay)[1]) for s, c in zip(states, changes, strict=True)]
                if actual != held:
                    raise ValueError("Unexpected prefill length")
            removed = [max(0, h - k) for h, (_, _, k) in zip(held, cases, strict=True)]
            remaining = [m - min(h, k) for h, (_, m, k) in zip(held, cases, strict=True)]
            results[key][str(delay)] = dict(
                rollbacks=sum(x > 0 for x in removed), discarded=sum(removed),
                prefill=sum(remaining), total=sum(m for _, m, _ in cases) + sum(removed),
            )
    return results


def validate_prefill(tok, groups):
    """Replay the policy through actual streams. A sealed suffix needs no deferral."""
    from rai_superbpe.stream import TokenStream

    for key, pairs in groups.items():
        states = [tok.stream() for _ in pairs]
        starts, ends = zip(*pairs, strict=True)
        deltas = TokenStream.append_batch(states, starts)
        old = [plan_prefill(state, change, 0)[1] for state, change in zip(states, deltas, strict=True)]
        changes = TokenStream.append_batch(states, [b[len(a):] for a, b in pairs])
        full = raw_batch(tok, list(ends))
        for state, prior, change, ids in zip(states, old, changes, full, strict=True):
            crop, suffix = plan_prefill(state, change, len(prior), final=True)
            if prior[:crop] + suffix != ids:
                raise ValueError(f"Incorrect final prefill for {key}")


def probes(tokenizers):
    groups = families()
    clean = [t for rows in pilot.held_out_genres().values() for t in rows]
    _, pairs = synthetic()
    appends = prompt_pairs(domains())
    result = dict(family_sizes=list(map(len, groups)), sentences=len(clean), rewrites=len(pairs),
                  appends={k: len(v) for k, v in appends.items()}, models={})
    for key, tok in tokenizers:
        print("Additional probes", key, flush=True)
        row = dict(forms=word_scores(tok, groups), vocab=tok.get_vocab_size())
        if isinstance(tok, SuperBPE):
            row.update(survival(tok, clean, pairs))
            row["rules_sha256"] = tok.manifest["rules_sha256"]
            row["changed_rules"] = tok.manifest.get("selection", {}).get("replacements", 0)
        if key in (DEFAULT_RUN, "append"):
            validate_prefill(tok, appends)
        row["cache"] = deferred(tok, appends)
        result["models"][key] = row
    return result


def collect(work, inputs, full=False, device="cuda"):
    home = work / "bench"
    snapshots = {}
    for key in ARMS:
        if key != DEFAULT_RUN:
            folder = (work / "refit" / key).resolve()
            if not folder.exists():
                fit.build(key, folder)
            if key not in store.names(home):
                store.register(home, key, folder)
            meta = read(folder / "manifest.json")
            recipe = {"combined": "balanced", "hybrid-plus": "hybrid"}.get(key, key if key in fit.RECIPES else None)
            if meta.get("selection", {}).get("recipe") != recipe:
                raise ValueError(f"Wrong merge selection for {key}")
            if key == "balanced" and sha(folder / "manifest.json") != read(
                    ROOT / "reports/scratch/summary.json")["models"]["balanced"]["tokenizer_sha256"]:
                raise ValueError("Balanced tokenizer differs from the scratch comparison")
            if store.resolve(home, key) != folder:
                raise ValueError(f"{key} points to a different experiment")
        with store.lock(store.folder(home, key)):
            requested = engine.PRESETS["full"] if full else SUITES
            if not engine.run(home, key, inputs, requested, device=device):
                raise ValueError(f"Failed selection panel for {key}")
            _, results, _ = engine.inspect(home, key, inputs)
            snapshots[key] = {s: results[s]["result"] for s in requested}

    def models():
        for key in EXTERNAL:
            yield key, get_tokenizer(key, inputs["external"])
        for key in ARMS:
            yield key, store.tokenizer(key, store.resolve(home, key))

    data = probes(models())
    original = display_name(UNICODE)
    control = snapshots[DEFAULT_RUN]
    archived = read(ROOT / "reports/linguistic/g2.json")["models"]
    for key, row in data["models"].items():
        local = key in ARMS
        for suite, fields in FIELDS.items():
            if local:
                metrics = snapshots[key][suite]["metrics"]
            else:
                label = key if key != RELEASE and suite == "fallback" else name(key)
                metrics = control[suite]["references"][label]
            for field, column in fields.items():
                row[field] = metrics[column]
                if key == DEFAULT_RUN and row[field] != control[suite]["references"][original][column]:
                    raise ValueError(f"Published default differs for {column}")
        if local:
            row["paired"] = snapshots[key]["compression"]["details"]["paired"][original]
            row["against_leader"] = snapshots[key]["compression"]["details"]["paired"][display_name("quota-both-A")]
            probe = snapshots[key]["linguistic"]["details"]["g2"]
            if full:
                row["extended"] = extended(snapshots[key])
        else:
            probe = archived[key]
        row["alone"] = probe["isolated"]["inflection_tok_per_form"]
    return data


def extended(results):
    """Keep the seven additional suites tied to the same checkpoint and inputs."""
    lang = results["multilingual"]["details"]["subsets"]
    parallel = results["parallel"]["metrics"]
    quality = results["quality"]["details"]
    gpu = results["gpu"]["details"]
    if len(lang) != 204 or [r["seed"] for r in quality["runs"]] != [42, 73]:
        raise ValueError("Incomplete multilingual or proxy run")
    return {
        "translations": {k: parallel[k + " Romanian tokens"] for k in ("FLORES-200", "FLORES+", "WMT16")},
        "regional": {k: lang[k]["tokens"] for k in ("deu_Latn", "hun_Latn", "ukr_Cyrl", "srp_Cyrl", "bul_Cyrl")},
        "languages": results["multilingual"]["metrics"]["FLORES-200 pooled tokens"],
        "domains": results["domains"]["metrics"],
        "runtime": results["runtime"]["metrics"],
        "integration": results["integration"]["metrics"],
        "proxy": [{k: run[k] for k in ("parameters", "bpb", "plain", "seed", "domains")} for run in quality["runs"]],
        "proxy_inputs": store.digest(quality["inputs"]),
        "proxy_vs_rai": quality["paired_delta"],
        "proxy_metrics": results["quality"]["metrics"],
        "cuda": {k: gpu[k] for k in ("padded_vocab", "vocab", "trials", "tokens_per_word", "cuda_sha256")},
        "gpu": results["gpu"]["metrics"],
    }


def aggregate(data):
    """Match the same lemma groups across tokenizers for bootstrap intervals."""
    sizes = np.asarray(data["family_sizes"])
    draws = np.random.default_rng(42).integers(len(sizes), size=(2000, len(sizes)))
    ref = np.asarray(data["models"][DEFAULT_RUN]["forms"][0])
    rows = {}
    for key, item in data["models"].items():
        raw, space = np.asarray(item["forms"])
        values = (raw - ref)[draws].sum(1) / sizes[draws].sum(1)
        cache_rows = item["cache"]
        word = cache_rows["word"]["0"]
        row = dict(bare=raw.sum() / sizes.sum(), spaced=space.sum() / sizes.sum(),
                   ci=np.percentile(values, [2.5, 97.5]).tolist(),
                   word_rollback=100 * word["rollbacks"] / data["appends"]["word"])
        if key in ARMS:
            row["survival"] = 100 * item["same_roots"] / item["merge_roots"]
            row["rewrites"] = 100 * item["kept"] / item["rules"]
        rows[key] = row
    return rows


def validate(data):
    if (set(data["models"]) != set((*ARMS, *EXTERNAL)) or data["rewrites"] != 450
            or data["sentences"] != 414 or data["family_sizes"] != list(map(len, families()))
            or list(sorted(data["appends"].values())) != [500] * 5):
        raise ValueError("Unexpected selection roster or sample")
    base = data["models"][DEFAULT_RUN]
    for key, row in data["models"].items():
        if (np.shape(row["forms"]) != (2, len(data["family_sizes"]))
                or np.any(np.asarray(row["forms"]) < data["family_sizes"])):
            raise ValueError("Missing family counts")
        if not (0 <= row["partial"] <= row["g2_tokens"] and 0 <= row["fallback"] <= 100):
            raise ValueError("Invalid fallback counts")
        totals = [c["0"] for c in row["cache"].values()]
        if (abs(sum(r["prefill"] for r in totals) / 2500 - row["prefill"]) > 1e-8
                or abs(sum(r["rollbacks"] for r in totals) / 25 - row["rollback"]) > 1e-8):
            raise ValueError("Mismatch with context suite")
        if key in ARMS:
            expected = 96512 if key in (*fit.RECIPES, DEFAULT_RUN) else 97024 if key == "regional" else 98304
            paired = row["paired"]
            if (row["vocab"] != expected or not 0 <= row["same_roots"] <= row["merge_roots"]
                    or not 0 <= row["kept"] <= row["rules"]
                    or sum(paired[k] for k in ("shorter", "same", "longer")) != 3126
                    or abs(paired["savings_pct"] - 100 * (1 - row["public"] / base["public"])) > 1e-8):
                raise ValueError("Invalid paired result")
            if key in ("wide", "regional", "append") and paired["longer"]:
                raise ValueError("Append-only control lengthened a public input")
    if base["public"] != 2240189 or base["rules_sha256"] != read(fit.PROFILE / "manifest.json")["rules_sha256"]:
        raise ValueError("Unexpected reference tokenizer")
    if data["models"]["append"]["rules_sha256"] != read(MODELS / REGIONAL / "manifest.json")["rules_sha256"]:
        raise ValueError("Regional rules differ from the released checkpoint")
    extended_keys = {k for k, r in data["models"].items() if "extended" in r}
    if extended_keys:
        if extended_keys != set(ARMS):
            raise ValueError("Incomplete full-suite comparison")
        ref = base["extended"]
        for key in ARMS:
            row = data["models"][key]
            result = row["extended"]
            gpu = result["cuda"]
            parity = result["integration"]
            if (gpu["vocab"] != row["vocab"] or gpu["padded_vocab"] != 98304 or gpu["trials"] != 9
                    or any(parity.get(f"Transformers {metric} parity (%)") != 100
                           for metric in ("ID", "alignment", "decode"))
                    or gpu["cuda_sha256"] != ref["cuda"]["cuda_sha256"]
                    or result["proxy_inputs"] != ref["proxy_inputs"]
                    or [r["seed"] for r in result["proxy"]] != [42, 73]):
                raise ValueError("Unmatched proxy or GPU protocol")


def render(data, output, check=False):
    from .selection_report import figures, markdown, speed

    validate(data)
    scores = aggregate(data)
    from statistics import median

    archive = read(ROOT / "reports/encoding-optimization-58.json")
    timing = archive["models"]
    original = read(ROOT / "reports/throughput-58.json")
    if (timing.keys() != original["models"].keys() or archive["documents"] != original["documents"]
            or archive["source_bytes"] != original["source_bytes"]):
        raise ValueError("CPU inputs differ from the original roster")
    for key, row in timing.items():
        if any(row[k] != original["models"][key][k] for k in ("tokens", "roundtrip_failures")):
            raise ValueError(f"Unmatched CPU count for {key}")
        for task in ("encode", "decode"):
            times = row["nanoseconds"][task]
            if len(times) != 5 or archive["source_bytes"] * 1000 / median(times) != row[task + "_MBps"]:
                raise ValueError(f"Invalid CPU timing for {key}")
    scratch = read(ROOT / "reports/scratch/summary.json")["models"]
    files = figures(data, scores, timing, scratch)
    files["cpu.md"] = speed(timing)
    files["README.md"] = markdown(data, scores, ARMS, EXTERNAL)
    for filename, body in files.items():
        path = output / filename
        if check:
            if path.read_bytes() != body.encode():
                raise ValueError(f"Stale {filename}")
        else:
            store.save(path, body)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--render", action="store_true")
    action.add_argument("--work", type=Path, help="Local refit directories and checkpoint registry")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--external-dir", type=Path)
    parser.add_argument("--g2", type=Path)
    parser.add_argument("--full", action="store_true", help="Run all 12 suites using a shared CUDA timing archive")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    output = args.output or (args.work / "report" if args.work else REPORT)
    if args.work:
        inputs = store.configure(args.work / "bench", [])
        if args.full and "cuda" not in inputs:
            parser.error("--full needs an input cuda in WORK/bench/config.toml for matched projections")
        for key, path in (("g2", args.g2), ("external", args.external_dir)):
            if path:
                inputs[key] = path.resolve()
        data = collect(args.work.resolve(), inputs, args.full, args.device)
        validate(data)
        store.save(output / "counts.json", data)
    else:
        data = read(output / "counts.json")
    render(data, output, args.check)
    print(f"Verified {len(ARMS)} SuperBPE configurations and {len(EXTERNAL)} controls.")


if __name__ == "__main__":
    main()

"""Replay five local load() IDs on Raul Nastasie's pinned G2 corpus, without registry writes."""
import argparse
import csv
import hashlib
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rai_superbpe import DEFAULT, MODELS, load, raw_batch
from rai_superbpe.runtime import _byte_map

from .common import ROOT, sha, write
from .coverage_domains import B, COLORS, REGIONAL, RELEASE, REUSE, SIZES, UNICODE
from .coverage_domains import LABELS as DOMAIN_LABELS
from .figures import INK, MUTED, PINE, Chart

REVISION = "cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7"
MANIFEST = "cf655fd4830dabd4e4cd78247cc2417f6e5eb64cfd85058765be5bb12f6d7997"
REGISTRY = "4871dd6466e003404d6f004f538e808ccf1a050314f2169579ee9e4211e5bfb4"
SOURCE = "20b0f3ff435d0902c30eccface2d8a3c2a84c34f6ab147f23e48c9ff32fbe0cb"
REGISTERED = {B: "rai-superbpe-ro65-dh-b", RELEASE: "rai-bpe-96k"}
LABELS = DOMAIN_LABELS | {RELEASE: "RAI BPE 96k"}
VARIANTS = ("normalised", "original", "cedilla", "stripped")
METRICS = ("tokens", "partial", "splits", "ro_splits", "unknown", "inexact", "lossy")
REPORT = ROOT / "reports" / "coverage"


def corpus():
    from bakeoff import (
        adapters,
        bootstrap,
        metrics,
        normalize,
        registry,
        variants,
        words,
    )

    modules = (adapters, bootstrap, metrics, normalize, registry, variants, words)
    source = b"".join(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n") for m in modules)
    if (hashlib.sha256(source).hexdigest() != SOURCE or metrics.corpus_key() != MANIFEST
            or sha(registry.DEFAULT_PATH) != REGISTRY):
        raise ValueError(f"Use tokenizer-bakeoff at {REVISION} with LF manifest and registry")
    reg = registry.load_registry()
    if DEFAULT != REGIONAL or len(reg.select()) != 54:
        raise ValueError("Unexpected default or G2 registry")
    for key, name in REGISTERED.items():
        spec = reg.get(name)
        files = spec["options"]["sha256"] if key == B else {"tokenizer.json": spec["sha256"]}
        if any(sha(MODELS / key / file) != digest for file, digest in files.items()):
            raise ValueError(f"{key} differs from the pinned registry")
    docs = metrics.load_docs()  # verifies the UTF-8 SHA-256 of every source in manifest order
    texts = {v: [variants.make(d.text, v) for d in docs] for v in VARIANTS}
    if any("\ufffd" in text for text in texts["original"]):
        raise ValueError("Literal replacement character would bias G2 fallback")
    return [d.domain for d in docs], texts


def splits(text, pieces, romanian):
    """Count distinct cut code points, even when a single character spans four IDs."""
    data = b"".join(pieces)
    if data != text.encode("utf-8"):
        raise ValueError("ByteLevel pieces do not reconstruct the decoded document")
    offset, last, total, ro = 0, -1, 0, 0
    for piece in pieces:
        if piece[0] & 0xC0 == 0x80:
            i = offset
            while data[i] & 0xC0 == 0x80:
                i -= 1
            if i != last:
                last = i
                total += 1
                ro += data[i:i + 4].decode("utf-8", "ignore")[0] in romanian
        offset += len(piece)
    return total, ro


def measure(key, texts):
    """Run each spelling through the encoder, including its own normalizer."""
    from bakeoff.adapters import _unk_ids
    from bakeoff.metrics import _Flags
    from bakeoff.normalize import RO_DIACRITICS, normalize

    tok = load(key)
    if tok.get_vocab_size() != SIZES[key]:
        raise ValueError(f"Unexpected vocabulary size for {key}")
    decode = partial(tok.decode, skip_special_tokens=False)
    flags = _Flags(SimpleNamespace(decode=decode, unk_ids=_unk_ids(getattr(tok, "base", tok))))
    alphabet, pieces = _byte_map(), {}
    data = {}
    for variant, docs in texts.items():
        rows = []
        for start in range(0, len(docs), 32):
            batch = docs[start:start + 32]
            for text, ids in zip(batch, raw_batch(tok, batch), strict=True):
                back = decode(ids)
                n_partial, unknown = flags.count(ids)
                for idx in set(ids).difference(pieces):
                    if idx < 128:
                        raise ValueError("Content encoded as a control token")
                    piece = pieces[idx] = bytes(map(alphabet.__getitem__, tok.id_to_token(idx)))
                    try:
                        piece.decode("utf-8")
                        incomplete = False
                    except UnicodeDecodeError:
                        incomplete = True
                    if (flags(idx) == 1) != incomplete:
                        raise ValueError(f"G2 and strict UTF-8 disagree for {key} ID {idx}")
                cut, ro = splits(back, list(map(pieces.__getitem__, ids)), RO_DIACRITICS)
                inexact = back != text
                lossy = inexact and normalize(back) != normalize(text)
                rows.append((len(ids), n_partial, cut, ro, unknown, inexact, lossy))
        data[variant] = dict(zip(METRICS, np.asarray(rows, dtype=np.int64).T, strict=True))
        print(key, variant, {k: int(v.sum()) for k, v in data[variant].items()}, flush=True)
    return data


def document_comparison(a, b):
    """Compare counts before any averaging. Compare rates by exact cross products."""
    def tally(x, y):
        if x.shape != y.shape:
            raise ValueError("Document counts differ")
        return [int(np.count_nonzero(c)) for c in (x < y, x == y, x > y)]

    out = {k: tally(a[k], b[k]) for k in METRICS}
    out["fallback"] = tally(a["partial"] * b["tokens"], b["partial"] * a["tokens"])
    return out


def check_documents(data, key, reference):
    """Keep count regressions distinct from rate increases caused by shorter encodings."""
    comparisons = {}
    for variant in VARIANTS:
        metrics = document_comparison(data[key][variant], data[reference][variant])
        for name, (_, _, worse) in metrics.items():
            if worse and (key, name) != (REGIONAL, "fallback"):
                raise ValueError(f"{key} regressed on {name} in {worse} {variant} documents vs {reference}")
        comparisons[variant] = metrics
    return comparisons


def verify_control(data, official):
    """Check all common per-document measurements, without using them to score the run."""
    for v, counts in data.items():
        if counts["tokens"].tolist() != official["tokens"][v]:
            raise ValueError(f"{v} token counts differ from the registry replay")
        if np.flatnonzero(counts["inexact"]).tolist() != official["roundtrip_failures"][v]:
            raise ValueError(f"{v} round trips differ from the registry replay")
        if v in ("normalised", "original"):
            for k, field in (("partial", "partial_tokens"), ("unknown", "unk_tokens")):
                sparse = {str(i): int(counts[k][i]) for i in np.flatnonzero(counts[k])}
                if sparse != official[field][v]:
                    raise ValueError(f"{v} {field} differ from the registry replay")
    if np.flatnonzero(data["original"]["lossy"]).tolist() != official["roundtrip_loose_failures"]:
        raise ValueError("Loose round trips differ from the registry replay")


def aggregate(values, mask=slice(None)):
    return {**{k: int(v[mask].sum()) for k, v in values.items()},
            "affected": int(np.count_nonzero(values["partial"][mask]))}


def summarise(key, data, bs, domains, words):
    norm = data["normalised"]
    # Same little-endian pairs as the independent adapter replay in reports/g2-bakeoff.
    pairs = np.column_stack((norm["tokens"], norm["partial"])).astype("<u4")
    file = "tokenizer.json" if key == RELEASE else "manifest.json"
    result = {"registry_id": REGISTERED.get(key), "vocab": SIZES[key], "sha256": {file: sha(MODELS / key / file)},
              "document_counts_sha256": hashlib.sha256(pairs.tobytes()).hexdigest()}
    details = []
    for variant, counts in data.items():
        row = result[variant] = aggregate(counts)
        tokens = bs.sums(counts["tokens"])
        rates = {
            "fr": bs.ratio(tokens, words),
            "fallback_pct": bs.ratio(counts["partial"], tokens).map(lambda r: 100 * r),
            "overhead_pct": bs.paired(tokens, norm["tokens"]).map(lambda r: 100 * r),
        }
        for metric, rate in rates.items():
            row["macro_" + metric] = rate.macro.as_list(8)
            row["pooled_" + metric] = rate.micro.as_list(8)
        for domain in bs.domains:
            mask = domains == domain
            details.append({"model": key, "variant": variant, "domain": domain, "docs": int(mask.sum()),
                            "words": int(words[mask].sum()), **aggregate(counts, mask),
                            **{k: round(v.domains[domain].value, 8) for k, v in rates.items()}})
    return result, details


def paired(bs, a, b):
    """Use the same stratified document draws for both rates and both token counts."""
    def fallback(data):
        p, t = (bs.sums(data[k]) for k in ("partial", "tokens"))
        num = np.stack([np.r_[p.point[d], p.replicates[d]] for d in bs.domains])
        den = np.stack([np.r_[t.point[d], t.replicates[d]] for d in bs.domains])
        return np.mean(num / den, axis=0), num.sum(axis=0) / den.sum(axis=0)

    def interval(values):
        return [round(float(z), 8) for z in (values[0], *np.percentile(values[1:], [2.5, 97.5]))]

    savings = bs.ratio(a["tokens"], b["tokens"]).map(lambda r: 100 * (1 - r))
    out = {"macro_savings_pct": savings.macro.as_list(8), "pooled_savings_pct": savings.micro.as_list(8)}
    for name, x, y in zip(("macro", "pooled"), fallback(a), fallback(b), strict=True):
        out[name + "_fallback_delta_pp"] = interval(100 * (x - y))
        out[name + "_fallback_reduction_pct"] = interval(100 * (1 - x / y))
    return out


def evaluate(official=None):
    from bakeoff.bootstrap import Bootstrap
    from bakeoff.metrics import versions
    from bakeoff.run import load_gz
    from bakeoff.words import count_words, diacritic_count

    labels, texts = corpus()
    bs = Bootstrap(labels)
    words = np.array([count_words(t, "shared") for t in texts["normalised"]])
    results = {"bakeoff": REVISION, "manifest_sha256": MANIFEST, "registry_sha256": REGISTRY,
               "versions": versions(), "documents": bs.n, "words": int(words.sum()),
               "romanian_diacritics": sum(map(diacritic_count, texts["normalised"])),
               "replicates": bs.replicates, "seed": bs.seed,
               "intervals": ["estimate", "low_95", "high_95"], "models": {}, "paired": [],
               "document_order": ["fewer", "equal", "more"], "documents_vs_B": {}}
    data, domains = {}, []
    for key in SIZES:
        data[key] = measure(key, texts)
        if official and key in REGISTERED:
            replay = load_gz(official / REGISTERED[key] / "counts.json.gz")
            if replay["corpus"] != MANIFEST or replay["tokenizer"] != REGISTERED[key]:
                raise ValueError(f"Incorrect reference counts for {key}")
            verify_control(data[key], replay)
        results["models"][key], rows = summarise(key, data[key], bs, np.asarray(labels), words)
        domains.extend(rows)
        if key not in REGISTERED:
            results["documents_vs_B"][key] = check_documents(data, key, B)
    results["documents_vs_unicode"] = {REGIONAL: check_documents(data, REGIONAL, UNICODE)}
    for key, ref in ((REUSE, B), (UNICODE, B), (UNICODE, REUSE), (B, RELEASE), (REUSE, RELEASE), (UNICODE, RELEASE),
                     (REGIONAL, UNICODE), (REGIONAL, REUSE), (REGIONAL, B), (REGIONAL, RELEASE)):
        results["paired"].append({"model": key, "reference": ref,
                                  **paired(bs, data[key]["normalised"], data[ref]["normalised"])})
    return results, domains


def save_data(output, results, domains):
    output.mkdir(parents=True, exist_ok=True)
    write(output / "g2.json", results)
    with (output / "g2-domains.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(domains[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(domains)


def figure(results, domains):
    """Intervals and domain rates on normalised text. Counts pool all five domains."""
    models = results["models"]
    domain_names = {"wiki": "Wikipedia", "books": "Books", "legal": "Legal", "news": "News", "forums": "Forums"}
    rates = {(r["model"], r["domain"]): float(r["fallback_pct"]) for r in domains if r["variant"] == "normalised"}
    title = "Byte fallback with SuperBPE B on Romanian text"
    desc = "Share of partial tokens on normalised text, averaged across five domains. " + ", ".join(
        f"{label} {models[key]['normalised']['macro_fallback_pct'][0]:.4f}%" for key, label in LABELS.items())
    chart = Chart(797, title, desc)
    chart.label(32, 38, "RAI   /   G2   •   CORPUS v0", 16, PINE, 700)
    chart.label(1008, 38, f"Local replay    /    {results['documents']:,} documents    /    Normalised text",
                16, MUTED, 500, "end")
    chart.label(32, 85, title, 34, INK, 700)
    chart.label(32, 119, "Dots show the mean share of partial tokens across five domains. Lines show 95% bootstrap intervals.",
                18, MUTED)
    chart.box(18, 142, 1004, 293, "#ffffff", 12)
    chart.label(34, 174, "Tokenizer", 16, MUTED, 600)
    for x, label in [(410, "Vocabulary"), (850, "Mean"), (1004, "Partial tokens")]:
        chart.label(x, 174, label, 16, MUTED, 600, "end")

    def pos(pct):
        return round(456 + 756 * pct, 2)

    for tick in (0, 0.1, 0.2, 0.3):
        chart.box(pos(tick), 188, 1, 227, "#dce5eb", 0)
        chart.label(pos(tick), 174, f"{tick:.1f}%", 16, MUTED, 500, "middle")
    for i, (key, color) in enumerate(COLORS.items()):
        row = models[key]["normalised"]
        mean, low, high = row["macro_fallback_pct"]
        y = 207 + i * 47
        label = LABELS[key] + ("*" if key not in REGISTERED else "")
        chart.label(34, y + 6, label, 17, color, 650)
        chart.label(410, y + 6, f"{models[key]['vocab']:,}", 18, INK, 500, "end")
        chart.box(pos(low), y - 2, pos(high) - pos(low), 4, color, 2)
        chart.items.append(f'<circle cx="{pos(mean)}" cy="{y}" r="8" fill="{color}" stroke="white" stroke-width="2"/>')
        chart.label(850, y + 6, f"{mean:.4f}%", 19, color, 700, "end")
        chart.label(1004, y + 6, f"{row['partial']:,}", 18, INK, 500, "end")

    chart.label(32, 479, "Fallback by domain", 23, INK, 700)
    chart.label(1008, 479, "Partial tokens as a share of each domain’s token count", 16, MUTED, 500, "end")
    for i, label in enumerate(domain_names.values()):
        chart.label(432 + i * 143, 519, label, 17, MUTED, 600, "end")
    for i, (key, color) in enumerate(COLORS.items()):
        y = 554 + 36 * i
        if i % 2 == 0:
            chart.box(18, y - 24, 1004, 35, "#e5edf2", 5)
        chart.label(34, y, LABELS[key], 17, color, 650)
        for j, domain in enumerate(domain_names):
            chart.label(432 + j * 143, y, f"{rates[key, domain]:.4f}%", 18, INK, 500, "end")
    chart.label(32, 744, "* Local additions to the 54 ready G2 entries. SuperBPE B Unicode + regional is the v1.4.0 default.",
                16, INK, 600)
    chart.label(32, 773, "G2 counts a token as partial if decoding it alone produces U+FFFD. Unknown IDs are counted separately.",
                16, MUTED)
    return chart.svg() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--official", type=Path, help="Optional G2 results directory for per-document checks")
    args = parser.parse_args()
    results, domains = evaluate(args.official)
    save_data(args.output, results, domains)
    (args.output / "g2.svg").write_text(figure(results, domains), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

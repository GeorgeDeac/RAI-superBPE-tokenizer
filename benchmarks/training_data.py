"""Measured document, character and byte counts for the three tokenizer samples."""
from __future__ import annotations

import math

from rai_superbpe import B96, MODELS, REGIONAL
from rai_superbpe.names import MIXES
from .common import EXPERIMENT, ROOT, read
from .figures import BLUE, Chart, INK, MUTED, PINE

CONTEXT = ROOT / "reports" / "context"
DATASETS = {
    "fineweb2": ("FineWeb-2", "Romanian", PINE),
    "hplt2": ("HPLT 2.0", "Romanian", "#198288"),
    "en_edu": ("FineWeb-Edu", "English", BLUE),
    "code": ("CodeParrot-clean", "Python", "#b35914"),
    "maths": ("FineMath", "Maths", "#794a9e"),
}
FIELDS = ("documents", "characters", "utf8_bytes")


def section(recipe):
    return "mix-" + MIXES[recipe].split("%")[0]


def totals(rows):
    return {f: sum(row[f] for row in rows.values()) for f in FIELDS}


def grouped(rows, field):
    return dict(ro_web=rows["fineweb2"][field] + rows["hplt2"][field],
                **{s: rows[s][field] for s in ("en_edu", "code", "maths")})


def validate(data):
    """Check aggregates against the original sampling and language-model records."""
    mixes = data["mixes"]
    if mixes.keys() != MIXES.keys():
        raise ValueError("Missing or unexpected tokenizer mix")
    inputs = read(ROOT / "data/training.json")
    if inputs["sources"].keys() != DATASETS.keys():
        raise ValueError("Missing or unexpected dataset in input record")
    for mix in mixes.values():
        if mix["sources"].keys() != DATASETS.keys():
            raise ValueError("Dataset roster changed")
        for row in mix["sources"].values():
            if not 0 <= row["documents"] <= row["characters"] <= row["utf8_bytes"]:
                raise ValueError("Invalid source counts")
    default = read(CONTEXT / "quota.json")
    ordered = read(CONTEXT / "ro70.json")
    if ordered["parts"] != inputs["parts_sha256"]:
        raise ValueError("Partition digest mismatch")
    if any(inputs["holdout_sha256"][k] != digest for k, digest in default["additional_holdouts"].items()):
        raise ValueError("Supplemental holdout digest mismatch")
    rows = mixes["quota"]["sources"]
    if grouped(rows, "characters") != default["actual"] or grouped(rows, "documents") != default["documents"]:
        raise ValueError("65% sample disagrees with training record")
    if (mixes["ro70"]["framed_sha256"] != ordered["sha256"]
            or totals(mixes["ro70"]["sources"])["documents"] != ordered["documents"]):
        raise ValueError("70% sample disagrees with training record")
    for control in read(CONTEXT / "mixtures.json"):
        rows = mixes[control["name"].rsplit("-", 1)[1]]["sources"]
        if (totals(rows)["characters"] != control["total"]
                or any(control[s] != n for s, n in grouped(rows, "characters").items())):
            raise ValueError(f"Allocation differs for {control['name']}")
    train = read(EXPERIMENT / "proxy.json")["inputs"]["train"]
    proxy = data["proxy"]
    if (sum(x["windows"] for x in proxy["sources"].values()) != train["n"]
            or sum(x["utf8_bytes"] for x in proxy["sources"].values()) != train["nbytes"]
            or proxy["train_sha256"] != train["sha256"]
            or not 0 < proxy["distinct_parents"] <= train["n"]
            or any(not 0 <= m["shared_proxy_parents"] <= proxy["distinct_parents"] for m in mixes.values())):
        raise ValueError("Proxy source counts disagree with sampled windows")


def table_rows(rows):
    total = totals(rows)
    for source, (name, domain, _) in DATASETS.items():
        row = rows[source]
        yield [f"{name} · {domain}", *(f"{row[k]:,}" for k in FIELDS),
               f'{row["characters"] / total["characters"]:.4%}']
    yield ["**Total**", *(f'**{total[k]:,}**' for k in FIELDS), "**100%**"]


def vocabulary_rows():
    """Keep the base fit and the later additions distinct from runtime stages."""
    base = read(MODELS / B96 / "manifest.json")
    default = read(MODELS / REGIONAL / "manifest.json")
    upgrade, regional = default["unicode_upgrade"], default["regional"]
    prefix = upgrade["source_coverage"]["training_records"]
    sample = read(ROOT / "reports/regional/vocab.json")["training"][regional["arm"]]
    articles = sum(row["articles"] for row in sample.values())
    components = [
        ("Stage 1 · BPE", base["cutoff"], f'Base sample of {base["documents"]:,} documents'),
        ("Stage 2 · SuperBPE", base["rules"], f'Pairs found in at least {base["min_documents"]} of those documents'),
        ("Unicode coverage", len(upgrade["source_coverage"]["pairs"]),
         f'Character inventory and counts from the first {prefix:,} documents'),
        ("Extended Unicode coverage", upgrade["extra"], "Curated characters and counts from the same subset"),
        ("Regional vocabulary", regional["extra"], f'Excerpts from {articles:,} articles across {len(sample)} Wikipedia editions'),
    ]
    total = 0
    for name, count, source in components:
        total += count
        yield [name, source, f"{count:,}", f"{total:,}"]
    if total != default["vocab"]:
        raise ValueError("Vocabulary components disagree with the default tokenizer")


def chart(mixes):
    rows = mixes["quota"]["sources"]
    total = totals(rows)
    caption = " · ".join(f'{name} {rows[s]["characters"] / total["characters"]:.2%}'
                         for s, (name, _, _) in DATASETS.items())
    figure = Chart(640, "Base tokenizer training data by source",
                   f"65% Romanian base mix. {caption}. The regional fit uses a separate Wikipedia sample.")
    label = figure.label
    label(32, 44, "What trained the shared 96k SuperBPE B vocabulary?", 27, INK, 700)
    label(32, 76, f'{total["characters"]:,} Unicode characters   /   {total["documents"]:,} whole documents',
          18, MUTED)
    label(367, 122, "Dataset", 16, MUTED, 600)
    for x, header in [(782, "Characters"), (904, "Documents"), (1008, "Share")]:
        label(x, 122, header, 16, MUTED, 600, "end")
    label(174, 230, MIXES["quota"].split()[0], 38, PINE, 700, "middle")
    label(174, 257, "Romanian", 19, INK, 600, "middle")
    label(174, 281, "by character", 16, MUTED, 400, "middle")
    angle = -math.pi / 2
    for i, (source, (name, domain, color)) in enumerate(DATASETS.items()):
        row = rows[source]
        share = row["characters"] / total["characters"]
        end = angle + math.tau * share
        x1, y1 = 174 + 115*math.cos(angle), 241 + 115*math.sin(angle)
        x2, y2 = 174 + 115*math.cos(end), 241 + 115*math.sin(end)
        figure.items.append(
            f'<path d="M{x1:.3f} {y1:.3f} A115 115 0 {int(share > 0.5)} 1 {x2:.3f} {y2:.3f}" '
            f'fill="none" stroke="{color}" stroke-width="46"><title>{name} · {share:.4%}</title></path>')
        angle = end
        y = 166 + 47*i
        figure.box(337, y-15, 17, 17, color)
        label(367, y, name, 18, INK, 600)
        label(541, y, domain, 16, MUTED)
        label(782, y, f'{row["characters"]:,}', 18, INK, 400, "end")
        label(904, y, f'{row["documents"]:,}', 18, INK, 400, "end")
        label(1008, y, f"{share:.2%}", 18, INK, 700, "end")
    figure.box(32, 402, 976, 1, "#ccd8de", 0)
    label(32, 441, "How the base mixes compare", 22, INK, 700)
    label(1008, 440, "Character shares exclude the regional Wikipedia sample", 16, MUTED, 400, "end")
    maths = {}
    for i, (key, name) in enumerate(MIXES.items()):
        y = 462 + i*46
        label(32, y+21, name, 17, INK, 600)
        rows = mixes[key]["sources"]
        count = totals(rows)["characters"]
        maths[key] = rows["maths"]["characters"] / count
        x = 213
        for source, (dataset, _, color) in DATASETS.items():
            share = rows[source]["characters"] / count
            if share:
                w = 795 * share
                figure.items.append(f"<g><title>{name} · {dataset} · {share:.4%}</title>")
                figure.box(round(x, 2), y, w, 31, color, 0)
                if w >= 60:
                    label(round(x + w/2, 2), y+21, f"{share:.1%}", 16, "#ffffff", 600, "middle")
                figure.items.append("</g>")
                x += w
    label(32, 619, f'FineMath supplied {maths["quota"]:.2%} of the 65% Romanian mix, {maths["ro70"]:.0%} '
          f'of the 70% mix and {maths["ro48"]:.2%} of the 47.5% mix.', 17, MUTED)
    return figure.svg()

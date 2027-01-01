"""Build nested, append-only Unicode extensions for SuperBPE B Unicode."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import unicodedata
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path

from rai_superbpe import UNICODE, MODELS, load, load_path, normalize
from rai_superbpe.runtime import _complete, _data_folder


BASE = 96_512
BUDGETS = (256, 512, 1024, 2048)
PADDED_BUDGETS = (1280, 1792)
SOURCE = MODELS / UNICODE
EMOJI_TEST_SHA = "24f0c534e86cf142e2496953e8f0e46a3e702392911eddcd29c6cced85139697"


def _block(first, last):
    return "".join(map(chr, range(first, last + 1)))


# Hand-selected scalars and Unicode blocks. The first Han entries follow
# document counts from the original 8,192 training records. See docs/unicode-upgrade.md.
EMOJI = (
    "\u200d\ufe0f🙂😉😀😂🤣😭😍❤👍🙏🥰😊🔥😁💕😘😅😆😎😢😋😜🙃🤔🤗😏😔😡🤩🥳😄😃😬😱😴🤭😇😌😞😐😒😕"
    "🙁😛🤷🤦🥺🙄🤯🤓😳😮🤝👋💪👏👌👇👈👉👆👀👎🙌✌🤞🤟💯🎉🎁🎂✨⭐🌟🚀💡✅❌⚠❗❓✔✍💬📌📍🔗💻📱📷"
    "💙💚💛🧡💜🖤🤍💔💖💗💞💘♥💋☺☀🌞🌙🌈❄☔⚡🌍🌎🌏🌊🌱🌳🌹🌸🌻🍀🐶🐱🐾🦋🐻🦄🐟🐦🍎🍕☕🍻🥂🏆"
    "⚽🎵🎶🎤🎧🎬🎮🏠🏡🚗✈🚂🚌🚲🛑🔴🟢🔵💰💵💎📚📖📅📢🔔⏰🕒⌚📞🔒🔑✉📧📦🛠⚙🤖👩👨🧑👧👦👶👪"
    + _block(0x1F3FB, 0x1F3FF) + _block(0x1F1E6, 0x1F1FF)
    + _block(0x1F600, 0x1F64F) + _block(0x1F900, 0x1F9FF) + _block(0x1F300, 0x1F5FF)
)
SCIENCE = (
    "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻₊₋±×÷−≈≠≤≥≡≃≅∞∑∫∏√∛∂∇∈∉∧∨¬∅∩∪⊂⊃⊆⊇∀∃∄⇒⇔⟹⟺↦⟶"
    "ℝℕℤℚℂℙℓℏ∝∴∵⊕⊗⋅∘∥⊥∠⌈⌉⌊⌋′″‴½¼¾⅓⅔‰℃℉ÅΩµ∆"
    "αβγδεζηθικλμνξοπρσςτυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩϕϵϑ"
    + _block(0x1D434, 0x1D467) + _block(0x2200, 0x22FF) + _block(0x1D400, 0x1D433)
)
SYMBOLS = (
    "→←↑↓↔↕↵↗↘↖↙➜➔➡✓✗✘★☆●○◦■□▪▫▸►▶◀▲▼◆◇♦♣♠•‣∙·‥…―–—‚„”«»‹›†‡§¶※©®™€£¥₽₹₿₴₺₩₫"
    "〈〉《》「」【】、。，：；！（）？＋＝－／％＃＄＠｜～＿…─│┌┐└┘├┤┬┴┼═║╔╗╚╝█░▒▓␣⌘⌥⌃⏎⌫"
    + _block(0x2500, 0x259F) + _block(0x2190, 0x21FF) + _block(0x20A0, 0x20BF)
)
REGIONAL = (
    "ȋȊǎǍǐǏǒǑǔǓșțȘȚăĂâÂîÎőűŐŰčćđšžČĆĐŠŽłŁńŃşŞğĞıİßẞəƏ"
    "іїєґІЇЄҐўЎёЁђјљњћџЂЈЉЊЋЏѓѕќЃЅЌѝЍъЪьыэЫЭ"
    "абвгдежзийклмнопрстуфхцчшщюяАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЮЯ"
    + _block(0x0180, 0x024F) + _block(0x1E00, 0x1EFF)
)
SCRIPTS = (
    "和法例面要已可上列应新选意我但只相也成得来化后因就文示月前度作考比计需这密开包等件函小程合如年种关发本生经里值单入别式户组且原字建析特设该都重"
    "ابتثجحخدذرزسشصضطظعغفقكلمنهويءأإؤئىةَُِّْ،؟پچژگکی"
    "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
    "कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसहािीुूेैोौं्।अआइईउऊएऐओऔ"
    "的是在有了不人中大一为个到说时能会国于用下也着道他她你它们好从都而新之分出地对作学可事行方家多日成开所无同天自去样现加数看主经动信息数据算法"
    + _block(0x3041, 0x3096) + _block(0x30A1, 0x30FE) + _block(0x0E01, 0x0E5B)
)


def _targets():
    # Each turn reserves a number of eligible forms. One form may need several ranks.
    seen = set()
    for name, chars, weight in (
        ("emoji", EMOJI, 4), ("science", SCIENCE, 2), ("symbols", SYMBOLS, 1),
        ("regional", REGIONAL, 1), ("scripts", SCRIPTS, 2),
    ):
        forms = []
        for ch in chars:
            if ch in seen or normalize(ch) != ch:
                continue
            seen.add(ch)
            if ch != "\u200d" and unicodedata.category(ch).startswith("C"):
                continue
            forms.extend((ch, " " + ch))
        yield name, forms, weight


def _eligible(tok, forms):
    for text, row in zip(forms, tok.raw_batch(forms), strict=True):
        if len(row) < 2 or any(i < 128 or i >= tok.cutoff or _complete(tok._pieces[i]) for i in row):
            continue
        if b"".join(tok._pieces[i] for i in row) != text.encode():
            raise ValueError("Non-literal scalar target")
        yield row


def extension_rules(tok):
    """Yield (left, right, family) in append order, sharing UTF-8 prefixes."""
    queues = [(name, iter(_eligible(tok, forms)), weight) for name, forms, weight in _targets()]
    pieces = tok._pieces.copy()
    ids = {piece: i for i, piece in pieces.items()}
    while queues:
        remaining = []
        for family, rows, weight in queues:
            batch = list(islice(rows, weight))
            if len(batch) == weight:
                remaining.append((family, rows, weight))
            for first, *rest in batch:
                left = first
                for right in rest:
                    data = pieces[left] + pieces[right]
                    if data in ids:
                        # Existing vocabulary pieces with a different segmentation
                        # cannot be re-issued under a second ID.
                        if ids[data] < BASE:
                            break
                    else:
                        ids[data] = len(pieces)
                        pieces[ids[data]] = data
                        yield left, right, family
                    left = ids[data]
        queues = remaining


def _json(obj):
    return (json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def _digest(data):
    return sha256(data).hexdigest()


def extend_checkpoint(source, destination, extra=1024):
    """Write a new, standalone folder. Allow refits with different learned rules."""
    if type(extra) is not int or extra not in BUDGETS + PADDED_BUDGETS:
        raise ValueError(f"Expected one of {sorted(BUDGETS + PADDED_BUDGETS)} extra IDs")
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    parent = json.loads((SOURCE / "manifest.json").read_bytes())
    tok = load_path(source, backend="portable")
    meta = tok.manifest.copy()
    coverage = meta.pop("coverage", {})
    if (tok.get_vocab_size() != BASE or meta["stage1_sha256"] != parent["stage1_sha256"]
            or coverage.get("mode") != "unicode" or coverage.get("pairs") != parent["coverage"]["pairs"]):
        raise ValueError("Expected a SuperBPE B Unicode checkpoint with the original 512 pairs")

    new = list(islice(extension_rules(tok), extra))
    if len(new) != extra:
        raise ValueError("Insufficient eligible scalar targets")
    # The coverage loader only supports two stage-one atoms. Materialize all
    # original pairs in rank order so later rules can also use partial prefixes.
    folder = _data_folder(source)
    data = (folder / "rules.tsv").read_bytes()
    if not data.endswith(b"\n"):
        data += b"\n"
    pairs = coverage["pairs"] + [(a, b) for a, b, _ in new]
    data += "".join(f"{a}\t{b}\t0\t0\t0\n" for a, b in pairs).encode()
    provenance = {
        "source_manifest_sha256": _digest((source / "manifest.json").read_bytes()),
        "source_rules_sha256": meta["rules_sha256"],
        "source_min_documents": meta["min_documents"],
        "source_coverage": coverage,
        "source_vocab": BASE,
        "extra": extra,
        "families": dict(Counter(family for _, _, family in new)),
        "zero_counts_from_id": BASE - len(coverage["pairs"]),
    }
    meta.update(vocab=BASE + extra, rules=len(tok.rules) + extra, rules_sha256=_digest(data),
                min_documents=0, unicode_upgrade=provenance)
    alignment = folder / "alignment.json"
    permutation = folder / "fit_to_aligned.json"
    if alignment.exists() or permutation.exists():
        # Validate the old permutation and extend it by identity over all appended IDs.
        aligned = load_path(source, aligned=True)
        perm = _json(aligned.perm + list(range(BASE, BASE + extra)))
        align = _json({"rules_sha256": meta["rules_sha256"], "permutation_sha256": _digest(perm),
                       "source_alignment_sha256": _digest(alignment.read_bytes())})
    destination.mkdir(parents=True)
    shutil.copyfile(folder / "stage1.json", destination / "stage1.json")
    (destination / "rules.tsv").write_bytes(data)
    if alignment.exists():
        (destination / "fit_to_aligned.json").write_bytes(perm)
        (destination / "alignment.json").write_bytes(align)
    (destination / "manifest.json").write_bytes(_json(meta))
    return destination


def _emoji_panels(path):
    """Post hoc diagnostic on all fully qualified UTS #51 emoji, version 16.0."""
    data = path.read_bytes()
    if _digest(data) != EMOJI_TEST_SHA:
        raise ValueError("Expected the pinned Unicode 16.0 emoji-test.txt")
    groups = {"single": [], "sequence": []}
    for line in data.decode().splitlines():
        points, _, status = line.split("#", 1)[0].partition(";")
        if status.strip() == "fully-qualified":
            text = "".join(chr(int(p, 16)) for p in points.split())
            groups["single" if len(text) == 1 else "sequence"].append(text)
    return {f"uts51-{group}-{context}": [prefix + s for s in texts]
            for group, texts in groups.items() for context, prefix in (("bare", ""), ("space", " "))}


def training_usage(output, sample):
    """Measure how often the new rows would be trained in the original prefix."""
    meta = json.loads((SOURCE / "manifest.json").read_bytes())["coverage"]
    tok = load_path(output / str(max(BUDGETS)))
    if tok.get_vocab_size() != BASE + max(BUDGETS):
        raise ValueError("Expected the largest extension")
    counts, digest = Counter(), sha256()
    with sample.open("rb") as stream:
        rows = islice(stream, meta["training_records"])
        while batch := list(islice(rows, 128)):
            digest.update(b"".join(batch))
            for ids in tok.raw_batch([json.loads(line)["text"] for line in batch]):
                counts.update(ids)
    if digest.hexdigest() != meta["prefix_sha256"]:
        raise ValueError("Expected the original training prefix in file order")
    # Undo the last ranks in reverse order. No earlier merge can consume a
    # later ID, so the resulting histogram is exact for each shorter prefix.
    results = {}
    stop = tok.get_vocab_size()
    for extra in sorted((0, *BUDGETS, *PADDED_BUDGETS), reverse=True):
        for i in reversed(range(BASE + extra, stop)):
            hits = counts.pop(i, 0)
            a, b = tok.rules[i - tok.cutoff]
            counts[a] += hits
            counts[b] += hits
        stop = BASE + extra
        new = [counts[i] for i in range(BASE, stop)]
        results[extra] = {"tokens": counts.total(), "new_tokens": sum(new),
                          "active_ids": sum(n > 0 for n in new), "ids_with_10_hits": sum(n >= 10 for n in new)}
    report = output / "report"
    report.mkdir(exist_ok=True)
    result = {"prefix_sha256": digest.hexdigest(), "records": meta["training_records"], "models": results}
    (report / "usage.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())


def _panels(flores, heldout):
    """Freeze the candidates before importing any evaluation inputs."""
    from benchmarks import coverage_domains as cov, public, sensitivity_noise as noise
    from benchmarks.common import ROOT, read

    data = cov.inputs(flores, heldout)
    with (ROOT / "reports/coverage/domains.csv").open(encoding="utf-8") as f:
        expected = {r["domain"]: r["document_counts_sha256"] for r in csv.DictReader(f)
                    if r["model"] == UNICODE}
    if data.keys() != expected.keys():
        raise ValueError("Coverage panel roster changed")
    docs, _ = noise.sample()
    locked = read(noise.REPORT / "noise.json")["conditions"]
    for (meta, batch), orig in zip(noise.conditions(docs), locked, strict=True):
        if meta != {k: v for k, v in orig.items() if k != "models"}:
            raise ValueError("Noise inputs changed")
        key = f"noise-{meta['family']}-{meta['dose_pct']}"
        data[key] = batch
        expected[key] = orig["models"][UNICODE]["document_counts_sha256"]
    public_docs, _ = public.corpus()
    reference = read(ROOT / "reports/public.json")["models"][UNICODE]["domains"]
    data.update(public_docs)
    return data, expected, reference


def evaluate(output, flores, heldout, emoji_test=None):
    """Replay the coverage, public and perturbation studies against the stock baseline."""
    from benchmarks import coverage_domains as cov

    data, expected, reference = _panels(flores, heldout)
    budgets = BUDGETS
    if emoji_test:
        # Keep post hoc padded-head and broader emoji checks in separate files.
        budgets = sorted(BUDGETS + PADDED_BUDGETS)
        subset = {*cov.HELDOUT, "noise-clean-0", "noise-emoji-10", "noise-emoji-100"}
        data = {k: v for k, v in data.items() if k in subset}
        data.update(_emoji_panels(emoji_test))
    base = load(UNICODE)
    records, models, baseline = [], {}, {}
    for extra in (0, *budgets):
        directory = output / str(extra) if extra else SOURCE
        tok = load_path(directory) if extra else base
        if (tok.get_vocab_size() != BASE + extra or tok._surface[:BASE] != base._surface
                or tok.rules[:len(base.rules)] != base.rules):
            raise ValueError("Changed original IDs or merge ranks")
        tables = cov.piece_tables(tok)
        models[extra] = {
            "vocab": BASE + extra,
            "manifest_sha256": _digest((directory / "manifest.json").read_bytes()),
            "rules_sha256": tok.manifest["rules_sha256"],
            "prefix_ids": sum(tables[1][BASE:]),
            "families": tok.manifest.get("unicode_upgrade", {}).get("families", {}),
        }
        for domain, docs in data.items():
            row, pairs = cov.score(tok, tables, docs, domain)
            if not extra:
                if domain in expected and row["document_counts_sha256"] != expected[domain]:
                    raise ValueError(f"Different baseline counts on {domain}")
                if domain in reference and pairs[:, 0].tolist() != reference[domain]["counts"]:
                    raise ValueError(f"Different baseline counts on {domain}")
                baseline[domain] = pairs
            delta = cov.compare(UNICODE, domain, pairs, baseline[domain])
            records.append(dict(extra=extra, domain=domain, **row, **delta))
            if domain in ("web", "code", "maths", "emoji", "noise-emoji-10", "noise-emoji-100"):
                print(extra, domain, row["tokens"], row["fallback_pct"], flush=True)
        del tok
    report = output / "report"
    report.mkdir(exist_ok=True)
    prefix = "diagnostic-" if emoji_test else ""
    with (report / (prefix + "counts.csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (report / (prefix + "models.json")).write_bytes((json.dumps(models, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/upgrade/unicode"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--evaluate", action="store_true", help="Score the four main experiments")
    action.add_argument("--padded", action="store_true", help="Build just the two padded-head profiles")
    action.add_argument("--training-prefix", type=Path, help="Audit new ID use in the original training JSONL")
    action.add_argument("--emoji-test", type=Path, help="Score all six on heldout and broad emoji panels")
    parser.add_argument("--flores", type=Path, default=Path("out/parallel-inputs/flores.tgz"))
    parser.add_argument("--heldout", type=Path, help="Pinned web/en/code/maths JSONL directory")
    args = parser.parse_args()
    if args.training_prefix:
        training_usage(args.output, args.training_prefix)
    elif args.evaluate or args.emoji_test:
        if args.heldout is None:
            parser.error("Evaluation requires --heldout")
        evaluate(args.output, args.flores, args.heldout, args.emoji_test)
    else:
        for extra in (PADDED_BUDGETS if args.padded else BUDGETS):
            print(extend_checkpoint(SOURCE, args.output / str(extra), extra), flush=True)


if __name__ == "__main__":
    main()

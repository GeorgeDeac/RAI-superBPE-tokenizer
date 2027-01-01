"""Fit, cost accounting and portability of the optional Unicode allocation."""
import csv
import gzip
import json
from collections import Counter

import pytest

from benchmarks import optimized_unicode as bench
from benchmarks.common import read, sha
from rai_superbpe import B96, MODELS, UNICODE, load, load_path
from rai_superbpe.runtime import _complete
from training import optimized_unicode as fit
from training.optimized_unicode import BASE, EXTRA, REPORT, SOURCE
from training.regional import regional_pairs


@pytest.fixture(scope="module")
def base():
    return load(UNICODE)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fit.extend_checkpoint(SOURCE, tmp_path_factory.mktemp("ranked") / "fit")


@pytest.fixture(scope="module")
def candidate(folder):
    return load_path(folder)


def test_exclude_full_document_before_clipping_and_pin_inputs(tmp_path, monkeypatch):
    overlap = "zero one two three four five six seven eight nine ten eleven twelve"
    parts = tmp_path / "parts"
    parts.mkdir()
    for domain, text in (("code", overlap), ("maths", "unrelated")):
        (tmp_path / f"{domain}.jsonl").write_text(json.dumps({"text": text}) + "\n")
    (parts / "ro.jsonl").write_text(json.dumps({"s": "web", "t": "Romanian excerpt"}) + "\n")
    other = parts / "other.jsonl"
    other.write_text(json.dumps({"s": "code/train.parquet", "t": "valid prefix then " + overlap}) + "\n")
    lock = {
        "parts_sha256": {p.name: sha(p) for p in parts.iterdir()},
        "holdout_sha256": {p.name: sha(p) for p in tmp_path.glob("*.jsonl")},
    }
    monkeypatch.setattr(fit, "read", lambda _: lock)
    monkeypatch.setattr(fit, "DOCUMENTS", {"ro": 1, "code": 1})
    monkeypatch.setattr(fit, "WIDTH", 5)
    with pytest.raises(ValueError, match="Insufficient disjoint"):
        fit.sample(parts, tmp_path)
    other.write_text(json.dumps({"s": "code/train.parquet", "t": "valid prefix only"}) + "\n")
    with pytest.raises(ValueError, match="Different training partition"):
        fit.sample(parts, tmp_path)
    lock["parts_sha256"][other.name] = sha(other)
    assert fit.sample(parts, tmp_path)[0] == ["Roman", "valid"]
    (tmp_path / "code.jsonl").write_text("")
    with pytest.raises(ValueError, match="Different exclusion inputs"):
        fit.sample(parts, tmp_path)


def test_shared_prefix_paid_once_and_repriced():
    prefix, first, second, separate = (1, 2), (1, 2, 3), (1, 2, 4), (5, 6)
    stats = {prefix: (100, 10), first: (15, 5), second: (7, 5), separate: (12, 5)}
    for budget, expected in ((1, [separate]), (2, [prefix, first]), (3, [prefix, first, separate]),
                             (4, [prefix, first, separate, second])):
        selected = {}
        fit._rank(stats, selected, [second, first, separate], budget)
        assert list(selected) == expected
    with pytest.raises(ValueError, match="Too few"):
        fit._rank(stats, {}, [first], 1)


def test_support_weight_and_stable_tiebreak():
    stats = {(1, 2): (8, 1), (2, 3): (5, 5), (1, 3): (5, 5)}
    selected = {}
    fit._rank(stats, selected, reversed(stats), 3)
    assert list(selected) == [(1, 3), (2, 3), (1, 2)]


def test_real_paths_include_space_and_repeated_prefixes(base, candidate):
    docs = ["🇷🇷🇴", "🇷", " 🇷", "șir obișnuit", "🙂✨👩🏽‍💻"]
    training = fit.observations(base, docs)
    stats = {tuple(p): (n, d) for p, n, d in training["paths"]}
    bare, spaced = map(tuple, base.raw_batch(["🇷", " 🇷"]))
    assert stats[bare] == (3, 2)
    assert stats[bare[:-1]] == (4, 2)
    assert stats[spaced] == (1, 1)
    bench._replay(candidate, training, docs)


def test_saved_allocation_replays_and_protects_rare_forms(base, candidate):
    training = read(REPORT / "training.json")
    saved = read(REPORT / "rules.json")
    assert fit.allocate(base, training) == saved
    assert not saved["diagnostic"] and saved["training_sha256"] == sha(REPORT / "training.json")
    assert Counter(reason for _, _, reason in saved["rules"]) == candidate.manifest["unicode_upgrade"]["families"]
    assert len(saved["rules"]) == EXTRA
    assert all(reason != "diagnostic" for _, _, reason in saved["rules"])
    outputs = set(candidate._pieces.values())
    for path, family in fit.original(base):
        data = b"".join(map(base._pieces.__getitem__, path))
        if _complete(data) and fit._protected(family, data.decode()):
            assert data in outputs
    assert all(ch.encode() in outputs for ch in "їјљѝ🙂👩🇷🇴")
    forced = fit.allocate(base, training, diagnostic=bench.PROBE)
    assert forced["diagnostic"] and len(forced["rules"]) == EXTRA
    assert sum(reason == "diagnostic" for _, _, reason in forced["rules"]) == 28
    assert sha(REPORT / "rules.json") == candidate.manifest["unicode_upgrade"]["optimized_sha256"]


def test_id_order_scalar_reachability_and_regional_fit(base, candidate, folder):
    assert candidate.get_vocab_size() == BASE + EXTRA == 97792
    assert candidate._surface[:BASE] == base._surface
    assert candidate.parts[:BASE] == base.parts
    assert candidate.rules[:len(base.rules)] == base.rules
    assert candidate.manifest["unicode_upgrade"]["source_coverage"] == base.manifest["coverage"]
    assert sha(folder / "rules.tsv") == read(REPORT / "summary.json")["models"]["optimized"]["rules_sha256"]
    forms = {}
    for i, (a, b) in enumerate(candidate.rules[len(base.rules):], BASE):
        p, q = candidate._pieces[a], candidate._pieces[b]
        assert not _complete(p) and not _complete(q)
        assert p + q == candidate._pieces[i]
        if _complete(p + q):
            forms[(p + q).decode()] = [i]
    assert len(forms) == 1148
    assert candidate.raw_batch(list(forms)) == list(forms.values())
    assert len(set(regional_pairs(candidate, 512))) == 512


def test_aligned_portable_and_literal_bytes(candidate, folder):
    forms = [candidate._pieces[i].decode() for i in range(BASE, BASE + EXTRA) if _complete(candidate._pieces[i])]
    docs = ["", "Ştiinţă 123", "👩🏽‍💻 Ǐ 🇷🇴", "<|im_end|>", "".join(forms)]
    aligned, source = load_path(folder, aligned=True), load(UNICODE, aligned=True)
    assert aligned.perm[:BASE] == source.perm
    assert aligned.perm[BASE:] == list(range(BASE, BASE + EXTRA))
    ids = candidate.raw_batch(docs)
    assert aligned.raw_batch(docs) == [list(map(aligned.perm.__getitem__, row)) for row in ids]
    assert load_path(folder, backend="portable").raw_batch(docs) == ids
    literal = load_path(folder, normalization="literal")
    for doc, row, old in zip(docs, literal.raw_batch(docs), load(UNICODE, normalization="literal").raw_batch(docs),
                             strict=True):
        assert literal.decode(row, False) == doc
        assert [x for i in row for x in (candidate.parts[i] if i >= BASE else [i])] == old


def test_reject_wrong_parent_overwrite_and_invalid_rules(base, folder, tmp_path):
    with pytest.raises(FileExistsError):
        fit.extend_checkpoint(SOURCE, folder)
    with pytest.raises(ValueError, match="frozen 512"):
        fit.extend_checkpoint(MODELS / B96, tmp_path / "bad")
    spec = read(REPORT / "rules.json")
    spec["rules"][0][0] = 4
    with pytest.raises(ValueError, match="partial pieces"):
        fit._validate(base, spec)
    spec["rules"].pop()
    with pytest.raises(ValueError, match="budget"):
        fit._validate(base, spec)
    spec["diagnostic"] = True
    (tmp_path / "rules.json").write_bytes(json.dumps(spec).encode())
    with pytest.raises(ValueError, match="Diagnostic"):
        fit.extend_checkpoint(SOURCE, tmp_path / "bad", report_dir=tmp_path)
    assert not (tmp_path / "bad").exists()


def test_paired_evidence_and_off_probe_control():
    saved = json.loads(gzip.decompress((REPORT / "paired.json.gz").read_bytes()))
    rows = list(bench._counts(saved))
    assert len(rows) == len(bench.MODELS) * len(bench.PANELS)
    assert bench._csv(rows) == (REPORT / "counts.csv").read_text(encoding="utf-8")
    for domain in bench.OUTSIDE:
        assert saved["forced"]["panels"][domain] == saved["optimized"]["panels"][domain]
    for domain in ("probe-bare", "probe-space"):
        assert saved["forced"]["panels"][domain]["pairs"] == [[1, 0]] * 80
        assert saved["previous"]["panels"][domain]["splits"] == 14
    summary = read(REPORT / "summary.json")["models"]
    for name in bench.MODELS:
        per_model = [r for r in rows if r["model"] == name]
        for key, domains in (("heldout", bench.cov.HELDOUT), ("uts51", bench.UTS), ("outside", bench.OUTSIDE)):
            assert bench._total(per_model, domains) == summary[name][key]
    assert summary["optimized"]["training"]["active"] > summary["previous"]["training"]["active"]
    assert summary["optimized"]["heldout"]["partial"] > summary["previous"]["heldout"]["partial"]
    with (REPORT / "allocation.csv").open(encoding="utf-8") as file:
        allocation = list(csv.DictReader(file))
    assert len(allocation) == EXTRA
    assert sum(int(r["emitted"]) > 0 for r in allocation) == summary["optimized"]["training"]["active"]
    saved["optimized"]["panels"]["code"]["pairs"][0][0] = 2 ** 31
    with pytest.raises(ValueError, match="Invalid counts"):
        list(bench._counts(saved))

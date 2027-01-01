"""Replay archived evidence with the actual checkpoint, including fits outside the catalog."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, normalizers

from benchmarks import g2_audit, public, supplement
from benchmarks.common import ROOT, read
from benchmarks.compare_common import name
from benchmarks.parallel import read_counts
from benchmarks.runner import romanian, romanian_fallback
from rai_superbpe import DEFAULT, MODELS, display_name, load_path, normalize, raw_batch
from rai_superbpe.names import RELEASE
from rai_superbpe.train import main


def _context(path, tmp_path, smoke=False):
    return SimpleNamespace(path=path, name="local-fit", tok=load_path(path), work=tmp_path,
                           root=ROOT, smoke=smoke, inputs={})


def _run(ctx, suite):
    result = getattr(romanian, suite)(ctx)
    assert not result["errors"]
    encoded = json.dumps(result, allow_nan=False)
    assert json.loads(encoded) == result
    for path in (ctx.path, ctx.work, *ctx.inputs.values()):
        assert json.dumps(str(path))[1:-1] not in encoded
    assert set(result["lower"]) <= result["metrics"].keys()
    assert all(row.keys() <= result["metrics"].keys() for row in result["references"].values())
    return result


@pytest.fixture(scope="module")
def default(tmp_path_factory):
    return _context(MODELS / DEFAULT, tmp_path_factory.mktemp("romanian"))


def test_compression_replays_67_matched_rows_and_the_58_integrity_checks(default):
    result = _run(default, "compression")
    refs, details = result["references"], result["details"]
    assert details["documents"] == 3126
    assert details["score"] == read(ROOT / "reports/public.json")["models"][DEFAULT]
    assert refs[display_name(DEFAULT)] == result["metrics"]
    assert len(refs) == len(details["paired"]) == 67
    assert sum("Public round-trip failures" in row for row in refs.values()) == 58
    expected = read(ROOT / "reports/metrics.json")[RELEASE]["default_vs_row"]
    assert details["paired"][name(RELEASE)] == expected
    assert details["paired"][name(DEFAULT)]["ci95"] == [0, 0]
    assert "Public characters/token" not in result["lower"]


def test_linguistic_replays_counts_offsets_and_short_probes(default):
    result = _run(default, "linguistic")
    refs, details = result["references"], result["details"]
    assert result["metrics"] == refs[display_name(DEFAULT)]
    assert len(refs) == 67 and sum("UD tokens" in row for row in refs.values()) == 58
    assert details["paragraphs"] == 24 and details["ud_sentences"] == 9524
    for key in ("g2", "syntax"):
        assert details[key] == read(ROOT / f"reports/linguistic/{key}.json")["models"][DEFAULT]
    saved = read_counts(ROOT / "reports/leaderboards/features-counts.json.gz")["models"][DEFAULT]
    assert details["short_probes"] == {k: saved[k] for k in details["short_probes"]}
    assert "Single-token triples" not in result["lower"]


@pytest.mark.parametrize("kind", ["bpe", "superbpe"])
def test_small_checkpoint_does_not_depend_on_registered_ids(kind, tmp_path):
    path = tmp_path / "new"
    args = [kind, "-i", str(ROOT / "data/toy.txt"), "-o", str(path), "--vocab-size", "448"]
    if kind == "superbpe":
        args += ["--cutoff", "424", "--min-documents", "2"]
    main(args)
    ctx = _context(path, tmp_path, smoke=True)
    result = _run(ctx, "compression")
    assert not result["references"] and not result["details"]["paired"]
    assert result["details"]["documents"] == 2 * len(public.DOMAINS)
    assert result["details"]["score"]["vocab"] == 448
    previous = ctx.tok.encode_special_tokens
    language = _run(ctx, "linguistic")
    assert ctx.tok.encode_special_tokens == previous
    raw = raw_batch(ctx.tok, supplement.prompts()["rai108"])
    assert language["metrics"]["RAI108 tokens"] == sum(map(len, raw))
    assert language["metrics"] != language["references"][display_name(DEFAULT)]
    assert language["details"]["syntax"]["vocab_size"] == 448

    original = "Şi RAI la Iaşi, în ţară."
    docs = [(original, normalize(original)), ("A", "A")]
    counts, forms = romanian_fallback._measure(ctx.tok, docs, np.array(["news", "wiki"]))
    expected = [normalize(original), original, original, "Si RAI la Iasi, in tara.",
                "ȘI RAI LA IAȘI, ÎN ȚARĂ.", "Și RAI La Iași, În Țară."]
    assert counts[0, :, 0].tolist() == list(map(len, raw_batch(ctx.tok, expected)))
    assert forms["original"]["inexact"] == 1 and not forms["original"]["lossy"]


def test_legacy_and_title_forms_preserve_case_and_unknowns_are_not_fallback():
    raw = "Şi RAI pe 3martie"
    assert romanian_fallback._variant(raw, normalize(raw), "title") == "Și RAI Pe 3Martie"
    tok = Tokenizer(models.WordLevel({"\ufffd": 0}, unk_token="\ufffd"))
    _, forms = romanian_fallback._measure(tok, [("abc", "abc")], np.array(["wiki"]))
    assert all(row["unknown"] == row["lossy"] == 1 and row["partial"] == 0 for row in forms.values())


def test_smoke_flags_unexpected_content_loss(tmp_path):
    ctx = _context(MODELS / RELEASE, tmp_path, smoke=True)
    ctx.tok.normalizer = normalizers.Lowercase()
    result = romanian.compression(ctx)
    assert result["errors"] and result["metrics"]["Public round-trip failures"] > 0


def test_g2_macro_rates_weight_domains_equally_and_pair_the_same_draws():
    profile = {"domains": ["wiki", "books", "wiki"], "words": [3, 10, 1], "chars": [8, 24, 4]}
    counts = np.zeros((3, len(romanian_fallback.FORMS), 2), dtype=int)
    counts[:, :, 0] = np.array([4, 10, 4])[:, None]
    counts[0, :, 1] = 2
    counts[:, romanian_fallback.FORMS.index("stripped"), 0] *= 2
    forms = {k: {"domains": {"wiki": {}, "books": {}}} for k in romanian_fallback.FORMS}
    romanian_fallback._rates(counts, forms, profile, {"replicates": 100, "seed": 3})
    norm = forms["normalised"]
    assert norm["macro_fr"][0] == 1.5
    assert norm["pooled_fr"][0] == pytest.approx(18 / 14)
    assert norm["macro_fallback_pct"][0] == 12.5
    assert norm["pooled_fallback_pct"][0] == pytest.approx(200 / 18)
    assert forms["stripped"]["macro_overhead_pct"] == [100, 100, 100]


def test_dependencies_and_untrusted_g2_manifest(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with pytest.raises(FileNotFoundError):
        romanian.dependencies("fallback", ROOT, {"g2": corpus})
    manifest = corpus / "manifest.jsonl"
    manifest.write_bytes(b"unexpected data")
    expected = {manifest, *(corpus / "data" / f"{d}.jsonl" for d in romanian_fallback.DOMAINS)}
    for source in (manifest, corpus, tmp_path):
        paths = romanian.dependencies("fallback", ROOT, {"g2": source})
        assert {p for p in paths if p.is_relative_to(tmp_path)} == expected
    for suite in ("compression", "linguistic"):
        paths = romanian.dependencies(suite, ROOT, {"g2": corpus})
        assert all(p.is_file() and p not in expected for p in paths)
    with pytest.raises(ValueError, match="G2 manifest"):
        romanian.fallback(SimpleNamespace(root=ROOT, inputs={"g2": tmp_path}))


def test_pinned_g2_replays_domain_rates_intervals_and_document_digest_when_available(tmp_path):
    corpus = ROOT.parent / "upstream/tokenizer-bakeoff/corpus"
    if not (corpus / "manifest.jsonl").is_file() or not all(p.is_file() for p in
            romanian_fallback.sources(ROOT, {"g2": corpus})):
        pytest.skip("Optional G2 v0 corpus is absent")
    ctx = _context(MODELS / DEFAULT, tmp_path, smoke=True)
    ctx.inputs = {"g2": corpus}
    result = _run(ctx, "fallback")
    refs, details = result["references"], result["details"]
    assert refs[display_name(DEFAULT)].items() <= result["metrics"].items()
    assert len(refs) == 56 and details["documents"] == 3806
    directory = ROOT / "reports/g2-bakeoff"
    audit = read(directory / "audit.json")["local_profiles"][g2_audit.UNICODE]
    assert details["document_counts_sha256"] == audit["document_counts_sha256"]
    forms = details["forms"]
    assert set(forms) == set(romanian_fallback.FORMS)
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
        ref = next(r for r in csv.DictReader(stream) if r["tokenizer"] == g2_audit.UNICODE)
    for metric, column in (("G2 tokens/word", "fr_rank"), ("G2 byte fallback (%)", "fallback_rank")):
        assert 1 + sum(r[metric] < result["metrics"][metric] for r in refs.values()) == int(ref[column])
    for form, metric, field in (
        ("normalised", "fr", "fr"), ("normalised", "cr", "cr"),
        ("normalised", "fallback_pct", "fallback_pct"), ("original", "fallback_pct", "original_fallback_pct"),
        ("stripped", "overhead_pct", "to_stripped_pct"), ("cedilla", "overhead_pct", "to_cedilla_pct"),
    ):
        assert forms[form]["tokens"] == int(ref[form])
        for kind in ("macro", "pooled"):
            assert forms[form][f"{kind}_{metric}"] == [
                float(ref[f"{kind}_{field}{suffix}"]) for suffix in ("", "_lo95", "_hi95")
            ]

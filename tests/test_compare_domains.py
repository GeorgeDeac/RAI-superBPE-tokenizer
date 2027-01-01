"""Replay the domain leaderboards without external tokenizers or corpora."""

from xml.etree import ElementTree

import pytest
from tokenizers import Tokenizer, decoders, models, normalizers

from benchmarks import compare_domains as bench
from benchmarks.common import read, sha
from rai_superbpe import DEFAULT, UNICODE


def test_isolated_decode_counts_occurrences_and_preserves_literal_caveat():
    vocab = {"<unk>": 0, "ș": 1, "\ufffd": 2, "<0xC8>": 3, "<0x9B>": 4}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>", byte_fallback=True))
    tok.normalizer = normalizers.Replace("ş", "ș")
    tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    flags = bench.Fragments(tok)
    row, counts = bench.score(flags, ["țț", "\ufffd", "ş", "?"])
    assert counts == [4, 1, 1, 1]
    assert row["tokens"] == 7 and row["partial"] == 5
    assert row["unk"] == 1
    assert row["changed"] == 2 and row["failures"] == 1
    assert flags == {0: False, 1: False, 2: True, 3: True, 4: True}


def test_pool_counts_before_division():
    rows = {
        ("a", "m"): {
            "docs": 1,
            "input_bytes": 40,
            "literal_fffd": 0,
            "tokens": 10,
            "partial": 4,
            "unk": 0,
            "changed": 0,
            "failures": 0,
        },
        ("b", "m"): {
            "docs": 1,
            "input_bytes": 10,
            "literal_fffd": 0,
            "tokens": 2,
            "partial": 0,
            "unk": 0,
            "changed": 1,
            "failures": 0,
        },
    }
    total = bench.pool(rows, ["a", "b"], ["m"])["m"]
    assert total["bytes_per_token"] == round(50 / 12, 6)
    assert total["fallback_pct"] == round(100 * 4 / 12, 6)
    assert total["changed"] == 1


def test_unlocked_holdout_rejected_before_encoding(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "flores", lambda _: {})
    (tmp_path / "web.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="Different input for web"):
        bench.load_inputs(tmp_path, tmp_path)


def test_saved_counts_and_charts_replay_offline(monkeypatch):
    def no_tokenizers(*args, **kwargs):
        pytest.fail("Offline verification must not load a tokenizer")

    monkeypatch.setattr(bench, "get_tokenizer", no_tokenizers)
    bench.main(["--check"])
    summary = read(bench.DEST / "domains.json")
    assert summary["csv_sha256"] == sha(bench.DEST / bench.EVIDENCE)
    languages = [code for subset in summary["subsets"].values() for code in subset]
    assert len(languages) == len(set(languages)) == 204
    assert not set(summary["subsets"]["Latn"]) & bench.SIDES.keys()
    assert sum(summary["shortest_subsets"].values()) >= 204
    assert {DEFAULT, UNICODE} <= set(bench.MULTILINGUAL) <= set(bench.ROSTER)
    heldout, flores = (summary[k]["all"] for k in ("heldout", "flores"))
    assert (heldout[DEFAULT]["tokens"], heldout[DEFAULT]["partial"]) == (1571683, 2937)
    assert (flores[DEFAULT]["tokens"], flores[UNICODE]["tokens"]) == (42164138, 44464927)
    for group, chart, roster, n in [
        ("heldout", "domains.svg", bench.ROSTER, 2250),
        ("flores", "domains-languages.svg", bench.MULTILINGUAL, 409836),
    ]:
        pooled = summary[group]["all"]
        assert set(pooled) == set(roster)
        assert all(row["docs"] == n for row in pooled.values())
        svg = ElementTree.parse(bench.DEST / chart)
        labels = [node.text for node in svg.iter("{http://www.w3.org/2000/svg}title")]
        assert all(any(text.startswith(bench.name(key) + " · ") for text in labels) for key in roster)


def test_rejects_missing_or_mismatched_comparisons():
    rows = bench.read_evidence(bench.DEST / bench.EVIDENCE)
    assert len(rows) == 204 * 16 + 4 * 29
    key = "ron_Latn", bench.CONTROL[0]
    with pytest.raises(ValueError, match="Incomplete"):
        bench.validate({k: row for k, row in rows.items() if k != key})
    with pytest.raises(ValueError, match="Parallel totals"):
        bench.validate({**rows, key: {**rows[key], "tokens": rows[key]["tokens"] + 1}})
    original = "web", bench.DEFAULT
    with pytest.raises(ValueError, match="Coverage counts"):
        bench.validate({**rows, original: {**rows[original], "document_counts_sha256": "0" * 64}})

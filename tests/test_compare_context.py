"""Verify the context leaderboard with no external tokenizer files or tiktoken."""

from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from benchmarks import compare_context as study
from benchmarks.compare_common import CONTROL, ROSTER, short
from rai_superbpe import DEFAULT, UNICODE, load


def test_cache_requires_contiguous_ids_and_pools_prefixes():
    records = [
        study.cache([], [1]),
        study.cache([1, 2, 3], [1, 9, 3, 4]),
        study.cache([1], [1]),
        study.cache([2, 3], [2]),
    ]
    assert records == [[0, 1, 0], [3, 4, 1], [1, 1, 1], [2, 1, 1]]
    assert study.cache_totals(records) == {
        "n": 4,
        "previous_ids": 6,
        "changed": 2,
        "rolled_back_ids": 3,
        "p95": 2,
        "max_rollback": 2,
        "prefix_ids": 3,
        "prefill": 4,
    }
    with pytest.raises(ValueError, match="prefix length"):
        study.cache_totals([[2, 1, 2]])


def test_span_reader_supports_dummy_space_and_byte_fallback():
    tok = SimpleNamespace(decoder=None, id_to_token=["▁", "<0xC8>", "<0x99>", "i"].__getitem__)
    spans = study.span_reader(tok)
    assert spans("și", [0, 1, 2, 3]) == [(0, 0, 0), (0, 1, 1), (1, 2, 2), (2, 3, 3)]
    with pytest.raises(ValueError, match="byte spans"):
        spans("si", [0, 1, 2, 3])
    raw = SimpleNamespace(decode_single_token_bytes=[b"\xc8", b"\x99i"].__getitem__)
    assert study.span_reader(raw)("și", [0, 1]) == [(0, 1, 0), (1, 3, 1)]


def test_boundary_flip_on_aligned_bytes_and_intact_word():
    pair = study.Pair("ș a", "ș ba")
    assert list(study.gaps(pair)) == [(1, 1), (2, 2)]
    old = [(0, 2, 1), (2, 4, 3)]
    new = [(0, 1, 4), (1, 2, 5), (2, 5, 6)]
    counts = dict(zip(study.EDITS, study.rewrite(pair, old, new), strict=True))
    assert counts["flips"] == counts["words_changed"] == 1
    assert counts["prefix_ids"] == 0
    assert counts["rollback_bytes"] == 3


def test_content_only_measurement_with_empty_and_equal_branches():
    tok = load(study.RELEASE)
    pairs = [study.Pair("azi", "ieri"), study.Pair("așa", "așa")]
    row = study.measure(tok, ["înainte"], pairs, [("în", "înainte")])
    assert row["branches"][0][0] == row["branches"][1][0] == 0
    assert row["branches"][2] == row["branches"][3]
    assert len(set(row["branches"][2])) == 1
    assert row["rewrites"][1][3:] == [0] * (len(study.EDITS) - 3)
    assert all(not a["changed"] and not a["unknown"] for a in row["audit"].values())


def test_prior_evidence_and_offline_rebuild(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline verification requested a tokenizer")

    monkeypatch.setattr(study, "get_tokenizer", forbidden)
    monkeypatch.setattr(study, "prompts", forbidden)
    study.main(["--check"])
    summary = study.read(study.DEST / "context.json")
    models = summary["models"]
    assert set(models) == set(ROSTER) and len(ROSTER) == 29 and len(CONTROL) == 11
    assert (summary["words"], summary["gaps"], summary["equal"], summary["empty"]) == (3740, 21864, 45, 97)
    default = models[DEFAULT]
    assert default["edits"]["words_changed"] == 86
    assert default["branches"]["rolled_back_ids"] == 467
    assert default["rewrites"]["prefill"] == 4344
    assert default["prompts"]["3968"]["total"] == 242465
    assert models[UNICODE]["rewrites"]["prefill"] == 4364
    assert models[UNICODE]["prompts"]["3968"]["total"] == 242649
    assert default["public"]["changed"] == models[UNICODE]["public"]["changed"] == 546
    assert models[UNICODE]["public"]["prefill"] - default["public"]["prefill"] == 85
    assert all(ci == [0, 0, 0] for ci in default["paired"].values())
    for row in models.values():
        for width, p in row["prompts"].items():
            assert p["saving"][0] == pytest.approx(100 * (1 - default["prompts"][width]["total"] / p["total"]))
            assert p["exact_n"] == default["prompts"][width]["exact_n"]
        assert row["exact_public"]["n"] == 2333
        for field in ("previous_ids", "changed", "rolled_back_ids", "prefix_ids", "prefill"):
            assert sum(g[field] for g in row["groups"].values()) == row["public"][field]
    for path in ("context.svg", "context-cache.svg"):
        labels = {n.text.removesuffix(" †") for n in ElementTree.parse(study.DEST / path).findall("{*}text")}
        assert {short(k) for k in ROSTER} <= labels


def test_detect_corrupt_saved_counts():
    data = study.read_counts(study.DEST / study.COUNTS)
    rows, pairs = study.synthetic()
    data["models"][DEFAULT]["prompts"][0] += 1
    with pytest.raises(ValueError, match="prior context"):
        study.validate(data, rows, pairs)
    data["models"][DEFAULT]["prompts"][0] -= 1
    data["models"][DEFAULT]["branches"][0][1] += 1
    with pytest.raises(ValueError, match="inconsistent rewrite"):
        study.validate(data, rows, pairs)


def test_fresh_and_saved_counts_render_identically(monkeypatch, tmp_path):
    data = study.read_counts(study.DEST / study.COUNTS)
    # The gzip writer sorts keys, but a fresh run inserts them in measurement order.
    for row in data["models"].values():
        row["audit"] = {k: dict(reversed(list(a.items()))) for k, a in reversed(list(row["audit"].items()))}
    monkeypatch.setattr(study, "benchmark", lambda *_: data)
    args = ["--out", str(tmp_path)]
    study.main(args)
    study.main([*args, "--check"])
    stale = tmp_path / "context-cache.svg"
    stale.write_bytes(b"stale")
    with pytest.raises(SystemExit):
        study.main([*args, "--check"])
    assert stale.read_bytes() == b"stale"

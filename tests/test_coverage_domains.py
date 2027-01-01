"""Offline evidence checks. No external FLORES or heldout text is needed."""
import csv
import io
import json
import tarfile
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks import coverage_domains as bench
from benchmarks.common import read, sha
from benchmarks.parallel import DEST, read_counts
from rai_superbpe import DEFAULT, REGIONAL
from rai_superbpe.runtime import _byte_map


def test_fragments_count_code_points_once_and_preserve_literal_replacement(monkeypatch):
    # One four-byte character spread over four tokens, with a complete U+FFFD
    # on the left and a whole normalized Romanian character on the right.
    chunks = [b"\xef\xbf\xbd\xf0", b"\x9f", b"\x98", b"\x80", "ș".encode(), b"\xff", "\ufffd".encode()]
    alphabet = {b: ch for ch, b in _byte_map().items()}

    class Tokenizer:
        def get_vocab_size(self):
            return 128 + len(chunks)

        def id_to_token(self, idx):
            return "".join(map(alphabet.__getitem__, chunks[idx - 128]))

        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            return b"".join(chunks[i - 128] for i in ids).decode("utf-8", "replace")

    tok = Tokenizer()
    tables = bench.piece_tables(tok)
    rows = [[128, 129, 130, 131, 132], [134]]
    monkeypatch.setattr(bench, "raw_batch", lambda *_: rows)
    score, pairs = bench.score(tok, tables, ["\ufffd😀ş", "\ufffd"], "test")
    assert pairs.tolist() == [[5, 4], [1, 0]]
    assert score["splits"] == score["normalized_docs"] == score["affected"] == 1
    assert score["utf8_bytes"] == 12
    # A lossy decoder can manufacture U+FFFD from an invalid byte.
    rows[:] = [[133]]
    with pytest.raises(ValueError, match="Reconstruction"):
        bench.score(tok, tables, ["\ufffd"], "test")
    rows[:] = [[0]]
    with pytest.raises(ValueError, match="reserved"):
        bench.score(tok, tables, ["x"], "test")


@pytest.mark.parametrize("model", [bench.REUSE, bench.UNICODE, bench.REGIONAL])
def test_growth_cannot_hide_behind_a_better_total(model):
    base = np.array([[8, 4], [4, 2]])
    for candidate, reason in [
        ([[4, 0], [5, 2]], "increased tokens"),
        ([[4, 0], [4, 3]], "increased partial tokens"),
        ([[4, 0], [3, 2]], "fallback rate"),
    ]:
        if model == REGIONAL and reason == "fallback rate":
            # A regional merge in otherwise complete text can shrink the denominator.
            row = bench.compare(model, "test", np.array(candidate), base)
            assert row["higher_fallback"] == 1 and not row["more_partial"]
            continue
        with pytest.raises(ValueError, match=reason):
            bench.compare(model, "test", np.array(candidate), base)
    with pytest.raises(ValueError, match="Mismatched"):
        bench.compare(model, "test", base[:1], base)
    # The independent released control may grow on individual documents.
    row = bench.compare(bench.RELEASE, "test", np.array([[4, 0], [5, 2]]), base)
    assert row["shorter"] == row["longer"] == row["fewer_partial"] == 1
    assert row["savings_pct"] == 25


def test_rejects_unlocked_corpora_before_encoding(tmp_path, monkeypatch):
    archive = tmp_path / "flores.tgz"
    archive.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Digest mismatch"):
        bench.inputs(archive, tmp_path)
    monkeypatch.setattr(bench, "flores", lambda _: {})
    (tmp_path / "web.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="digest mismatch for web"):
        bench.inputs(archive, tmp_path)


def test_flores_keeps_repeated_positions_and_dev_before_devtest(tmp_path, monkeypatch):
    archive = tmp_path / "flores.tgz"
    monkeypatch.setattr(bench, "SPLITS", {"dev": 2, "devtest": 1})
    for missing in (False, True):
        with tarfile.open(archive, "w:gz") as tgz:
            for split, data in [("devtest", b"last\n"), ("dev", b" first \nfirst\n")]:
                for code in range(204):
                    if missing and code == 0 and split == "devtest":
                        continue
                    item = tarfile.TarInfo(f"./flores200_dataset/{split}/{code}.{split}")
                    item.size = len(data)
                    tgz.addfile(item, io.BytesIO(data))
        monkeypatch.setitem(bench.LOCK["archives"]["flores"], "sha256", sha(archive))
        if missing:
            with pytest.raises(ValueError, match="Incomplete FLORES"):
                bench.flores(archive)
        else:
            assert bench.flores(archive)["0"] == ["first", "first", "last"]


def saved_rows():
    with (bench.REPORT / "domains.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yield {k: v if k in ("domain", "model", "document_counts_sha256") else json.loads(v)
                   for k, v in row.items()}


def test_replay_all_synthetic_inputs_offline():
    expected = [r for r in saved_rows() if r["domain"] in bench.PROBES]
    assert bench.measure(bench.probes()) == expected


def test_saved_domains_and_reports_are_consistent():
    rows = list(saved_rows())
    assert DEFAULT == bench.REGIONAL and bench.SIZES[DEFAULT] == 98_304
    assert len(rows) == len({(r["model"], r["domain"]) for r in rows}) == 213 * 5
    archived = read_counts(DEST / "counts.json.gz")["models"]
    summary = read(bench.REPORT / "domains.json")
    for name in bench.SIZES:
        data = {r["domain"]: r for r in rows if r["model"] == name}
        assert set(data) >= bench.MAIN.keys() | bench.PROBES.keys() | bench.REGIONAL_LANGUAGES.keys()
        assert sum(d["docs"] for d in data.values()) == 421334
        assert sum(data[d]["docs"] for d in bench.HELDOUT) == 2250
        for domain, row in data.items():
            if domain not in bench.HELDOUT and domain not in bench.PROBES:
                assert row["docs"] == 2009
            if name in (bench.REUSE, bench.UNICODE, REGIONAL):
                assert row["longer"] == row["more_partial"] == 0
                assert row["higher_fallback"] <= row["shorter"]
            if name in (bench.REUSE, bench.UNICODE):
                assert row["higher_fallback"] == 0
            if name == bench.REUSE:
                assert row["shorter"] == 0
            if domain in ("ron_Latn", "eng_Latn"):
                lang = "ro" if domain == "ron_Latn" else "en"
                assert row["tokens"] == sum(archived[name]["flores"][lang]["counts"])
            assert row["fallback_pct"] == round(100 * row["partial"] / row["tokens"], 6)
            assert row["bytes_per_token"] == round(row["utf8_bytes"] / row["tokens"], 6)
        assert summary["flores"][name]["docs"] == 204 * 2009
    current = {r["domain"]: r for r in rows if r["model"] == REGIONAL}
    old = {r["domain"]: r for r in rows if r["model"] == bench.UNICODE}
    assert current.keys() == old.keys()
    assert all(current[d][k] <= old[d][k] for d in current for k in ("tokens", "partial"))
    assert sum(current[d]["tokens"] for d in bench.REGIONAL_LANGUAGES) == 648_095
    assert sum(current[d]["partial"] for d in bench.REGIONAL_LANGUAGES) == 38
    assert sum(row["higher_fallback"] for row in current.values()) == 4_072
    artifacts = bench.render(rows)
    labels = [node.text for node in ElementTree.fromstring(artifacts["domains.svg"]).findall("{*}text")]
    assert set(bench.LABELS.values()) <= set(labels)
    for name, body in artifacts.items():
        assert (bench.REPORT / name).read_bytes() == body.encode()

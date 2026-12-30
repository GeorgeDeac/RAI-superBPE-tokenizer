"""Test pilot cleaning and the two sampling policies at a 100-character budget."""
import gzip
import json

import pytest

from rai_superbpe.train import main, sha256
from rai_superbpe.train_mix import Holdouts
from training.prepare_pilot import articles


def _parts(folder, ro, other):
    for filename, rows in (("ro.jsonl", ro), ("other.jsonl", other)):
        with (folder / filename).open("w", encoding="utf-8") as out:
            for source, text in rows:
                out.write(json.dumps({"s": source, "t": text}) + "\n")


def _sample(folder, recipe, name, *extra):
    out = folder / name
    main(["mix", "--recipe", recipe, "--parts", str(folder), "--budget", "100", "-o", str(out), *extra])
    manifest = json.loads((out / "manifest.json").read_bytes())
    sample = out / "sample.jsonl"
    assert manifest["sha256"] == sha256(sample)
    return manifest, [json.loads(row) for row in sample.read_bytes().splitlines()]


def test_historical_preserves_order_and_duplicates(tmp_path):
    _parts(tmp_path, [("web", "ș" * 35)] * 2, [("code", "c" * 31), ("code", "c" * 10),
                                              ("en_edu", "e" * 20), ("maths", "m" * 20)])
    info, rows = _sample(tmp_path, "ro70", "first")
    assert info["actual"] == {"ro": 70, "other": 30}
    assert info["oversize_skipped"] == {"other": 1}
    assert [r["source"] for r in rows] == ["web", "code", "web", "en_edu"]
    assert rows[0] == rows[2]


def test_quota_whole_docs_hash_order_holdouts_and_shortfall(tmp_path):
    ro = [("web", "ș" * 25), ("web", "ț" * 40), ("web", "ț" * 40), ("web", "Ţară")]
    other = [("corpora/other/code/train.parquet", "c" * 10), ("maths", "m" * 5), ("en_edu", "e" * 20)]
    held = tmp_path / "eval.txt"
    held.write_text("țară\n", encoding="utf-8")
    _parts(tmp_path, ro, other)
    first, rows = _sample(tmp_path, "quota", "first", "--exclude", str(held))
    assert first["actual"] == {"ro_web": 65, "en_edu": 20, "code": 10, "maths": 5}
    assert first["duplicate_skipped"] == first["dropped_docs"] == {"ro_web": 1}
    _parts(tmp_path, reversed(ro), reversed(other))
    second, reordered = _sample(tmp_path, "quota", "second", "--exclude", str(held))
    assert rows == reordered and first["sha256"] == second["sha256"]
    _parts(tmp_path, ro, other[1:])
    with pytest.raises(SystemExit):
        _sample(tmp_path, "quota", "short")
    assert not (tmp_path / "short").exists()


def test_holdout_lengths():
    held = Holdouts(["şase", "a b c d e f", "1 2 3 4 5 6 7 8 9 10 11 12 13 14"])
    assert held("ȘASE!") and not held("am șase")
    assert held("x a b c d e f y") and not held("a b c d e")
    assert held("x 2 3 4 5 6 7 8 9 10 11 12 13 14")
    assert not held("x 2 3 4 5 6 7 8 9 10 11 12 13")


def test_pilot_cleaning_and_filtering(tmp_path):
    source = tmp_path / "articles.json.gz"
    text = "  Şi  ţara\u00a0mea   " + "ș" * 400 + "\n\n\n\nfinal "
    with gzip.open(source, "wt", encoding="utf-8") as f:
        f.write('{"index":{}}\n')
        for body in ("prea scurt", "x" * 500, text, text.lower()):
            f.write(json.dumps({"title": " Ţara ", "text": body}) + "\n")
    assert list(articles(source)) == ["Țara\n\nȘi țara mea " + "ș" * 400 + "\n\nfinal"]

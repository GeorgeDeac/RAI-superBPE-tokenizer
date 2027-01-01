"""Cross-codec UTF-8 fragments, paired growth, and offline report replay."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models

from benchmarks import compare_noise as noise
from benchmarks import sensitivity_noise as study
from benchmarks.compare_common import short
from rai_superbpe import DEFAULT, UNICODE


def test_byte_fallback_counts_occurrences_and_excludes_unknowns():
    vocab = {"<unk>": 0, "a": 1}
    vocab.update({f"<0x{v:02X}>": i for i, v in enumerate("ț😀".encode(), 2)})
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>", byte_fallback=True))
    tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    flags = {}
    unknown = noise.unknown_ids(tok)
    row = noise.score(tok, ["aț😀ț", "?"], flags, unknown)
    assert row == {"tokens": [9, 1], "partial": [8, 0], "changed": 1, "failures": 1, "missing_space": 0, "unk": 1}
    assert noise.score(tok, ["ț"], flags, unknown)["partial"] == [2]
    with pytest.raises(ValueError, match="U\\+FFFD"):
        noise.score(tok, ["\ufffd"], flags, unknown)


def test_ordinary_byte_codec_distinguishes_normalization_from_loss():
    class ByteCodec:
        def encode_ordinary_batch(self, texts, num_threads):
            return [list(noise.normalize(t).removeprefix(" ").encode()) for t in texts]

        def decode(self, ids):
            return bytes(ids).decode(errors="replace")

    row = noise.score(ByteCodec(), ["ş", " ă", "x😀x"], {}, set())
    assert row == {
        "tokens": [2, 2, 6],
        "partial": [2, 2, 4],
        "changed": 2,
        "failures": 1,
        "missing_space": 1,
        "unk": 0,
    }
    with pytest.raises(ValueError, match="empty"):
        noise.score(ByteCodec(), [" "], {}, set())


def test_pooled_net_and_area_separate_shorter_passages_before_summing():
    # The first family has no net growth, even as the first passage triples in length.
    counts = np.array([[10, 90], [20, 80], [30, 70], [10, 100], [10, 110]])
    weights = np.array([[1, 1], [2, 0], [0, 2]])
    result = noise.growth(counts, weights, doses=(25, 100))
    assert result["extra"] == 60 and result["saved"] == 30
    assert result["net_pct"] == pytest.approx([7.5, 75.0, 0.0])
    # Each increase curve has area 0.25 * 5 + 0.75 * 15 = 12.5 tokens.
    assert result["family_pct"][0] == pytest.approx([12.5, 12.5])
    assert result["degradation_pct"] == pytest.approx([12.5, 62.5, 625 / 90])
    assert result["reduction_pct"] == pytest.approx([6.25, 0, 625 / 90])


def test_trapezoids_include_clean_and_nonuniform_dose_steps():
    curves = np.array([study.DOSES, [0, 0, 0, 0, 100], [100, 100, 100, 100, 100]])
    assert noise.areas(curves) == pytest.approx([50, 25, 97.5])
    with pytest.raises(ValueError, match="doses"):
        noise.areas(curves, (5, 10, 10, 50, 100))


def test_all_26_conditions_match_original_counts_and_paired_intervals():
    summary = noise.summarize(noise.read_counts(noise.DEST / noise.COUNTS))
    reference = noise.read(study.REPORT / "noise.json")
    assert len(summary["models"]) == 29 and len(summary["conditions"]) == 26
    assert summary["paired_reference"] == DEFAULT
    assert {DEFAULT, UNICODE} <= study.LABELS.keys()
    previous, current = (summary["models"][k] for k in (UNICODE, DEFAULT))
    assert previous["edited"] - current["edited"] == 37588
    assert previous["degradation_pct_vs_default_pp"] == [3.913199, 3.718074, 4.112776]
    for key, row in summary["models"].items():
        assert row["edited"] == 25 * row["clean"] + row["extra"] - row["saved"]
        assert row["net_pct"][0] == round(100 * (row["edited"] / (25 * row["clean"]) - 1), 6)
        for case, original in zip(row["cases"], reference["conditions"], strict=True):
            assert case["unk"] == 0
            assert case["failures"] == case["missing_space"] == (45 if key == "salamandra-2b-256k" else 0)
            if key in study.LABELS:
                old = original["models"][key]
                for field in ("tokens", "partial", "token_change_pct", "fallback_change_pp", "fallback_pct"):
                    assert case[field] == old[field]
    for metric in ("net_pct", "degradation_pct", "reduction_pct"):
        assert summary["models"][noise.DEFAULT][metric + "_vs_default_pp"] == [0] * 3


def test_rejects_bad_counts_and_misaligned_inputs():
    data = noise.read_counts(noise.DEST / noise.COUNTS)
    row = data["models"][noise.DEFAULT][0]
    row["tokens"][0] += 1
    with pytest.raises(ValueError, match="Original document counts"):
        noise.validate(data)
    row["tokens"][0] -= 1
    row["partial"][0] = -1
    with pytest.raises(ValueError, match="Invalid noise counts"):
        noise.validate(data)
    data["conditions"][1]["input_sha256"] = ""
    with pytest.raises(ValueError, match="Inputs differ"):
        noise.validate(data)


def test_offline_replay_never_loads_models_and_flags_stale_report(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline analysis must use counts only")

    monkeypatch.setattr(noise, "get_tokenizer", forbidden)
    monkeypatch.setattr(study, "sample", forbidden)
    source = noise.DEST / noise.COUNTS
    noise.main(["--from-counts", str(source), "--output", str(tmp_path)])
    plot = tmp_path / "noise-curves.svg"
    assert plot.read_bytes() == (noise.DEST / plot.name).read_bytes()
    lines = ET.parse(plot).findall("{*}polyline")
    assert {short(DEFAULT), short(UNICODE)} <= {n.text for n in ET.parse(plot).findall("{*}text")}
    assert len(lines) == len(noise.ROSTER) * len(study.FAMILIES)
    assert all(len(line.get("points").split()) == 1 + len(study.DOSES) for line in lines)
    for filename in ("noise.md", "noise.json", "noise.svg", "noise-fallback.svg"):
        copy = tmp_path / filename
        assert copy.read_bytes() == (noise.DEST / filename).read_bytes()
        if copy.suffix == ".svg":
            texts = [node.text for node in ET.parse(copy).findall("{*}text")]
            for key in noise.ROSTER:
                assert sum(t.removesuffix(" †") == short(key) for t in texts) == 1
    monkeypatch.setattr(noise, "DEST", tmp_path)
    noise.main(["--check"])
    stale = tmp_path / "noise-fallback.svg"
    stale.write_bytes(b"stale")
    with pytest.raises(ValueError, match="noise-fallback.svg differs"):
        noise.main(["--check"])
    assert stale.read_bytes() == b"stale"

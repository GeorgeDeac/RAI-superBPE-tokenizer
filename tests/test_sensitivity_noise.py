"""Offline checks for controlled edits, paired inference and the published evidence."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from benchmarks import sensitivity_noise as noise
from benchmarks.common import read
from rai_superbpe import DEFAULT, UNICODE, normalize


@pytest.mark.parametrize("family", noise.FAMILIES)
def test_seeded_nested_edits_keep_replacements_and_offsets(family):
    docs = ["Știință și Țară cu litere simple. " * 25, "Orașul are apă și străzi. " * 15]
    cases = list(noise.perturb(docs, family))
    assert cases == list(noise.perturb(docs, family))
    assert cases[0] != next(noise.perturb(docs, family, seed=35))
    previous = {}
    for dose, eligible, count, batch in cases:
        assert count == eligible * dose // 100
        changed = {}
        for i, (clean, edited) in enumerate(zip(docs, batch, strict=True)):
            if family == "legacy":
                assert normalize(edited) == clean
            if family == "space":
                assert edited.replace("  ", " ") == clean
                # Represent each inserted space at the offset of the original space.
                edited = edited.replace("  ", "_")
            for j, (a, b) in enumerate(zip(clean, edited, strict=True)):
                if a != b:
                    changed[i, j] = b
        assert len(changed) == count
        assert previous.items() <= changed.items()
        previous = changed
    assert len(previous) == eligible


def test_artificial_tests_and_spacing_target_identical_sites():
    docs = ["1 a,B  c d\tE É z ț Ș é. " * 60]
    arms = [noise.perturb(docs, k) for k in ("latin", "emoji", "space")]
    for latin, emoji, space in zip(*arms, strict=True):
        assert latin[:3] == emoji[:3] == space[:3]
        assert latin[1] == 3 * 60
        positions = [j for j, c in enumerate(latin[-1][0]) if c in noise.LATIN]
        assert positions == [j for j, c in enumerate(emoji[-1][0]) if c in noise.EMOJI]
        assert len(positions) == latin[2]
        assert space[-1][0] == "".join((" " if j in positions else "") + c for j, c in enumerate(docs[0]))
    with pytest.raises(ValueError, match="No eligible"):
        next(noise.perturb(["ascii"], "legacy"))


def test_paired_bootstrap_preserves_source_sizes_and_uses_ratios_of_totals():
    w = noise.weights(groups=2, size=3, draws=99)
    assert w.shape == (100, 6)
    assert np.all(w[0] == 1) and np.all(w.reshape(100, 2, 3).sum(2) == 3)
    assert np.array_equal(w, noise.weights(groups=2, size=3, draws=99))
    counts = np.array([[8, 2], [12, 0], [1, 0], [6, 3], [4, 0], [9, 0]])
    current = (w @ counts).T
    clean = current * [[2], [1]]
    deltas = noise.contrasts(current, clean, clean, current)
    assert deltas["token_change_pct"] == [-50] * 3
    assert deltas["savings_vs_released_pct"] == [50] * 3
    assert deltas["fallback_change_pp"][0] == 6.25
    assert deltas["fallback_vs_superbpe_b_pp"] == [0] * 3
    assert deltas["savings_vs_superbpe_b_pct"] == [0] * 3


def test_rejects_changed_corpus_and_nonreversible_spelling(monkeypatch):
    monkeypatch.setattr(noise, "corpus", lambda: ({}, {}))
    with pytest.raises(ValueError, match="corpus differs"):
        noise.sample()
    monkeypatch.setitem(noise.LEGACY, "ț", "t")
    with pytest.raises(ValueError, match="Legacy spelling"):
        list(noise.conditions(["ț" * 50]))


def test_replay_input_hashes_and_review_saved_measurements():
    data = read(noise.REPORT / "noise.json")
    docs, sources = noise.sample()
    assert data["sources"] == sources
    assert len(docs) == len(noise.DOMAINS) * noise.PER_DOMAIN
    assert all(len(doc) == noise.WIDTH for doc in docs)
    assert len(data["conditions"]) == 1 + len(noise.DOSES) * len(noise.FAMILIES)
    clean = data["conditions"][0]["models"]
    assert len(clean) == 6 and clean[DEFAULT]["tokens"] == 47863 and clean[UNICODE]["tokens"] == 47930
    assert f"{DEFAULT}/manifest.json" in data["files_sha256"]
    for row, (meta, _) in zip(data["conditions"], noise.conditions(docs), strict=True):
        assert row == dict(meta, models=row["models"])
        models = row["models"]
        assert models.keys() == noise.LABELS.keys()
        for key, values in models.items():
            assert values["roundtrip_failures"] == 0 and values["docs"] == len(docs)
            assert values["fallback_pct"] == round(100 * values["partial"] / values["tokens"], 6)
            assert values["token_change_pct"][0] == round(100 * (values["tokens"] / clean[key]["tokens"] - 1), 6)
            if row["family"] == "legacy":
                assert values["changed_id_sequences"] == 0
                assert values["document_counts_sha256"] == clean[key]["document_counts_sha256"]
                assert values["fallback_change_pp"] == values["token_change_pct"] == [0] * 3
            if row["family"] == "space":
                assert values["partial"] == clean[key]["partial"]
        if row["family"] == "latin":
            assert models[noise.UNICODE]["partial"] < models[noise.REUSE]["partial"] < models[noise.B]["partial"]
            assert models[noise.UNICODE]["tokens"] < models[noise.REUSE]["tokens"] == models[noise.B]["tokens"]
        if row["family"] in ("latin", "emoji"):
            assert models[DEFAULT]["tokens"] < models[UNICODE]["tokens"]
            assert models[DEFAULT]["partial"] < models[UNICODE]["partial"]
        if row["family"] == "emoji" and row["dose_pct"] == 10:
            assert (models[DEFAULT]["partial"], models[UNICODE]["partial"]) == (814, 4654)
    artifacts = noise.render(data)
    labels = [node.text for node in ET.fromstring(artifacts["noise.svg"]).findall("{*}text")]
    assert all(labels.count(name) == 2 for name in noise.LABELS.values())
    for name, body in artifacts.items():
        assert (noise.REPORT / name).read_bytes() == body.encode()


def test_check_compares_every_file_without_rewriting(tmp_path, monkeypatch):
    monkeypatch.setattr(noise, "REPORT", tmp_path)
    monkeypatch.setattr(noise, "measure", lambda: None)
    monkeypatch.setattr(noise, "render", lambda _: {"noise.md": "one", "noise.svg": "two"})
    noise.main(["--output", str(tmp_path)])
    noise.main(["--check"])
    file = tmp_path / "noise.svg"
    file.write_bytes(b"stale")
    with pytest.raises(ValueError, match="noise.svg differs"):
        noise.main(["--check"])
    assert file.read_bytes() == b"stale"

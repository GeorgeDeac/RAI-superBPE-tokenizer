"""Training-only rule reselection and exact incremental prompt prefill."""
import gzip
import json
from hashlib import sha256

import pytest

from benchmarks import selection as study
from rai_superbpe import UNICODE, load, load_path
from rai_superbpe.prefill import plan_prefill
from training import selection as fit


def test_training_pool_identity_and_evidence():
    raw = fit.pool_bytes()
    assert len(raw.splitlines()) == 32000
    assert raw.startswith((fit.SOURCE / "rules.tsv").read_bytes())
    for name, digest in [("words", fit.WORDS_SHA), ("evidence", fit.EVIDENCE_SHA)]:
        data = gzip.decompress((fit.DATA / f"{name}.json.gz").read_bytes())
        assert sha256(data).hexdigest() == digest
    counts = json.loads(data)
    assert sum(counts["sources"].values()) == 8192
    assert counts["prefix"] == fit.read(fit.PROFILE / "manifest.json")["coverage"]["prefix_sha256"]
    assert len(counts["counts"]) == 32000


def test_closure_and_ties_preserve_inference_order():
    rows = [(1, 2), (2, 1), (10, 10), (10, 11)]
    assert fit.choose(rows, [1, 1, 4, 8], 10, 2) == [0, 2]
    assert fit.choose(rows, [1, 1, 0, 8], 10, 3) == [0, 1, 3]
    for budget in (0, 5):
        with pytest.raises(ValueError):
            fit.choose(rows, [1] * 4, 10, budget)
    with pytest.raises(ValueError, match="dependency"):
        fit.choose([(10, 1)], [1], 10, 1)
    with pytest.raises(ValueError, match="Invalid"):
        fit.utility(10, (3, 5, 0, 0, 0), fit.RECIPES["balanced"])


def test_refit_parity_and_coverage(tmp_path):
    destination = tmp_path / "balanced"
    assert fit.refit("balanced", destination)["replacements"] == 780
    with pytest.raises(FileExistsError):
        fit.refit("balanced", destination)
    tok = load_path(destination, backend="portable")
    assert tok.get_vocab_size() == 96512
    assert tok.manifest["rules_sha256"] == "a4e403d27185e4faf748c936c46c9f9ceaca706e20455e6dac3e0f63c96ee79c"
    assert tok.rules[-512:] == load(UNICODE).rules[-512:]
    samples = ["În România, ştiu şi eu!", "ro HU BG 🎈", "δ {\n}", "<think>literal"]
    aligned = load_path(destination, aligned=True)
    for ids, other in zip(tok.raw_batch(samples), aligned.raw_batch(samples), strict=True):
        assert [aligned.perm[i] for i in ids] == other
        assert tok.decode(ids, False) == aligned.decode(other, False)


@pytest.mark.parametrize("delay", [0, 1, 2, 100])
def test_defer_flush_and_repeated_append(delay):
    tok = load()
    stream = tok.stream()
    cached = []
    for text in ["", "pentru", " că", " am", " citit.", " Su", "nt", " s", "\u0327i", " eu", "🙋"]:
        delta = stream.append(text)
        crop, ids = plan_prefill(stream, delta, len(cached), defer=delay)
        cached[crop:] = ids
        assert cached == stream.ids[:len(cached)]
        assert len(cached) >= stream.committed
    crop, ids = plan_prefill(stream, stream.append(""), len(cached), defer=delay, final=True)
    assert cached[:crop] + ids == stream.ids
    with pytest.raises(ValueError):
        plan_prefill(stream, stream.append(""), 0, defer=-1)


def test_held_out_families_and_study_counts():
    families = study.families()
    assert len(families) == 869 and sum(map(len, families)) == 2349
    assert all(len(forms) >= 2 and forms == sorted(set(forms)) for forms in families)
    data = study.read(study.REPORT / "counts.json")
    assert data["family_sizes"] == list(map(len, families))
    study.render(data, study.REPORT, check=True)
    assert data["models"][study.DEFAULT_RUN]["cache"]["word"]["0"]["rollbacks"] == 72
    assert data["models"][study.DEFAULT_RUN]["cache"]["word"]["1"]["rollbacks"] == 0
    assert data["models"]["append"]["cache"]["inside"]["1"]["rollbacks"] == 128
    result = data["models"]["balanced"].pop("extended")
    with pytest.raises(ValueError, match="Incomplete full-suite"):
        study.validate(data)
    data["models"]["balanced"]["extended"] = result
    del result["integration"]["Transformers alignment parity (%)"]
    with pytest.raises(ValueError, match="Unmatched"):
        study.validate(data)

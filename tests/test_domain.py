"""Independent byte, budget, provenance, initialization and pilot checks."""

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import pytest

from rai_superbpe.domain import DomainTokenizer, PILOT_TERMS, load_domain
from training.domain_fit import candidates
from training.domain_prepare import HASHES, TECHNICAL_EVAL, TEMPLATES, TERMS

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/domain"


@pytest.fixture(scope="module")
def pilot():
    return load_domain()


def test_proxy_and_independent_checks():
    assert tuple(TERMS) == PILOT_TERMS
    assert len(TEMPLATES) == 4 and len(TECHNICAL_EVAL) == 12
    checks = json.loads((ROOT / "data/domain/holdout.json").read_bytes())
    assert len(set(TECHNICAL_EVAL + checks["new_context"] + checks["other_technical"])) == 40
    for term in TERMS:
        assert sum(term in t for t in checks["new_context"]) == 2
        assert all(term not in t for t in checks["other_technical"])


def test_literal_whole_words(pilot):
    term = TERMS[0]
    hit = pilot.cutoff
    for text in (term, f"{term}!", f"🙂{term}", f"({term})", f"{term}-azi"):
        assert hit in pilot.encode(text).ids
    for text in ("", term + "ui", term + "_a", "ă" + term, term + "2", term + "\u0301",
                 "\u200d" + term, term.upper(), "a_" + term, "中" + term):
        assert pilot.encode(text).ids == pilot.base.raw_batch([text])[0]
    texts = ["", "Şţ s\u0326\tā🍏", "  " + term, "<|im_start|>" + term + "\x00", "\r\n" + term]
    for text, ids in zip(texts, pilot.raw_batch(texts), strict=True):
        assert pilot.decode(ids) == text
        assert all(i >= 128 for i in ids)
    assert pilot.decode([0], skip_special_tokens=False) == "<|begin_of_text|>"
    with pytest.raises(ValueError):
        pilot.decode([-1])


def test_old_ids_and_composition(pilot):
    assert pilot.get_vocab_size() == 96519
    assert pilot.base.get_vocab().items() <= pilot.get_vocab().items()
    for i, word in enumerate(TERMS, pilot.cutoff):
        assert pilot.encode(word).ids == [i]
        assert pilot.token_to_id(pilot.id_to_token(i)) == i
        assert pilot.base.decode(pilot.components[i - pilot.cutoff]) == word
    with pytest.raises(ValueError):
        DomainTokenizer(pilot.base, [TERMS[0]] * 2)
    with pytest.raises(ValueError):
        DomainTokenizer(pilot.base, ["două cuvinte"])


def test_initialize_only_new_rows(pilot):
    torch = pytest.importorskip("torch")
    weights = torch.arange(2 * pilot.get_vocab_size(), dtype=torch.float32).reshape(-1, 2)
    old = weights[:pilot.cutoff].clone()
    pilot.initialize_embeddings(weights)
    assert torch.equal(weights[:pilot.cutoff], old)
    for i, pieces in enumerate(pilot.components, pilot.cutoff):
        assert torch.equal(weights[i], old[pieces].mean(0))


def test_guarded_overlay_and_fitted_support(pilot):
    path = REPORT / "vocab.json"
    spec = json.loads(path.read_bytes())
    assert len(set(spec["terms"])) == len(spec["support"]) == 4096
    assert all(3 <= docs <= freq and n >= 2 for _, docs, freq, n in spec["support"])
    assert Counter(row[0] for row in spec["support"][:256]) == {
        "code": 64, "technical": 64, "morphology": 64, "mixed": 64
    }
    tok = load_domain(path, budget=257)
    assert tok.get_vocab_size() == 96512 + 257
    texts = TECHNICAL_EVAL + ["🙂" + term + " !" for term in tok.terms] + ["", "\r\n a\u0301"]
    for text, ids, old in zip(texts, tok.raw_batch(texts), pilot.base.raw_batch(texts), strict=True):
        assert tok.decode(ids) == text
        assert len(ids) <= len(old)
        if ids != old:
            assert len(ids) < len(old)
    assert tok.additions[" " + TERMS[0]] in tok.encode(" " + TERMS[0]).ids
    for bad in (255, 4097):
        with pytest.raises(ValueError):
            load_domain(path, budget=bad)


def test_discovery_uses_training_document_support(pilot):
    rows = [("code", "myFastBuffer_X " + " oneRareWord_X" * 10)] + [("code", "myFastBuffer_X")] * 2
    choices = list(candidates(pilot.base, rows, {}))
    assert len(choices) == 1
    assert choices[0][:4] == ("myFastBuffer_X", "code", 3, 3)


def test_matched_runs_and_pooled_bytes():
    report = json.loads((REPORT / "rai150m.json").read_bytes())
    assert HASHES.items() <= report["hashes"].items()
    assert sum(report["transfer"][k] for k in ("copied", "retokenized", "byte_fallback")) == 96512
    assert len(report["runs"]) == 8
    for seed, size in ((12, 195583), (42, 196748)):
        runs = [r for r in report["runs"] if r["seed"] == seed]
        assert {r["arm"]: r["active_rows"] for r in runs} == {
            "rai": 96000, "plus7": 96007, "unicode": 96512, "domain": 96519
        }
        rng = random.Random(seed)
        groups = [rng.sample(range(5888), 8) for _ in range(240)]
        assert {r["order_sha256"] for r in runs} == {hashlib.sha256(json.dumps(groups).encode()).hexdigest()}
        for r in runs:
            assert r["parameters"] == 240421888
            assert r["train_bytes"] == size and r["train_rows"] == 1920
            assert r["padded_positions"] == 245760
            for metrics in (r["before"], r["after"]):
                assert metrics["technical"]["bytes"] == 842
                assert metrics["general"]["rows"] == 240
                for item in metrics.values():
                    assert math.isclose(item["bpb"], item["nll_nats"] / math.log(2) / item["bytes"])
                assert math.isclose(metrics["general"]["nll_nats"],
                                    sum(metrics[d]["nll_nats"] for d in ("books", "forums", "legal", "news", "wiki")))


def test_benchmark_counts():
    report = json.loads((REPORT / "compression.json").read_bytes())
    assert report["vocabulary_sha256"] == hashlib.sha256((REPORT / "vocab.json").read_bytes()).hexdigest()
    results = report["results"]
    for k in ("domain256", "domain512", "domain1024", "domain2048", "domain4096"):
        for name, result in results[k].items():
            assert result["longer_rows"] == 0
            assert result["tokens"] <= results["unicode"][name]["tokens"]
            assert result["hits"] >= result["hit_rows"] and result["hits"] >= result["active_additions"]


def test_transfer_map_and_frozen_source(pilot):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from rai_superbpe import MODELS
    from training.domain_pilot import digest, original, transfer, transfer_map

    report = json.loads((REPORT / "rai150m.json").read_bytes())
    folder = MODELS / "ro70-baseline"
    assert digest(folder / "tokenizer.json") == report["hashes"]["tokenizer.json"]
    baseline, extended = original(folder)
    assert extended.get_vocab_size() == 96007
    mapping, counts = transfer_map(baseline, pilot.base)
    assert counts == report["transfer"]
    assert mapping[:128] == [[i] for i in range(128)]
    weights = torch.tensor([[2.0], [8.0], [0.0]])
    transfer(weights, [[1], [0], [0, 1]])
    assert weights.tolist() == [[8.0], [2.0], [5.0]]

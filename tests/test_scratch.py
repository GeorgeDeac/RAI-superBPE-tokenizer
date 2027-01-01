"""Verify matched training, masked vocabulary and CPU-only score replay."""
from __future__ import annotations

import pytest

from benchmarks import scratch
from benchmarks.common import read
from benchmarks.parallel import read_counts


def test_fresh_shared_weights_and_masked_gradient():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.27")
    from training.scratch import Qwen3Config, fingerprint, fresh

    def decoder(seed, active):
        config = Qwen3Config(vocab_size=136, num_hidden_layers=1, hidden_size=16,
                             intermediate_size=32, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8, tie_word_embeddings=True)
        return fresh(config, seed, active)

    short, full = decoder(42, 132), decoder(42, 136)
    assert fingerprint(short) == fingerprint(full) != fingerprint(decoder(73, 132))
    ids = torch.tensor([[0, 128, 129]])
    logits = short(ids, use_cache=False).logits
    expected = full(ids, use_cache=False).logits
    assert torch.equal(logits[..., :132], expected[..., :132])
    assert torch.isneginf(logits[..., 132:]).all()
    targets = torch.tensor([128, 129, 130])
    loss = torch.nn.functional.cross_entropy(logits[0], targets)
    assert torch.allclose(loss, torch.nn.functional.cross_entropy(expected[0, :, :132], targets))
    loss.backward()
    grad = short.lm_head.weight.grad
    assert grad[:132].abs().sum() > 0 and not torch.count_nonzero(grad[132:])
    with pytest.raises(ValueError):
        decoder(42, 137)


def test_equal_byte_replay():
    data = read_counts(scratch.REPORT / "scores.json.gz")
    summary = scratch.summarize(data)
    assert summary == read(scratch.REPORT / "summary.json")
    assert summary["protocol"]["inputs"]["train"]["nbytes"] == 1571728
    assert all(r["qa"]["n"] == 1152 for r in summary["runs"].values())
    for arm, ref in [("unicode", "rai"), ("balanced", "rai"), ("balanced", "unicode")]:
        model = summary["models"][arm]
        delta = model["vs_" + ref]["original"]["delta_bpb"]
        assert delta == pytest.approx(model["mean_bpb"] - summary["models"][ref]["mean_bpb"])


@pytest.mark.parametrize("damage", ["seed", "weights", "order", "score", "answer", "missing", "tokenizer"])
def test_reject_unmatched_runs(damage):
    data = read_counts(scratch.REPORT / "scores.json.gz")
    run = data["balanced-73"]
    if damage == "seed":
        run["initial_sha256"] = data["rai-42"]["initial_sha256"]
    elif damage == "weights":
        run["trained_sha256"] = run["initial_sha256"]
    elif damage == "order":
        run["curve"][0]["nbytes"] -= 1
        run["curve"][1]["nbytes"] += 1
    elif damage == "score":
        run["metrics"]["web"]["rows"][0]["bits"] += 1
    elif damage == "answer":
        run["answers"][0]["raw"] = "private"
    elif damage == "missing":
        del data["unicode-42"]
    else:
        run["tokenizer_sha256"] = data["unicode-73"]["tokenizer_sha256"]
    with pytest.raises(ValueError):
        scratch.summarize(data)

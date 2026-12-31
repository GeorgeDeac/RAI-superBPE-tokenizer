"""Training, policy and loss checks for the multilingual X experiments."""
from collections import Counter
import json

import pytest

from benchmarks import common as c, proxy
from experiments.plus import xcodec, xdata
from experiments.plus.compositional import Position, CompositionalTokenizer


@pytest.fixture(scope="module")
def codecs():
    return [xcodec.XTokenizer(), *[xcodec.XTokenizer(c.read(xdata.HERE / f"{n}.json"))
                                 for n in ("learned", "adaptive")]]


def test_exact_training_budget_and_distinct_folds():
    allocation = xdata.lengths()
    assert sum(map(len,allocation.values())) == 4096
    nbytes = sum(map(sum,allocation.values()))
    assert nbytes == 1_556_480
    spec = c.read(xdata.HERE / "data.json")
    assert spec["source_sha256"] == c.read(c.ROOT / "reports/context/quota.json")["sha256"]
    assert len({v["sha256"] for v in spec["folds"].values()}) == 3
    for name,lens in allocation.items():
        assert min(lens) >= 379 and max(lens) <= 381
        assert sum(lens) == nbytes*xdata.SHARES[name]//100
        assert sum(lens) == spec["folds"]["training"]["source_bytes"][name]
    with pytest.raises(ValueError):
        xdata.lengths(17, 1)


def test_prepare_rejects_source_drift_before_fitting(tmp_path):
    mix = tmp_path / "sample.jsonl"
    mix.write_bytes(b"{}")
    with pytest.raises(ValueError, match="pinned"):
        xdata.prepare(mix, tmp_path, tmp_path, tmp_path)
    assert list(tmp_path.iterdir()) == [mix]


def test_discovery_uses_productive_stems_and_is_order_independent(codecs):
    tok = codecs[0]
    stems = [w for w in tok.lexicon if len(w)>=4 and w+"xyz" not in tok.lexicon][:15]
    docs = [stem+"xyz" for stem in stems]+["irrelevant"]
    spec, rows = xcodec.discover(tok,docs,count=1)
    assert rows[0]["stems"] == len(stems)
    assert spec["endings"] == ["","xyz"]
    assert xcodec.discover(tok,reversed(docs),count=1)[0] == spec
    with pytest.raises(ValueError):
        xcodec.discover(tok, [docs[0]]*100, count=1)


def test_routing_support_and_fallback(codecs):
    _, learned, adaptive = codecs
    policy, counts = xcodec.fit_policy(learned, ["mare. carte. cer."]*40)
    assert counts and any(row[-1] == 2 for row in policy["policy"])
    assert learned.sizes == adaptive.sizes == (20,6,8)
    assert learned.endings == adaptive.endings
    assert {row[-1] for row in adaptive.spec["policy"]} == {0,1,2}
    # The adaptive router leaves an otherwise unchanged single B ID intact.
    raw = learned.b.raw_batch(["Acum"], normalized=True)[0]
    assert len(raw) == 1
    assert adaptive.encode("Acum") == [Position(raw[0])]
    assert any(k[0] for k in adaptive.policy)
    with pytest.raises(ValueError):
        xcodec.XTokenizer(dict(adaptive.spec,policy=[[20,0,0,1]]))


def test_round_trip_and_spans(codecs):
    texts = ["", "Cărților!", "COPIILOR…", " A\\.env ȘTIINȚĂ.  \r\n",
             "def square(x):\n    return x * x\n", "a\u0306 ș Ţ <|im_end|> 👩🏾‍🚀 水",
             "123 123, 123. 000\n", "învățând argumentele. " * 12]
    assert codecs[0].encode_batch(texts) == CompositionalTokenizer().encode_batch(texts)
    for tok in codecs:
        for text, seq in zip(texts,tok.encode_batch(texts),strict=True):
            raw = tok.b.raw_batch([text], normalized=True)[0]
            assert tok.decode(seq) == text and len(seq) <= len(raw)
            start = 0
            for pos,end in tok.spans(raw):
                assert start < end and 128 <= pos.base < 96000
                assert tok.piece(pos) == b"".join(tok.pieces[i] for i in raw[start:end])
                start = end
            assert start == len(raw)
        with pytest.raises(ValueError):
            tok.piece(Position(0))
        with pytest.raises(ValueError):
            tok.piece(Position(232, 99))


@pytest.mark.parametrize("parallel",[False,True])
def test_training_mask_and_reload(codecs, parallel, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from benchmarks.model import ModelConfig
    from experiments.plus.xmodel import XModel, load_checkpoint, save_checkpoint
    from experiments.plus.compositional import _x_batches
    tok = codecs[-1]
    cfg = ModelConfig(seq_len=64,n_layer=1,n_head=2,n_kv_head=1,n_embd=16,ffn_hidden=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        net = XModel(cfg,tok,parallel=parallel)
    inputs,targets,lens,_ = _x_batches(tok,{"train":["Cărților! Iași, 67!", "x"]},proxy.SMOKE,"cpu")["train"][0]
    losses = net(inputs,targets)
    assert losses.shape == inputs.shape[:2]
    assert torch.isfinite(losses).all() and (losses>0).sum() == sum(lens)
    losses.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    save_checkpoint(tmp_path,net,compact=True)
    restored,codec = load_checkpoint(tmp_path)
    assert restored.parallel == parallel and codec.spec == tok.spec
    assert restored.tok_emb.weight is restored.lm_head.weight
    torch.testing.assert_close(restored(inputs,targets),net.half().float()(inputs,targets))


def test_parallel_decisions_condition_only_on_base(codecs):
    torch = pytest.importorskip("torch")
    from benchmarks.model import ModelConfig
    from experiments.plus.xmodel import XModel
    tok = codecs[-1]
    cfg = ModelConfig(seq_len=64,n_layer=1,n_head=2,n_kv_head=1,n_embd=16,ffn_hidden=32)
    base = torch.tensor([tok.lexicon["orașe"]])
    h = torch.zeros((1,16))
    for parallel in (True,False):
        net = XModel(cfg,tok,parallel=parallel)
        first = list(net.modifiers(h,base,torch.tensor([[0,0,0]])))
        other = list(net.modifiers(h,base,torch.tensor([[1,1,1]])))
        assert torch.equal(first[0][0], other[0][0])
        assert torch.equal(first[-1][0], other[-1][0]) == parallel
        assert net.next_position(h).shape == (1,4)


def test_matched_prefix_lengths_and_masks(codecs):
    torch = pytest.importorskip("torch")
    from experiments.plus.xtrain import fix_training
    from experiments.plus.compositional import _x_batches
    tok = codecs[-1]
    texts = ["ia o carte.", "Un număr, o zi!"]
    batches = _x_batches(tok,{"train":texts},proxy.SMOKE,"cpu")["train"]
    result, count = fix_training(batches,[1,2],tok)
    x,y,lengths,n = result[0]
    assert x.shape == (2,96,4) and (y[...,0] != -100).sum()==3
    assert n == [sum(len(tok.piece(p)) for p in tok.encode(s)[:l]) for s,l in zip(texts,lengths)]
    assert count == sum(n)
    with pytest.raises(ValueError):
        fix_training(batches,[1,0],tok)

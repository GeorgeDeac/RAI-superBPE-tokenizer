"""Reversibility and neural semantics of the isolated SuperBPE+ X branch."""
import math

import pytest

from experiments.plus import compositional as x


@pytest.fixture(scope="module")
def tok():
    return x.CompositionalTokenizer()


def test_literal_bytes_and_span_boundaries():
    tok = x.CompositionalTokenizer(normalization="literal")
    texts = [
        "", " ", "Ştiinţă s\u0326 t\u0327 ă a\u0306", "💡👩🏽‍💻👏 中文 日本語",
        "\x00\t  \r\n...", tok.b.id_to_token(0) + tok.b.id_to_token(1),
        "Iași-Arad și-a luat 000 108 999, Țara? România!", "S.A. aBcD. Bineînțeles…",
    ]
    assert tok.encode_batch([]) == []
    seen = {}
    for text, encoded in zip(texts, tok.encode_batch(texts), strict=True):
        assert tok.decode(encoded) == text
        assert tok.encode(text) == encoded
        ids = tok.b.raw_batch([text], normalized=True)[0]
        assert len(encoded) <= len(ids)
        start = 0
        for pos, (found, end) in zip(encoded, tok.spans(ids), strict=True):
            assert pos == found and pos.base >= 128 and start < end
            raw = b"".join(tok.pieces[i] for i in ids[start:end])
            assert seen.setdefault(pos, raw) == raw == tok.piece(pos)
            start = end
        assert start == len(ids)


def test_unicode_extensions_and_explicit_legacy_layout(tok):
    legacy = x.CompositionalTokenizer(base_name=x.B96)
    assert tok.base_name == x.DEFAULT and len(tok.pieces) == 96_512
    assert len(legacy.pieces) == 96_000
    assert tok.encode("Cărților!") == legacy.encode("Cărților!")
    assert len(legacy.encode(" Č")) == 2
    covered, = tok.encode(" Č")
    assert covered.base >= 96_000
    assert all(tok.complete[i] for i in range(96_000, 96_512))
    with pytest.raises(ValueError):
        legacy.piece(covered)


def test_composition_reuses_stems_and_endings(tok):
    forms = [" cărți", " cărțile", "Cărților!", " CĂRȚILOR?", " orașelor"]
    rows = tok.encode_batch(forms)
    assert all(len(row) == 1 for row in rows)
    assert [tok.decode(row) for row in rows] == forms
    stem, article, title, upper, other = (row[0] for row in rows)
    assert stem.base == article.base == title.base == upper.base != other.base
    assert x.ENDINGS[article.ending] == "le"
    assert title.ending == upper.ending == other.ending == x.ENDINGS.index("lor")
    assert x.SHAPES[title.shape] == "bare_initial"
    assert x.SHAPES[upper.shape] == "upper"
    assert x.MARKS[title.mark] == "!"
    assert len(tok.b.raw_batch([forms[2]])[0]) > 1
    # Aliases are possible in the reverse direction, but both tuples decode exactly.
    direct = x.Position(tok.b.raw_batch([forms[1]])[0][0])
    assert direct != article and tok.piece(direct) == tok.piece(article)


def test_illegal_positions(tok):
    number = tok.b.raw_batch(["123"])[0][0]
    for pos in [x.Position(0), x.Position(-1), x.Position(len(tok.pieces)), x.Position(number, 1),
                x.Position(number, shape=1), x.Position(number, mark=-1),
                x.Position(number, mark=len(x.MARKS))]:
        with pytest.raises(ValueError):
            tok.piece(pos)
    with pytest.raises(ValueError):
        list(tok.spans([0]))


@pytest.fixture
def model(tok):
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            cfg = x.ModelConfig(vocab_size=len(tok.pieces), seq_len=16, n_layer=1,
                                n_embd=16, n_head=2, n_kv_head=1, ffn_hidden=32)
            yield x.CompositionalLM(cfg, tok)
    finally:
        torch.set_num_threads(previous)


def test_additive_inputs_and_joint_nll(tok, model):
    import torch

    group = x._x_batches(tok, {"tiny": ["Cărților! orașelor", "123"]}, x.proxy.SMOKE, "cpu")
    inputs, targets, lengths, nbytes = group["tiny"][0]
    assert lengths == [2, 1] and nbytes == [len("Cărților! orașelor".encode()), 3]
    assert inputs[0, 0].tolist() == [0] * 4
    assert inputs[0, 1].tolist() == targets[0, 0].tolist()
    assert model.lm_head.weight is model.tok_emb.weight
    added = model.tok_emb(inputs[..., 0])
    for i, emb in enumerate(model.features, 1):
        assert emb.weight[0].count_nonzero() == 0
        added = added + emb(inputs[..., i])
    torch.testing.assert_close(added, model.embed(inputs))
    loss = model(inputs, targets)
    assert torch.isfinite(loss).all()
    assert (loss > 0).sum() == sum(lengths)
    assert torch.equal(loss[targets[..., 0] == -100], torch.zeros_like(loss[targets[..., 0] == -100]))
    h = model.hidden(inputs)
    base = targets[..., 0].clamp_min(0)
    logits = model.lm_head(h)
    # First position is a compound. Independently evaluate its four log probabilities.
    manual = logits[0, 0].log_softmax(-1)[base[0, 0]]
    prefix = model.tok_emb(base[0, 0])
    for i, head in enumerate(model.heads, 1):
        lp = head(h[0, 0] + torch.nn.functional.layer_norm(prefix, (16,))).log_softmax(-1)
        manual = manual + lp[targets[0, 0, i]]
        prefix = prefix + model.features[i-1](targets[0, 0, i])
    torch.testing.assert_close(loss[0, 0], -manual)
    loss.sum().backward()
    for module in [model.tok_emb, *model.features, *model.heads]:
        grad = module.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_conditional_chain_and_greedy_generation(tok, model):
    import torch

    item = tok.encode("Cărților!")[0]
    h = torch.zeros(1, model.cfg.n_embd)
    base = torch.tensor([item.base])
    a = torch.tensor([item[1:]])
    b = a.clone()
    b[:, 0] = 0
    first = list(model.modifiers(h, base, a))
    second = list(model.modifiers(h, base, b))
    torch.testing.assert_close(first[0][0], second[0][0])
    assert not torch.equal(first[1][0], second[1][0])
    assert not torch.equal(first[0][0], next(model.modifiers(h, torch.tensor([tok.lexicon["orașe"]])))[0])

    # Make the preferred base a control, next an incomplete fragment, then a word.
    # Generation must skip the first two and feed each predicted field forward.
    fragment = next(i for i in range(128, len(tok.pieces)) if not tok.complete[i])

    def force_base(_module, _inputs, logits):
        logits.fill_(-10)
        logits[:, 0], logits[:, fragment], logits[:, item.base] = 10, 9, 8
        return logits

    model.lm_head.register_forward_hook(force_base)
    with torch.no_grad():
        for head, value in zip(model.heads, item[1:], strict=True):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[value] = 10
    prompt = tok.encode("🍃 ")
    out = model.generate(prompt, 2)
    assert out == prompt + [item, item]
    assert tok.decode(out) == "🍃 Cărților!Cărților!"


def test_joint_checkpoint_reload(tok, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    samples = {d + s: ["Iași!"] for d in (*x.common.PUBLIC, "web") for s in ("", "_plain")}
    samples["train"] = ["Cărților!"]
    groups = x._x_batches(tok, samples, x.proxy.SMOKE, "cpu")
    config = x.ModelConfig(vocab_size=len(tok.pieces), seq_len=16, n_layer=1,
                           n_embd=16, n_head=2, n_kv_head=1, ffn_hidden=32)
    with torch.random.fork_rng(devices=[]):
        run, windows = x._trial("X", groups, 42, tok, config, "cpu", save_dir=tmp_path)
    assert run["checkpoint_sha256"] == x.common.sha(tmp_path / "X-42.safetensors")
    assert len(windows["public_web"]) == 4
    assert math.isfinite(run["bpb"]["public_web"])


@pytest.mark.parametrize("filename", ["x-proxy.json", "x-proxy-large.json"])
def test_coverage_and_matched_proxy_reports(filename):
    data = x.common.read(x.DEST / "x-coverage.json")
    total = data["public"]
    archived = x.common.read(x.common.ROOT / "reports/public.json")["models"][data["tokenizer"]]
    assert total["inputs"] == 3126 and total["b_positions"] == archived["tokens"]
    assert total["x_positions"] == sum(d["x_positions"] for d in data["domains"].values())
    assert data["observed_feature_tuples"] >= data["distinct_span_bytes"]
    assert set(data["bases_per_ending"]) == set(x.ENDINGS[1:])
    for d in [total, *data["domains"].values(),
              *(p[lang] for p in data["parallel"].values() for lang in ("ro", "en"))]:
        assert d["feature_collisions"] == d["round_trip_failures"] == d["span_mismatches"] == 0
        assert d["lexical_savings"] + d["mark_savings"] == d["b_literal_positions"] - d["x_positions"]
        assert d["shorter"] + d["same"] + d["longer"] == d["inputs"]
    report = x.common.read(x.DEST / filename)
    assert report["config"]["vocab_size"] == x.BASE_VOCABS[report["tokenizer"]]
    assert report["inputs"] == x.common.read(x.common.EXPERIMENT / "proxy.json")["inputs"]
    b, candidate = (report["models"][key] for key in ("B", "X"))
    for arm in (b, candidate):
        assert [r["seed"] for r in arm["runs"]] == [42, 73]
        for run in arm["runs"]:
            assert run["train_ce"][-1]["step"] == 256
            assert math.isfinite(run["bpb"]["public_web"])
            n = {d: report["inputs"][d]["nbytes"] for d in (*x.common.PUBLIC, "web")}
            pooled = sum(run["bpb"][d] * length for d, length in n.items()) / sum(n.values())
            assert pooled == pytest.approx(run["bpb"]["public_web"])
    delta = candidate["mean_bpb"]["public_web"] - b["mean_bpb"]["public_web"]
    assert delta == pytest.approx(report["x_minus_b"]["public_web"]["delta_bpb"])

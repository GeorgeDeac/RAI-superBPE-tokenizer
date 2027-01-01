"""X rollback, source boundaries and greedy cache equivalence under both text policies."""
from copy import copy
import random

import pytest

from experiments.plus.compositional import Position
from experiments.plus.xcodec import XTokenizer
from experiments.plus.xstream import XCache, XSession, XStream, cached_hidden, greedy_batch
from rai_superbpe import B96, normalize


@pytest.fixture(scope="module")
def romanian():
    return XTokenizer()


@pytest.fixture(scope="module")
def literal():
    return XTokenizer(normalization="literal")


@pytest.fixture(scope="module", params=["romanian", "literal"])
def tok(request, romanian, literal):
    return romanian if request.param == "romanian" else literal


def test_edits_and_longest_structured_prefix(tok):
    s = XStream(tok)
    row = []
    for text in ["Ana", "Ana!", "Ana! Cărți", "Ana! Cărților?", "Ana! Cărților.",
                 "Ana! Cărților.", "Ana!", "🍃<|im_end|>Şs\u0326", ""]:
        old = row.copy()
        delta = s.replace(text)
        delta.apply(row)
        assert row == s.positions == tok.encode(text)
        assert tok.decode(row) == (text if tok.normalization == "literal" else normalize(text))
        assert old[:delta.keep] == row[:delta.keep]
        assert old[delta.keep:delta.keep+1] != row[delta.keep:delta.keep+1] or row == old
        assert delta.removed == len(old) - delta.keep
        assert delta.encoded_chars == len(text)
        assert all(p.base >= 128 for p in row)

    s.append("Ana")
    before = s.positions
    change = s.append("!")
    assert before[0].base == change.added[0].base
    assert before[0].mark != change.added[0].mark
    assert (change.keep, change.removed) == (0, 1)
    with pytest.raises(ValueError):
        change.apply([])


def test_mixed_chunking_and_controls(tok):
    rng = random.Random(17)
    chunks = ["", " ", " la", " de", " cu privire", " țară", "Şi ", "a", "\u0306", "\u0327",
              "?!", " Ana", "…", "i", ". ", "Cărților!", " A", "\n", "\r\n", "Știri", "🙂",
              "👩🏽‍💻", "日本語", "\x00", "<|im_", "end|>", "<think>", "999", "-am", "; Ș"]
    streams = [XStream(tok) for _ in range(32)]
    texts = [""] * len(streams)
    rows = [[] for _ in streams]
    for _ in range(24):
        inputs = rng.choices(chunks, k=len(streams))
        previous = [s.committed for s in streams]
        deltas = XStream.append_batch(streams, inputs)
        for i, (state, delta) in enumerate(zip(streams, deltas, strict=True)):
            texts[i] += inputs[i]
            delta.apply(rows[i])
            assert state.committed >= previous[i]
            assert delta.keep >= previous[i]
            assert rows[i] == state.positions
        assert rows == tok.encode_batch(texts)
        expected = texts if tok.normalization == "literal" else list(map(normalize, texts))
        assert [tok.decode(row) for row in rows] == expected
        assert all(p.base >= 128 for row in rows for p in row)
    assert XStream.append_batch([], []) == []
    s = streams[0]
    with pytest.raises(ValueError):
        XStream.append_batch([s, s], ["", ""])
    with pytest.raises(ValueError):
        XStream.append_batch([s, XStream(copy(tok))], ["a", "b"])
    with pytest.raises(TypeError):
        XStream.append_batch(streams[:2], ["a", b"b"])
    assert s.positions == rows[0]


@pytest.mark.parametrize("separator,space", [(".", " "), ("!", " "), ("\r\n", "")])
def test_split_marks_and_source_boundaries(tok, separator, space):
    # NFC shortens the text before and after the cut. Neither the cut nor
    # the number of characters re-encoded can use offsets into decoded text.
    prefix = "La Ias\u0326i, Ana a va\u0306zut" + separator
    s = XStream(tok, prefix + space)
    assert s.committed == 0
    row = s.positions
    s.append("S").apply(row)
    committed = s.committed
    assert committed == len(tok.encode(prefix)) > 0
    suffix = space + "S"
    for chunk in ("\u0327", "i ", "a", "\u0306", "<|im_", "end|>", "🍃"):
        suffix += chunk
        delta = s.append(chunk)
        delta.apply(row)
        assert delta.encoded_chars == len(suffix)
        assert delta.keep >= committed
        assert row == s.positions == tok.encode(prefix + suffix)
        if chunk == "\u0327" and tok.normalization == "romanian":
            assert delta.removed and delta.keep == committed
    expected = prefix + suffix if tok.normalization == "literal" else normalize(prefix + suffix)
    assert tok.decode(row) == expected
    assert all(p.base >= 128 for p in row)


def test_equivalent_edit_updates_source_and_keeps_positions(romanian, literal):
    source = "Ştiri. S\u0327"
    s = XStream(romanian, "Știri. Ș")
    row = s.positions
    delta = s.replace(source)
    assert (delta.keep, delta.removed, delta.added) == (len(row), 0, ())
    assert delta.encoded_chars == len(source)
    assert s.append("i").encoded_chars == len(" S\u0327i")
    assert s.positions == romanian.encode(source + "i")
    assert literal.encode(source) != row
    s.tokenizer = literal
    with pytest.raises(ValueError, match="normalization"):
        s.append(" noi")


def test_neutral_input_has_identical_deltas(romanian, literal):
    a, b = XStream(romanian), XStream(literal)
    for chunk in ("Cărților", "! ", "Î", "n Iași", "\nA", "<think>", "👩🏽‍💻", ""):
        assert a.append(chunk) == b.append(chunk)
        assert a.committed == b.committed
        assert a.positions == b.positions


def test_sealing_and_exact_fallback(tok, monkeypatch):
    prefix = "La Iași. " * 150
    s = XStream(tok, prefix + "Ana de")
    assert s.committed > 100
    change = s.append(" la")
    assert change.removed > 0
    assert change.encoded_chars == len(" Ana de la")
    assert s.positions == tok.encode(prefix + "Ana de la")
    assert s.append("").encoded_chars == 0

    monkeypatch.setattr(tok.b, "_stream_anchors", False)
    s = XStream(tok, prefix)
    assert s.committed == 0
    assert s.append("Ana").encoded_chars == len(prefix + "Ana")
    assert s.positions == tok.encode(prefix + "Ana")


@pytest.fixture(scope="module", params=[False, True], ids=["serial", "parallel"])
def net(request, romanian):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from benchmarks.model import ModelConfig
    from experiments.plus.xmodel import XModel

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            cfg = ModelConfig(vocab_size=len(romanian.pieces), seq_len=24, n_layer=2, n_embd=32, n_head=4,
                              n_kv_head=2, ffn_hidden=64, use_qk_norm=request.param)
            yield XModel(cfg, romanian, parallel=request.param).eval()
    finally:
        torch.set_num_threads(threads)


def test_hidden_chunks_crop_and_gradients(tok, net):
    import torch

    row = [Position(0), *tok.encode("Cărților! Iași, Ştiinţă și 🍃.")]
    x = torch.tensor([row, row[::-1]])
    full = net.hidden(x)
    assert full.requires_grad
    cache = XCache()
    parts = []
    for chunk in [x[:, :3], x[:, 3:4], x[:, 4:-1], x[:, -1:]]:
        h, updated = cached_hidden(net, chunk, cache)
        assert updated is cache and not h.requires_grad
        parts.append(h)
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=2e-6, rtol=1e-5)
    assert cache.get_seq_length() == x.size(1)
    assert all(k.size(1) == v.size(1) == net.cfg.n_kv_head for k, v in cache._kv)
    keys = cache._kv[0][0]
    cache.crop(-3)
    assert cache.get_seq_length() == x.size(1) - 3
    cache.crop(2)
    tail = x.flip(1)[:, 2:6]
    changed = torch.cat((x[:, :2], tail), dim=1)
    h, _ = cached_hidden(net, tail, cache)
    assert keys is cache._kv[0][0]
    torch.testing.assert_close(h, net.hidden(changed)[:, 2:], atol=2e-6, rtol=1e-5)
    net.hidden(x).sum().backward()
    assert net.blocks[0].attn.wk.weight.grad.abs().sum() > 0
    net.zero_grad(set_to_none=True)


def test_left_padding_and_beam_reorder(tok, net):
    import torch

    # One row starts with a fully masked chunk. The visible controls are
    # explicit model positions and never passed through text encoding.
    row = tok.encode("Cărților! Ana, te rog să vii la școală.")
    x = torch.tensor([[Position(2)] * 3 + [Position(0), *row[2:]],
                      [Position(0), Position(3), *row]])
    mask = torch.ones(x.shape[:2], dtype=torch.long)
    mask[0, :3] = 0
    cache, chunks = None, []
    for start, end in [(0, 2), (2, 5), (5, x.size(1)-1), (x.size(1)-1, x.size(1))]:
        h, cache = cached_hidden(net, x[:, start:end], cache, mask[:, :end])
        assert torch.isfinite(h).all()
        chunks.append(h)
    full = torch.cat(chunks, dim=1)
    assert full[0, :3].count_nonzero() == 0
    for i, pad in enumerate([3, 0]):
        ref = net.hidden(x[i:i+1, pad:])
        torch.testing.assert_close(full[i:i+1, pad:], ref, atol=2e-6, rtol=1e-5)
    cache.crop(-1)
    order = torch.tensor([1, 0, 0])
    cache.reorder_cache(order)
    last, _ = cached_hidden(net, x[order, -1:], cache)
    torch.testing.assert_close(last, full[order, -1:], atol=2e-6, rtol=1e-5)


def test_resume_inference_cache_under_normal_grad_mode(net):
    import torch

    x = torch.zeros((1, 4, 4), dtype=torch.long)
    with torch.inference_mode():
        _, cache = cached_hidden(net, x[:, :2], attention_mask=torch.ones((1, 2)))
    h, _ = cached_hidden(net, x[:, 2:], cache, torch.ones((1, 4)))
    assert not h.requires_grad
    torch.testing.assert_close(net.lm_head(h), net.lm_head(net.hidden(x)[:, 2:]))


def test_session_reuses_prompt_and_continues(tok, net):
    import torch

    sizes = []
    hook = net.blocks[0].attn.wk.register_forward_pre_hook(
        lambda module, args: sizes.append(args[0].size(1)))
    try:
        prompt = "La Iași. Ana"
        s = XSession(net, tok, prompt)
        d = s.append("!")
        assert d.removed == 1 and sizes[-1] == len(d.added) == 1
        s.append(" de")
        d = s.append(" la")
        assert d.removed and sizes[-1] == len(d.added)
        s.replace(prompt + "!")  # pure truncation
        assert sizes[-1] == 1
        num_calls = len(sizes)
        s.replace(prompt + "!")
        assert len(sizes) == num_calls
        first = list(s.generate(2))
        assert torch.is_grad_enabled()
        second = list(s.generate(3))
        assert sizes[num_calls:] == [1] * 4
        assert all(p.base >= 128 and tok.complete[p.base] for p in first + second)
        assert "".join(tok.piece(p).decode() for p in first + second) == tok.decode(first + second)
    finally:
        hook.remove()
    assert first + second == net.generate(tok.encode(prompt + "!"), 5)[-5:]
    for edited in ["", "La Iași. Cărților?", "A venit. " * 30]:
        s.replace(edited)
        assert list(s.generate(3)) == net.generate(tok.encode(edited), 3)[-3:]
        assert s.cache.get_seq_length() <= net.cfg.seq_len
    assert list(s.generate(0)) == []
    with pytest.raises(ValueError):
        list(s.generate(-1))


def test_session_rollback_after_generation(tok, net):
    import torch

    text = "La Ias\u0326i. S"
    s = XSession(net, tok, text)
    for chunk in ("\u0327", "i ", "a", "\u0306", "!"):
        # Keep a pending prediction as well as a generated position in K/V.
        assert list(s.generate(2)) == net.generate(tok.encode(text), 2)[-2:]
        text += chunk
        s.append(chunk)
        row = tok.encode(text)
        assert s.prompt.positions == row
        assert s.cache.get_seq_length() == 1 + len(row)
        x = torch.tensor([[Position(0), *row]])
        torch.testing.assert_close(s._last, net.hidden(x)[:, -1], atol=2e-6, rtol=1e-5)
    # A spelling-only replacement can keep the whole normalized prompt, but
    # it still invalidates both generated positions.
    list(s.generate(2))
    s.replace(normalize(text))
    assert list(s.generate(3)) == net.generate(tok.encode(normalize(text)), 3)[-3:]


def test_session_rejects_mismatched_codec(tok, net):
    foreign = copy(tok)
    foreign.base_name = B96
    with pytest.raises(ValueError, match="tokenizer"):
        XSession(net, foreign)
    foreign = copy(tok)
    foreign.spec = dict(tok.spec, mode="learned")
    with pytest.raises(ValueError, match="tokenizer"):
        XSession(net, foreign)


@pytest.mark.parametrize("overflow", [False, True])
def test_batched_greedy_matches_independent_full(tok, net, overflow):
    prompts = tok.encode_batch(["", "Ana", "Cărților!", "La Braşov, 🍃 <think>", "S\u0327i t\u0326ara"])
    if overflow:
        prompts.append(tuple(tok.encode("La școală. " * 24)))
    expected = [net.generate(row, 5)[-5:] for row in prompts]
    batches = list(greedy_batch(net, prompts, 5))
    assert batches == [list(step) for step in zip(*expected, strict=True)]
    assert list(greedy_batch(net, [], 2)) == []


def test_cache_input_validation(net):
    import torch

    x = torch.zeros((1, 3, 4), dtype=torch.long)
    _, cache = cached_hidden(net, x)
    for bad in [x.float(), x[:, :0], x[..., :3], x[0], x.repeat(2, 1, 1),
                x.repeat(1, net.cfg.seq_len, 1)]:
        with pytest.raises(ValueError):
            cached_hidden(net, bad, cache)
    with pytest.raises(ValueError):
        cached_hidden(net, x, cache, torch.ones((1, 3)))
    with pytest.raises(ValueError):
        cache.crop(4)
    assert cache.get_seq_length() == 3

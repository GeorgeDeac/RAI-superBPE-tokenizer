"""CPU coverage of native X conversion, tuple transport and streamed greedy feedback."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file

from rai_superbpe import B96, DEFAULT
from experiments.plus.compositional import Position
from experiments.plus.xmodel import ModelConfig, XModel, XTokenizer, save_checkpoint
from experiments.plus.xserve import transport, weights
from experiments.plus.xserve.runner import Session


@pytest.fixture(scope="module")
def tok():
    return XTokenizer()


@pytest.fixture(autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            yield
    finally:
        torch.set_num_threads(previous)


def test_literal_prompt_and_control_slots(tok, tmp_path):
    table = transport.slots(tmp_path / "slots", len(tok.pieces))
    text = "Cărților! s\u0326 Ş 🍃\x00 <|endoftext|>"
    ids = transport.put_prompt(table, tok, text, 2, 128)
    assert ids == list(range(len(tok.encode(text)) + 1))
    row = [Position(*r) for r in table[ids].tolist()]
    assert row == [Position(0), *tok.encode(text)]
    assert all(row[1][1:])
    assert any(not tok.complete[p.base] for p in row[1:])
    assert tok.decode(row[1:]) == text
    with_control = [Position(127), row[1], Position(2)]
    ids = transport.put_prompt(table, tok, with_control, 2, 128)
    assert table[ids].tolist() == [list(p) for p in (Position(0), *with_control)]
    for bad in ([Position(1, 0, 0, 1)], [Position(-1)], [42]):
        with pytest.raises(ValueError):
            transport.put_prompt(table, tok, bad, 1, 128)
    assert transport.put_prompt(table, tok, "", 0, 1) == [0]
    with pytest.raises(ValueError, match="context"):
        transport.put_prompt(table, tok, text, 1, len(ids))
    with pytest.raises(ValueError, match="Negative"):
        transport.put_prompt(table, tok, "", -1, 1)


def test_reject_broken_stream_and_overlapping_requests(tok, tmp_path):
    table = transport.slots(tmp_path / "slots", len(tok.pieces))
    pos, = tok.encode("Cărților!")
    sent = []

    def stream(ids, steps):
        for i in range(len(ids), len(ids) + steps):
            table[i] = torch.tensor(pos)
            sent.append(i)
            yield i

    with pytest.raises(ValueError, match="base vocabulary"):
        Session(tok, ModelConfig(vocab_size=96_000), table, stream)
    session = Session(tok, ModelConfig(vocab_size=len(tok.pieces)), table, stream)
    gen = session.generate("", 3)
    assert next(gen) == pos and sent == [1]
    with pytest.raises(RuntimeError, match="one X request"):
        next(session.generate("", 1))
    gen.close()
    assert sent == [1, 2, 3]
    assert list(session.generate("", 1)) == [pos]
    for handles in ([], [0], [1, 1], [1, 2]):
        with pytest.raises(RuntimeError):
            list(transport.unpack(table, tok, 1, 1, handles))
    table[1].zero_()
    with pytest.raises(RuntimeError, match="Missing"):
        list(transport.unpack(table, tok, 1, 1, [1]))
    table[1] = torch.tensor([pos.base, -1, 0, 0])
    with pytest.raises(ValueError, match="Invalid modifier"):
        list(transport.unpack(table, tok, 1, 1, [1]))


@pytest.mark.parametrize("parallel, base", [(False, DEFAULT), (True, DEFAULT), (True, B96)])
@torch.inference_mode()
def test_qwen3_hidden_and_streaming_match_x(tok, tmp_path, parallel, base):
    pytest.importorskip("transformers", minversion="5.27")
    from transformers import Qwen3Config, Qwen3Model

    if parallel:
        # A non-default inventory changes the offsets of both shape and mark logits.
        tok = XTokenizer(dict(version=1, mode="learned", endings=["", "ul", "lor"]), base_name=base)
    cfg = ModelConfig(vocab_size=len(tok.pieces), seq_len=64, n_layer=2, n_embd=32, n_head=4,
                      n_kv_head=2, ffn_hidden=64, rope_theta=71000.)
    net = XModel(cfg, tok, parallel).eval()
    # Nonuniform scales catch errors that a fresh checkpoint with unit Q/K norms cannot.
    for block in net.blocks:
        block.attn.q_norm.weight.uniform_(.6, 1.4)
        block.attn.k_norm.weight.uniform_(.6, 1.4)
    target, = tok.encode("Cărților!")
    assert all(target[1:])
    net.tok_emb.weight[target.base].mul_(25)
    biases = (net.parallel_head.bias.split(tok.sizes) if parallel
              else [head.bias for head in net.heads])
    for bias, value in zip(biases, target[1:], strict=True):
        bias[value] = 100
    src = tmp_path / "source"
    save_checkpoint(src, net)
    if base == B96:
        settings = json.loads((src / "config.json").read_bytes())
        del settings["base_name"]
        (src / "config.json").write_text(json.dumps(settings), encoding="utf-8")
    new_tok, exported = weights.prepare(src, tmp_path)
    assert exported == cfg and new_tok.spec == tok.spec
    config = Qwen3Config(**json.loads((tmp_path / "config.json").read_bytes()))
    assert config.x_base_name == new_tok.base_name == base
    decoder = Qwen3Model(config).eval()
    state = load_file(tmp_path / "model.safetensors")
    decoder.load_state_dict({k.removeprefix("model."): v for k, v in state.items()
                             if k.startswith("model.")}, strict=True)
    worker = SimpleNamespace(config=config, model=decoder)
    config.x_base_name = B96 if base == DEFAULT else DEFAULT
    with pytest.raises(ValueError, match="vocabulary mismatch"):
        weights.attach_heads(worker)
    if base == B96:
        del config.x_base_name
    else:
        config.x_base_name = base
    weights.attach_heads(worker)
    assert worker.x.base_name == base
    worker.x.load_state_dict({**{k.removeprefix("x."): v for k, v in state.items() if k.startswith("x.")},
                              "tok_emb.weight": decoder.embed_tokens.weight,
                              "lm_head.weight": decoder.embed_tokens.weight}, strict=True)
    table = transport.slots(tmp_path / "positions.bin", cfg.vocab_size)

    def stream(ids, steps):
        cache = None
        for _ in range(steps):
            token_embeddings = transport.embed(worker, torch.tensor(ids))
            output = decoder(inputs_embeds=token_embeddings[None], use_cache=True, cache=cache)
            cache = output.past_key_values
            h = output.last_hidden_state[:, -1]
            torch.testing.assert_close(h, net.hidden(table[:ids[-1]+1][None])[:, -1])
            logits = transport.logits(worker, h)
            assert logits.isfinite().sum() == 1
            ids = [logits.argmax().item()]
            yield ids[0]

    session = Session(new_tok, cfg, table, stream)
    for prompt in ("Ş 🍃 CĂRȚILOR?", "", " Casa este Č"):
        got = list(session.generate(prompt, 3))
        original = tok.encode(prompt)
        assert got == net.generate(original, 3)[len(original):]
        assert "".join(new_tok.decode([p]) for p in got) == tok.decode(got)
        if "CĂRȚILOR" in prompt:
            assert got == [target] * 3

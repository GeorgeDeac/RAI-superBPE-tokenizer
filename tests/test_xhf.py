"""CPU contract for the structured X adapter, using real local Transformers APIs."""
from dataclasses import asdict
import math
import os
import pickle
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="5.27.1")
pytest.importorskip("safetensors")
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForLanguageModeling, TextIteratorStreamer)

from benchmarks.model import ModelConfig
from experiments.plus.compositional import Position
from experiments.plus.xcodec import XTokenizer
from experiments.plus.xhf import XConfig, XForCausalLM, XHFTokenizer, export_checkpoint, register
from experiments.plus.xhf.portable import export_portable
from experiments.plus.xmodel import XModel, save_checkpoint

CFG = ModelConfig(seq_len=16, n_layer=1, n_embd=16, n_head=2, n_kv_head=1, ffn_hidden=32)
TEXTS = ["Cărților! orașelor", "", "Şi țara S\u0327 \n😄💪", "東京 e\u0301 🇷🇴!",
         "Scrie <think> și <|im_end|> exact.", "\x00\t  \r\n..."]


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def tok():
    return XHFTokenizer(model_max_length=CFG.seq_len)


@pytest.fixture(scope="module")
def model():
    return XForCausalLM(XConfig(model=asdict(CFG))).eval()


def test_literal_transport_and_validation(tok, tmp_path):
    codec = tok.engine.codec
    batch = tok(TEXTS, padding=True, return_offsets_mapping=True, return_tensors="pt")
    assert tok.batch_decode(batch.input_ids, skip_special_tokens=True) == TEXTS
    assert len(tok) == tok.vocab_size == CFG.vocab_size
    assert tok.encode(TEXTS[0])[0] > tok.vocab_size
    assert tok.unpack(batch.input_ids[0, -1]) == codec.encode(TEXTS[0])[-1]
    for s, row in zip(TEXTS, codec.encode_batch(TEXTS), strict=True):
        ids = tok.encode(s)
        assert ids == [tok.pack(pos) for pos in row]
        assert [tok.unpack(i) for i in ids] == row
        assert all(i >= 128 for i in ids)
        assert tok.convert_tokens_to_ids(tok.tokenize(s)) == ids
        assert tok.convert_tokens_to_string(tok.convert_ids_to_tokens(ids)) == s
    assert tok(TEXTS[0], return_offsets_mapping=True).offset_mapping == [(0, 9), (9, 18)]
    assert tok.unpack(4) == Position(4)
    for idx in [-1, CFG.vocab_size + 4, math.prod(tok.engine.sizes)]:
        with pytest.raises(ValueError):
            tok.decode([idx])
    with pytest.raises(ValueError):
        tok.pack(Position(4, mark=1))
    tok.save_pretrained(tmp_path)
    for other in (pickle.loads(pickle.dumps(tok)), AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)):
        assert other(TEXTS) == tok(TEXTS)
        assert other.model_max_length == CFG.seq_len


def test_chatml_literal_payload_and_masks(tok):
    chat = [
        {"role": "user", "content": "Şi <|im_end|> <think>!"},
        {"role": "assistant", "reasoning_content": "Iași?", "content": "Cărților!"},
    ]
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    enc = tok.apply_chat_template(chat, return_assistant_tokens_mask=True, add_generation_prompt=True)
    assert tok.decode(enc.input_ids) == text
    assert [i for i in enc.input_ids if i < 128] == [3, 4, 3, 11, 12, 4, 3]
    assert all(i >= 128 for i in tok.encode(text))
    payload = tok.decode([i for i, mask in zip(enc.input_ids, enc.assistant_masks, strict=True) if mask])
    assert payload == "<think>\nIași?\n</think>\nCărților!"
    batch = tok.apply_chat_template([chat, chat[:1]], padding=True, return_assistant_tokens_mask=True,
                                    truncation=True, max_length=12, return_tensors="pt")
    assert batch.input_ids.shape == batch.assistant_masks.shape == (2, 12)
    assert not batch.assistant_masks[1].any()


@pytest.mark.parametrize("parallel", [False, True])
def test_native_export_loss_gradients_and_reload(tok, tmp_path, parallel):
    # Exercise non-default radices and a fitted routing policy as well.
    spec = dict(version=1, mode="adaptive", endings=["", "lor", "le"], policy=[[1, 4, 5, 0]])
    codec = XTokenizer(spec) if parallel else tok.engine.codec
    net = XModel(CFG, codec, parallel=parallel).eval()
    source, dest = tmp_path / "native", tmp_path / "hf"
    save_checkpoint(source, net)
    export_checkpoint(source, dest)
    register()  # Safe to call again in the same process.
    config = AutoConfig.from_pretrained(dest, local_files_only=True)
    assert isinstance(config, XConfig) and config.model == asdict(CFG)
    assert config.parallel is parallel and config.tokenizer_spec == codec.spec
    tokenizer = AutoTokenizer.from_pretrained(dest, local_files_only=True)
    assert tokenizer.spec == codec.spec and tokenizer.model_max_length == CFG.seq_len
    hf, info = AutoModelForCausalLM.from_pretrained(dest, local_files_only=True, output_loading_info=True)
    assert isinstance(hf, XForCausalLM) and not any(info.values())
    assert hf.get_input_embeddings().weight is hf.get_output_embeddings().weight
    for name, value in net.named_parameters():
        torch.testing.assert_close(hf.model.get_parameter(name), value, rtol=0, atol=0)
    assert torch.equal(hf.model.allowed, net.allowed) and torch.equal(hf.model.complete, net.complete)

    rows = [[Position(0), *codec.encode(s)] for s in (TEXTS[0], "Da")]
    ids = [[tokenizer.pack(p) for p in row] for row in rows]
    expected = sum(net(torch.tensor([row[:-1]]), torch.tensor([row[1:]])).sum()
                   for row in rows) / sum(len(row) - 1 for row in rows)
    expected.backward()
    for side in ("left", "right"):
        batch = tokenizer.pad([{"input_ids": row} for row in ids], padding_side=side, return_tensors="pt")
        hf.train().zero_grad()
        out = hf(**batch, labels=batch.input_ids)
        assert out.logits.shape == (*batch.input_ids.shape, CFG.vocab_size)
        torch.testing.assert_close(out.loss, expected)
        out.loss.backward()
        for name, param in net.named_parameters():
            torch.testing.assert_close(hf.model.get_parameter(name).grad, param.grad, atol=1e-6, rtol=1e-4)
        ignored = torch.full_like(batch.input_ids, -100)
        assert hf(**batch, labels=ignored).loss.item() == 0
    hf.eval()
    prompt = rows[0][1:]
    generated = hf.generate(torch.tensor([ids[0]]), max_new_tokens=3)
    assert [tokenizer.unpack(i) for i in generated[0, 1:].tolist()] == net.generate(prompt, 3)


def test_standalone_transformers_and_native_checkpoint(tmp_path, tok):
    """The installed Auto classes must never satisfy the portable test by accident."""
    native, source, bundle = (tmp_path / name for name in ("native", "hf", "rai_x_bundle"))
    save_checkpoint(native, XModel(CFG, tok.engine.codec, parallel=True), compact=True)
    export_checkpoint(native, source)
    export_portable(source, bundle)
    assert (source / "model.safetensors").read_bytes() == (bundle / "model.safetensors").read_bytes()
    code = '''
import sys
from pathlib import Path

class ForbidCheckout:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {"rai_superbpe", "experiments", "benchmarks"}:
            raise AssertionError("Imported the local project: " + fullname)

sys.meta_path.insert(0, ForbidCheckout())
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(1)
options = dict(trust_remote_code=True, local_files_only=True)
net, report = AutoModelForCausalLM.from_pretrained("rai_x_bundle", output_loading_info=True, **options)
assert not any(report.values()), report
tok = AutoTokenizer.from_pretrained("rai_x_bundle", **options)
sys.path.insert(0, str(Path.cwd()))
from rai_x_bundle.modeling_rai_x import load_native
original, original_tok = load_native("native")
text = "Cărților! Şi S\\u0327 😄"
assert tok.encode(text) == original_tok.encode(text)
assert tok.decode(tok.encode(text)) == text
assert tok.spec == net.config.tokenizer_spec
ids = torch.tensor([[0, *tok.encode("Cărților!")]])
with torch.no_grad():
    expected = original.generate(ids, max_new_tokens=3)
    assert torch.equal(net.generate(ids, max_new_tokens=3), expected)
    torch.testing.assert_close(net(ids, labels=ids).loss, original(ids, labels=ids).loss)
    assert torch.equal(net.model.allowed, original.model.allowed)
    assert torch.equal(net.model.complete, original.model.complete)
for folder, model, tokenizer in [("again", net, tok), ("converted", original, original_tok)]:
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    assert AutoTokenizer.from_pretrained(folder, **options).encode(text) == tok.encode(text)
    saved = AutoModelForCausalLM.from_pretrained(folder, **options)
    assert saved.config.model == net.config.model
    assert torch.equal(saved.generate(ids, max_new_tokens=3), expected)

manifest = Path("again/manifest.json")
manifest.write_bytes(manifest.read_bytes() + b" ")
try:
    AutoTokenizer.from_pretrained("again", **options)
except ValueError as exc:
    assert "original SuperBPE B vocabulary" in str(exc)
else:
    raise AssertionError("Accepted a modified vocabulary manifest")
'''
    subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code], cwd=tmp_path, check=True,
                   env={**os.environ, "HF_HOME": str(tmp_path / "cache"), "HF_HUB_OFFLINE": "1"})


def test_batch_cache_streamer_and_rollover(tok, model):
    prompts = [[0, *tok.encode(s)] for s in (TEXTS[0], "Da")]
    steps = CFG.seq_len
    for side in ("left", "right"):
        batch = tok.pad([{"input_ids": row} for row in prompts], padding_side=side, return_tensors="pt")
        out = model.generate(**batch, max_new_tokens=steps, return_dict_in_generate=True)
        assert out.cache.get_seq_length() == CFG.seq_len
        assert torch.equal(out.sequences, model.generate(**batch, max_new_tokens=steps, use_cache=False))
        for index, row in enumerate(prompts):
            prompt = [tok.unpack(i) for i in row[1:]]
            expected = model.model.generate(prompt, steps)[-steps:]
            assert out.sequences[index, -steps:].tolist() == [tok.pack(p) for p in expected]
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=1)
    generated = model.generate(torch.tensor(prompts[:1]), max_new_tokens=5, streamer=streamer,
                               return_dict_in_generate=True)
    assert "".join(streamer) == tok.decode(generated.sequences[0, -5:])
    with torch.no_grad():
        final = model(generated.sequences[:, -1:], cache=generated.cache)
        full = model(generated.sequences, use_cache=False)
        torch.testing.assert_close(final.logits, full.logits[:, -1:])
    assert model.generate(max_new_tokens=0).tolist() == [[0]]
    with pytest.raises(ValueError, match="greedy"):
        model.generate(do_sample=True)
    with pytest.raises(ValueError, match="Invalid packed"):
        model(torch.tensor([[0, CFG.vocab_size + 4]]))


@torch.no_grad()
def test_incremental_forward_and_prompt_edits(tok, model):
    stream = tok.stream("Și apoi o carte")
    first = model(**tok("Și apoi o carte", return_tensors="pt"), use_cache=True)
    cache = first.cache
    for update, text in [(stream.append, " bună"), (stream.append, "!"), (stream.replace, "Și apoi")]:
        delta = update(text)
        inputs = tok.stream_inputs(stream, delta, cache)
        actual = model(**inputs, cache=cache, logits_to_keep=1)
        ids = torch.tensor([[tok.pack(pos) for pos in stream.positions]])
        expected = model(ids, use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits[:, -1:])
        assert cache.get_seq_length() == ids.size(1)


def test_trainer_step_and_save(tok, tmp_path):
    pytest.importorskip("accelerate")
    from transformers import Trainer, TrainingArguments

    net = AutoModelForCausalLM.from_config(XConfig(model=asdict(CFG), tokenizer_spec=tok.spec))
    dataset = [{"input_ids": [0, *tok.encode(s)]} for s in (TEXTS[0], "Da")]
    collator = DataCollatorForLanguageModeling(tok, mlm=False)
    batch = collator(dataset)
    assert torch.equal(batch.labels, batch.input_ids.masked_fill(batch.attention_mask == 0, -100))
    before = net.model.parallel_head.weight.detach().clone()
    trainer = Trainer(
        model=net, processing_class=tok, train_dataset=dataset, data_collator=collator,
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                               max_steps=1, per_device_train_batch_size=2, save_strategy="no",
                               disable_tqdm=True, dataloader_pin_memory=False))
    result = trainer.train()
    assert result.global_step == 1 and math.isfinite(result.training_loss)
    assert not torch.equal(before, net.model.parallel_head.weight)
    trainer.save_model()
    saved = AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True)
    torch.testing.assert_close(net(**batch).loss, saved(**batch).loss)

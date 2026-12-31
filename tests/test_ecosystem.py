"""Offline framework checks. No pretrained weights or network access required."""
import math

import pytest

pytest.importorskip("transformers", minversion="5.27.1")
from rai_superbpe import RAISuperBPETokenizer, RAISuperBPETokenizerFast

TEXTS = ["Bună ziua!", "Și-a luat o carte de la bibliotecă în 2026."]


@pytest.fixture(scope="module", params=[RAISuperBPETokenizer, RAISuperBPETokenizerFast])
def tok(request):
    return request.param.from_rai()


def tiny_lm(tok):
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
            bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        )).eval()


def test_generation_and_pipeline(tok):
    torch = pytest.importorskip("torch")
    from transformers import TextIteratorStreamer, pipeline
    model = tiny_lm(tok)
    inputs = tok(TEXTS, padding=True, return_tensors="pt")
    assert inputs.input_ids.dtype == torch.long
    generated = model.generate(**inputs, max_new_tokens=2, do_sample=False)
    assert generated.shape == (2, 11)
    assert torch.equal(generated[:, :-2], inputs.input_ids)
    assert len(tok.batch_decode(generated, skip_special_tokens=True)) == 2

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    streamed = model.generate(**tok(TEXTS[1], return_tensors="pt"), max_new_tokens=2,
                              do_sample=False, streamer=streamer)
    assert "".join(streamer) == tok.decode(streamed[0, -2:], skip_special_tokens=True)

    generate = pipeline("text-generation", model=model, tokenizer=tok, device=-1)
    output = generate(TEXTS, batch_size=2, max_new_tokens=2, do_sample=False, return_full_text=False)
    assert all(isinstance(item[0]["generated_text"], str) for item in output)
    chat = [{"role": "user", "content": "Salut!"}]
    answer = generate(chat, max_new_tokens=2, do_sample=False)[0]["generated_text"]
    assert answer[:-1] == chat and answer[-1]["role"] == "assistant"


def test_cached_logits_match_fresh_prefill(tok):
    torch = pytest.importorskip("torch")
    from transformers import DynamicCache
    model = tiny_lm(tok)
    cache = DynamicCache(config=model.config)
    stream = tok.stream()
    text, rolled_back = "", False
    with torch.inference_mode():
        for fragment in ["Primul enunț. O carte de", " la", " bibliotecă", ". Şi", "-a luat încă una."]:
            delta = stream.append(fragment)
            text += fragment
            before = cache.get_seq_length()
            batch = tok.stream_inputs(stream, delta, cache)
            rolled_back |= int(cache.get_seq_length()) < int(before)
            assert batch.attention_mask.size(1) == len(stream.ids)
            assert stream.ids == tok.encode(text)
            cached = model(**batch, cache=cache, use_cache=True).logits
            fresh = model(**tok(text, return_tensors="pt"), use_cache=False).logits
            torch.testing.assert_close(cached, fresh[:, -cached.shape[1]:], atol=2e-6, rtol=2e-5)
    assert rolled_back


@pytest.mark.parametrize("adapter", [RAISuperBPETokenizer, RAISuperBPETokenizerFast])
def test_dataset_collators_and_trainer(tmp_path, adapter):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    torch = pytest.importorskip("torch")
    from transformers import (AutoTokenizer, DataCollatorForLanguageModeling, DataCollatorWithPadding,
                              Trainer, TrainingArguments)

    from datasets.fingerprint import Hasher

    tok = adapter.from_rai(padding_side="right")
    digest = Hasher.hash(tok)
    ds = datasets.Dataset.from_dict({"text": TEXTS}).map(
        lambda rows: tok(rows["text"]), batched=True, remove_columns=["text"])
    assert list(ds["input_ids"]) == tok.engine.raw_batch(TEXTS)
    assert Hasher.hash(tok) == digest
    padded = DataCollatorWithPadding(tok)(list(ds))
    assert torch.equal(padded.input_ids, tok(TEXTS, padding=True, return_tensors="pt").input_ids)
    collate = DataCollatorForLanguageModeling(tok, mlm=False)
    batch = collate(list(ds))
    assert torch.equal(batch.labels, batch.input_ids.masked_fill(batch.attention_mask == 0, -100))

    trainer = Trainer(
        model=tiny_lm(tok), processing_class=tok, train_dataset=ds, data_collator=collate,
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                               max_steps=1, per_device_train_batch_size=2, save_strategy="no",
                               disable_tqdm=True, dataloader_pin_memory=False))
    result = trainer.train()
    assert result.global_step == 1 and math.isfinite(result.training_loss)
    trainer.save_model()
    saved = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=True, local_files_only=True)
    assert saved(TEXTS) == tok(TEXTS)


def test_onnx_integer_boundary(tok):
    """Check actual ONNX Runtime feeds and mask arithmetic with an integer-only probe."""
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    helper = onnx.helper

    def field(name):
        return helper.make_tensor_value_info(name, onnx.TensorProto.INT64, ["batch", "seq"])

    graph = helper.make_graph(
        [helper.make_node("Mul", ["input_ids", "attention_mask"], ["masked"])],
        "tokenizer_inputs", [field("input_ids"), field("attention_mask")], [field("masked")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = tok(TEXTS, padding=True, return_tensors="np")
    assert all(arr.dtype == np.int64 for arr in feeds.values())
    result, = session.run(None, dict(feeds))
    for ids, row in zip(tok.engine.raw_batch(TEXTS), result, strict=True):
        assert row.tolist() == [0] * (len(row) - len(ids)) + ids


def test_onnx_decoder_logits(tok, tmp_path):
    """Export a tiny version of the repository's decoder and check two input lengths."""
    torch = pytest.importorskip("torch", minversion="2.8")
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from benchmarks.model import ModelConfig, RAILanguageModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = RAILanguageModel(ModelConfig(n_embd=32, n_layer=1, ffn_hidden=64, vocab_size=len(tok))).eval()
    path = tmp_path / "decoder.onnx"
    with torch.inference_mode():
        torch.onnx.export(model, (tok(TEXTS[1], return_tensors="pt").input_ids,), path,
                          input_names=["input_ids"], output_names=["logits"], opset_version=18, dynamo=True,
                          dynamic_shapes=({1: torch.export.Dim("length", min=2, max=256)},))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for text in TEXTS:
            ids = tok(text, return_tensors="np").input_ids
            logits, = session.run(None, {"input_ids": ids})
            expected = model(torch.from_numpy(ids)).numpy()
            np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("module,kind", [("jax", "jax"), ("tensorflow", "tf"), ("mlx.core", "mlx")])
def test_optional_tensors(tok, module, kind):
    pytest.importorskip(module)
    import numpy as np
    expected = tok(TEXTS, padding=True)
    batch = tok(TEXTS, padding=True, return_tensors=kind)
    padded = tok.pad([tok(s) for s in TEXTS], return_tensors=kind)
    for k, v in batch.items():
        np.testing.assert_array_equal(np.asarray(v), expected[k])
        np.testing.assert_array_equal(np.asarray(padded[k]), expected[k])
    assert tok.batch_decode(batch.input_ids, skip_special_tokens=True) == TEXTS
    assert tok.decode(batch.input_ids[0], skip_special_tokens=True) == TEXTS[0]

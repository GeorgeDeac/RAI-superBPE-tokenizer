"""Opt-in export for the native two-stage model in the experimental Tokenizers build."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers

from . import DEFAULT, MODELS, SuperBPE, display_name, load
from .export_hf import _notice
from .native_json import _validate
from .runtime import _require_rust as require_backend
from .runtime import _sha


def rust_tokenizer(engine: SuperBPE) -> tokenizers.Tokenizer:
    """Preserve the complete first pass, learned pair order and optional ID permutation."""
    require_backend()
    if not isinstance(engine, SuperBPE):
        raise TypeError("The Rust exporter requires a two-stage SuperBPE checkpoint")
    return engine._rust_tokenizer()


def export_rust(output, *, name=DEFAULT, aligned=False, normalization="romanian"):
    """Save both stages and the chosen text normalization with literal control spellings."""
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"Choose a new directory. {target} already exists.")
    require_backend()
    from transformers import PreTrainedTokenizerFast

    engine = load(name, aligned=aligned, normalization=normalization)
    backend = rust_tokenizer(engine)
    controls = [engine.id_to_token(i) for i in range(128)]
    hf = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        split_special_tokens=True,
        padding_side="left",
        bos_token=controls[0],
        eos_token=controls[1],
        pad_token=controls[2],
        extra_special_tokens=controls[3:],
        clean_up_tokenization_spaces=False,
        model_input_names=["input_ids", "attention_mask"],
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp) / "candidate"
        hf.save_pretrained(folder)
        _validate(folder, engine, controls)
        path = folder / "tokenizer.json"
        raw = tokenizers.Tokenizer.from_file(str(path))
        probes = controls + [
            " de la",
            "    def",
            " Č",
            " ■",
            "Žilina ← Ệ",
            "\n\t\tiffoo",
            "Şi eu am fost la Iaşi.",
            "a\u0306 <|im_end|> t\u0327",
        ]
        rows = raw.encode_batch(probes, add_special_tokens=False)
        reference = engine.encode_batch(probes, literal=True)
        if not raw.encode_special_tokens or any(
            (row.ids, row.offsets) != (gold.ids, gold.offsets)
            for row, gold in zip(rows, reference, strict=True)
        ):
            raise ValueError("The bare JSON did not preserve the trained IDs or control policy")
        for filename in ("LICENSE", "NOTICE"):
            (folder / filename).write_bytes(_notice(filename))
        meta = {
            "model": name,
            "vocab": engine.get_vocab_size(),
            "coverage": engine.coverage,
            "manifest_sha256": _sha(MODELS / name / "manifest.json"),
            "aligned": aligned,
            "normalization": engine.normalization,
            "tokenizers": tokenizers.__version__,
            "stage1_sha256": engine.manifest["stage1_sha256"],
            "rules_sha256": engine.manifest["rules_sha256"],
            "tokenizer_sha256": _sha(path),
            "config_sha256": _sha(folder / "tokenizer_config.json"),
        }
        (folder / "rust_native.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        (folder / "README.md").write_text(
            f"# Experimental RAI {display_name(name)}\n\n"
            "Requires the [SuperBPE build of Tokenizers](https://github.com/GeorgeDeac/"
            "RAI-superBPE-tokenizer/blob/experimental/rust-native/docs/rust-native.md). "
            "Use AutoTokenizer.from_pretrained('.', trust_remote_code=False) or load tokenizer.json "
            f'directly in Tokenizers. This export uses `normalization="{engine.normalization}"`. '
            "Control spellings are literal text by default. Insert trusted "
            "chat delimiters by ID. Use the same ID layout as your model (see rust_native.json).\n",
            encoding="utf-8",
        )
        folder.rename(target)
    return meta

"""Build a local tokenizer-only directory for review before Hub distribution."""
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from . import DEFAULT, _local_options, display_name
from .runtime import _data_folder


def _notice(filename):
    # Source checkout or an installed wheel with PEP 639 license files.
    root = Path(__file__).resolve().parents[2]
    if (root / "src" / "rai_superbpe").resolve() == Path(__file__).resolve().parent:
        return (root / filename).read_bytes()
    dist = distribution("rai-superbpe")
    path = next(p for p in dist.files if p.as_posix().endswith(f".dist-info/licenses/{filename}"))
    return path.locate().read_bytes()


def export_tokenizer(output, *, name=DEFAULT, source=None, aligned=False, fast=False, normalization="romanian",
                     repair_boundaries=None):
    """Export a catalog fit or local bundle, inheriting any saved repair setting by default."""
    try:
        if fast:
            from .tokenization_rai_fast import RAISuperBPETokenizerFast as adapter
        else:
            from .tokenization_rai import RAISuperBPETokenizer as adapter
    except ImportError as exc:
        raise ImportError('Install the Transformers extra with python -m pip install -e ".[hf]"') from exc

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new export directory. {output} already exists.")
    repair_boundaries, digests = _local_options(source, repair_boundaries)
    if source is not None:
        source = Path(source).resolve()
        if not (_data_folder(source) / "stage1.json").is_file():
            raise ValueError("Expected a two-stage SuperBPE bundle for export-hf")
        tok = adapter(manifest_file=source / "manifest.json", aligned=aligned, normalization=normalization,
                      repair_boundaries=repair_boundaries, bundle_sha256=digests)
        title = "Custom SuperBPE"
    else:
        tok = adapter.from_rai(name, aligned=aligned, normalization=normalization,
                               repair_boundaries=repair_boundaries)
        title = display_name(name)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        # Keep the new directory on the destination volume for an atomic rename.
        root = Path(temp) / "tokenizer"
        tok.save_pretrained(root)
        # Git's automatic CRLF conversion would change the recorded digests.
        (root / ".gitattributes").write_text(
            "".join(f"{name} -text\n" for name in tok.vocab_files_names.values()), encoding="utf-8")
        for filename in ("LICENSE", "NOTICE"):
            (root / filename).write_bytes(_notice(filename))
        (root / "README.md").write_text(_card(tok, title, source), encoding="utf-8")
        root.rename(output)


def _card(tok, title, source):
    license_line = "" if source else "license: apache-2.0\n"
    layout = "aligned" if tok.aligned else "learned merge order"
    repair = ""
    if tok.engine.repair_boundaries:
        repair = (
            "\n**UTF-8 boundary repair is enabled** (`repair_boundaries=True`). "
            "This changes some ID sequences without changing their length. "
            "Use the adapter included here or RAI SuperBPE v1.5.0 or newer. "
            "Keep this setting consistent across training, inference and prompt caches.\n"
        )
    coverage = {
        None: "",
        "reuse": " Reuse redistributes split UTF-8 bytes between two existing token IDs.",
        "unicode": " Unicode adds 512 UTF-8 completion merges. The model needs 96,512 usable input and output rows.",
    }[tok.engine.coverage]
    if not source and "regional" in tok.engine.manifest:
        coverage = (
            " The 65% Romanian share describes the base training mix. The last 512 merges were fitted "
            "separately on six Wikipedia editions and run in the same second stage."
        )
    return f"""---
library_name: transformers
{license_line}tags:
- tokenizer
- superbpe
language:
- ro
- en
---

# RAI {title}

Two-stage tokenizer for the [Romanian AI initiative](https://www.romania-ai.com/).
The first stage has {tok.engine.cutoff:,} entries. The final vocabulary has
{len(tok):,} entries.{coverage} This export uses **{layout}** IDs. Pair it only with weights
trained for this exact vocabulary and layout. This folder contains no model weights.
{repair}
Install `transformers>=5.27.1,<6`, `tokenizers==0.23.3`, NumPy and Jinja2.
Review the Python files before enabling custom code. From this directory run

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(".", trust_remote_code=True, local_files_only=True)
ids = tok.encode("Și-a luat o carte de la bibliotecă în 2026.")
print(ids, tok.decode(ids))
```

For Hub loading, replace `"."` with the repository ID, remove `local_files_only` and
pin `revision` to a reviewed commit. Keep `manifest.json`, `stage1.json` and `rules.tsv` together.
This export uses `normalization="{tok.normalization}"`. Choose `"romanian"` for NFC and
Romanian cedilla conversion or `"literal"` to preserve the original UTF-8 bytes.
Both modes treat control spellings as plain text. Use `apply_chat_template` for ChatML,
reasoning and tools. Use `tok.stream()` for incremental prompts.

The implementation builds on [RAI](https://github.com/pax-k/rai) and
[RAI Lab](https://github.com/ursuciprian/rai-lab). See [LICENSE](LICENSE) and [NOTICE](NOTICE)
for code attribution. Verify terms for any custom training data and artifacts before sharing.
"""

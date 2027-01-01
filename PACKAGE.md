# RAI SuperBPE for Python

A two-stage Romanian tokenizer for the [Romanian AI initiative](https://www.romania-ai.com/).
The wheel includes 28 tokenizers, with 15 SuperBPE variants and 13 single-stage BPEs.
Version 1.5.0 defaults to **SuperBPE B Unicode + regional** (98,304 IDs).
No model weights or network connection are required to use the bundled tokenizers.

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.5.0"
```

Python 3.11 or newer is required. The core
package uses Hugging Face Tokenizers. The `hf` extra adds Transformers and
registers the fast tokenizer when AutoTokenizer is imported.

```python
import rai_superbpe
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("XooR/RAI-superBPE-tokenizer", revision="v1.5.0", trust_remote_code=False)
assert tok.is_fast and tok.vocab_size == 98_304
print(tok("Și-a luat o carte de la bibliotecă în 2026.").tokens())
```

For offline use, open the same fit with
`rai_superbpe.RAISuperBPETokenizerFast.from_rai()`. For high-throughput ID-only
batches, use `tok.encode_batch_fast(texts)`. Word and character lookups build
native alignment objects on demand for each requested row. A token can
span multiple words. Use original strings and character offsets for annotations.

Version 1.5.0 preserves the v1.4.0 encoding by default. To try
[UTF-8 boundary repair](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/v1.5.0/docs/repair.md),
use `rai_superbpe.load(repair_boundaries=True)`. Repair keeps the same vocabulary
and sequence length but changes some IDs in context. Keep the training setting
when loading a model or reusing its prompt cache.

Plain text keeps control spellings literal. Use `apply_chat_template` to insert
trusted chat controls. Text is normalized to NFC and Romanian cedillas are mapped
to comma-below letters. Pair checkpoints with their exact tokenizer and ID layout.

SuperBPE B Unicode + regional keeps the 96,512 IDs of SuperBPE B Unicode
and appends 1,280 Unicode rules and 512 regional pairs. The 65% Romanian share
describes the base training mix. Only the final 512 pairs used a separate
[six-language Wikipedia sample](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/v1.5.0/docs/training-data.md#regional-pair-training).
All additions run in the second stage. The model needs
98,304 trained input and output rows, even if it already reserves that much
space. Rebuild pretokenized data and prompt caches when changing tokenizers.

| Checkpoint tokenizer | Local ID for `rai_superbpe.load()` | Hub subfolder on v1.5.0 |
|---|---|---|
| SuperBPE B Unicode + regional (v1.4.0 and v1.5.0) | `quota-both-B-unicode-regional` | Root or `variants/ro65-digits-hyphens-b-unicode-regional` |
| SuperBPE B Unicode (v1.3.0) | `quota-both-B-unicode` | `variants/ro65-digits-hyphens-b-unicode` |
| SuperBPE B (v1.2.0) | `quota-both-B` | `variants/ro65-digits-hyphens-b` |

[Documentation and benchmarks](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/v1.5.0)
· [Tokenizer files](https://huggingface.co/XooR/RAI-superBPE-tokenizer/tree/v1.5.0)
· [License and attribution](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/v1.5.0/NOTICE)

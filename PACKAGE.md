# RAI SuperBPE for Python

A two-stage Romanian tokenizer for the [Romanian AI initiative](https://www.romania-ai.com/).
The wheel includes 12 trained SuperBPE variants, two byte coverage profiles and the single-stage BPE comparisons.
No model weights or network connection are required to use the bundled tokenizers.

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@v1.3.0"
```

Python 3.11 or newer is required. The core
package uses Hugging Face Tokenizers. The `hf` extra adds Transformers and
registers the fast tokenizer when AutoTokenizer is imported.

```python
import rai_superbpe
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("XooR/RAI-superBPE-tokenizer", revision="v1.3.0", trust_remote_code=False)
assert tok.is_fast
print(tok("Și-a luat o carte de la bibliotecă în 2026.").tokens())
```

For offline use, open the same fit with
`rai_superbpe.RAISuperBPETokenizerFast.from_rai()`. For high-throughput ID-only
batches, use `tok.encode_batch_fast(texts)`. Word and character lookups build
native alignment objects on demand for each requested row. A token can
span multiple words. Use original strings and character offsets for annotations.

Plain text keeps control spellings literal. Use `apply_chat_template` to insert
trusted chat controls. Text is normalized to NFC and Romanian cedillas are mapped
to comma-below letters. Pair checkpoints with their exact tokenizer and ID layout.

Version 1.3.0 loads **SuperBPE B Unicode** by default. It appends 512 IDs
to the earlier SuperBPE B vocabulary and needs 96,512 trained input and output rows.
For models trained on the previous default, use `rai_superbpe.load("quota-both-B")`,
`subfolder="variants/ro65-digits-hyphens-b"` on v1.3.0 or the v1.2.0 Hub root.
Rebuild pretokenized data and prompt caches when switching tokenizers. See the [coverage measurements](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/v1.3.0/reports/coverage).

[Documentation and benchmarks](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/main)
· [Tokenizer files](https://huggingface.co/XooR/RAI-superBPE-tokenizer)
· [License and attribution](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/main/NOTICE)

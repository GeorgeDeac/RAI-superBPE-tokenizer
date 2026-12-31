# RAI SuperBPE for Python

A two-stage Romanian tokenizer for the [Romanian AI initiative](https://www.romania-ai.com/).
The wheel includes all 12 SuperBPE variants and the single-stage BPE comparisons.
No model weights or network connection are required to use the bundled tokenizers.

```sh
python -m pip install "rai-superbpe[hf] @ git+https://github.com/GeorgeDeac/RAI-superBPE-tokenizer.git@experimental/native-fast"
```

This is an experimental release. Python 3.11 or newer is required. The core
package uses Hugging Face Tokenizers. The `hf` extra adds Transformers and
enables local registration of the fast tokenizer.

```python
import rai_superbpe
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("XooR/RAI-superBPE-tokenizer")
assert tok.is_fast
print(tok("Și-a luat o carte de la bibliotecă în 2026.").tokens())
```

For offline use, open the same fit with
`rai_superbpe.RAISuperBPETokenizerFast.from_rai()`. For high-throughput ID-only
batches, use `tok.encode_batch_fast(texts)`. The fast adapter builds native
alignment objects using a Python bridge between two trained stages. A token can
span multiple words. Use original strings and character offsets for annotations.

Plain text keeps control spellings literal. Use `apply_chat_template` to insert
trusted chat controls. Text is normalized to NFC and Romanian cedillas are mapped
to comma-below letters. Pair checkpoints with their exact tokenizer and ID layout.

[Documentation and benchmarks](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/experimental/native-fast)
· [Tokenizer files](https://huggingface.co/XooR/RAI-superBPE-tokenizer)
· [License and attribution](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/blob/experimental/native-fast/NOTICE)

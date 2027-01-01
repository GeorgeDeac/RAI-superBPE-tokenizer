# Earlier experiment with fixed boundaries

This page records the earlier split for comparison. [Current compiler and measurements](README.md)

**The current candidate still changes model inputs.** On the 96k SuperBPE B, the number of documents with different IDs fell from 1,015 to **87 of 3,126**. Decoding the new IDs gave the original text every time. A model would still see a different sequence in those 87 documents. Use the [released two-stage adapter](https://github.com/GeorgeDeac/RAI-superBPE-tokenizer/tree/v1.1.0#hugging-face-transformers) with trained checkpoints.

## What changed

We combined both merge lists in their original order and kept the [number boundaries](../native-fast/README.md#why-keep-two-stages). We also split before the final space in runs of horizontal whitespace followed by a non-space, and before a letter preceded by two punctuation or symbol characters. We serialized and reloaded the candidate with stock Tokenizers 0.23.3 before evaluating it. The [experiment](../../benchmarks/native_json.py) only writes measurements.

The test checks the trained ID digest for each of the three Romanian collections before comparing each candidate. There are 2,759 Wikipedia articles, 235 book excerpts and 132 legal documents. Both difference columns count **whole documents with at least one changed ID**. The last column counts isolated second-stage strings that fail even if we allow merges throughout the string. None of the 12 candidates lost text on this corpus.

| Trained tokenizer | Earlier numeric split | New split | New token count | Blocked strings |
|---|---:|---:|---:|---:|
| **SuperBPE B · 65% Romanian · digits + hyphens** | 1,015 | 87 | 2,242,352 | 449 |
| SuperBPE A · 65% Romanian · standard | 1,011 | 98 | 2,333,531 | 760 |
| SuperBPE B · 65% Romanian · standard | 1,011 | 70 | 2,343,008 | 441 |
| SuperBPE C · 65% Romanian · standard | 1,012 | 68 | 2,371,460 | 220 |
| SuperBPE A · 65% Romanian · digits + hyphens | 1,013 | 113 | 2,235,865 | 757 |
| SuperBPE C · 65% Romanian · digits + hyphens | 1,015 | 82 | 2,269,545 | 229 |
| SuperBPE A · 70% Romanian · standard | 1,011 | 170 | 2,337,417 | 1,341 |
| SuperBPE B · 70% Romanian · standard | 1,011 | 98 | 2,342,537 | 735 |
| SuperBPE C · 70% Romanian · standard | 1,011 | 69 | 2,373,616 | 388 |
| SuperBPE A · 70% Romanian · digits + hyphens | 1,015 | 184 | 2,240,461 | 1,335 |
| SuperBPE B · 70% Romanian · digits + hyphens | 1,015 | 117 | 2,243,026 | 749 |
| SuperBPE C · 70% Romanian · digits + hyphens | 1,015 | 88 | 2,271,712 | 399 |

[All results](results.json) · [Earlier strategies](../native-fast/compilation.json) · [Regression tests](../../tests/test_native_json.py)

## Two remaining problems

1. **Merge order and whitespace.** Both implementations return ID 80002 for `" de la"`. For four spaces followed by `def`, the trained tokenizer returns `[80023]`, the new split returns `[457, 807]` and the unsplit BPE returns `[404, 1734]`. All decode to the same string. Adding an internal split prevents a single token from spanning the string. Leaving the string whole already fails with these ranks. We found 449 such strings for the 96k SuperBPE B fit. This rules out a fix based solely on adding splits to this merge list. The measurements do not rule out other ways to construct a tokenizer.
2. **Literal controls after reload.** With the special-token metadata intact, all 128 control spellings typed as user text become reserved IDs. Removing that metadata lets the tokenizer read them literally, but `decode(..., skip_special_tokens=True)` now retains all 128 controls. The adapter distinguishes trusted template controls from identical user text.

The `affected_documents` field counts documents containing at least one of the blocked IDs in the trained reference. It is a diagnostic. Context can change which merges run, so this count need not equal the number of documents with changed IDs.

## Reproduce locally

```sh
python -m pip install -e ".[test]"
python -m benchmarks.native_json --all
python -m pytest -q tests/test_native_json.py
```

Compare `out/native-json/results.json` with [the saved results](results.json). Before using a new export, check exact ID sequences, offsets, normalization, literal controls and trusted chat decoding after a fresh load. Even one changed ID can select a different embedding.

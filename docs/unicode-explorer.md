# Unicode explorer

Open the [interactive report](../reports/unicode-explorer/index.html) in a browser from a local checkout, or download the HTML file and open it directly. The [comparison explorer](../reports/index.html) links to the same page. The input field, script grid and merge history work offline. The page makes no network requests and sends no text to a service.

The explorer follows [TOFU](https://arxiv.org/abs/2612.35311) in examining character coverage through UTF-8 token boundaries. The probes, corpus weights and two-stage replay here use this project's own models and data.

## Start with a boundary repair

The opening example is a space followed by Greek small alpha with tonos, `U+0020 U+03AC`. Its three UTF-8 bytes are `20 CE AC`.

| SuperBPE B Unicode + regional | First ID and bytes | Second ID and bytes | Incomplete pieces |
|---|---|---|---:|
| v1.4.0 | `5824` · `20 CE` | `233` · `AC` | 2 |
| Boundary repair enabled | `348` · `20` | `49568` · `CE AC` | 0 |

The repair moves the boundary one byte to the left. Both pieces now decode independently. Use the slider to rewind through the repair. Selecting either replacement shows the source pair. The two IDs change together, so their shared history appears under both outputs. A model trained with the first ID sequence can distinguish the change even though the decoded bytes and token count stay constant.

Choose **Across words** to see how the first pass turns ` de la` into IDs `396` and `458`. The second pass combines them as `80002`. Try **Cedillas** under both normalization modes. **Emoji sequence** shows how one displayed symbol can include several code points.

## What the grid counts

The [public corpus](../data/public/manifest.json) contains 2,759 Romanian Wikipedia articles, 235 books and 132 legal documents. The generator verifies each file and its counts against the [public comparison](../reports/public.json). It counts the 11,107,095 normalized Unicode scalars in those documents, without adding separators. For example, `ș` occurs 34,434 times in Wikipedia, 24,268 times in books and 23,652 times in legal text. The legacy `ş` has zero weight after normalization. [Corpus terms and attribution](../THIRD_PARTY.md) apply.

The grid includes every one of the 655 observed scalars plus 296 fixed probes for additional letters, marks, symbols and emoji. Groups follow Unicode name families and descriptive symbol categories. They are a browsing aid. They do not exhaust Unicode scripts or implement the Unicode Script property. A tile represents one scalar, which may be only part of a grapheme cluster.

- **Character alone** encodes just the selected scalar. **After one space** prepends exactly one ASCII space. Both modes inspect every emitted token, including a separate space token.
- **Whole UTF-8** means all pieces pass strict UTF-8 decoding individually. One token and several complete tokens both qualify. Orange marks a split. The literal replacement character `U+FFFD` is valid UTF-8 and can be a whole token.
- **Character** gives each probe equal weight, including unseen probes. **Frequency** divides occurrences of passing scalars by all occurrences in that group and selected corpus. Unseen scalars contribute zero, and an empty denominator displays a dash. Counts remain fixed when changing the probe context or normalization mode.
- Both contexts are controlled probes. Frequency weighting reuses each scalar's count even when the corpus has no preceding space at that position. Actual document-level fallback also depends on neighboring characters and word merges. Use the [coverage reports](../reports/coverage/) for measurements on running text.

![Whole probes for eight tokenizers in two contexts](../reports/unicode-explorer/coverage.svg)

With one leading space, optional repair on **SuperBPE B Unicode + regional** raises whole probes from **679 to 698 of 951**. Both settings have 594 one-token results. The 19 newly whole probes contribute 225 occurrences by the public weights. Without the added space both settings keep 699 probes whole. The [full table](../reports/unicode-explorer/coverage.csv) gives the underlying counts for each group with the saved normalization. The interactive page also offers literal input and separate domain weights.

## Replay and scope

Six RAI configurations accept custom text. The page includes **SuperBPE B Unicode + regional** with and without boundary repair, **SuperBPE B**, **SuperBPE B Reuse**, **SuperBPE B Unicode** and the **released BPE 96k**. The field accepts up to 256 UTF-16 code units. Browsers convert line endings in a text area to line feeds. All spellings of special tokens are treated as ordinary text. The IDs are in the fitted layout.

The [generator](../benchmarks/unicode_explorer.py) loads verified package files and measures raw encoder outputs for every grid input and example. It checks that all inputs reconstruct their normalized bytes. The browser uses the saved split expressions, byte alphabet and merge ranks. It performs two rounds of NFC and Romanian cedilla substitution in Romanian mode and preserves input bytes in literal mode. Stage one merges the lowest-ranked adjacent byte pair within each pre-token, resolving ties from the left. SuperBPE then merges the full stream of stage-one IDs across pre-token boundaries. The last step applies the selected profile's two-ID repairs. Each merge node retains the two operands that actually produced it.

Browser Unicode tables may differ from the package for newly assigned characters. On a recorded probe, the page compares replayed IDs with the Python output and displays verified pieces if they differ. For custom inputs, use the package as the authority for an exact comparison.

```python
from rai_superbpe import DEFAULT, load, raw_batch

tok = load(DEFAULT, repair_boundaries=True)
print(raw_batch(tok, [" ά", " de la Iași"]))
```

**Neurograf 80k · original** and **Qwen 3 8B** use [recorded outputs](../reports/unicode-explorer/references.json) for the same grid and examples. They retain their native normalization, respectively unchanged text and NFC. These rows show final IDs and bytes only. The report excludes their models, so no custom input or merge history is available for these two rows. The [source lock](../src/rai_superbpe/external.json) identifies the files used for the observations.

## Reproduce

From the checkout with the test dependencies installed and `src` and the repository root on `PYTHONPATH`, run the following commands. The first regenerates the interactive page, [figure](../reports/unicode-explorer/coverage.svg) and [CSV](../reports/unicode-explorer/coverage.csv). The second compares every output byte without writing. Both work offline using the archived reference observations.

```sh
python -m benchmarks.unicode_explorer
python -m benchmarks.unicode_explorer --check
python -m pytest -q tests/test_unicode_explorer.py
```

With the two [verified external files](../THIRD_PARTY.md#external-references) under `external/`, use `python -m benchmarks.unicode_explorer --external-dir external --check` to remeasure those rows too. Omit `--check` to refresh the snapshot. The generator never downloads a model. The optional Node.js test executes the exact embedded replay code against the recorded IDs and additional mixed-script inputs.

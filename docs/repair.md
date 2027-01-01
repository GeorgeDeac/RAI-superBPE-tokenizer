# Optional UTF-8 boundary repair

SuperBPE B Unicode + regional can replace two adjacent byte fragments with two complete tokens from its existing vocabulary. Version 1.5.0 keeps all 98,304 vocabulary entries, token meanings and merge ranks from v1.4.0. Repair is off by default. **Opting in changes some encoded ID sequences.** Use the same setting for training, inference, saved inputs and prefix caches. No language-model quality gain follows from these counts.

```python
from rai_superbpe import DEFAULT, load

standard = load(DEFAULT)
repair = load(DEFAULT, repair_boundaries=True)
text = " ⁄"  # Space followed by U+2044 FRACTION SLASH
assert standard.encode(text).ids == [96626, 354]
enc = repair.encode(text)
assert enc.ids == [348, 96324]
assert enc.offsets == [(0, 1), (1, 2)]
assert repair.decode(enc.ids) == text
assert repair.expand(enc.ids) == repair.base.encode(text).ids
```

The example keeps two tokens. The first now contains the space, the second the whole fraction slash. The [paired CPU replay](../reports/repair/README.md) shows 779 → 675 partial tokens on normalised G2, 2,753 → 2,647 on heldout documents and 20,224,778 → 19,689,728 across 204 FLORES-200 subsets. Only five heldout documents changed. One code document accounted for 98 of the 106 fewer partial tokens. The artificial emoji edits added the same number of partial tokens in both modes.

The [joint study](../reports/interactions/README.md) compares repair across six vocabularies.
It includes [a frozen decoder check](../reports/interactions/README.md#turning-on-repair-after-training)
for existing model weights and a separate [emoji diagnostic](../reports/repair-probe/README.md).

![Change in decoder loss on G2 windows where the input IDs changed](../reports/interactions/frozen.svg)

With the released vocabulary, repair changed no IDs in the ordinary decoder sample.
On the 29 affected G2 windows, both seeds favored repair on 16 and ordinary encoding
on nine. In the remaining four, at least one seed tied or the direction differed.
The [paired measurements](../reports/interactions/frozen.json) cover only these two small decoders.

## How the pass works

1. At load time, build a byte-to-ID map from every content entry, including stage-two merges. Exclude controls 0–127. Strict UTF-8 decoding identifies 407 incomplete IDs in the release. A genuine U+FFFD is complete.
2. Consider ordered pairs of incomplete IDs. Require a valid concatenation with no existing single ID and exclude text containing U+FFFD, matching [the historical fitter](../training/fit_coverage.py). Choose the first byte cut giving two complete existing pieces. The frozen table has 550 rules. No evaluation text enters the search.
3. After the last ranked merge, scan left to right. Replacements concatenate to exactly the original bytes. Both outputs are complete, so they cannot trigger another repair. Every hit removes one split character and two partial tokens without changing the sequence length. Some entries are unreachable in isolation and many split characters have no eligible rule.

`load_path(folder, repair_boundaries=True)` also accepts 98,304-entry research refits with the same stage-one file and first 16,512 ordered merges as the release. It checks the original 96,512-ID prefix, rejects separate coverage profiles and derives the table anew for each vocabulary and ID layout. It rejects a refit whose rule would move more than the shared scalar. Earlier profiles retain their original semantics with the option off.

## Runtime details

- The portable and Cython paths share the repair pass. Both fit-order and aligned IDs work. `raw_batch` and `encode_batch(..., literal=True)` treat control spellings as text. `encode` recognizes trusted controls by default. Choose `normalization="literal"` independently to retain the original UTF-8 bytes. The standard Romanian mode reconstructs normalized text.
- Offsets are half-open character spans in the original Python string. They retain the stage-one normalizer’s alignment, including possible gaps for composed combining marks and overlap for remaining byte fragments. Group the **original** stage-one spans before assigning the shared scalar to its new owner. The replacement IDs can have different expansion widths. For example, `" 🌈\n"` moves the shared scalar in the opposite direction and returns spans `[(0, 2), (2, 3)]`.
- `expand` recovers stage-one IDs for complete encoded rows. A possible replacement pair can also occur naturally. The runtime therefore re-encodes the complete decoded text between controls with normalization disabled when it sees such a pair. An arbitrary token slice may lack enough context to recover the original boundaries.
- Streaming uses the same repair pass for each open segment. Apply the returned delta or call `cache_update` with the actual previous cache length. An append can change earlier IDs even if the new text fits in a single token. Never carry a cache across a change of mode.
- Both Transformers classes accept `.from_rai(repair_boundaries=True)`. Pickling and `save_pretrained` preserve the setting. Use the v1.5.0 adapter or newer, or the reviewed code in the saved folder. Older installed adapters cannot read the versioned digest map in a repaired export. Ordinary exports retain the original format. Single-stage JSON cannot represent the pass.

## Save and reload a repaired tokenizer

~~~sh
rai-superbpe --repair-boundaries export-hf out/repaired --fast
rai-superbpe --path out/repaired encode " ⁄"
rai-superbpe --path out/repaired --no-repair-boundaries encode " ⁄"
~~~

The two commands return `[348, 96324]` and `[96626, 354]` respectively. The override leaves the saved configuration intact.

~~~python
from rai_superbpe import load_path, register_transformers
from transformers import AutoTokenizer

register_transformers()
local = load_path("out/repaired")
hf = AutoTokenizer.from_pretrained("out/repaired", trust_remote_code=False)
assert local.encode(" ⁄").ids == hf.encode(" ⁄") == [348, 96324]
~~~

`load_path`, local re-export and [checkpoint registration](experiments.md#compare-boundary-repair-on-the-same-fit) read `repair_boundaries` from `tokenizer_config.json` when present. A raw training folder uses ordinary encoding. Supply an explicit boolean or either CLI flag to override the saved value.

## Offline checks and full replay

Run from the repository root with the package installed or `src` and the repository on `PYTHONPATH`. The first two commands use the checked-in evidence. The check recomputes the rule table, compares the archived default counts and available document digests, validates paired totals and regenerates all four report files in memory. Rendering rewrites only the derived summary, table page and SVG.

```sh
python -m benchmarks.repair --check
python -m benchmarks.repair --render
python -m pytest -q tests/test_repair.py
```

For a fresh measurement, install the benchmark dependencies, put the local tokenizer-bakeoff checkout on `PYTHONPATH` and supply its G2 corpus data. The replay uses `bakeoff.metrics.load_docs` and `bakeoff.variants.make`, checks the G2 manifest and document hashes, and reads the pinned FLORES archive and four heldout JSONL files. It makes no downloads. These PowerShell commands show the default input locations.

```powershell
$env:PYTHONPATH = "src;.;../upstream/tokenizer-bakeoff"
$env:TOKENIZERS_PARALLELISM = "false"
python -m benchmarks.repair --measure --check --flores out/parallel-inputs/flores.tgz --extra ../results/audit/recovery/eval
```

Omit `--check` to write the fresh results. Use `--output` for another directory. The [counts](../reports/repair/counts.csv) contain one paired row per panel and SHA-256 digests of ordered little-endian uint32 token and partial-token count pairs. The [summary](../reports/repair/summary.json) records the inputs and rule digest. Each fresh run verifies both decoded text and concatenated token bytes against normalized text for each input, rejects controls, and checks that length is unchanged and partial counts never increase. The four G2 spellings and nested noise doses share documents and should be read separately.

## CPU timing limits

```sh
python -m benchmarks.repair --time --backend cython --repeat 9
python -m benchmarks.repair --time --backend portable --repeat 9
```

The timer alternates warmed calls on batches of 288 Romanian passages, first clean and then with emoji at every eligible site. Medians below are milliseconds per batch on a shared Windows host with a Ryzen 9 3900X, Python 3.12 and Tokenizers 0.23.3, with tokenizer parallelism disabled.

| Path | Clean default | Clean repaired | Emoji default | Emoji repaired |
|---|---:|---:|---:|---:|
| Cython IDs | 33.79 | 35.45 | 290.56 | 299.82 |
| Cython with offsets | 237.18 | 246.88 | 387.85 | 383.43 |
| Portable IDs | 185.10 | 183.39 | 354.84 | 353.15 |
| Portable with offsets | 269.76 | 271.47 | 411.96 | 420.05 |

Small differences can reflect scheduling noise. Timings exclude loading and rule construction, decoding, expansion, streaming and model execution. Cython may fall back to the original tokenizer on complex text. The repair scan adds work, and the length-preserving pass saves no context positions. Timing is excluded from deterministic checks.

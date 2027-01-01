# Append-only Unicode experiments

**+1,792 is the strongest tested Unicode-only option that fits 98,304 rows.**
It matched +2,048 on the 80-face substitution test and saved 1,915 tokens
across 2,250 held-out documents, just 17 fewer than +2,048. If a separate
extension needs 512 rows, +1,280 leaves that much space. All numbers here use
the shipped 96,512-ID SuperBPE B Unicode as the starting point. No other refit,
additional vocabulary or model training is included.

For a fixed budget of 1,280 rows, see the [training-ranked allocation](optimized-unicode.md)
and its [comparison with optional boundary repair](../reports/interactions/README.md).
The [three-seed emoji test](../reports/repair-probe/README.md) isolates the effect
of choosing rules for the test alphabet.

The [combined experiment](../reports/selection/README.md#compression-and-fallback)
tests that split of 1,280 Unicode and 512 regional rows. It reports the G2
fallback proxy separately from the byte-level measurement below.

## What changed

Fallback is the share of emitted tokens that start or end inside a UTF-8 code
point. It counts occurrences, including partial prefixes. An emoji sequence
can span multiple complete tokens with zero fallback. Savings are measured
against the same inputs encoded by the original tokenizer.

In [TOFU](https://arxiv.org/abs/2612.35311), Liang et al. (2026) inspect which
characters a tokenizer stores whole. The rates below depend on the input
as well as the vocabulary. A single split character repeated a hundred
times contributes partial tokens on every occurrence.

| Extra IDs | Total IDs | Web fallback | Code | Math | 10% emoji edits | 100% emoji edits | All Unicode 16 emoji | Held-out tokens saved |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96,512 | 0.0158% | 0.6662% | 1.4369% | 8.6115% | 42.9018% | 95.41% | 0 |
| 256 | 96,768 | 0.0135% | 0.5932% | 1.3481% | 5.4179% | 28.8439% | 85.01% | 252 |
| 512 | 97,024 | 0.0113% | 0.5344% | 0.8890% | 4.9887% | 26.6500% | 83.50% | 920 |
| 1,024 | 97,536 | 0.0080% | 0.5213% | 0.5308% | 4.9482% | 26.6304% | 51.93% | 1,406 |
| 1,280* | 97,792 | 0.0077% | 0.5190% | 0.4007% | 1.5617% | 9.4141% | 47.43% | 1,573 |
| 1,792* | 98,304 | 0.0074% | 0.3206% | 0.3548% | 0.0425% | 0.0260% | 43.94% | 1,915 |
| 2,048 | 98,560 | 0.0074% | 0.3172% | 0.3479% | 0.0425% | 0.0260% | 43.35% | 1,932 |

\* Added post hoc to study padded model sizes. The rule order was frozen before
the replay. These two sizes received the [smaller diagnostic panel](../reports/unicode-upgrade/diagnostic-counts.csv).

**The emoji tests answer different questions.** The targeted Romanian stress
test replaces eligible letters after spaces with one of 80 emoticons. On 288
passages with every eligible position edited, +1,792 and +2,048 both went
from 107,604 to 84,533 tokens. Both still emitted 22 partial tokens, the same
as on the clean passages. The additional diagnostic uses all 3,781 fully
qualified forms in [Unicode 16.0](https://unicode.org/Public/emoji/16.0/emoji-test.txt)
once bare and once after a space. Across those 7,562 inputs +2,048 reduced
total tokens from 54,209 to 29,569. It still split 6,043 code points. This
inventory gives rare emoji and sequences equal weight with everyday ones.

**Real text saw smaller savings.** At +2,048, 60 of 2,250 held-out documents
got shorter (0.123% fewer tokens overall). The public Romanian Wikipedia,
books and legal collections saved 365 of 2,240,189 tokens (0.016%).
All 2,009 Romanian FLORES sentences retained their original 47,976 tokens.
Across the 204 FLORES language and script variants, 91 had at least one
shorter sentence. Total tokens fell 6.23%, from 44,464,927 to 41,695,591.
Ukrainian fallback fell from 3.44% to 0.011%, Serbian Cyrillic from 11.73%
to 0.006%, Arabic from 50.07% to 8.54% and Hindi from 85.13% to 17.48%.
Simplified Chinese and Japanese still exceeded 70%. The
[full per-domain results](../reports/unicode-upgrade/counts.csv) include
unchanged sets, affected inputs and split code points.

## Selection and compatibility

The [builder](../training/unicode_upgrade.py) uses a fixed list of scalar
priorities. Common emoji, symbols, regional letters, scientific notation
and productive alphabets are hand-selected. The Han priorities also draw on
document frequencies in the [original 8,192-record training prefix](training.md).
No held-out text, noise replacements, FLORES sentences, public documents or
emoji-test file enter the builder. Prior benchmark weaknesses motivated the
categories, so the existing stress tests are targeted diagnostics.

1. Deduplicate in family order. Skip scalars changed by normalization and
   Unicode categories beginning with `C`, except the emoji joiner U+200D.
   Try each bare and with a leading ASCII space.
2. Keep forms represented entirely by two or more incomplete stage-one IDs.
   Reject controls, complete tokens and byte mismatches. Visit four eligible
   emoji forms, two scientific, one symbol, one regional and two other-script
   forms per round, skipping exhausted queues.
3. Join left to right, sharing new UTF-8 prefixes and avoiding duplicate
   surfaces. An incomplete prefix uses a row too. For +2,048, 114 rows are
   partial and 1,934 are complete. All six sizes are prefixes of one ranking.

The standalone folder retains stage one, all learned ranks and all original
512 Unicode pairs in order. The latter are materialized in `rules.tsv` so
the same runtime can represent longer chains. Counts for deterministic ranks
from ID 96,000 onward are zero placeholders. The new manifest uses
`min_documents=0` and records the original minimum, coverage profile and source
hashes under `unicode_upgrade`. Existing alignment, when present, is extended
by identity. The builder refuses an existing output folder.

Every new merge consumes two incomplete pieces, preserves their bytes and
reduces the number of partial tokens by at least one. Its rank follows every
old rank, and its output cannot feed an earlier merge. Thus an input made of
complete tokens keeps exactly its original IDs. Expanding just the added IDs
recovers the old sequence for other inputs. Old IDs keep their original byte
meanings in fit and aligned order. A prefix ID alone may be undecodable.

The saved tokenizer normalizes Romanian by default. For unusual stacks of
cedillas its two normalization passes can differ from the Python helper
`normalize()`, including U+015F followed by two U+0327 marks. The extension
preserves the original tokenizer's behavior. Use `normalization="literal"`
and `raw_batch` for byte-exact input, including literal control spellings.

## Model cost and training exposure

For an unpadded model of hidden width $d$, adding $n$ IDs costs $nd$ tied
parameters or $2nd$ untied parameters. At width 768 and two bytes per weight,
+1,792 adds 2.625 MiB tied and +2,048 adds 3 MiB. A model already padded to
98,304 rows can reuse unused rows up to +1,792. Enable and train any newly
active rows, keep padding masked and regenerate token caches.

On the [training prefix](../reports/unicode-upgrade/usage.json), the +2,048
tokenizer emitted new IDs only 1,817 times in 5,834,000 tokens. Just 348 rows
appeared and 55 reached ten occurrences. At +1,792 those figures were 1,775
occurrences, 332 rows and 54 with ten or more. This sample informed selection
and measures exposure only. The experiment establishes no model quality or
serving speed improvement.

## Reproduce

Use the repository's benchmark dependencies and a fresh output directory.
The recorded run used Python 3.12.8, Unicode data 15.0, tokenizers 0.23.3
and at most two Rayon threads. Building needs only the local checkpoint.

```sh
python -m training.unicode_upgrade
python -m training.unicode_upgrade --padded
python -m pytest -q tests/test_unicode_upgrade.py
```

For another 96,512-ID fit with the same stage one and Unicode pairs, supply
its folder and a new destination. The learned rule digest may differ.

```python
from training.unicode_upgrade import extend_checkpoint
from rai_superbpe import load_path

path = extend_checkpoint("out/refit", "out/refit-extended", extra=1280)
tok = load_path(path, normalization="literal")
```

Supply the [locked FLORES archive](../data/parallel.json), the original
[held-out JSONL files](../reports/experiment/input_hashes.json), Unicode's
`emoji-test.txt` linked above and the original 65% training mix. The commands
write under `out/upgrade/unicode/report`. The two diagnostic sizes use the
same ranking as the main study. The exposure audit encodes the largest fit
once and undoes the last merges in reverse order for each smaller size.

```sh
python -m training.unicode_upgrade --evaluate --flores /path/to/flores.tgz --heldout /path/to/heldout
python -m training.unicode_upgrade --emoji-test /path/to/emoji-test.txt --flores /path/to/flores.tgz --heldout /path/to/heldout
python -m training.unicode_upgrade --training-prefix /path/to/sample.jsonl
```

The main panel reuses [coverage inputs](../reports/coverage/domains.md),
3,126 public documents and all 26 conditions of the Romanian perturbation
study. Its 431,948 rows include repeated windows. Each SuperBPE B Unicode result matches
the archived paired count digest or, for public text, the original document
lengths. Each candidate decoded to the expected normalized bytes without
reserved IDs. No row increased in token count, partial-token count or
fallback rate. The same per-row checks passed on the 10,676 diagnostic
inputs. The CSV digest uses ordered little-endian uint32 pairs of token and
partial-token counts. [Main hashes](../reports/unicode-upgrade/models.json)
and [diagnostic hashes](../reports/unicode-upgrade/diagnostic-models.json)
identify the corresponding manifests, ordered rules and family counts.

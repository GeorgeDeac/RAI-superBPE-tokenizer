# Romanian paired prompts

[Tokenizer results](../../reports/romanian-pairs/README.md) · [Synthetic JSONL](pairs.jsonl) · [Independent review queue](review.jsonl) · [Generator](../../benchmarks/romanian_pairs_data.py)

The checked-in evaluation set contains **631 distinct synthetic pairs in 122 families**. The labels and answers are draft proposals. No independent human review has been completed here. Use these examples for controlled tests. Their frequency and register mix do not estimate how people write online.

The [67-tokenizer ranking](../../reports/leaderboards/rewrites.md) uses the 450 pairs intended to preserve the answer. It also shows the results without the 45 legacy-spelling controls. The [prefix analysis](../../reports/leaderboards/context.md#replacing-completed-prompts) tracks the effects of those rewrites on unchanged words.

## Which pairs have an answer?

| Source and relation | Pairs | Families | Scoring rule |
|---|---:|---:|---|
| Synthetic · equivalent | 450 | 90 | Both sides should yield the same requested fact. |
| Synthetic · contrast | 100 | 20 | The correct answer changes. Score each side against its own key. |
| Synthetic · ambiguous | 46 | 9 | Interpretation is uncertain. Both keys are blank. |
| Synthetic · collision | 35 | 3 | Stripping diacritics maps multiple sources to one surface. Both keys are blank. |
| Optional PR #4 · equivalent | 26 | 26 | The upstream key applies to both sides. |

Examples are short Romanian utterances and questions. A template varies a controlled span and fills aligned slots for a name, amount, date, place, object or other detail. A typical family has five members. Closely related subjects can recur across families. The 35 collision probes deliberately share 15 distinct variants. The 631 standard texts and all ordered pairs are unique. Simulated OCR includes inserted line breaks, dropped or inserted spaces and visually similar characters. Legal references are examples for parsing, with no claims about the contents or applicability of any law.

- Context may resolve a plain spelling. In `O fata din Iași a câștigat concursul.` the requested city remains `Iași`. In isolation, `fata` can hide `fată`, `față` or `făta`. Restoring diacritics without context can invent information.
- Contrasts include `peste` versus `pește`, `mama` versus `mamă`, `țară` versus `tară`, negation, punctuation, digit changes and exact code casing. An equal token count does not establish semantic equivalence.
- The intended reading of `pt`, `dc`, `ms`, `nș`, `fb` and `bn` is explicit in the paired standard text. The standalone fragments remain unscored. Regional forms and chat shorthand deserve a native-speaker check for naturalness. Several prompts allow extraction from nearby context without interpreting every changed word.

Each UTF-8 JSON line contains string fields. `id` identifies a pair, `family` identifies related examples and `phenomenon` identifies the intervention. `standard` and `variant` preserve prompt text. `relation` follows the table. `expected` and `variant_expected` are corresponding short keys. `origin` is `synthetic` or `pr4`. `locale` is `ro-RO` for numeric answers and otherwise empty. Decimal keys use a comma and omit thousands separators. Times and exact identifiers are strings. `note` records why a row is unscored or needs special interpretation. Treat each family as a unit for splits, resampling and review. Keep these items out of training data.

## Regeneration and the optional pilot

Run from the repository root with the package installed or `PYTHONPATH=src`. The first two commands are offline. The last two use a separate ignored directory for the joined set.

```sh
python -m benchmarks.romanian_pairs validate
python -m benchmarks.romanian_pairs build
python -m benchmarks.romanian_pairs build --download
python -m benchmarks.romanian_pairs validate --pilot
```

`build --download` retrieves the [unaltered TSV](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/592ff0858b4c0e00f43bbc6bff666f1252bad6675407b533cfdb9a83b8742b4a/experiments/romanian-pairs/pairs.tsv) by Dan Stan from [tokenizer-bakeoff PR #4](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4). A cached copy must match the pinned SHA-256. To use a supplied copy, put it at the TSV path below and run `build --pilot`. The join keeps the pilot first, in source order. It retains IDs, prompt text, topics and keys, decoding the two literal `\n` markers to line breaks as in the upstream evaluator. Each pilot pair is its own resampling unit.

| File | SHA-256 |
|---|---|
| `data/romanian_pairs/pairs.jsonl` | `098b624dcc7ea96f0ca26620aaceb28089ea7575ee254b4d4eee06cbee6826fc` |
| `out/romanian-pairs/inputs/pairs.tsv` | `472813a1909d7517eb2447082c99d81a12320f6e23255bb24e4c7f92c75ce6ee` |
| `out/romanian-pairs/pairs.jsonl` | `d945eb1c43aba1546bcde8a557f3de2492928dfc08aec82cee4979c3741512d0` |

The new prompts and code follow this repository’s [Apache-2.0 license](../../LICENSE). The shared word rule comes from the same upstream revision, under Apache-2.0. See the [upstream notice](NOTICE). The upstream case generator identifies its 14 selected prompt pairs as MIT. It supplies no explicit case license for the remaining 12. The export records `NOASSERTION` for those 12. Confirm terms with the source before redistributing pilot text. The joined data, original TSV, combined review sheet and any pilot exports belong under `out/`.

## Independent review

Give a reviewer a **copy** of [review.jsonl](review.jsonl) without the answers, or use `out/romanian-pairs/review.jsonl` for the combined run. The deterministic shuffle hides IDs, families, notes and proposed labels. `item` binds the sheet to the exact input record and `same_variant` counts the occurrences of that visible variant. Compare shared surfaces to distinguish intentional collisions.

1. Check Romanian idiom, punctuation, intended meaning and whether each side has a unique defensible answer. Examine ambiguous abbreviations, regional usage, legal wording, dates, currency and OCR repairs closely.
2. Keep the two prompts, hash and count intact. Fill in `reviewer`, `decision` (`usable`, `revise` or `exclude`), `relation`, `expected`, `variant_expected` and `comment`. Use the same reviewer identifier across one complete sheet. Explain every revision or exclusion. For usable rows follow the answer rules above.
3. Run `python -m benchmarks.romanian_pairs review out/completed.jsonl`, adding `--pilot` for a combined sheet. The validator rejects missing, stale, modified, repeated and inconsistent items. It lists disagreements and non-usable rows for adjudication. It cannot verify identity or independence. Resolve disagreements before promoting any items. The command never changes the source labels.

## Inference Lab

The exporter writes two custom draft cases per answerable pair. Supply a new or empty destination. With the optional pilot downloaded, the following commands produce 1,100, 1,152 and 28 cases respectively.

```sh
python -m benchmarks.romanian_pairs export out/romanian-pairs/synthetic-lab
python -m benchmarks.romanian_pairs export out/romanian-pairs/joined-lab --pilot
python -m benchmarks.romanian_pairs export out/romanian-pairs/selected-lab --pilot-only
```

`--pilot-only` uses the 14-pair selection from [make_cases.py](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/592ff0858b4c0e00f43bbc6bff666f1252bad6675407b533cfdb9a83b8742b4a/experiments/romanian-pairs/make_cases.py). All exports use local case IDs, English titles and the Romanian short-answer instruction. Numeric grading uses `numberLocale="ro"` and zero tolerance, as in [Inference Lab PR #3](https://github.com/Romanian-AI-Initiative/rai-inference-lab/pull/3). Text grading accepts a final period and ignores case, except for exact identifier-copy questions. Cedilla cases accept either Romanian encoding in answers. Coding-related questions ask only for a stated value, never for a program to execute.

The pinned [schema and graders](https://github.com/Romanian-AI-Initiative/rai-inference-lab/tree/3a040f7cf87bd11862308f6eb7ecb62f98dbd9eb/benchmarks/lib) loaded all 1,152 combined cases and the 28 selected cases without errors. Supplying each key as a completed response passed every case. The opposite key failed on all 200 contrast sides. These are fixture checks. No live inference was run. A strict short-answer grader can reject a correct fact embedded in a sentence. Report format compliance separately when evaluating model outputs.

<details>
<summary>Reproduce the grader checks against a local Inference Lab checkout</summary>

Use a checkout at `3a040f7cf87bd11862308f6eb7ecb62f98dbd9eb` and the two joined exports above. Save the snippet as `out/romanian-pairs/check-lab.mjs`, then run this from the SuperBPE root with a TypeScript-capable Node version.

```sh
node --experimental-strip-types out/romanian-pairs/check-lab.mjs /path/to/rai-inference-lab out/romanian-pairs/joined-lab out/romanian-pairs/selected-lab
```

```js
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import assert from 'node:assert/strict'
const [lab, joined, selected] = process.argv.slice(2)
const lib = name => import(pathToFileURL(resolve(lab, 'benchmarks/lib', name + '.ts')))
const { loadCorpusDirectory } = await lib('caseSchema')
const { gradeCase } = await lib('graders')
const raw = readFileSync('out/romanian-pairs/pairs.jsonl', 'utf8')
const prompts = new Map()
for (const row of raw.trim().split('\n').map(JSON.parse)) {
  const keys = [row.expected, row.variant_expected]
  if (!keys[0]) continue
  for (const [i, side] of ['standard', 'variant'].entries()) {
    prompts.set('ro-pairs-' + row.id + '-' + side, [keys[i], keys[1-i]])
  }
}
for (const [dir, size] of [[joined, 1152], [selected, 28]]) {
  const { cases, errors } = loadCorpusDirectory(dir)
  assert.deepEqual(errors, [])
  assert.equal(cases.length, size)
  for (const item of cases) {
    const [key, other] = prompts.get(item.caseId)
    const grade = output => gradeCase(item, { output, technicalStatus: 'completed', finishReason: 'stop' }).status
    assert.equal(grade(key), 'PASS', item.caseId)
    if (key !== other) assert.equal(grade(other), 'FAIL', item.caseId)
  }
}
```

</details>

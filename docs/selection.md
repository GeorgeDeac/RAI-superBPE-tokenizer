# Selecting SuperBPE merges for Romanian

[Results, intervals and figures](../reports/selection/README.md) · [Translation and proxy training](../reports/selection/README.md#translation-held-out-text-and-proxy-training) · [Training code](../training/selection.py) · [Measurement code](../benchmarks/selection.py) · [Decoder experiment](scratch.md)

## Which checkpoint should I use?

Keep the tokenizer each model was trained with. **SuperBPE B Unicode + regional** is the v1.4.0 default. The comparisons below use the previous SuperBPE B Unicode as their reference. For a new pretraining run, choose the experiment that matches the constraint.

| Constraint | Candidate | Evidence and cost |
|---|---|---|
| Keep 96,512 entries and improve spelling robustness | SuperBPE B balanced refit | Saves 1,618 public tokens. Removing diacritics raises fertility by 0.869% instead of 0.986%. It changes existing IDs and lengthens 514 documents. |
| Keep the existing IDs and reduce fallback | SuperBPE B Unicode +1,792 | G2 fallback falls to 0.02128%. No public document lengthened. The new rows see little training exposure. |
| Keep the existing IDs and prioritize regional text | SuperBPE B Unicode + regional | The 1,280 Unicode and 512 regional additions save 3,570 public tokens with 0.02198% G2 fallback. Emoji stress is worse than allocating all 1,792 rows to Unicode. |
| Reduce total Romanian tokens in a new vocabulary | SuperBPE B balanced + extensions | Saves 5,188 tokens, with 372 longer documents. It changes existing IDs and needs 98,304 active rows. |

The other candidates remain experimental. Equal size does not imply interchangeable IDs. A refit changes second-stage token meanings, including in the aligned layout. Append-only extensions keep the input and output meanings of existing IDs but may emit new IDs. Train the additional rows, mask any remaining padding and rebuild tokenized datasets and caches before switching.

## Where the rules came from

[Wegmann et al. (2025)](https://aclanthology.org/2025.findings-acl.572/) study how tokenizer design affects sensitivity to language variation. Our [Romanian rewrite study](../reports/sensitivity/README.md) measures changes in token counts. The selection experiment below also tracks which individual merges survive a spelling edit.

The [archived tail](../data/selection/pool-tail.tsv.gz) holds the final 16,000 numeric rows of a 32,000-rule training run. The first 16,000 rows match the packaged SuperBPE B rules byte for byte. The original source was `experiments/plus/evidence/pool/rules.tsv` at local research revision `0c5487d`. The [training code](../training/selection.py) checks the reassembled pool against its SHA-256. No access to that branch is required. The pool used the same 80,000-entry first stage and [65% Romanian mix](training-data.md) as the packaged model.

We used the first 1,024 normalized characters of each of the same 8,192 training records used for the Unicode fit. The [evidence](../data/selection/evidence.json.gz) has one row per rule in pool order. It counts uses in clean text and uses that retain the original rule ID and character span after stripping Romanian diacritics or attempting one adjacent letter swap. It also stores two morphology flags as a sum and the number of letter-to-letter spaces. The [word candidates](../data/selection/words.json.gz) contain two first-stage IDs and the case-folded training frequency. These archives contain no document text.

For a rule with application count $a$ in the original pool, clean prefix count $n$ and surviving counts $s$ and $t$, the balanced score is

$$\log(a) - 0.50\frac{2n-s-t}{2(n+5)} + 0.18m - 0.12c.$$

Here $m$ counts a suffix-family match and a hyphenated clitic match, and $c$ counts word boundaries. A suffix family requires three different endings observed at least twice with the same stem in Romanian web text. This heuristic does not determine the lemma or part of speech. Word-boundary counts are a proxy for the risk of changing an earlier token after appending text.

Selection takes the highest-scoring available pair whose parents have already been selected. Earlier pool rank breaks ties. We restore original merge order, renumber dependencies, regenerate alignment and keep the original 512 Unicode repairs. The TSV support columns describe the original training pool. Added word and coverage rows have zero placeholders.

## What the controls isolate

- **SuperBPE B edit survival**, **SuperBPE B suffix families** and **SuperBPE B word boundaries** each enable only the named term alongside log frequency. The balanced refit enables all three and replaces 780 rules.
- **SuperBPE B word forms** reserves 512 slots for two-piece spellings of frequent training words from the suffix families. **SuperBPE B hybrid** uses the balanced score and reserves 256 slots. **SuperBPE B compact** also reserves 256 slots for complete scalar repairs built from two incomplete first-stage pieces. These are exploratory follow-ups to the initial selection runs.
- **SuperBPE B regional +512** and **SuperBPE B Unicode +1,792** append only the [regional](regional.md) or [Unicode](unicode-upgrade.md) pairs. The other three 98,304-entry candidates spend 1,280 entries on Unicode and 512 on regional pairs after starting from SuperBPE B Unicode, the balanced refit or the hybrid checkpoint.
- Only the archived training counts and preselected spelling heuristics determine the fits. We inspected evaluation results during development, so intervals are descriptive. A new held-out sample is needed before claiming a general improvement.

The [report](../reports/selection/README.md) pairs fresh SuperBPE runs with published RAI BPE 96k and Neurograf 80k comparisons on the same inputs. We separately encoded the Romanian-RRT test forms and cache probes for all 15 tokenizers. The RRT evaluation groups distinct lowercase noun, verb and adjective forms by lemma and part of speech, requiring at least two forms. Bootstrap draws sample 869 families with replacement and weight each distinct form once per selected family. The 414-sentence edit panel uses news, legal, medical and fiction sentences from the test split. Its final merge counts exclude Unicode and regional repairs. The [450-pair analysis](../reports/sensitivity/merges.md) includes hidden child merges and uses aligned byte spans.

## Deferred prefill

A merge spanning the next word can change a token already in the prompt cache. If another chunk is expected, the optional [prefill helper](../src/rai_superbpe/prefill.py) can postpone some work without changing the tokenizer. It returns a crop length and the IDs to process. This example uses a list to represent the cache.

```python
from rai_superbpe import load
from rai_superbpe.prefill import plan_prefill

tokenizer = load()
stream = tokenizer.stream()
cached = []
for part, final in [("Am plecat de", False), (" la gară.", True)]:
    change = stream.append(part)
    keep, inputs = plan_prefill(stream, change, len(cached), defer=1, final=final)
    cached[keep:] = inputs
assert cached == tokenizer.raw_batch(["Am plecat de la gară."])[0]
```

With a model, crop the previous cache to `keep` and prefill `inputs` when nonempty. Use the actual cached length at each update. Flush with `stream.append("")` and `final=True` if the last chunk was already processed. Defer only during prompt ingestion. Flush before using logits for generation. The original streaming behavior is unchanged.

![Cache rollbacks and deferred work](../reports/selection/prefill.svg)

Delaying one ID avoided all 72 rollbacks at word boundaries on this sample. Inside words, 128 of 500 updates still required a crop. Delaying two left six. Always honor the returned crop length. These results measure token work and give no guarantee of lower latency.

## Reproduce

From a source checkout with analysis dependencies, [G2 inputs and the external Neurograf tokenizer](benchmark-index.md#local-inputs), run the study or check the saved tables offline.

```sh
python -m benchmarks.selection --check
python -m benchmarks.selection --work out/new-selection --external-dir external --g2 ../upstream/tokenizer-bakeoff/corpus
python -m benchmarks.runner --home out/new-selection/bench run balanced --preset standard
```

The measurement builds missing arms, uses the [checkpoint runner](experiments.md) to cache five suites per fit and writes the comparison under `out/new-selection/report`. Repeat the command to reuse current measurements. Use a fresh directory after changing the training recipe. The runner checks individual checkpoint and measurement dependencies. To regenerate only the public tables and figures, use `python -m benchmarks.selection --render`.

For the full 12-suite comparison, supply a shared CUDA timing file from the [GPU replay](experiments.md#replay-the-original-studies). Put the following in `out/new-selection/bench/config.toml`, adjusting the path relative to that file. Add the other [input locations](experiments.md#configure-data-once) when needed.

```toml
[inputs]
cuda = "../../replay/gpu/cuda.json"
```

Then run `python -m benchmarks.selection --work out/new-selection --full`. This requires the model dependencies and CUDA for the proxy runs. It adds held-out, translation, runtime, integration, multilingual, proxy and GPU results for every SuperBPE configuration. The recorded run used `RAYON_NUM_THREADS=3`, `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1`. Use the same settings when inspecting that registry. Measurements with different thread limits have different cache keys.

To build independent folders without running evaluations, use `python -m training.selection --out out/refits --extensions`. Add `--sample path/to/sample.jsonl` to recompute the training evidence and require an exact match. For just one fixed-size arm use `--recipes balanced` without `--extensions`. Load each folder with `rai_superbpe.load_path`. The [decoder comparison](scratch.md) includes the released regional checkpoint and the balanced refit.

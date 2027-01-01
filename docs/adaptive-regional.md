# Adaptive regional allocation for SuperBPE B Unicode + regional

**The unweighted pool used the fewest tokens across the five regional FLORES-200 translations.** It saved 3.53% against SuperBPE B Unicode + regional v1.4.0. Rewarding cross-language use increased the number of rules that fired in several training languages from 324 to 347. That reward cost 387 tokens on the five translations and saved 9,342 across all 204 subsets relative to the unweighted pool.

[All tables](../reports/adaptive-regional/README.md) · [Per-dataset counts](../reports/adaptive-regional/counts.csv) · [Fit and support](../reports/adaptive-regional/fit.json) · [Trainer](../training/adaptive_regional.py) · [Benchmark](../benchmarks/adaptive_regional.py)

![Token savings on five aligned FLORES-200 translations](../reports/adaptive-regional/savings.svg)

## What changes at the same vocabulary size?

Every candidate keeps the first 97,792 IDs and adds exactly 512 rules. The starting checkpoint is SuperBPE B Unicode with the [1,280-ID Unicode extension](unicode-upgrade.md). All five policies refit on the upgraded tokenizer. The [v1.4.0 builder](training-data.md#regional-pair-training) originally ranked pairs at 96,512 IDs, then skipped incompatible pairs after the Unicode upgrade. Its final 512 differ from a fresh equal rotation. Comparing to both controls separates the effect of refitting from the effect of allocation.

| Policy | Five regional sides | Saved vs v1.4.0 | Saved vs equal | Extra Romanian document tokens vs v1.4.0 |
|---|---:|---:|---:|---:|
| SuperBPE B Unicode + regional v1.4.0 | 648,095 | — | −0.48% | 0 |
| Equal rotation | 645,025 | 0.47% | — | 261 |
| Residual fragmentation | 630,822 | 2.67% | 2.20% | 1,084 |
| Expected savings | 631,359 | 2.58% | 2.12% | 1,418 |
| Minimum + pool | 625,197 | 3.53% | 3.07% | 762 |
| Minimum + reward | 625,584 | 3.47% | 3.01% | 814 |

The rewarded pool saved 9.06% on Serbian Cyrillic, 4.39% on Bulgarian and 4.79% on Ukrainian against v1.4.0. It cost 1.79% on German and 1.70% on Hungarian. Only the expected-savings allocation beat v1.4.0 on Hungarian, by 291 tokens. The five sides had 38 partial UTF-8 tokens under every policy. The compression changes came from longer letter sequences.

For a Romanian-heavy workload, every refit used more tokens than v1.4.0 across Wikipedia, books, legal text and web documents combined. The rewarded pool's 814 extra tokens amount to 0.026%. No existing neural checkpoint should switch tokenizers on that evidence. The final 512 IDs can change meaning, and these measurements do not establish language-model quality or runtime performance.

## How allocation works

The trainer reads the same [325 Wikipedia articles](regional.md#data-licensing-and-exclusions) as the original six-language run, with the same exclusions, order and 2,999,999 UTF-8 bytes. It checks each language's input digest against the [frozen sample](../reports/regional/vocab.json). Romanian, German, Hungarian, Ukrainian, Bulgarian and Serbian each contribute about 500,000 bytes.

The [existing ranker](../training/regional_fit.py) enumerates pairs of adjacent content IDs within each article, using literal text. A candidate needs at least three supporting articles in a nominating language. Its bytes must form a new sequence of letters, optionally with one leading ASCII space. Rank by descending article support, descending occurrences and ascending operand IDs. Rotations skip occupied surfaces within the same turn. Every merge consumes two source IDs, so a later rule can lose occurrences to a previous rule but cannot acquire new ones.

![Training nominations and cross-language use](../reports/adaptive-regional/allocation.svg)

| Mode | How the 512 turns are assigned |
|---|---|
| `equal` | Rotate through the six lists in the order above. Romanian and German receive 86 turns each, the other four receive 85 each. |
| `fragmentation` | Allocate in proportion to source token boundaries per alphabetic character inside letter sequences. Include boundaries within a multibyte letter and exclude spaces and punctuation. |
| `savings` | For each language in isolation, apply its first 85 supported pairs in order on its own training text. Allocate in proportion to tokens saved after resolving overlaps. |
| `minimum` | Give each language 48 turns. Spend each of the remaining 224 on the pair saving the most training tokens across all six languages. |
| `shared` | Keep those same 288 reserved turns. For the other 224, score each pair by its total remaining savings plus the savings outside its largest beneficiary. |

Both proportional policies use the largest remainder method, breaking ties in language order. The pilot depth is the integer part of 512 divided by six. The floor of 48 preserves more than half of the equal turns for each language. These choices, the one-for-one reward and all tie-breaks are fixed in the trainer. No FLORES or held-out scores enter the fit.

For the pool, if a pair saves 12 tokens in one language and 4 in another, its unweighted score is 16 and its rewarded score is 20. Both scores use all six training samples, including occurrences in languages below the nomination threshold. The largest eligible contributor gets the nomination, with language order breaking ties. The pair with the highest current score wins, breaking ties by ascending ID pair. The trainer recomputes gains when an earlier merge blocks occurrences. Overlapping matches resolve left to right. The benchmark checks each of the 512 predicted application counts per language against the fitted tokenizer. Reserved turns can produce inactive rules when earlier merges consume every match.

The [ByteSpan paper](https://arxiv.org/pdf/2506.18639#page=7) motivates comparing multilingual allocation strategies. This experiment uses the existing SuperBPE pair learner. It requires no additional inference component.

## Held-out evidence

All tokenizers are frozen before the evaluation text is loaded. Each independently encodes 415,212 inputs in literal mode. The scorer verifies exact decoded text, concatenated token bytes, valid content IDs and no increases against the 97,792-ID source. The [counts](../reports/adaptive-regional/counts.csv) also report increases and decreases against the released tokenizer.

- **FLORES-200** uses all 204 subsets, 997 dev and 1,012 devtest rows each, with sentence edges stripped. The five regional translations are German, Hungarian, Ukrainian, Bulgarian and Serbian Cyrillic. The main total sums their counts across both splits. Devtest alone used 320,480 tokens for the unweighted pool and 320,715 for the rewarded pool, against 332,309 in v1.4.0.
- **Document sets** cover the three public Romanian domains and the locked Romanian web, English, code and mathematics samples. English, code and mathematics stay separate from the Romanian total.
- **Uncertainty** uses 10,000 paired resamples of the [562 source articles](../reports/parallel/README.md), seed 42. Each draw preserves the grouping of all five translations and reuses the same weights across tokenizers. Savings are `100 × (1 − candidate / reference)` on totals. The intervals are the 2.5th and 97.5th percentiles. They describe sampling variability on this panel. They do not measure fit variability across Wikipedia samples or adjust for multiple comparisons.

The [original overlap audit](../reports/regional/overlap.json) covers these same mixed training excerpts, the Romanian documents and FLORES. Two three-byte substrings outside the study languages matched. No complete record or held-out Romanian paragraph matched. The audit cannot rule out paraphrases or overlap with earlier training stages. See [training sources and licensing](regional.md#data-licensing-and-exclusions) and the [evaluation data notice](../THIRD_PARTY.md). Raw text stays outside the reports.

## Replay and build

From the repository root, install the test dependencies. The check reads the shipped models and archived evidence locally. It verifies the source and appended rule hashes, budgets, rotation and support invariants, reconstructs all per-document lengths from the [compressed observations](../reports/adaptive-regional/observations.json.gz), and compares regenerated tables, intervals and figures. It does not refit or re-encode. Use `--render` to rewrite the derived files.

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests/test_adaptive_regional.py
python -m benchmarks.adaptive_regional --check
python -m benchmarks.adaptive_regional --render --report-dir out/adaptive-render
```

A fresh replay needs PyArrow, the [two exclusion files and pinned Wikipedia ranges](regional.md#build-or-replay), the [FLORES archive](parallel.md) and the [four supplemental JSONL files](evaluation.md) with their [recorded hashes](../reports/experiment/input_hashes.json). The original run used Python 3.12.8, tokenizers 0.23.3, NumPy 2.6.0 and PyArrow 27.0.0. Set `RAYON_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=2` to limit CPU parallelism. No GPU is required.

```sh
python -m pip install pyarrow==27.0.0
python -m benchmarks.adaptive_regional --refresh --download --corpus ../upstream/tokenizer-bakeoff/corpus --flores out/parallel-inputs/flores.tgz --heldout heldout --report-dir out/adaptive-replay --output out/adaptive-model
python -m benchmarks.adaptive_regional --check --report-dir out/adaptive-replay
```

The download flag only fetches missing pinned Wikipedia ranges. Omit it for an offline refresh. The report directory defaults to `reports/adaptive-regional` for raw and derived evidence. Rendering into a new directory copies the two saved inputs there first. The separate checkpoint destination defaults to `out/research/adaptive-regional`. A refresh accepts an identical existing model there.

To apply a policy to another compatible 97,792-ID upgrade, use a fresh destination. The builder tokenizes the same Wikipedia sample again with the supplied source and preserves any verified alignment by identity on the 512 new IDs. Both ranking and marginal savings use that source's own IDs. The example runs the equal control and the rewarded pool on the same input.

```python
from pathlib import Path
from rai_superbpe import load_path
from training.adaptive_regional import extend_checkpoint

source = Path("out/research/optimized-unicode")
for mode in ("equal", "shared"):
    path = extend_checkpoint(source, Path("out") / f"regional-{mode}", mode=mode)
    assert load_path(path).get_vocab_size() == 98_304
```

Pass `mode="minimum"` for the unweighted pool. The default `mode="shared"` identifies the cross-language experiment. The comparison above used the original Unicode upgrade throughout.

# Robustness-aware SuperBPE training pilot

Across 926 held-out rows, Robustness-aware SuperBPE used 40 more tokens on clean text and 383 fewer after both edits than Frequency-only SuperBPE. Exact second-stage survival under both edits rose by 5.14 percentage points. The pooled split-word rate was the same for both methods in every condition.

**Most of the savings came from Wikipedia.** Its held-out excerpts accounted for 343 of the 383 tokens saved after both edits. Across news, legal, medical and fiction text, the reduction was 40 of 21,344 tokens (0.19%). For transpositions alone, the pooled interval includes zero.

This exploratory CPU experiment uses two new, small vocabularies. All shipped tokenizers and defaults remain unchanged.

## Held-out results

| Input | Training method | Tokens | Bytes per token | Saved vs first stage | Split words | Surviving merges | Survival | Split merges |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | Frequency-only SuperBPE | 31,834 | 3.682 | 12.81% | 37.78% | 1,525/1,525 | 100.00% | 0.00% |
| Clean | Robustness-aware SuperBPE | 31,874 | 3.677 | 12.70% | 37.78% | 1,634/1,634 | 100.00% | 0.00% |
| Diacritics removed | Frequency-only SuperBPE | 36,435 | 3.075 | 6.31% | 44.53% | 788/1,525 | 51.67% | 48.33% |
| Diacritics removed | Robustness-aware SuperBPE | 36,033 | 3.109 | 7.34% | 44.53% | 929/1,634 | 56.85% | 43.15% |
| One transposition | Frequency-only SuperBPE | 33,993 | 3.448 | 10.56% | 39.90% | 1,285/1,525 | 84.26% | 15.74% |
| One transposition | Robustness-aware SuperBPE | 33,957 | 3.451 | 10.66% | 39.90% | 1,404/1,634 | 85.92% | 14.08% |
| Both edits | Frequency-only SuperBPE | 37,952 | 2.952 | 5.50% | 46.12% | 714/1,525 | 46.82% | 53.18% |
| Both edits | Robustness-aware SuperBPE | 37,569 | 2.982 | 6.45% | 46.12% | 849/1,634 | 51.96% | 48.04% |

A surviving merge is a final second-stage token with the same identifier and character span in the same row. Each arm uses its own clean emissions as the denominator. Internal rules absorbed into longer tokens are excluded. Split merges are clean emissions whose spans now overlap multiple output tokens. Split words are runs of letters touching multiple tokens. Savings use the shared first stage on that input. Removing diacritics changes UTF-8 byte counts.

### Paired token differences (Robustness-aware SuperBPE minus Frequency-only SuperBPE)

| Input | Changed inputs | Token difference | Relative difference | 95% interval | Shorter rows | Longer rows |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0 | +40 | +0.13% | +0.02% to +0.23% | 76 | 109 |
| Diacritics removed | 901 | -402 | -1.10% | -1.26% to -0.96% | 269 | 2 |
| One transposition | 926 | -36 | -0.11% | -0.21% to +0.00% | 137 | 99 |
| Both edits | 926 | -383 | -1.01% | -1.14% to -0.89% | 287 | 3 |

Percentages divide by the frequency-only token count. Intervals use the 25th and 975th ordered values from 1,000 paired bootstrap draws of pooled rows with replacement (seed 42). They describe row variation conditional on this fit. Sentences within a source may be correlated.

### Transfer across domains

Token differences again subtract Frequency-only SuperBPE from Robustness-aware SuperBPE. Negative values favor Robustness-aware SuperBPE. Survival columns use both edits. The [aggregate results](pilot.json) include all domain and edit combinations.

| Domain | Rows | Clean | Diacritics removed | One transposition | Both edits | Frequency-only SuperBPE survival | Robustness-aware SuperBPE survival |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | 512 | +68 | -363 | -8 | -343 | 43.13% | 48.21% |
| News | 77 | -7 | -10 | -7 | -10 | 66.00% | 71.93% |
| Legal | 113 | -9 | -11 | -9 | -11 | 63.77% | 69.23% |
| Medical | 83 | -7 | -8 | -7 | -8 | 76.36% | 80.65% |
| Fiction | 141 | -5 | -10 | -5 | -11 | 62.90% | 65.15% |

## Training and evaluation protocol

Only Wikipedia excerpts from the [local proxy training split](../../docs/domain.md#reproduction) enter fitting. Sort 4,096 distinct Wikipedia article identifiers by SHA-256, reserve the first 512 for evaluation and fit on the remaining 3,584. Exclude all synthetic templates. After fitting both arms, evaluate on the reserve and four genres from the [Romanian Reference Trees test split](../../data/ud/README.md), grouped by the documented news, legal, medical and fiction document prefixes. A case-folded overlap check across groups includes generated views. No evaluation prompts, scores or labels enter either fit or rule selection.

Fit one 4,096-entry Romanian byte-level BPE first stage (digits + hyphens) on clean training rows. Both arms add exactly 256 ranked rules, with at least 4 distinct clean articles per pair. The package filter excludes control identifiers, incomplete UTF-8, numeric text and sentence boundaries. Reject duplicate spellings. Count adjacent pairs including overlaps, break ties by lowest identifier pair and replace left to right without overlap. Recount affected rows after each rule. A dependent rule consumes at least one earlier second-stage identifier. Cross-word rules contain letters in at least two whitespace-separated fields.

Frequency-only SuperBPE ranks by clean frequency. Robustness-aware SuperBPE starts with that count. Each of two independently tokenized training edits adds one point for each clean occurrence that retains both adjacent identifiers at the same spans. These counts approximate token savings. The edits strip all Romanian diacritics or swap one adjacent pair of unequal interior letters, indexed by the SHA-256 of the normalized row modulo eligible positions. Rows with no possible edit stay in the sample. The combined stress test swaps first and strips second, and is used only for evaluation.

| Training method | Rules | Dependent rules | Cross-word rules | Clean training replacements |
|---|---:|---:|---:|---:|
| Frequency-only SuperBPE | 256 | 157 | 208 | 32,543 |
| Robustness-aware SuperBPE | 256 | 127 | 184 | 32,109 |

The arms share 184 new spellings. The portable SuperBPE runtime validates both tables and round-trips all evaluated inputs. The pilot has one split, a small Wikipedia-only fit and two artificial edit types. Its results cannot establish real user error rates, model quality or gains at release vocabulary sizes.

## Reproduction

Use Python 3.12 and tokenizers 0.23.3 from the repository root. Supply the verified local training file at `out/domain/proxy/train.jsonl` or pass `--train`. See the [proxy preparation instructions](../../docs/domain.md#reproduction) and [source notices](../../data/domain/NOTICE). Only the proxy preparation step needs the local Wikipedia shard and tokenizer-bakeoff corpus. No network, model checkpoint or GPU is required.

```powershell
$env:PYTHONPATH = 'src'
$env:RAYON_NUM_THREADS = '4'
$python = '../.venv-audit/Scripts/python.exe'
& $python training/robust_pilot.py
& $python training/robust_pilot.py --check
& $python -m pytest -q tests/test_robust_pilot.py
```

The check refits both arms and compares both reports without rewriting them. Scratch bundles are temporary. The reports contain aggregate counts and hashes only.

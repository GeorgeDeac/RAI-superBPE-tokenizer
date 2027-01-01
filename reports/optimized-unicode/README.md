# SuperBPE B Unicode at a fixed vocabulary size

**Training-ranked rules produced 1,165 more partial tokens** and 556 more tokens overall on 2,250 held-out documents. 12 documents got shorter and 12 got longer. Keep the previous upgrade for general use.

[Method and replay](../../docs/optimized-unicode.md) · [Paired counts](paired.json.gz) · [All panels](counts.csv) · [Summary](summary.json) · [ID use](allocation.csv)

All variants start from SuperBPE B Unicode · 65% Romanian · digits + hyphens. Frozen has 96,512 IDs. Each other row has 97,792 IDs before any regional extension. Previous uses the published priority lists. Only the forced diagnostic requires all 80 probe emoji.

## Held-out text

![Partial tokens by held-out domain](evaluation.svg)

| Allocation | Tokens | Partial tokens | Split characters | Affected documents | Fallback |
|---|---:|---:|---:|---:|---:|
| Frozen | 1,573,642 | 5,797 | 2,718 | 75 | 0.3684% |
| Previous | 1,572,069 | 2,753 | 1,247 | 49 | 0.1751% |
| Training-ranked | 1,572,625 | 3,918 | 1,856 | 53 | 0.2491% |
| Forced diagnostic | 1,572,627 | 3,921 | 1,857 | 53 | 0.2493% |

Fallback is the share of emitted tokens that contain incomplete UTF-8. The largest single increase was 1,224 partial tokens on a maths document. All results include this document.

| Domain | Documents | Previous partial | Training-ranked partial | Fewer | More | Token change |
|---|---:|---:|---:|---:|---:|---:|
| Web | 1,526 | 68 | 83 | 1 | 2 | +7 |
| English | 230 | 327 | 299 | 1 | 0 | -20 |
| Code | 299 | 1,381 | 1,102 | 6 | 4 | -164 |
| Mathematics | 195 | 977 | 2,434 | 4 | 6 | +733 |

Fewer and more count documents with a change in partial tokens. Token change includes complete and partial pieces.

## Exposure on the fitting sample

![New IDs grouped by training exposure](allocation.svg)

| Allocation | Active IDs | At least 10 hits | New tokens | Partial tokens | Prefix IDs | Space IDs |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0 | 0 | 0 | 18,683 | 0 | 0 |
| Previous | 476 | 77 | 2,730 | 13,221 | 96 | 590 |
| Training-ranked | 664 | 170 | 5,206 | 7,441 | 132 | 438 |
| Forced diagnostic | 639 | 171 | 5,086 | 7,707 | 126 | 450 |

An ID can be both a prefix and space-prefixed. The [training counts](training.json) determine the [saved rules](rules.json). These exposure figures describe the same 14,336 excerpts.

## Emoji diagnostics

Unicode 16.0 contributes 3,781 fully qualified forms, each tested bare and after one ASCII space. The last column drops every single and sequence containing any probe character, leaving 7,168 inputs. The two context columns pool singles and sequences separately for each context.

| Allocation | Bare fallback | After space | All 7,562 | Outside the probe |
|---|---:|---:|---:|---:|
| Frozen | 95.4330% | 95.3842% | 95.4085% | 95.5073% |
| Previous | 47.4427% | 47.4090% | 47.4258% | 47.1357% |
| Training-ranked | 48.3812% | 48.3670% | 48.3741% | 48.1221% |
| Forced diagnostic | 47.2197% | 47.2070% | 47.2133% | 48.1221% |

### Benchmark-informed diagnostic

Complete counts are out of 80 per context. The last three columns count partial tokens across 288 Romanian passages, first clean and then with emoji substitutions.

| Allocation | Bare complete | After space | Clean | 10% edits | 100% edits |
|---|---:|---:|---:|---:|---:|
| Frozen | 0 | 4 | 46 | 4,654 | 46,164 |
| Previous | 66 | 66 | 22 | 814 | 8,350 |
| Training-ranked | 66 | 66 | 22 | 814 | 8,350 |
| Forced diagnostic | 80 | 80 | 22 | 22 | 22 |

The forced diagnostic spends 28 rows on the 14 missing characters in both contexts. Its gain over training-ranked rules disappears outside the probe. No boundary repair was active. The 22 partial tokens on clean text remain after substitution.

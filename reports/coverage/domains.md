# Byte coverage across languages and domains

On 2,250 heldout documents, **SuperBPE B Unicode + regional** (the v1.4.0 default) reduced partial tokens from **5,797 to 2,753** compared with SuperBPE B Unicode. It used 1,959 fewer tokens overall (0.124%). On the paired FLORES-200 translations, the new default produced 0 partial tokens for Romanian and 2 for English.

![Partial-token rates for five tokenizers across six datasets](domains.svg)

## Matched sentences and heldout documents

Each cell shows **total tokens / partial tokens**. A partial token starts or ends inside a UTF-8 code point. Fallback is the share of all tokens that are partial. A four-byte character can count as several partial tokens but only one split code point.

| Dataset | Inputs | SuperBPE B | SuperBPE B Reuse | SuperBPE B Unicode | SuperBPE B Unicode + regional | RAI BPE |
|---|---:|---:|---:|---:|---:|---:|
| FLORES RO | 2,009 | 47,984 / 16 | 47,984 / 16 | 47,976 / 0 | 47,965 / 0 | 60,224 / 16 |
| FLORES EN | 2,009 | 46,006 / 18 | 46,006 / 16 | 45,998 / 2 | 45,994 / 2 | 55,784 / 20 |
| Web | 1,526 | 878,970 / 329 | 878,970 / 245 | 878,875 / 139 | 878,542 / 68 | 1,074,951 / 293 |
| English | 230 | 183,407 / 454 | 183,407 / 450 | 183,361 / 362 | 183,306 / 327 | 222,652 / 444 |
| Code | 299 | 266,468 / 2,134 | 266,468 / 2,114 | 266,288 / 1,774 | 266,019 / 1,381 | 290,931 / 2,303 |
| Mathematics | 195 | 245,446 / 4,178 | 245,446 / 4,090 | 245,118 / 3,522 | 243,816 / 977 | 314,774 / 7,213 |

| Model | Vocabulary | FLORES RO vs EN | Heldout bytes/token | Heldout fallback | Heldout inputs with splits |
|---|---:|---:|---:|---:|---:|
| SuperBPE B | 96,000 | +4.299% | 5.2620 | 0.4507% | 125 |
| SuperBPE B Reuse | 96,000 | +4.299% | 5.2620 | 0.4382% | 113 |
| SuperBPE B Unicode | 96,512 | +4.300% | 5.2642 | 0.3684% | 75 |
| SuperBPE B Unicode + regional | 98,304 | +4.285% | 5.2707 | 0.1752% | 49 |
| RAI BPE | 96,000 | +7.959% | 4.3524 | 0.5387% | 156 |

The gap compares total Romanian tokens with total English tokens on the same sentences. Higher bytes per token means better compression on the same normalized text. Heldout ratios pool all four files, so longer documents contribute more.

### How do other tokenizers compare on the same four domains?

The [wider comparison](../leaderboards/domains.md#held-out-documents) flags tokens that produce a replacement character when decoded alone. This also flags 184 intact replacement characters in the math text for SuperBPE B Unicode. That explains its 0.380% pooled rate below compared with 0.3684% using exact byte boundaries above.

![Bytes per token and fallback estimates on 2,250 documents](../leaderboards/domains.svg)

## All 204 FLORES language and script variants

Each variant has the same 997 dev and 1,012 devtest positions. The totals below include Romanian and English once. Each language contributes equally many sentences, while scripts with more tokens carry more weight in the pooled fallback rate.

| Model | Tokens | Partial | Fallback | Split code points | Shorter than SuperBPE B | Longer than SuperBPE B |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B | 44,796,468 | 24,732,113 | 55.210% | 10,168,111 | 0 | 0 |
| SuperBPE B Reuse | 44,796,468 | 24,209,817 | 54.044% | 9,906,963 | 0 | 0 |
| SuperBPE B Unicode | 44,464,927 | 24,069,031 | 54.130% | 9,836,570 | 101,410 | 0 |
| SuperBPE B Unicode + regional | 42,164,138 | 20,224,778 | 47.967% | 7,927,678 | 196,721 | 0 |
| RAI BPE | 45,880,556 | 25,977,049 | 56.619% | 10,816,319 | 101,509 | 223,186 |

Compared with SuperBPE B, SuperBPE B Reuse reduced partial tokens in 148 variants, SuperBPE B Unicode in 203 and SuperBPE B Unicode + regional in 204. With the new default, 92.94% of tokens on Japanese text were partial, compared with 0.01% on Russian.

### Five languages in the regional training mix

Across the five non-Romanian languages in the [regional fit](../../docs/regional.md), the total fell from 770,401 to 648,095 tokens (**15.88% fewer**) and from 27,814 to 38 partial tokens. The comparison includes both the 1,280 extra Unicode rules and the 512 regional merges. Each cell shows **total tokens / partial tokens**.

| Dataset | Inputs | SuperBPE B Unicode | SuperBPE B Unicode + regional |
|---|---:|---:|---:|
| German | 2,009 | 107,028 / 8 | 99,721 / 4 |
| Hungarian | 2,009 | 129,151 / 2 | 115,157 / 2 |
| Ukrainian | 2,009 | 183,843 / 6,330 | 149,467 / 20 |
| Bulgarian | 2,009 | 169,941 / 302 | 141,459 / 2 |
| Serbian Cyrillic | 2,009 | 180,438 / 21,172 | 142,291 / 10 |

### Which writing systems account for the difference?

The [wider comparison](../leaderboards/domains.md#flores-200-across-204-language-and-script-subsets) groups the same 204 subsets by script and separates Romanian and English from the other Latin-script texts. Compare tokenizers within each column because UTF-8 character width varies by script.

![Compression and estimated fallback by script](../leaderboards/domains-languages.svg)

## Robustness probes

| Dataset | Inputs | SuperBPE B | SuperBPE B Reuse | SuperBPE B Unicode | SuperBPE B Unicode + regional | RAI BPE |
|---|---:|---:|---:|---:|---:|---:|
| Numbers | 1,000 | 11,496 / 0 | 11,496 / 0 | 11,496 / 0 | 11,496 / 0 | 24,951 / 0 |
| Literal controls | 128 | 859 / 0 | 859 / 0 | 859 / 0 | 859 / 0 | 962 / 0 |
| Mixed stress | 8,000 | 80,878 / 13,388 | 80,878 / 13,356 | 80,862 / 13,356 | 77,757 / 7,892 | 89,803 / 14,786 |
| Unicode | 72 | 966 / 694 | 966 / 694 | 764 / 290 | 739 / 243 | 1,017 / 745 |
| Emoji | 48 | 577 / 450 | 577 / 450 | 577 / 450 | 399 / 147 | 546 / 408 |

The mixed stress set uses 1,000 cases per family from the existing generator with seed 742909. The numeric set uses the existing seed-30 templates. Each of the 128 controls is encoded as literal text. Dedicated Unicode and emoji cases run alone, after a space and in a sentence fragment. They cover stacked marks, bidirectional text, nonbreaking spaces, a literal U+FFFD, rare code points, skin tones, joiners, flags and variation selectors. On the emoji probes, partial tokens fell from 450 with SuperBPE B Unicode to 147 with SuperBPE B Unicode + regional. These probes measure behavior on specific strings.

## Per-input checks

All five tokenizers reconstructed the normalized text and its UTF-8 bytes exactly on all **421,334 inputs**. No literal input emitted a reserved ID. Relative to SuperBPE B, none of the three SuperBPE variants increased any individual token count or partial-token count. The same checks passed for SuperBPE B Unicode + regional against SuperBPE B Unicode. A shorter encoding with the same number of partial tokens has a higher fallback rate. The table uses SuperBPE B as the reference.

| Model | Shorter | Same length | Longer | Fewer partial tokens | More partial tokens | Higher fallback rate |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Reuse | 0 | 421,334 | 0 | 94,140 | 0 | 0 |
| SuperBPE B Unicode | 101,515 | 319,819 | 0 | 101,515 | 0 | 0 |
| SuperBPE B Unicode + regional | 197,770 | 223,564 | 0 | 176,743 | 0 | 4,072 |
| RAI BPE | 102,819 | 87,898 | 230,617 | 50,256 | 81,052 | 99,580 |

FLORES follows the [parallel study](../../docs/parallel.md) and trims sentence edges. The tokenizer applies NFC and maps Romanian cedillas to comma-below letters. This changes one sentence on each of the Romanian and English sides. Across FLORES, 18,772 sentences change, including 1,509 in Turkish. The heldout reader normalizes before encoding. The CSV counts normalization changes relative to what the encoder received. These results concern tokenization only.

## Reproduce offline

[Per-dataset CSV](domains.csv) · [Pooled counts and SHA-256 locks](domains.json) · [Benchmark source](../../benchmarks/coverage_domains.py)

Use the repository's benchmark dependencies and a local copy of the [pinned FLORES-200 archive](../../data/parallel.json). The heldout directory must contain the original web, en, code and maths JSONL files matching [the experiment hashes](../experiment/input_hashes.json). The report contains no corpus text.

```sh
python -m benchmarks.coverage_domains --flores /path/to/flores.tgz --extra-domains /path/to/heldout --check
```

Run from the repository root with the local package installed. Replace `--check` with `--output out/coverage` for fresh files. The benchmark uses `load()` with the IDs below and `raw_batch()` without added controls. It checks all five tokenizers against the archived Romanian and English FLORES lengths. For SuperBPE B and RAI BPE it also checks the archived lengths on all four heldout files. Each CSV digest covers ordered pairs of token and partial-token counts as little-endian unsigned 32-bit integers. Positive savings mean fewer tokens than SuperBPE B.

- SuperBPE B uses `quota-both-B`
- SuperBPE B Reuse uses `quota-both-B-reuse`
- SuperBPE B Unicode uses `quota-both-B-unicode`
- SuperBPE B Unicode + regional uses `quota-both-B-unicode-regional`
- RAI BPE uses `ro70-baseline`

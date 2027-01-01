# Can a byte model improve Romanian SuperBPE merges?

[Results and figures](../reports/bytespan/README.md) · [Trainer](../training/bytespan.py) · [Benchmark](../benchmarks/bytespan.py) · [Tests](../tests/test_bytespan.py)

**SuperBPE B Frequency gave the shortest clean Romanian encoding** among five matched fits. SuperBPE B Combined used 3,479 extra clean tokens across 4,652 Romanian documents. It saved 2,806 tokens on 1,526 web documents after a letter swap and diacritic removal. The samples differ, so subtracting the two counts would overstate the evidence for a net cost.

![Clean Romanian compression and stability under spelling edits](../reports/bytespan/comparison.svg)

Keep the tokenizer that matches the trained model. These experimental checkpoints share 80,000 entries with SuperBPE B and assign new meanings to the final 16,000 IDs. Switching requires new tokenized data and compatible model weights. SuperBPE B Unicode + regional remains the v1.4.0 reference at 98,304 entries. Across all seven clean domains it used 60,312 fewer tokens than SuperBPE B Frequency.

For the same five refits, see [Romanian word boundaries and rewrite sensitivity](../reports/interactions/README.md#bytespan-inspired-refits-at-96000-ids)
and [paired decoder loss at 96,000 IDs](../reports/interactions/README.md#96000-ids).
The decoder training sample starts after both tokenizer training partitions.

| Fit | Seed 42 BPB | Seed 73 BPB | Mean BPB |
|---|---:|---:|---:|
| SuperBPE B Frequency | 2.80402 | 2.79371 | 2.79887 |
| SuperBPE B Surprisal | 2.77776 | 2.79920 | 2.78848 |
| SuperBPE B Entropy | 2.78831 | 2.79202 | 2.79017 |
| SuperBPE B Combined | 2.77613 | 2.80571 | 2.79092 |
| SuperBPE B Seeded | 2.79809 | 2.78487 | 2.79148 |

Lower bits per byte (BPB) means the decoder assigned higher probability to
the evaluation text. The ranking depends on the seed. SuperBPE B Combined
finished first at seed 42 and last at seed 73. Both SuperBPE B Entropy and
SuperBPE B Seeded beat SuperBPE B Frequency at both seeds. The earlier
RAI BPE 96k control reached 2.75373 BPB on average, ahead of all five.
Its training history differs, so it cannot isolate the effect of merge scoring.

## What comes from ByteSpan

[Goriely et al., *ByteSpan: Information-Driven Subword Tokenisation*, §§2.2–3](https://arxiv.org/html/2506.18639v1#S2.SS2) use a separate autoregressive byte model to locate predictable runs. Their combined constraint accepts a continuation if its information value falls below a global threshold **or** decreases relative to the preceding byte. One vocabulary strategy seeds BPE with predictable units. The byte model can then be discarded.

This study adapts the method to ranked SuperBPE inference. The paper experiments with a Transformer, maximal spans, pre-token boundaries, a percentile threshold, 50% seeding and longest-prefix inference. Here a CPU four-gram scores UTF-8 bytes. Candidates are reachable pairs of existing pieces, including pairs across word boundaries. Intermediate merges consume vocabulary slots. Three variants give partial credit for predictable interiors. The seeded fit reserves 2,048 of 16,000 rules for fully predictable occurrences, then switches to ordinary frequency. The edit reward and the scoring weights below are local experiments.

## Three separate data roles

The [historical training data](training-data.md) supply a fixed prefix of `parts/ro.jsonl`. Normalize each document once and keep its first 2,048 Unicode code points. Deduplicate those strings in file order across both training partitions. The second partition lost one duplicate. The split uses zero-based row indices with an exclusive upper bound.

| Purpose | Input | Documents | UTF-8 bytes |
|---|---|---:|---:|
| Learn causal byte probabilities | Romanian web rows `[0, 4096)` | 4,096 | 6,405,466 |
| Score bytes and learn tokenizer rules | Romanian web rows `[4096, 12288)` | 8,191 | 12,771,344 |
| Evaluation only | Full web, Wikipedia, books, legal, English, code and maths documents | 5,376 | 19,954,345 |

The trainer checks the raw prefix digest. The benchmark checks the seven source hashes in [the training manifest](../data/training.json) and rejects exact normalized evaluation-prefix matches to either training partition. The two new training inputs are disjoint. The shared stage-one vocabulary comes from the earlier multilingual fit and may have seen both training partitions. The checks cannot exclude near-duplicates or shorter shared passages. No evaluation document enters the four-gram, the edit features or the rule search.

## Byte predictions

The model counts all 256 outcomes given the previous zero, one, two or three bytes. Document starts use distinct padding. Half a count per outcome smooths the unigram. Each longer context adds eight pseudo-observations distributed according to its suffix model. Unseen contexts fall back to the longest seen suffix. Context resets for each document. The distribution for byte $t$ depends only on earlier bytes.

For distribution $p_t$ and observed byte $b_t$, the two cached values in bits are

$$S_t=-\log_2 p_t(b_t), \qquad H_t=-\sum_{j=0}^{255}p_t(j)\log_2 p_t(j).$$

Changing the observed byte can change its surprisal while leaving its predictive entropy fixed. Both arrays have one float32 value per byte. The cache includes document offsets. Byte widths come from the frozen tokenizer's byte pieces, including incomplete UTF-8 fragments. Each document's concatenated pieces must reproduce its input exactly.

![Observed loss and predictive entropy across held-out domains](../reports/bytespan/validation.svg)

On web text the four-gram needed 2.660 bits/byte and the smoothed unigram needed 4.629. Legal text and code reversed that ranking. Predictive entropy on legal text was 2.859 bits despite 5.254 bits/byte of observed loss. The results show why a low entropy value alone cannot guarantee a good prediction. These figures describe the external byte model. They do not measure a decoder trained on the new token IDs.

## How the five fits score an occurrence

For a candidate spanning bytes from $l$ through $r$, test every byte **after the first**, including bytes inside both parents. Define $q(I)$ as the fraction of these $r-l$ positions where $I_t < 3$ bits or $I_t < I_{t-1}$. A two-byte candidate therefore has one decision. Prefix sums make the calculation independent of how the span was built.

For each spelling edit, give one survival vote if every underlying stage-one ID retains its character offsets and ID in the edited document. Let $e$ be the mean of the two votes. The edits separately remove Romanian diacritics and transpose one pair of distinct interior letters selected by a text hash. This training feature approximates stability. The held-out test measures actual final merged IDs.

| Tokenizer | Contribution of each current occurrence | Folder |
|---|---|---|
| SuperBPE B Frequency | $1$ | `frequency` |
| SuperBPE B Surprisal | $1+q(S)$ | `surprisal` |
| SuperBPE B Entropy | $1+q(H)$ | `entropy` |
| SuperBPE B Combined | $1+q(S)+e$ | `combined` |
| SuperBPE B Seeded | One vote if every interior byte passes the surprisal test at 3.5 bits for the first 2,048 rules. Then $1$ for every occurrence for the remaining 13,952 rules. | `seeded` |

The 3-bit test left only 1,186 initial pairs with at least four fully predictable occurrences and could not fill the seed budget. The seeded fit uses 3.5 bits, chosen from training support before held-out scoring. A seed needs at least four predictable occurrences and meets the same four-document floor on clean occurrences as the other fits. Once accepted it merges everywhere in rank order. Switching objectives rebuilds the queue from the current segmentation, including pairs without predictable occurrences.

The learner sums contributions for each eligible pair and breaks ties by the lowest ID pair. Counts include overlaps. Applications run left to right without overlap. Duplicate byte pieces, controls, numbers, invalid UTF-8 and [blocked sentence boundaries](../src/rai_superbpe/train_stage2.py) are ineligible. Only adjacent parents present in the current segmentation can form a rule. The benchmark replays all 8,191 fit documents with the portable tokenizer and recursively counts applications, including hidden child merges, against every row of `rules.tsv`.

## Reading the evidence

- [Compression and utilization](../reports/bytespan/metrics.csv) report ratios of totals. The Romanian pool combines web, Wikipedia, books and legal text. The 95% descriptive intervals use 1,000 paired document resamples with replacement within each domain and seed 42. They cover document variation for these fixed fits. They do not cover another training sample or another set of thresholds.
- [Edit stability](../reports/bytespan/edits.csv) compares each edited total with both the same tokenizer's clean total and SuperBPE B Frequency on the identical edit. The joint edit swaps letters before folding diacritics. Survival divides matching final IDs and character spans by clean final emissions in IDs 80,000–95,999. Packaged extensions and hidden merges are excluded. Documents without an eligible swap stay in the panel.
- [Vocabulary use](../reports/bytespan/usage.svg) counts final emissions. Rényi efficiency divides order-2.5 entropy in bits by the log base two of content vocabulary capacity, including unseen content IDs. Effective size is two raised to that entropy. The 128 controls are excluded. The learned-rule counts use the same 16,000-ID range throughout.
- [Byte-model validation](../reports/bytespan/byte-lm.csv) uses the frozen training distributions on all seven held-out domains. The [evidence](../reports/bytespan/evidence.json) includes split sizes, fingerprints, cache digests, rule hashes, edit totals and loss sums. The [count archive](../reports/bytespan/counts.npz) contains document lengths and clean ID counts. Neither file includes training text.

## Reproduce from a source checkout

Use the project's `bench` dependencies with `src` and the repository root on the Python import path. The offline check verifies the count archive, model and split metadata, totals, all tables and figures. It also checks every public document length for both packaged references against the [archived public run](../reports/public.json). It requires neither private text nor the experimental checkpoints. Rendering writes the derived files from the same two evidence files.

```sh
python -m benchmarks.bytespan --check
python -m benchmarks.bytespan --render
python -m pytest -q tests/test_bytespan.py
```

Full refresh needs the local recovery tree with `parts/ro.jsonl` and the four `eval/{web,en,code,maths}.jsonl` files, plus the bundled public domains. The default recovery root is `../results/audit/recovery`. Use `RAYON_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for the CPU run. With default paths the following command writes caches and checkpoints to `out/research/bytespan` and replaces the study evidence in `reports/bytespan`.

```sh
python -m benchmarks.bytespan --refresh
```

To keep the tracked report unchanged, supply both output paths. Each model folder is a direct child of the work directory. The private `signals.npz` and `stage1.npz` training caches stay there too.

```sh
python -m benchmarks.bytespan --refresh --recovery ../results/audit/recovery --work out/new-bytespan/checkpoints --report-dir out/new-bytespan/report
python -m benchmarks.bytespan --check --report-dir out/new-bytespan/report
```

Inference uses the standard, unaligned SuperBPE runtime. Only `stage1.json`, `rules.tsv` and `manifest.json` are needed in each checkpoint directory.

```python
from rai_superbpe import load_path

tok = load_path("out/research/bytespan/seeded")
text = "Și-a luat o carte de la bibliotecă."
ids = tok.raw_batch([text])[0]
assert tok.decode(ids) == text
```

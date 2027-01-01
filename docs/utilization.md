# Vocabulary use and embedding exposure

[Results and figures](../reports/utilization/summary.md) · [All tokenizer and panel combinations](../reports/utilization/metrics.csv) · [Matched vocabulary steps](../reports/utilization/marginal.csv) · [Component counts](../reports/utilization/components.csv)

**SuperBPE B Unicode + regional** used more distinct IDs and distributed occurrences more evenly than RAI BPE 96k on the public Romanian documents. The effective Shannon vocabulary was 6,755 versus 2,339. The most frequent 1% of content IDs carried 48.16% versus 63.41% of tokens. This advantage in frequency balance came with fewer opportunities to see each ID in the [short decoder experiment](scratch.md).

![Observed share, effective size and Rényi efficiency on public Romanian documents](../reports/utilization/utilization.svg)

## Training exposure and early loss

The decoder trained on 4,096 Romanian FineWeb-2 windows totaling 1,571,728 UTF-8 bytes per seed. Its 256 clean evaluation windows contain a separate 93,176 bytes. Count each content token once as a positive prediction target. For input lookups, omit the last token of **each** training window, following [the actual batch construction](../benchmarks/proxy_model.py). BOS predicts the first token. Exclude controls, right padding and masked vocabulary rows. Both seeds saw the same text in the same order, so replay the training data once.

| Measure | SuperBPE B Unicode + regional | RAI BPE 96k |
| --- | ---: | ---: |
| Content lookups | 264,999 | 325,676 |
| Distinct rows looked up | 48,644 | 41,850 |
| Rows with at least 100 lookups | 163 | 262 |
| Clean evaluation targets with no prior lookup | 2,067 / 18,966 | 2,187 / 21,758 |
| Clean evaluation targets with fewer than 10 prior lookups | 8,461 / 18,966 (44.61%) | 7,292 / 21,758 (33.51%) |
| Mean scratch loss after 256 updates, bits per byte | 2.77508 | 2.68678 |

![Training lookups by tokenizer and component](../reports/utilization/exposure.svg)

The default exposed more rows but repeated many of them infrequently. For example, 38 of the 1,792 entries added since SuperBPE B Unicode occurred as targets, and 37 occurred as inputs. A tied output layer can send gradients to rows with zero lookups. The counts show how often a row occurred in the training text. They cannot establish gradient magnitudes or embedding quality. Training token counts, fitting mixtures, splitting rules and vocabulary sizes differ. A causal explanation for the loss difference would require further experiments.

## Where the entries help

The last 512 regional pairs saved **108,418 of 756,513 tokens** on German, Hungarian, Ukrainian, Bulgarian and Serbian Cyrillic translations combined. Those languages used 427 of the 512 entries. On the Romanian public documents, 352 entries appeared, saving **3,226 of 2,239,845 tokens**. Counting distinct entries alone misses how often they help.

![Local savings by vocabulary increment](../reports/utilization/marginal.svg)

Each step is a prefix of one frozen SuperBPE B Unicode + regional merge list, starting with its 80,000-entry first stage. Undo later rules in descending rank order. Transfer each removed ID’s frequency to both children, including twice when the two children coincide. Later ranks cannot feed earlier rules. This recovers exact unigram counts even for nested merges. The checker compares every ID against independent encodings with SuperBPE B at 96,000 rows and SuperBPE B Unicode at 96,512. SuperBPE B Reuse changes segmentation without adding entries and has no marginal rate. A separate BPE fit also lacks this matched ordering.

For a step from `V₀` to `V₁` with total token counts `T₀` and `T₁`, the absolute rate is `1000 × (T₀ − T₁) / (V₁ − V₀)`. The percentage rate divides this by `T₀` and multiplies by 100. Both describe an observed step. For instance, the last 512 entries reduced the five-language total by 14.33%, which scales to 27.99% per thousand. The latter is not a forecast for the next thousand entries. Counts use complete sequences, including training targets. Removing a window’s final target before undoing merges would give the wrong input exposure.

## Definitions

[ByteSpan](https://arxiv.org/pdf/2506.18639#page=5) reports Rényi efficiency alongside compression. We use the empirical unigram statistic in [Zouhar et al., ACL 2023, revised paper, §6.1 and Figure 2](https://aclanthology.org/2023.acl-long.284v2.pdf#page=7). Set **α = 2.5** explicitly, the order selected in that translation study. The [authors’ scorer](https://github.com/zouharvi/tokenization-scorer/blob/main/tokenization_scorer/metrics.py) also supports other powers and a vocabulary override. These are intrinsic diagnostics. [Counterexamples](https://aclanthology.org/2024.lrec-main.1469/) show why optimizing this statistic alone can hurt downstream performance.

For a single panel let `V` be the count of content IDs, `S` the number seen, `cᵢ` each ID count, `N = Σ cᵢ` and `pᵢ = cᵢ / N`. Pool records by summing counts first. For entropy, sum over positive counts without smoothing.

| Statistic | Calculation |
| --- | --- |
| Rényi entropy in bits | `Hα = log₂(Σ pᵢ^α) / (1 − α)` |
| Observed efficiency | `H₂.₅ / log₂ S` using empirical support |
| Capacity efficiency | `H₂.₅ / log₂ V` including unused content IDs |
| Effective vocabulary | `2^H₂.₅` and `2^H₁`, with Shannon entropy `H₁ = −Σ pᵢ log₂ pᵢ` |
| Occupancy | `100 × S / V` percent. Unseen IDs have zero counts. Rare IDs have 1–9 occurrences, including singletons. |
| Top 1% | Percent of all occurrences covered by the most frequent `ceil(V / 100)` IDs |
| Gini | `Σ (2i − V − 1) cᵢ / (V × N)` for ascending counts indexed from 1, including zeros |

At a one-ID denominator the corresponding efficiency is undefined. Unused IDs are sample-specific. Multilingual inventories and larger tables generally leave more IDs unseen on any single language. Even samples with the same number of sentences differ in bytes and tokens. A low effective size can reflect frequent punctuation, spacing or reused byte fragments. The benchmark makes no claim that unused IDs can be removed safely.

## Sources and checks

- The [public files](../data/public/) cover 3,126 Romanian Wikipedia, book and legal documents. The four supplemental domains contain 2,250 documents. Files must match the [training and holdout fingerprints](../data/training.json). The [training provenance](training-data.md#what-was-held-out) explains differences in holdout filtering between fits.
- The [pinned FLORES-200 archive](../data/parallel.json) supplies 997 dev and 1,012 devtest sentences per subset, stripped at the edges. We chose the two translation reference languages, five regional languages and three additional scripts. These ten subsets cannot represent all 204. Documents use the project’s Romanian normalization. FLORES retains each source spelling before each tokenizer’s own normalization. A decoded change is a failure if it persists after applying project normalization to both strings. Unknown markers and failures remain visible in the CSV.
- The [historical sampler](../benchmarks/proxy.py) draws evaluation windows before drawing training windows with seed 127. Training draws come only from the Romanian training partition. The ordered hashes must match the [decoder archive](../reports/experiment/proxy.json), including the stripped-text checks. The benchmark rejects exact matches between a training window and any normalized evaluation record. The clean windows are slices of the evaluation domains and are never added to document totals. This check cannot exclude every shared passage or near-duplicate.
- The two BPE controls are the released RAI BPE 96k and the single-stage 65% Romanian fit with matched splits. The SuperBPE profiles use their original fit IDs. External comparisons include Romanian specialists, multilingual references and general-purpose tokenizers from the [domain benchmark](../reports/leaderboards/domains.csv) and [translation panel](../reports/parallel/README.md). Their training-window counts show hypothetical exposure to these same bytes. Only the local profiles are checked against real decoder training runs.
- Use ordinary encodings without templates, added special tokens, padding or truncation. For each dense inventory exclude the IDs marked special by the tokenizer, including 128 controls in the bundled tokenizers. OpenAI o200k_base uses its 199,998 ordinary ranks. Actual model embedding tables may have padding or additional reserved entries. Only use rows with zero failures and unknown markers for comparisons. Exposure comparisons also require valid training rows.

## Offline replay

Install the project with `.[test]`. From the repository root, recompute the statistics, tables and figures without downloading anything or opening a GPU.

~~~sh
python -m benchmarks.utilization --check
python -m pytest -q tests/test_utilization.py
~~~

Run `python -m benchmarks.utilization --render` to rebuild the published Markdown and three SVG figures in place from the saved counts. This standalone mode leaves the source matrices, metadata and CSV tables untouched. Run `--check` separately to verify every output.

[Source metadata](../reports/utilization/sources.json) identifies the tokenizer files, ordered samples, panels, controls, diagnostics and matrix digests. [ID counts](../reports/utilization/counts.npz) contains one little-endian unsigned 32-bit matrix per tokenizer, with panel rows in metadata order and ID columns in fit order. No texts or token sequences are included. The final row contains training lookups, derived from the same windows as the preceding target row. The three pools are computed on demand. The `zero_*` and `under_10_*` fields in the CSV count evaluation **occurrences** grouped by their IDs’ training targets or input lookups. Divide by the evaluation row’s `tokens` for shares.

## Full CPU replay

Install `.[parallel]` for the extra tokenizer dependency. Supply the [training partition and supplemental documents](training-data.md#verify-the-counts), the [locked FLORES archive and translation references](parallel.md) and verified [external tokenizer files](../src/rai_superbpe/external.json) under their respective terms. Place `flores.tgz`, `ergo.json`, `gemma4.json` and `o200k.tiktoken` in the inputs directory. External tokenizer subdirectories are `neurograf-80k`, `rai-300m-bpe-32k`, `salamandra-2b-256k` and `eurollm-9b`, each with `tokenizer.json`. Set `TOKENIZERS_PARALLELISM=false` and cap OpenMP, BLAS and Rayon at three workers. The CLI never fetches missing files.

~~~sh
python -m benchmarks.utilization --measure --check --inputs out/parallel-inputs --external-dir external --extra-domains heldout --train parts/ro.jsonl
~~~

Omit `--check` to write a separate replay under `out/utilization`. To add a local SuperBPE bundle or tokenizer JSON without remeasuring the reference roster, use the same raw corpus files and the frozen comparison. This path requires no external tokenizers. It keeps the published counts intact.

~~~sh
python -m benchmarks.utilization --extra-checkpoint out/candidate --inputs out/parallel-inputs --extra-domains heldout --train parts/ro.jsonl --out out/utilization-candidate
python -m benchmarks.utilization --check --out out/utilization-candidate
~~~

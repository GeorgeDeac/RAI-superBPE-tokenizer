# Which tokenizer changes carry over?

[Joint results](../reports/interactions/README.md) · [Study index](benchmark-index.md) · [Checkpoint runner](experiments.md) · [References](references.md)

Version 1.5.0 keeps the SuperBPE B Unicode + regional vocabulary and ordinary encoding introduced in v1.4.0. These experiments test two different questions. Can a different encoding of the same bytes avoid splitting characters? Can a different use of vocabulary space improve compression or decoder loss? Only the first change can use the existing vocabulary without assigning new meanings to IDs.

## Training and evaluation stages

| Stage | What is fitted or measured | Budget and dependencies | Evidence |
|---|---|---|---|
| 1 · Repair | Derive substitutions that turn two incomplete pieces into two complete pieces. | No new IDs. Runs after both merge stages when enabled. | [Repair counts](../reports/repair/README.md) and [implementation](repair.md) |
| 1 · Translation | Compare byte and token counts on aligned translations with English. | 204 FLORES-200 language and script subsets. | [Premiums and regional intervals](../reports/premiums/README.md) |
| 1 · Vocabulary use | Count emitted IDs, effective vocabulary, concentration, embedding exposure and marginal savings. | 13 tokenizers across 20 panels. | [Usage tables and plots](../reports/utilization/summary.md) |
| 2 · Unicode | Compare the existing priority list with a training-ranked list. | 96,512 frozen IDs + 1,280 additions. | [Allocation and transfer](../reports/optimized-unicode/README.md) |
| 2 · Regional | Compare the published ranking with five new policies on 325 Wikipedia articles in six languages. | 97,792 frozen IDs + 512 additions. | [Allocation by language](../reports/adaptive-regional/README.md) |
| 2 · Morphology | Compare proposed surface cuts, inventory coverage and a separate UD clitic sample. | 256 synthetic forms and 47 clitic types, each alone and after a space. | [68-tokenizer comparison](../reports/morphology/README.md) and [review](../data/morphology/REVIEW.md) |
| 3 · Byte predictor | Estimate probabilities of the next byte from up to three preceding bytes. Cache surprisal and entropy. | 4,096 Romanian training excerpts. No runtime model. | [Held-out byte prediction](../reports/bytespan/byte-lm.csv) |
| 3 · Merge fitting | Compare frequency, surprisal, entropy, edit survival and predictable seeds. | 80,000 frozen IDs + 16,000 fresh rules on 8,191 other excerpts. | [ByteSpan adaptation](bytespan.md) and [measurements](../reports/bytespan/README.md) |
| 3 · Decoder | Train a tied four-layer causal decoder from scratch on byte-matched windows. Test changing repair with weights frozen. | 19 tokenizer settings × two seeds. | [Loss intervals and counts](../reports/interactions/README.md) |
| 4 · Inspection | Compare UTF-8 bytes, partial tokens, ID sequences and merge histories in a browser. | 951 scalar probes, six live RAI configurations, two saved comparisons. | [Offline explorer](unicode-explorer.md) |

## Deciding what to use

| Use case | Recommendation | Evidence to weigh |
|---|---|---|
| An existing model | Keep its trained encoding and cache settings. | [Repair](repair.md) preserves length but changes embeddings on affected inputs. |
| A new 98,304-ID model | Start with SuperBPE B Unicode + regional. Compare repair before training if split characters matter. | [The matched study](../reports/interactions/README.md) found fewer partial tokens on G2, with no changed IDs on the ordinary decoder sample. |
| A new mix of scripts or languages | Measure each domain before reallocating vocabulary. | [Training-ranked Unicode](optimized-unicode.md) improved exposure but increased partial tokens on held-out data. [Regional refits](adaptive-regional.md) traded savings across languages. |
| A fixed 96,000-ID budget | Compare SuperBPE B Frequency on clean text and SuperBPE B Combined on noisy web text. Include RAI BPE 96k in decoder tests. | The [matched refits](bytespan.md) had different compression winners. RAI BPE 96k had the lowest average early loss in that group. |

**For existing weights**, leave the tokenizer settings used for training in place. The optional pass keeps each token's meaning and sequence length. It can still replace two IDs in a prompt, which changes embeddings, next-token targets and cache keys. See [the decoder check on affected windows](../reports/interactions/README.md#turning-on-repair-after-training). The other fits reassign rows and need compatible model weights.

**For new 98,304-ID training**, the comparison crosses two Unicode allocations, three regional rankings and two repair settings. The original 80,000 initial IDs, 16,000 cross-word rules and 512 earlier Unicode rules are common to all twelve settings. A new Unicode allocation can change ID meanings from 96,512. A different regional list can change them from 97,792.

| Regional ranking | Published Unicode extension | Training-ranked Unicode extension |
|---|---|---|
| Published rotation, learned at 96,512 IDs and remapped by byte string | `release` | `optimized` |
| Equal rotation refitted on the extended parent at 97,792 IDs | `rotation` | `reranked` |
| Guaranteed minimum with a shared pool and cross-language reward | `shared` | `joint` |

Append `-repair` to an experiment key for the same vocabulary with the optional pass enabled. Equal rotation is a useful control because the original ranking and the refitted ranking differ by 23 pairs on the published Unicode extension. Only the six fitted vocabularies need model folders. The runtime derives substitutions afresh for each one.

![How allocation interacts with the optional boundary pass](../reports/interactions/repair.svg)

Ranking by training exposure improved G2 results when combined with repair. The same change **raised** the number of partial tokens on the four held-out domains. The [per-domain evidence](../reports/optimized-unicode/README.md) shows why the mix matters. Reducing the number of partial tokens does not by itself shorten a document.

The [80-emoji control](../reports/repair-probe/README.md) deliberately uses information about a stress test. Its 28 targeted rules take up slots within the 1,280. The diagnostic is excluded from all 19 decoder settings. Check the [outside-alphabet evaluation](optimized-unicode.md#forced-coverage-is-a-diagnostic) before interpreting the zero-fragment result.

**For new 96,000-ID training**, compare the five ByteSpan-inspired fits with SuperBPE B Frequency. SuperBPE B and released RAI BPE 96k are earlier references with different training histories. For the new fits, training a fresh 16,000-rule second stage can change row meanings starting at 80,000. The first 2,048 rules of SuperBPE B Seeded use predictable occurrences. The remaining 13,952 use frequency. The [fit protocol](bytespan.md) documents how training support determined the 3.5-bit seed threshold.

![Matched clean and edited document comparisons](../reports/bytespan/comparison.svg)

## What the decoder sees

The [proxy](../benchmarks/runner/systems.py) uses 256 updates, 16 windows per batch, a maximum of 384 UTF-8 bytes per window, tied embeddings and random initialization. Seeds 42 and 73 start from identical weights within each vocabulary size. Different vocabulary sizes change the parameter count. Each run predicts all content tokens, including the first after the start marker. Padding and end markers are excluded. Fewer tokens change the number of prediction targets even though input bytes are matched.

The byte predictor uses zero-based rows 0–4,095 of the Romanian partition. Tokenizer fitting uses rows 4,096–12,287. Proxy sampling starts at row 12,288. We exclude repeated normalized article prefixes of up to 2,048 characters from prior stages and evaluation documents, then apply the existing window sampler. These checks cover the new fitting stages. The original first-stage vocabulary and previously developed recipes have their own training histories. The new windows are independent of the historical proxy training sample by row index, so the comparisons use freshly trained controls.

Evaluation uses 64 windows from each of Wikipedia, books, legal text and Romanian web. Compute bits per byte by summing negative log probabilities in bits, then dividing by byte count. For each comparison, average the paired differences in bits over seeds before resampling the 256 windows with replacement 1,000 times. Public compression intervals resample all 3,126 documents in pairs. Intervals describe these panels, without a multiple-comparison adjustment or an estimate of variation across future training runs.

![Paired decoder loss with uncertainty](../reports/interactions/loss.svg)

The strongest 98,304-ID result was **2.77982 bits per byte** for SuperBPE B optimized + regional,
against **2.78582** for the released control. Switching on repair for that refit changed
just two training targets in one window. The mean moved to **2.79279**. None of the
six repair comparisons changed an ordinary evaluation window. This makes the
[exposure counts](../reports/interactions/README.md#how-often-did-repair-change-the-decoder-input)
important for interpreting differences after retraining.

At 96,000 IDs, [the five matched fits](bytespan.md) all trailed RAI BPE 96k on
mean loss. SuperBPE B Surprisal had the best average of those five, while SuperBPE B
Entropy and SuperBPE B Seeded each beat the frequency objective on both seeds.
Training histories differ for the older controls. The five refits isolate the change
in the merge objective more directly.

We also test the same two v1.4.0 decoders with repair disabled and enabled at evaluation. On G2, select one window per affected document around the first ID change, up to 192 bytes of preceding context and 384 bytes total. Shift windows inwards at the document edges and discard any incomplete first or final code point. Verify that every cut still changes IDs. Selection uses token sequences only. No decoder scores enter it. This small, deliberately enriched sample cannot estimate risk for another language or model.

![Changes in bits per byte on the 29 G2 windows, by seed](../reports/interactions/frozen.svg)

For the released vocabulary, **none** of the ordinary training or evaluation windows
changed IDs. On the 29 selected G2 windows, repair reduced pooled loss by **0.01568
bits per byte** (95% paired interval for the reduction, 0.00856 to 0.02335).
The direction differed across windows. Both seeds favored ordinary encoding in
nine cases. These results give no reason to switch the tokenizer for existing weights.

## Checks against archived studies

We replayed the earlier studies separately with ordinary encoding. The table
distinguishes exact reproductions from numerical differences. The [66 per-seed
records](../reports/research-replay/proxy.csv) include both weight hashes, the
token and padding counts and the new loss minus the saved loss. Use those runs to
check reproducibility. The 38 new runs above use a separate training sample.

| Study | Replayed result |
|---|---|
| [G2](../reports/g2-bakeoff/README.md) | All 54 registered tokenizers, three additional profiles and three independent controls ran. The available document digests matched. Previously reported round-trip failures on some external models recurred. |
| [Aligned translations](parallel.md) | All 68 configurations and 379 vocabulary settings matched. The extended FLORES+ comparison matched all 58 entries. |
| [Unicode budgets](unicode-upgrade.md) | The six builds reproduced the original values. The current counts writer also emits `higher_fallback`, zero on all 1,210 rows in this replay. |
| [Small decoders](benchmarks.md#equal-byte-language-model-proxy) | Both loss and weight hash matched for 42 of 44 original trials, 14 of 16 coverage trials and five of six regional trials. The largest absolute difference was 0.004101 bits per byte. |
| [Rai-150M](evaluation.md#paired-efficiency-and-continuation-tests) | All 288 continuation records, 144 transfer scores and seven G4 summaries matched. |
| [Training from scratch](scratch.md) | All eight weight hashes and losses matched. The same 9,216 answers were generated. None passed the G4 acceptance check. |

The GPU replay used an RTX 3090 and PyTorch 2.8.0 with CUDA 12.6. Runtime
development overlapped the first group of proxy runs. A separate pass with the
final encoder reproduced training counts, padding and 33,792 held-out token and
byte counts. The historical summaries do not retain all input IDs, so these
counts cannot establish ID equality. Timing runs shared the machine with other
jobs. The earlier speed tables remain the reference.

## Reproduce the studies

Use a source checkout and the [runner inputs](benchmark-index.md#local-inputs). Checking saved results needs the test and analysis extras. Fresh measurements also need the parallel, LM and native extras, PyArrow, the [regional Wikipedia cache](adaptive-regional.md), the [pinned emoji file](optimized-unicode.md#replay-and-compatibility), external tokenizers and the matching bake-off code. Keep the recovered training files in `parts/` beside `eval/` under one recovery directory. The full measurement command uses BF16 CUDA for decoder training.

```sh
python -m benchmarks.runner replay --mode check --suite research
python -m benchmarks.runner replay --mode render --suite research
python -m benchmarks.runner replay --mode measure --suite research --out out/replay-new --dry-run
python -m benchmarks.runner replay --mode measure --suite research --out out/replay-new
```

The measured study is under `out/replay-new/research/`. Inspect `jobs/README.md` in the replay root before resuming with `--from-job`. The rendering command updates tracked reports from reviewed evidence. Measurement keeps fresh results separate.

The full replay passes the newly fitted Unicode rules and their training record to the emoji probe and the joint comparison. Both verify the rule digest before use. To repeat just those steps from a checkout with the documented default paths, start with a new work directory. The published Unicode list and the old regional ranks stay fixed. The two new regional policies are fitted again on each parent.

```sh
python -m benchmarks.optimized_unicode --refresh --checkpoint out/new/unicode --report-dir out/new/optimized
python -m benchmarks.repair_probe --measure --optimized-report out/new/optimized --out out/new/repair-probe
python -m benchmarks.bytespan --refresh --work out/new/fits --report-dir out/new/byte-report
python -m benchmarks.interactions --work out/new/joint --build --optimized-report out/new/optimized
python -m benchmarks.interactions --work out/new/joint --fits out/new/fits --part text
python -m benchmarks.interactions --work out/new/joint --fits out/new/fits --part morphology
python -m benchmarks.interactions --work out/new/joint --fits out/new/fits --part quality
python -m benchmarks.interactions --work out/new/joint --fits out/new/fits --assemble --out out/new/report
python -m benchmarks.interactions --check --out out/new/report
```

`--part` accepts `--arms release release-repair` or any other subset. `--assemble` requires all three measurements for every setting and checks that the checkpoint hashes match. Use `--device cpu` for a CPU-only quality experiment. Its times and floating-point results can differ. The saved evidence contains aggregate scores, per-document lengths and per-window bits and byte counts. It excludes text, model weights and generated completions.

Omitting `--optimized-report` in the standalone commands selects the archived [Unicode fit](../reports/optimized-unicode/README.md). To run other checkpoint suites on a fresh fit, register the folder as in the [experiment guide](experiments.md). The joint driver sets the repair option for each run. To evaluate the same raw checkpoint with that option enabled, pass `--repair-boundaries` to `rai-bench register`.

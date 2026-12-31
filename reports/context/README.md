# How earlier RAI and RAI Lab results compare

[Tokenizer names](../../README.md#how-to-read-a-tokenizer-name) · [Common tokenizer leaderboard](../comparison.md) · [SuperBPE proxy](../experiments.md) · [Methods](../../docs/evaluation.md) · [Sources](../../THIRD_PARTY.md)

The original studies used different texts, models and denominators. These tables preserve their units. Their architectures and language-model results should stay separate from the public tokenizer ranking. The files here archive the measured results. Full historical neural checkpoints and raw training corpora are outside this repository.

## RAI Experiment 2

RAI selected 96k as the smallest vocabulary within practical equivalence on its target domains. The published 128k row used a single seed. The 96k row averages two. The released Rai-150M-Base is the 96k seed-0 model. [Per-seed tables](exp2.md)

| Tokenizer | Seeds | Web BPB | Wiki BPB | Legal BPB | Legal, spacing collapsed |
|---|---:|---:|---:|---:|---:|
| BPE 64k · 70% Romanian · standard | 2 | 0.9748 | 1.1006 | 0.6522 | 0.7372 |
| BPE 96k (released) · 70% Romanian · standard | 2 | 0.9689 | 1.0996 | 0.6480 | 0.7376 |
| BPE 128k · 70% Romanian · standard | 1 | 0.9653 | 1.0957 | 0.6466 | 0.7354 |

When fitting on the 70% Romanian sample, code and English filled the remaining 30% before the sampler reached maths. The 65% Romanian sample reserves 5% for maths. See [the full dataset breakdown](../../docs/training-data.md), [the source trace](training-sources.json), [source counts](mixtures.json), [70% Romanian sample](ro70.json), [65% Romanian sample](quota.json) and [the smaller Wikipedia fits](pilots.json).

### Released models, replayed on an RTX 3090

| Checkpoint | Wiki BPB | Books BPB | Legal BPB | Legal, spacing collapsed |
|---|---:|---:|---:|---:|
| Rai-150M-Base | 1.0950 | 1.3273 | 0.6458 | 0.7332 |
| Neurograf 560M | 0.9485 | 1.1248 | 2.5897 | 0.5607 |
| Neurograf 1.5B | 0.9246 | 1.0403 | 1.9683 | 0.5073 |

[Checkpoint records](checkpoints.json) preserve source digests, windows, strides, published BPB and local measurements. The scorer omits the first prediction per document and divides by full UTF-8 bytes. Raw legal layout reverses the order of the RAI and Neurograf rows after space collapse. The models differ in size, context and data.

## RAI Lab · Wikipedia controls

A shared 60,000-article base supplied four tokenizer fits. Augmentation added stripped copies to the **tokenizer fitting sample**. These measurements use the old Wikipedia holdout. The [common comparison](../comparison.md) applies each of the same files to the three modern domains.

| Fit | IDs/word | Stripped | Change | Matched model loss, seed 42 |
|---|---:|---:|---:|---:|
| Lab BPE 32,768 · no augmentation | 1.626 | 1.749 | +7.61% | 0.77608 |
| Lab BPE 32,768 · 5% stripped copies | 1.627 | 1.702 | +4.62% | 0.78029 |
| Lab BPE 64,512 · 5% stripped copies | 1.519 | 1.580 | +4.00% | 0.77645 |
| Lab Unigram 32,768 · 5% stripped copies | 1.612 | 1.698 | +5.32% | 0.79205 |

Loss here is **nats per UTF-8 byte**, lower is better. The matched scorer uses 3,950 complete articles which decode exactly under all four fits. Excluding the 50 articles with Unigram unknowns can favor that arm. The three-seed matched means are 0.77528 for Lab BPE 64,512 with 5% stripped copies and 0.77764 for Lab BPE 32,768 without augmentation. [Intrinsic measurements](lab-tokenizers.json) · [All eight training trials](lab-models.json)

The [released RAI Lab 300M](rai300m.json) produced 0.53453 clean and 0.77533 stripped nats/byte under the historical estimator. Changing window selection and charging exact content bytes produced 0.55265 and 0.74917. The original Lab BPE 32,768 tokenizer uses its own control layout. The RAI BPE 64k/96k/128k family uses BOS 0 and EOS 1. Reusing the wrong delimiter silently changes training targets. Our cache writer enforces literal content and a single EOS per document.

## H-Net v2 · model comparison

The second evaluation used complete windows for all 200 passages. The historical v1 summary truncated one passage, so the table uses v2. Values below are BPB from the [checkpoint replay](hnet.json). The first two rows average seeds 42 and 43.

| Recipe | Clean | Stripped | Legacy cedillas | Same normalization | Marker removed |
|---|---:|---:|---:|---:|---:|
| BPE 64k · 70% Romanian · standard + ShortConv | 0.9942 | 1.4406 | 0.9942 | 0.9942 | 1.0108 |
| H-Net dynamic | 1.1671 | 1.5620 | 1.7269 | 1.1671 | 1.1897 |
| H-Net fixed pooling | 1.2246 | 1.7034 | 1.7946 | 1.2246 | 1.2527 |
| H-Net whitespace | 1.1562 | 1.5442 | 1.7045 | 1.1562 | 1.1814 |

Both models trained on normalized input. A raw H-Net byte stream sees a synthetic spelling change that the BPE normalizer removes. Applying NFC and cedilla mapping before both arms yields identical input by construction. Differences in parameter count, unique training bytes and repetition also prevent a causal tokenizer conclusion. A byte model has no comparable fixed-vocabulary token count.

## Vocabulary cost

The [earlier RTX 3090 benchmark](vocab.json) used a fixed decoder body per size and measured output-head cost. The numbers below are training tokens/s. The column labels are nominal model sizes. The vocabulary changes the number of trainable parameters. The Salamandra 2B tokenizer has 256,000 entries.

| Tokenizer | 150M | 500M | 1B |
|---|---:|---:|---:|
| BPE 64k · 70% Romanian · standard | 35,693 | 10,246 | 4,450 |
| Neurograf 80k · original | 33,360 | 9,997 | 4,265 |
| BPE 96k (released) · 70% Romanian · standard | 29,632 | 9,308 | 4,058 |
| BPE 128k · 70% Romanian · standard | 32,296 | 8,838 | 3,838 |
| Salamandra 2B | 22,869 | 7,611 | 3,344 |

All 12 SuperBPE configurations keep the vocabulary at 96k. The [new shape measurements](../experiment/cuda.json) use a padded output dimension of 98,304. Converting those token rates through fertility gives [projected word rates](../experiment/projection.json). Actual generation and time to first token require a trained model and a serving workload.

## Historical limits

The [old G2 control audit](g2-specials.json) includes automatic special tokens and isolated forms. Use the [corrected G2 comparison](../linguistic/g2.md) for rankings. Two earlier interim BPE references predate the six documented sample fits and lack matching input manifests. They remain unverified. Only the six reconstructed [early controls](../../data/controls/README.md) enter the common table.

# Historical tokenizer controls

The benchmark loads these 19 local files by name using [checksums.json](checksums.json). Keep them separate from the package defaults. The counts in [the common comparison](../../reports/comparison.md) are fresh scores on the current three-domain corpus.

| Tokenizer and ID prefix | Fits | Preparation |
|---|---:|---|
| Early BPE (`early-bpe-`) | 6 | Historical 136,668,308-character sample at 47.5% and 70% Romanian, each at 64k, 96k and 128k. Rebuilt with the two-round normalizer. File hashes match the [earlier RAI study](https://github.com/pax-k/rai/tree/ca413e8/reports/tokenizer). These files are Apache 2.0. |
| Pilot BPE (`pilot-`) | 8 | Four split rules at 32k on 3,178 documents, then 96k on 14,959. The historical pilot excluded the initial 7,568 documents of the shuffled dump and screened 13-word overlap with evaluation. [Training fingerprints](../../reports/context/pilots.json) |
| Lab BPE 32,768 · full Wikipedia refit (`lab-rowiki-`) | 1 | Full Wikipedia BPE refit. The 32,768 IDs and 32,511 merges match the published 300M tokenizer. |
| Lab BPE and Lab Unigram (other `lab-`) | 4 | BPE and Metaspace Unigram fitted to a shared 60,000-article base. `aug5` adds 5% copies with Romanian diacritics stripped during tokenizer fitting. [Fit records](../../reports/context/lab-tokenizers.json) |

The [model index](../../docs/model-index.md) lists all 19 historical names and their exact IDs. The [training data guide](../../docs/training-data.md#other-tokenizer-controls) gives the early character allocations and Wikipedia split sizes.

## Attribution

The `pilot-` and `lab-` fits are derived from Romanian Wikipedia contributors’ [2025-12-29 CirrusSearch snapshot](https://dumps.wikimedia.org/other/cirrussearch/20251229/) under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). Changes include filtering articles, shuffling with seed 42, normalization and vocabulary training. Only the derived tokenizers are included. Preserve this attribution and license for those files. Snapshot SHA-256 is `276e29613fef909983931f00ae586aa7bb0ade6cfb1a00f4699d500fdfb648bd`.

See [RAI Lab](https://github.com/ursuciprian/rai-lab/tree/e4485c861e30e808355e2a3860c5dc68e41a0b99/overnight) for the historical fitting scripts. The original code and the primary RAI artifacts are credited [here](../../THIRD_PARTY.md).

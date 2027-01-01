# What trained the RAI tokenizers?

[README](../README.md#training) · [Exact counts](#the-three-training-samples) · [Dataset versions](#source-datasets) · [Filtering](#from-raw-documents-to-the-training-pool) · [Holdouts](#what-was-held-out) · [Loss experiment](#what-trained-the-small-language-models) · [Verification](#verify-the-counts)

**SuperBPE B Unicode + regional** uses the original SuperBPE B fit on **515,238 documents** and a [separate sample of 325 Wikipedia articles](#regional-pair-training) for its final 512 regional pairs. The chart and the three base sample totals exclude the Wikipedia excerpts.

The original 65% sample contains 1,998,021,121 characters, including 711,780,738 from FineWeb-2 and 586,933,114 from HPLT 2.0. Those two Romanian sources supplied **65.00% of characters** and **76.08% of documents**. Python files tend to be longer, so 19,701 files account for about 10% of characters.

[![Original SuperBPE B training mix by dataset and comparison of the three character budgets](../reports/figures/training-mix.svg)](../reports/figures/training-mix.svg)

See [the experimental stages](research.md#training-and-evaluation-stages) for the separate
byte prediction, merge fitting and decoder training samples. These trials leave the
published training mixture and vocabulary unchanged.

## How the 98,304 entries were built

<!-- vocabulary-components -->
| Component | Training input | New entries | Running total |
| --- | --- | ---: | ---: |
| Stage 1 · BPE | Base sample of 515,238 documents | 80,000 | 80,000 |
| Stage 2 · SuperBPE | Pairs found in at least 100 of those documents | 16,000 | 96,000 |
| Unicode coverage | Character inventory and counts from the first 8,192 documents | 512 | 96,512 |
| Extended Unicode coverage | Curated characters and counts from the same subset | 1,280 | 97,792 |
| Regional vocabulary | Excerpts from 325 articles across 6 Wikipedia editions | 512 | 98,304 |
<!-- /vocabulary-components -->

The last three rows extend the same ranked merge table. During encoding, the first stage produces BPE IDs and the second applies all 18,304 rules. The separately fitted regional pairs occupy IDs 97,792–98,303.

The [byte coverage profiles](training.md#rebuild-the-byte-coverage-profiles) share this SuperBPE B fit. SuperBPE B Reuse needs only the fitted vocabulary. SuperBPE B Unicode uses a Unicode inventory and the first 8,192 records of this sample to select 512 pairs. The [default](training.md#rebuild-the-default-tokenizer) retains those pairs and adds 1,280 [Unicode rules](unicode-upgrade.md#selection-and-compatibility) before the regional pairs. The Unicode priorities also use character frequencies from that same prefix. Those records count once in the totals below.

**Counting rule.** Count Python `len(text)` on the selected document strings before tokenization. A Unicode code point counts once, including spaces, punctuation and newlines inside documents. UTF-8 bytes measure the same text encoded without JSON, delimiters, length prefixes or special tokens. “Romanian” describes the source partition. A page may contain several languages. Percentages use each sample's actual total, with rounding only for display.

## The three training samples

Every recipe had a **2,000,000,000-character ceiling**. The sampler accepts whole documents, skips an item if it would exceed the remaining allowance, and stops filling each bucket within 0.1% of its target. The tables count the sample once, even when several tokenizers use it. Both stages of each original SuperBPE fit use the same documents. The second stage counts pairs inside document boundaries, with at least 100 supporting documents per learned entry. [Training algorithm](training.md#how-the-second-stage-works) · [28 bundled tokenizers](model-index.md)

### 65% Romanian

Four BPE 96k split variants and six original SuperBPE fits used this sample, including the 96,000-ID SuperBPE B tokenizer underlying the three extensions. The Romanian target applied to both web sources together. FineWeb-2 supplied 54.81% of those Romanian characters. The two individual shares emerged from the sampled documents.

<!-- mix-65 -->
| Dataset | Documents | Characters | UTF-8 bytes | Character share |
| --- | ---: | ---: | ---: | ---: |
| FineWeb-2 · Romanian | 224,092 | 711,780,738 | 739,980,397 | 35.6243% |
| HPLT 2.0 · Romanian | 167,886 | 586,933,114 | 608,804,533 | 29.3757% |
| FineWeb-Edu · English | 83,940 | 399,601,801 | 401,613,707 | 19.9999% |
| CodeParrot-clean · Python | 19,701 | 199,803,484 | 199,954,415 | 10.0001% |
| FineMath · Maths | 19,619 | 99,901,984 | 101,287,770 | 5.0000% |
| **Total** | **515,238** | **1,998,021,121** | **2,051,640,822** | **100%** |
<!-- /mix-65 -->

| Target bucket | Target characters | Selected characters | Shortfall |
|---|---:|---:|---:|
| Romanian web · 65% | 1,300,000,000 | 1,298,713,852 | 1,286,148 |
| Educational English · 20% | 400,000,000 | 399,601,801 | 398,199 |
| Python · 10% | 200,000,000 | 199,803,484 | 196,516 |
| Maths · 5% | 100,000,000 | 99,901,984 | 98,016 |

After the five shared exclusions, the sampler checked two more holdouts, removed exact duplicates globally and ranked documents within each bucket. It visits buckets in alphabetical order (`code`, `en_edu`, `maths`, `ro_web`), keeping the first occurrence of each UTF-8 text. It discarded 79 duplicate English and 12 duplicate Romanian records. The ascending rank is `SHA256(b"42\0" + SHA256(utf8_text).digest())`.

At each step it chooses the active bucket with the largest gap between its target share of the characters emitted so far and the number already emitted from that bucket. Alphabetical order breaks ties. One maths document exceeded the remaining space and was skipped. [Selection code](../src/rai_superbpe/train_mix.py) · [Recorded targets, exclusions and hashes](../reports/context/quota.json)

### 70% Romanian

The released BPE 96k is the standard split in this group. The same text trained the three other BPE 96k split variants, six SuperBPE variants and the standard 64k and 128k BPEs.

<!-- mix-70 -->
| Dataset | Documents | Characters | UTF-8 bytes | Character share |
| --- | ---: | ---: | ---: | ---: |
| FineWeb-2 · Romanian | 265,093 | 860,469,022 | 893,769,889 | 43.0659% |
| HPLT 2.0 · Romanian | 151,964 | 538,153,435 | 558,415,550 | 26.9342% |
| FineWeb-Edu · English | 56,888 | 272,545,628 | 273,883,646 | 13.6407% |
| CodeParrot-clean · Python | 32,069 | 326,862,147 | 327,099,237 | 16.3592% |
| FineMath · Maths | 0 | 0 | 0 | 0.0000% |
| **Total** | **506,014** | **1,998,030,232** | **2,053,168,322** | **100%** |
<!-- /mix-70 -->

The historical sampler alternates one Romanian document and one other document, starting with Romanian. It continues the remaining stream after one fills. It preserves file order and repeated documents. The 1.4 billion Romanian and 600 million other character targets are independent. The second stream visits Python first, then English, then maths. Python and part of the English stream filled it, leaving **zero maths documents**. [Ordered sample record](../reports/context/ro70.json)

### 47.5% Romanian

The historical standard BPE 64k, 96k and 128k controls use the same ordered procedure with 950 million Romanian and 1.05 billion other characters. The larger second allowance reached FineMath. Neither ordered sample skipped an oversized document. [All six historical allocations](../reports/context/mixtures.json)

<!-- mix-47.5 -->
| Dataset | Documents | Characters | UTF-8 bytes | Character share |
| --- | ---: | ---: | ---: | ---: |
| FineWeb-2 · Romanian | 198,501 | 641,102,989 | 665,782,190 | 32.0863% |
| HPLT 2.0 · Romanian | 87,665 | 307,994,985 | 319,607,303 | 15.4147% |
| FineWeb-Edu · English | 138,162 | 656,985,697 | 660,296,694 | 32.8812% |
| CodeParrot-clean · Python | 32,069 | 326,862,147 | 327,099,237 | 16.3590% |
| FineMath · Maths | 12,858 | 65,114,334 | 65,975,511 | 3.2589% |
| **Total** | **469,255** | **1,998,060,152** | **2,038,760,935** | **100%** |
<!-- /mix-47.5 -->

**How to compare the results.** Moving from 70% to 65% changed the source composition, exposure to later probes, deduplication and document order. Compare a SuperBPE tokenizer with the BPE parent on the same text and split rules to isolate the effect of replacing later BPE merges with cross-word merges.

## Regional pair training

The final 512 pairs in **SuperBPE B Unicode + regional** come from a [frozen vocabulary](../reports/regional/vocab.json) fitted on excerpts from **325 articles**, totaling **2,281,407 characters** and **2,999,999 UTF-8 bytes**. The mixed sample allocates about 500,000 bytes each to Romanian, German, Hungarian, Ukrainian, Bulgarian and Serbian. A pair needs support from at least three articles in the language that nominates it. The fitter rotates through the six languages. The builder then skips any pairs the Unicode upgrade already covers.

These 512 entries make up **0.52% of the final vocabulary**. After accounting for overlap with the Unicode upgrade, Romanian, German and Hungarian each contributed 87 pairs, Bulgarian 86, Ukrainian 84 and Serbian 81. These counts identify the Wikipedia edition that supplied each pair. A merge can apply to text in any language.

The excerpts come from [Wikimedia’s November 2023 Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa). The [regional data guide](regional.md#data-licensing-and-exclusions) gives per-language counts, licensing, exclusions and overlap checks. It also describes the Romanian-only comparison, which supplied no pairs to the default. The [source ranges](../reports/regional/sources.json) and vocabulary hashes let you check this stage separately from the training mixes.

For the rationale behind rotating through language lists, see [how the six languages share the vocabulary](regional.md#how-the-six-languages-share-the-vocabulary) and the [related work on multilingual allocation](references.md#regional-vocabulary).

## Source datasets

The table lists the five sources for the base fits. The [regional extension](#regional-pair-training) has its own Wikipedia snapshot and selection criteria.

The [FineWeb2](https://arxiv.org/abs/2506.20920) and [HPLT v2](https://arxiv.org/abs/2503.10267) papers describe the two Romanian web sources. For the other three sources, see [Penedo et al. (2024)](https://arxiv.org/abs/2406.17557) on FineWeb-Edu, the [CodeParrot contributors’ dataset card](https://huggingface.co/datasets/codeparrot/codeparrot-clean) on Python deduplication and [Ben Allal et al. (2025)](https://arxiv.org/abs/2502.02737) on FineMath.

| Dataset and card | Selection | Content and terms |
|---|---|---|
| [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9) | `ron_Latn` / `train` / `text` | Romanian web. ODC-By 1.0 and [Common Crawl terms](https://commoncrawl.org/terms-of-use). |
| [HPLT/HPLT2.0_cleaned](https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned/tree/d1324a5283f762ee62c2a5c81de08fc6450ea540) | `ron_Latn` / `train` / `text` | Cleaned Romanian web. HPLT applies CC0 to the packaging. Rights in underlying texts vary. |
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | `sample-10BT` / `train` / `text` | Educational English. ODC-By 1.0. |
| [codeparrot/codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) | Converted Parquet, `default/partial-train` / `content` | Python only. Per-file license filter below. |
| [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath/tree/e92b25a616738fe95dc186b64dfb19f9c8525594) | `finemath-4plus` / `train` / `text` | Mathematical web text. ODC-By 1.0. |

**Which versions are known?** The [input record](../data/training.json) contains the two Romanian revisions observed during reconstruction, the cached FineWeb-Edu and FineMath card revisions, the ten Python shard paths, package versions, hashes and filter counts. The original acquisition code left the Hub revisions unpinned. A cached card identifies the local snapshot available at replay time. It cannot certify the version of every upstream row.

All three supplemental training Parquets matched the original SHA-256 values. The four reconstructed Romanian Parquets differed at file level. The replay matched the five original holdout hashes, the recorded partition and source totals and the six [published BPE tokenizer hashes](https://github.com/pax-k/rai/blob/16431bd151066d091f3fdf2b36875141c19779f5/reports/tokenizer/gate.json). The dataset counts here apply exactly to the **local fitted and reconstructed samples**. Historical Romanian file identity remains unverified.

The full training text is external. Obtain it under each source's terms and check rights before redistribution. The repository's software license applies separately. See [attribution](../THIRD_PARTY.md).

## From raw documents to the training pool

### Romanian web

The [RAI pipeline](https://github.com/pax-k/rai/blob/16431bd151066d091f3fdf2b36875141c19779f5/data/pipeline.py) ran the [full configuration](https://github.com/pax-k/rai/blob/16431bd151066d091f3fdf2b36875141c19779f5/configs/full.yaml) with four workers, shuffled input files and four tasks of 125,000 documents per dataset. The run record has no global seed. CulturaX, FuLG and institutional sources were disabled.

| Stage | Documents remaining | Removed at this step |
|---|---:|---:|
| FineWeb-2 and HPLT, 500,000 each | 1,000,000 | — |
| NFC, Romanian cedilla conversion, CNP masking and GlotLID at 0.65 | 999,673 | 327 |
| Cross-source MinHash, 5-grams, 14 buckets × 8 hashes | 993,066 | 6,607 |
| Clean lines and require at least 200 characters per document | 993,013 | 53 |
| Gopher repetition filter | 949,958 | 43,055 |
| FineWeb quality filter | 830,955 | 119,003 |
| Gopher quality filter | 741,635 | 89,320 |
| Personal information formatting and 1% domain cap | 741,476 | 159 |
| Exclude matches to the five shared holdouts | 701,050 | 40,426 |
| Secondary Romanian language checks | **697,716** | **3,334** |

The capped files contained 2,531,447,141 characters. The [partition filter](https://github.com/pax-k/rai/blob/16431bd151066d091f3fdf2b36875141c19779f5/src/rai/tokenizer_sample.py) recorded first failures. It dropped 1,889 documents with over 5% non-Latin letters, 85 for non-Romanian language metadata or a score below 0.80 when present, and 1,360 with fewer than 1% Romanian function words among at least 20 words. The resulting Romanian pool held **2,320,497,993 characters**. Cedilla conversion maps `ş/ţ` to `ș/ț` and their uppercase equivalents. The pipeline does not infer missing accents.

### English, Python and maths

The [historical fetcher](https://github.com/pax-k/rai/blob/6860cc1082e8b57fd97c84b04c234f85679650c5/data/fetch_other.py) streams each source with seed 0 and a 10,000-record shuffle buffer. It skips missing text, reserves the first million eligible characters per source and continues up to the training target. Each step retains the final complete document, which can put the fetched pool just over its nominal size.

| Source | Train target | Fetched documents | Fetched characters | Reserved documents | Reserved characters |
|---|---:|---:|---:|---:|---:|
| FineWeb-Edu | 660,000,000 | 138,546 | 660,000,463 | 230 | 1,001,867 |
| CodeParrot-clean | 330,000,000 | 32,125 | 330,000,045 | 107 | 1,009,590 |
| FineMath | 165,000,000 | 31,890 | 165,017,572 | 195 | 1,028,659 |

The Python reader used `refs/convert/parquet/default/partial-train/0000.parquet` through `0009.parquet`. It kept only records with a `license` value of `mit`, `apache-2.0`, `bsd-3-clause`, `bsd-2-clause`, `isc`, `unlicense` or `cc0-1.0`. The 107 reserved Python files are separate from the later 299-document Stack-Edu probe.

The shared holdout check removed 687 of the 202,561 fetched training documents, leaving **201,874 documents and 1,145,288,264 characters**. Each recipe samples from this pool and the 697,716 eligible Romanian documents.

## What was held out?

All three primary recipes applied the first five checks during partitioning. The 65% recipe also applied the last two before deduplication. The public compression leaderboard pools only the first three rows.

| Evaluation domain | Documents | Origin | Exclusion applied to |
|---|---:|---|---|
| Wikipedia | 2,759 | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) · `20231101.ro` | All three |
| Books | 235 | [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) · `20231201.ro`, non-legislative pages | All three |
| Legal | 132 | Same Wikisource snapshot, legislative titles | All three |
| Romanian web | 1,526 | Capped Romanian web pool | All three |
| English | 230 | FineWeb-Edu reserve | All three |
| Code | 299 | [Stack-Edu via Common Pile](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/tree/c354dbe88469a1153e97c6a63ac50591849654de) | 65% only |
| Maths | 195 | FineMath reserve | 65% only |

[Held-out selection and title filters](../data/public/manifest.json) · [Evaluation method](evaluation.md) · [File hashes and later checks](../data/training.json)

For each check, normalize and case-fold text, then extract `\w+` sequences. Any shared run of 13 words excludes the training document. Held-out items of 6–12 words must occur in full. Shorter nonempty items require an exact match of the entire word list. The earlier general decontamination step had an empty benchmark list. These specific comparisons do not guarantee removal of paraphrases or overlap with G2, UD or RAI108.

The [later code reader](https://github.com/pax-k/rai/blob/16431bd151066d091f3fdf2b36875141c19779f5/data/fetch_other.py) used seed 0, a 2,050,000,000-character budget for calculating per-file sampling, and a 1,000,000-character reserve. It selected permissively licensed files, excluded vendor and generated files, and skipped texts over 1,000,000 characters. These two later probes matched the reported document counts, byte totals and effective sample sizes. The hashes in this repository identify the local probe files.

- **65% Romanian.** The extra check removed 5,277 candidate documents containing 42,700,078 characters before sampling. The breakdown was 77 Romanian, 153 English, 1,790 Python and 3,257 maths documents.
- **70% and 47.5% Romanian.** A retrospective check flagged 1,909 and 3,364 selected documents respectively. No flagged document was a byte-for-byte copy of an entire probe document. A shared license header can trigger the filter. Interpret scores on code and maths with this difference in mind.

## What trained the small language models?

The [historical loss chart](../reports/experiments.md#language-model-screen) covers 22 original configurations plus four from the [coverage study](../reports/coverage/README.md), each with seeds 42 and 73. All 52 runs used the same **4,096 windows from 4,096 distinct FineWeb-2 documents**. Together the windows contain **1,571,728 UTF-8 bytes**. The [selection experiment](../reports/selection/README.md#translation-held-out-text-and-proxy-training) reports SuperBPE B Unicode + regional separately. The [Rai-150M-Base experiment](../reports/context/README.md#rai-experiment-2) used an existing checkpoint.

| Training or evaluation input | Windows | UTF-8 bytes |
|---|---:|---:|
| Model training · FineWeb-2 only | 4,096 | 1,571,728 |
| Held-out Wikipedia | 64 | 20,699 |
| Held-out books | 64 | 23,341 |
| Held-out legal | 64 | 24,573 |
| Held-out Romanian web | 64 | 24,563 |
| Pooled clean evaluation | 256 | 93,176 |
| Same evaluation windows with diacritics stripped | 256 | 89,483 |

The [sampler](../benchmarks/proxy.py) uses seed 127 for text selection. It samples 64 documents per evaluation domain in the order shown, chooses a character offset per text and caps each window at 384 UTF-8 bytes, dropping a partial final code point. It then reads the Romanian partition in order and takes the first 4,096 distinct training windows of at least 350 bytes that differ from every clean and stripped evaluation window. The 256 updates use 16 windows each. [Training protocol](benchmarks.md#equal-byte-language-model-proxy) · [Window digests](../reports/experiment/proxy.json)

**Why this matters.** The base tokenizer and decoder fits drew on the same training pool. The separate regional Wikipedia sample supplied no decoder training windows. Exact full-document matching found 2,300 of the 4,096 decoder training documents in the 65% tokenizer sample and all 4,096 in the 70% sample. The 47.5% sample also contains all 4,096, although it has no row in the loss chart. This measures shared training material. It gives no evidence that evaluation passages were used for training. A broader experiment should stratify the decoder training sample by source and control overlap with tokenizer training across recipes.

## Other tokenizer controls

The [19 historical controls](../data/controls/README.md) have their own inputs. Their leaderboard results use today's common evaluation documents.

| Group | Fits | Fitting data |
|---|---:|---|
| [Early RAI BPE](https://github.com/pax-k/rai/tree/ca413e8/reports/tokenizer) | 6 | Separate 136,668,308-character ceiling, 64k/96k/128k for each share. At 47.5%, 64,854,436 Romanian, 41,172,882 English and 30,511,456 Python characters. At 70%, 95,573,890 Romanian, 10,454,630 English and 30,511,456 Python characters. Neither reached maths. |
| [Wikipedia split pilots](training.md#reproduce-the-split-rule-pilots) | 8 | Romanian Wikipedia CirrusSearch, 2025-12-29. Four 32k fits share 3,178 documents and 11,998,121 characters. Four 96k fits share 14,959 documents and 59,940,413 characters. [Fingerprints](../reports/context/pilots.json). |
| [Lab full Wikipedia BPE refit](https://github.com/ursuciprian/rai-lab/blob/e4485c861e30e808355e2a3860c5dc68e41a0b99/overnight/prepare_rowiki.py) | 1 | Same dump, 378,411 cleaned articles shuffled with seed 42. A 4,000-article validation cap left 374,411 training articles. The trainer added 18,721 stripped copies, one every 20 articles starting at index zero. |
| [Lab BPE and Unigram](../reports/context/lab-tokenizers.json) | 4 | 60,000 articles decoded from the Wikipedia training shard. Three augmented fits add 3,000 stripped copies each. One 32,768-entry BPE uses the base articles alone. |

The [59-tokenizer public benchmark](evaluation.md#evidence-and-definitions) combines 28 bundled tokenizers, 19 historical controls and 12 configurations of 11 [external tokenizer files](../THIRD_PARTY.md#external-references). Two configurations use the same Neurograf file with different normalization settings. Consult the respective model cards for training provenance.

## Verify the counts

**Offline.** The [aggregate trace](../reports/context/training-sources.json) contains document, character and byte counts, ordered text digests, the four replay Parquet digests and decoder training overlap. The [input record](../data/training.json) contains dataset identifiers and acquisition details. Run from the repository root.

~~~sh
python -m pip install -e ".[test,analysis]"
python -m pytest -q tests/test_training_data.py
python -m benchmarks.report --check
~~~

The test checks the original sample records, window totals and the default tokenizer’s links to the Unicode and regional training data. The report command verifies the rendered tables and SVG. Omit `--check` to rebuild the reports. This path needs no training dumps.

**Full source trace.** To repeat the document attribution, obtain the matching external files under their applicable terms. Start with the [partition and sample instructions](training.md#rebuild-the-original-document-mixtures). Keep the four reconstructed `*.parquet` files with `text` and `metadata.source`, both original partition JSONLs with `s` and `t` fields, the 65% sample with `source` and `text`, and `heldout/web.jsonl`. Preserve row order and line endings. The three public evaluation files are already bundled.

~~~sh
python -m pip install pyarrow==27.0.0
python -m training.trace_sources --parts parts --capped outputs/full/capped --sample out/quota/sample.jsonl --eval-dir heldout --check
~~~

The [trace script](../training/trace_sources.py) checks the partition files and the 65% sample by SHA-256. It replays the two ordered samplers. For each Romanian document it matches the SHA-256 of exact UTF-8 text to the source recorded inside the capped Parquets. Missing and ambiguous matches fail. The other datasets are identified by their source field or directory. The script reuses the benchmark sampler and verifies the hashes of all train and evaluation windows. To save a new audit separately, replace `--check` with `--output out/training-sources.json`.

The ordered sample hashes frame each UTF-8 document with its eight-byte big-endian byte length. The archived 65% SuperBPE manifests use the file digest instead, which also includes JSON labels and line endings. [Both values](training.md#rebuild-the-original-document-mixtures) are recorded. Only aggregate counts and whole-file or ordered-stream hashes are published here.

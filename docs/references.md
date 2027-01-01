# Research behind RAI SuperBPE

[Liu et al. (2025), SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423) introduced the two-stage approach. The [RAI implementation](../README.md#how-superbpe-works) applies it to Romanian, with [rules for splitting words and learning phrases](training.md#how-the-second-stage-works). The [measurements](../README.md#romanian-leaderboard) come from this repository.

We adapted the training and normalization code from [pax-k/rai](https://github.com/pax-k/rai) and the benchmark and decoder code from [RAI Lab](https://github.com/ursuciprian/rai-lab). [Raul Nastasie’s G2 bake-off](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff) supplies the shared evaluation corpus and metrics. See the [source notices](../THIRD_PARTY.md) for attribution and licensing.

[Vocabulary and streaming](#vocabulary-learning-and-streaming) · [Regional vocabulary](#regional-vocabulary) · [Training data](#training-data) · [Romanian evaluation](#romanian-data-and-evaluation) · [Byte coverage](#unicode-and-byte-fallback) · [Paired tests](#paired-efficiency-and-context-tests) · [Sensitivity](#sensitivity-to-rewrites) · [Vocabulary transfer](#vocabulary-transfer) · [Model training](#the-small-language-model-experiment) · [Serving](#transformers-and-serving)

## Vocabulary learning and streaming

| Reference | Connection to this repository |
|---|---|
| Gage (1994). [A New Algorithm for Data Compression](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm) | Introduced byte pair encoding for compression by repeatedly replacing frequent adjacent byte pairs. |
| Sennrich, Haddow and Birch (2016). [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/) | Adapted BPE to learn subword units for machine translation. See the [RAI BPE trainer](../src/rai_superbpe/train_bpe.py). |
| Radford et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | Section 2.2 describes byte-level BPE. The [RAI vocabulary](training.md#documents-and-vocabulary) retains all 256 byte symbols before adding learned merges. |
| Kudo (2018). [Subword Regularization](https://aclanthology.org/P18-1007/) | Introduces the unigram approach to subword segmentation. The [Lab controls](../data/controls/README.md) include a Unigram tokenizer alongside three BPEs trained from the same 60,000 articles. |
| Berglund and van der Merwe (2023). [Formalizing BPE Tokenization](https://arxiv.org/abs/2309.08715) | Covers merge order and incremental tokenization. Our [append implementation](runtime.md#exact-appends) seals verified boundaries, re-encodes the open suffix and reports which cached IDs to replace. |
| Schmidt, Tanner and Pinter (2026). [Faster Superword Tokenization](https://arxiv.org/abs/2604.05192) | Related work on accelerating **training** by aggregating candidate sequences. The [CPU figure](../reports/figures/runtime.svg) measures **encoding** with an already trained vocabulary. |

## Regional vocabulary

The [regional experiment](regional.md) asks how to spend 512 extra IDs on six languages while preserving the original 65% Romanian fit. The papers below address related questions. The [RAI fitter](../training/regional_fit.py) ranks adjacent pairs once on frozen SuperBPE B Unicode tokens, first by the number of articles containing the pair and then by frequency.

| Related work | Connection to the regional experiment |
|---|---|
| Goriely et al. (2025). [ByteSpan: Information-Driven Subword Tokenisation](https://arxiv.org/abs/2506.18639) | [Figure 5 and footnote 6](https://arxiv.org/pdf/2506.18639#page=7) describe taking turns across language-specific frequency lists when subwords overlap. RAI rotates through lists of supported token pairs. ByteSpan discovers spans with a byte-level language model. |
| Purason et al. (2026). [Teaching Old Tokenizers New Words: Efficient Tokenizer Adaptation for Pretrained Models](https://aclanthology.org/2026.findings-eacl.341/) | Continued BPE learns new merges iteratively from an existing tokenizer. RAI uses a fixed ranking for the regional additions and [skips collisions with the Unicode rules](training-data.md#regional-pair-training). |
| Zheng et al. (2021). [Allocating Large Vocabulary Capacity for Cross-Lingual Language Model Pre-Training](https://aclanthology.org/2021.emnlp-main.257/) | VoCap estimates how much vocabulary each language needs. The RAI experiment gives each language one turn per round and compares that allocation with spending every slot on Romanian. |
| Limisiewicz, Balhar and Mareček (2023). [Tokenization Impacts Multilingual Language Modeling: Assessing Vocabulary Allocation and Overlap Across Languages](https://aclanthology.org/2023.findings-acl.350/) | Studies how language-specific coverage and shared tokens affect downstream tasks. In RAI, the nominating language records where a pair came from. The pair can compress text in any language. |

## Training data

The [base training records](training-data.md#source-datasets) document the five sources, filtering and available revisions. The [regional sample](training-data.md#regional-pair-training) supplied only the final 512 pairs.

| Source | Contribution to SuperBPE B Unicode + regional |
|---|---|
| Penedo et al. (2025). [FineWeb2](https://arxiv.org/abs/2506.20920) · Burchell et al. (2025). [HPLT v2](https://arxiv.org/abs/2503.10267) | Romanian web text supplied 65% of the base training characters. |
| Penedo et al. (2024). [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) | The [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) educational English sample supplied 20%. |
| CodeParrot contributors. [CodeParrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) | Python files supplied 10% after [license and content filtering](training-data.md#english-python-and-maths). |
| Ben Allal et al. (2025). [SmolLM2: When Smol Goes Big](https://arxiv.org/abs/2502.02737) | The paper describes [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath). The `finemath-4plus` subset supplied 5%. |
| Wikimedia contributors. [Wikipedia, 2023-11-01](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) | The separate [regional fit](regional.md#data-licensing-and-exclusions) used excerpts from 325 articles across six editions. |

## Romanian data and evaluation

| Reference | Connection to this repository |
|---|---|
| Rotaru (2026). [Neurograf v1](https://arxiv.org/abs/2610.13134) | Describes the Romanian-first model family and its 80k byte-level BPE. The [Romanian leaderboard](../README.md#romanian-leaderboard) and [matched vocabulary experiment](../reports/parallel/vocabulary.md) include its tokenizer. |
| Romanian AI Initiative. [G2 tokenizer bake-off, corpus v0](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7) | Supplies the five domains, normalization and word-counting rules for the [3,806-document comparison](../reports/g2-bakeoff/README.md). [PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) adds SuperBPE B Reuse, SuperBPE B Unicode and SuperBPE B Unicode + regional to the original 54 ready entries. |
| Barbu Mititelu and Irimia (2016). [Linguistic Data Retrievable from a Treebank](https://aclanthology.org/2016.clib-1.3/) | Describes the Romanian dependency treebank. We map [Romanian-RRT](https://universaldependencies.org/treebanks/ro_rrt/index.html) word pairs into token spans for the [window analysis](linguistic.md#dependencies-and-sliding-windows). |
| Rust et al. (2021). [How Good is Your Tokenizer?](https://aclanthology.org/2021.acl-long.243/) | Studies language-specific tokenization in multilingual models. The earlier [24-paragraph G2 probe](../reports/linguistic/g2.md) uses whitespace words across four Romanian registers. Its word counts differ from the shared bake-off. |
| Schmidt et al. (2024). [Tokenization Is More Than Compression](https://aclanthology.org/2024.emnlp-main.40/) | Tests whether shorter sequences predict better downstream results. Compare our [token counts](../README.md#romanian-leaderboard) with [held-out loss](../reports/experiments.md#language-model-screen) to see how the rankings differ. |
| NLLB Team et al. (2022). [No Language Left Behind](https://arxiv.org/abs/2207.04672) · [FLORES-200 dataset](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) | We use 2,009 Romanian–English sentence pairs for [translation lengths](../reports/parallel/README.md#flores-200) and 204 language and script sets for [byte coverage](../reports/coverage/domains.md). |
| Bojar et al. (2016). [Findings of the 2016 Conference on Machine Translation](https://aclanthology.org/W16-2301/) · [WMT16 translation task](https://www.statmt.org/wmt16/translation-task.html) | The [news comparison](../reports/parallel/README.md#wmt16-news) uses 1,999 pairs from 93 articles. Each article stays together when we [resample](parallel.md#reading-the-estimates) the sentences. |
| Petrov et al. (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) · Ahia et al. (2023). [Do All Languages Cost the Same?](https://aclanthology.org/2023.emnlp-main.614/) | Motivate comparing translation lengths, character counts and input costs across languages. |
| Koehn (2004). [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/) | Background on paired bootstrap resampling. Our [compression intervals](evaluation.md#evidence-and-definitions) resample matched documents. The [loss comparison](benchmarks.md#equal-byte-language-model-proxy) resamples matched windows after averaging over seeds. |

## Unicode and byte fallback

- [UTF-8, RFC 3629 §3](https://www.rfc-editor.org/rfc/rfc3629#section-3) defines the byte sequences for Unicode code points. A token boundary can fall inside a multibyte character. Our [byte coverage checks](../reports/coverage/domains.md) count partial tokens and split characters separately.
- [Unicode Normalization Forms, UAX #15](https://www.unicode.org/reports/tr15/) defines NFC. [The Unicode Standard §7.1](https://unicode.org/versions/Unicode17.0.0/core-spec/chapter-7/#G25377) discusses legacy cedillas and modern comma-below forms in Romanian. [RAI’s normalizer](../src/rai_superbpe/text.py) maps `ŞşŢţ` to `ȘșȚț` separately from NFC. [Literal mode](runtime.md#choosing-normalization) skips both steps.
- Liang et al. (2026), [TOFU: Tokens or Fragments of UTF-8?](https://arxiv.org/abs/2612.35311), preprint. TOFU examines which characters a vocabulary stores whole. The [RAI coverage experiments](unicode-upgrade.md#what-changed) count how often partial tokens occur in encoded text. The [Unicode Emoji 16.0 test file](https://unicode.org/Public/emoji/16.0/emoji-test.txt) supplies the separate diagnostic of 3,781 fully qualified forms.
- The [G2 metric implementation](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/blob/cc28cd6499370bc70490d8c93be0cb66bc6f7cf4143e1b59cd10ae2e8a9b40e7/bakeoff/metrics.py) checks for U+FFFD when decoding a token in isolation. Our [Romanian audit](../reports/coverage/g2.md#what-changed-on-normalised-text) cross-checked this against strict UTF-8 decoding. G2 gives each domain equal weight.
- The [two earlier coverage profiles](training.md#rebuild-the-byte-coverage-profiles) use different strategies. SuperBPE B Reuse moves a boundary between existing IDs. SuperBPE B Unicode adds 512 merges selected from a character inventory and a sample of the original training data. G2 informed the design, so we also report [checks on other domains](../reports/coverage/domains.md).
- [SuperBPE B Unicode + regional](training.md#rebuild-the-default-tokenizer) appends 1,280 [Unicode rules](unicode-upgrade.md) and 512 [regional pairs](regional.md) to SuperBPE B Unicode. The [selection study](../reports/selection/README.md#compression-and-fallback) separates this combination from the Unicode-only and regional-only experiments.

## From byte prediction to decoder loss

The [training stages](research.md#training-and-evaluation-stages) connect the two papers to distinct experiments.

| Research question | How we test it |
|---|---|
| Can predictable bytes guide merge learning? | [Goriely et al., ByteSpan, §§2–3](https://arxiv.org/html/2506.18639v1#S2) motivate [five matched fits](bytespan.md). We estimate byte probabilities with a four-gram model. The edit-survival score and the Romanian cross-word constraints are local choices. |
| Which languages benefit from shared entries? | [ByteSpan’s rotation](https://arxiv.org/pdf/2506.18639#page=7) and [VoCap](https://aclanthology.org/2021.emnlp-main.257/) motivate comparing [fixed, weighted and shared allocations](adaptive-regional.md). The [aligned translation study](premiums.md) separates differences in UTF-8 length from differences in tokens per byte. |
| Does storing a character whole ensure a clean encoding? | Following [Liang et al., TOFU](https://arxiv.org/abs/2612.35311), the [explorer](unicode-explorer.md) distinguishes inventory coverage from emitted fragments. We compare [training-ranked additions](optimized-unicode.md) with [repair using existing IDs](repair.md). |
| Do the changes help a model? | We measure [vocabulary exposure](utilization.md), [word boundaries](morphology.md) and [paired decoder loss](research.md#what-the-decoder-sees) on separate samples. These experiments use RAI data and models. |

## Paired efficiency and context tests

Alostad, H. and Almutairi, Y. (2026), [Evaluating LLM Tokenization Efficiency on Kuwaiti Dialect, MSA and Other Arabic Dialects](https://doi.org/10.3390/bdcc10100356), *Big Data and Cognitive Computing* 10(10), 356. [Full article](https://www.mdpi.com/2504-2289/10/10/356) · [Companion code](https://github.com/hanaalostad/KuwaitiTokenizationEval).

We adapted the paper’s compression rate, fertility and token overhead measures to Romanian spelling. For each document we compare the normalized text with two versions, one without diacritics and one with legacy cedillas. [Definitions and results](../reports/efficiency/README.md#matched-documents) · [Per-tokenizer comparisons](../reports/efficiency/comparisons.md#spelling)

- Demšar (2006), [Statistical Comparisons of Classifiers over Multiple Data Sets](https://www.jmlr.org/papers/v7/demsar06a.html), describes Friedman and Wilcoxon signed-rank tests for matched observations. Here the unit is a document. We report Kendall’s W, rank-biserial effects and Bonferroni-adjusted p-values. [Test families and tie handling](../reports/efficiency/README.md#paired-tests)
- Dror et al. (2018), [The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing](https://aclanthology.org/P18-1128/), discuss the assumptions behind NLP significance tests. For [compression versus model loss](../reports/efficiency/README.md#compression-and-model-loss), we calculate Spearman’s ρ and permute scores only within matching training mixtures and splitting rules. [Implementation](../benchmarks/efficiency_stats.py)
- The [Rai-150M-Base checkpoint](https://huggingface.co/rai-llm/rai-150m-base/tree/9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a) supplies the model and its original tokenizer for [prediction and greedy generation](../reports/efficiency/README.md#rai-150m-at-four-prompt-lengths). We vary the amount of visible context for the same continuation. A [separate comparison](../reports/efficiency/README.md#how-much-space-would-the-same-prompts-need) encodes those prompts with SuperBPE to measure input length.

## Shared Romanian evaluations

- [Tokenizer bake-off PR #5](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/5) supplies the 55-tokenizer comparison on [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus). Our [replay](flores-plus.md#which-pairs-and-tokenizers) uses matching FLORES-200 rows, reproduces the published totals and intervals, adds per-word overhead and tests differences across 281 articles. The [extended comparison](../reports/flores-plus/extended.md) adds the three profiles in [PR #6](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/6) for a total of 58.
- [Bake-off PR #4](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4) provides the pilot pairs. [Inference Lab PR #3](https://github.com/Romanian-AI-Initiative/rai-inference-lab/pull/3) documents numeric formats for Romanian answers. Our [paired dataset](../data/romanian_pairs/README.md) adds 631 synthetic pairs and a review queue.
- The [technical vocabulary pilot](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/0a424058de8c0c0ea6bf46247cd7c0f6acb505dd7b900dec9945fda0b4e48add/experiments/proxy) defines seven maintenance terms, templates and a technical test. The [Rai-150M continuation](domain.md) measures the effect of those additions after adapting a pretrained, tied-embedding model.
- [G4 minimal pairs](https://github.com/Romanian-AI-Initiative/evaluation/pull/9) and [the diacritics scoring pilot](https://github.com/Romanian-AI-Initiative/evaluation/pull/8) define the mirrored Romanian grammar checks. Our [G4 reproduction](g4.md) adds separate short-answer and retrieval controls for the same checkpoints.

## Sensitivity to rewrites

In [Tokenization is Sensitive to Language Variation](https://aclanthology.org/2025.findings-acl.572/), Wegmann, Nguyen and Jurgens (2025) study how tokenizer choices affect tasks where linguistic variation can change the answer and tasks where it should leave the answer unchanged. Our [Romanian pair design](../data/romanian_pairs/README.md) separates meaning-preserving rewrites, semantic contrasts and ambiguous cases.

The [Romanian sensitivity study](../reports/sensitivity/README.md) compares the same rewrites across tokenizers. We resample whole template families to keep related prompts together and report the change in both token costs and model accuracy.

- Holm (1979), [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). We adjust [42 signed-rank comparisons](../reports/sensitivity/README.md#statistical-methods) together, covering 21 distinct alternatives on two measures of change.
- Lakens (2017), [Equivalence Tests](https://doi.org/10.1177/1948550617697177). We use two one-sided tests to show which differences the observations can rule out at three exploratory margins.
- Laird and Ware (1982), [Random-Effects Models for Longitudinal Data](https://doi.org/10.2307/2529876). Our balanced repeated-measures model gives each template family its own random intercept. [Implementation and assumptions](../benchmarks/sensitivity_stats.py)
- [The training pilot](../reports/sensitivity/pilot.md) adds an edit-survival score to the second-stage frequency objective. It uses separate small vocabularies and a held-out test split.

## Vocabulary transfer

In [Fast Vocabulary Transfer for Language Model Compression](https://aclanthology.org/2022.emnlp-industry.41/), Gee et al. (2022) reuse embeddings for shared tokens and average the source embeddings for an unfamiliar token’s pieces. Our [Rai-150M transfer](domain.md#paired-design) matches by exact bytes and also handles incomplete UTF-8 fragments with the original byte rows. The [G4 study](g4.md) measures the transferred model after continued training.

## The small language-model experiment

The [four-layer decoder](../benchmarks/model.py) keeps the architecture fixed across tokenizers. These papers describe the components behind the [training protocol](benchmarks.md#equal-byte-language-model-proxy).

- **Attention.** Ainslie et al. (2023), [Grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/), and Su et al. (2021), [RoFormer](https://arxiv.org/abs/2104.09864). Four query heads share two key/value heads, and rotary embeddings encode position.
- **Normalization.** Zhang and Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), and Henry et al. (2020), [Query-Key Normalization for Transformers](https://aclanthology.org/2020.findings-emnlp.379/). This decoder applies RMSNorm to queries and keys within each head before the rotary transform.
- **Feed-forward layers.** Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). Each decoder block uses the SwiGLU variant with a hidden width of 768.
- **Shared embeddings.** Press and Wolf (2017), [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859), describe weight tying. The decoder shares one matrix between input embeddings and output predictions. The [coverage study](../reports/coverage/README.md) used 96,512 rows for SuperBPE B Unicode. The [selection study](../reports/selection/README.md#translation-held-out-text-and-proxy-training) used 98,304 for SuperBPE B Unicode + regional.
- **Optimization.** Loshchilov and Hutter (2019), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), describe AdamW. The [training runs](../benchmarks/proxy_model.py) use the same optimizer schedule across tokenizers.

## Transformers and serving

| Reference | What the integration does |
|---|---|
| Wolf et al. (2020). [Transformers](https://aclanthology.org/2020.emnlp-demos.6/) | The [fast adapter](native-fast.md) exposes both stages through `AutoTokenizer` with character offsets, word IDs and batch alignment. |
| Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | The [vLLM gateway](serving.md#launch-a-trained-checkpoint) passes token IDs to the engine. The engine manages the model’s KV cache. |
| Zheng et al. (2023). [SGLang](https://arxiv.org/abs/2312.07104) | The [SGLang integration](serving.md#prefix-caching-and-token-identity) uses the same token IDs for prefix reuse. The [verification record](serving.md#what-we-verified) distinguishes tokenizer checks from GPU generation. |

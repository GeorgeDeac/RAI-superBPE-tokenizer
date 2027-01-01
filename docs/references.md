# Research behind RAI SuperBPE and SuperBPE+ X

[Liu et al. (2025), SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423) introduced the two-stage approach. The [RAI implementation](../README.md#how-superbpe-works) applies it to Romanian, with [rules for splitting words and learning phrases](training.md#how-the-second-stage-works). The [measurements](../README.md#romanian-leaderboard) come from this repository.

## Structured positions in SuperBPE+ X

A *factor* is one attribute of the item at a sequence position. The X experiment asks which parts of a written form can share a position while remaining exactly reversible. These references describe related modeling choices. The field inventory, spelling rules and measured results below refer to the [RAI implementation](../README.md#four-x-variants).

### What goes into a position

| Earlier work | How it relates to X |
| --- | --- |
| Bilmes and Kirchhoff (2003). [Factored Language Models and Generalized Parallel Backoff](https://aclanthology.org/N03-2002/) | Treats words as sets of factors that can enter conditional language models. X borrows the idea of a structured position. The paper’s parallel backoff concerns probability estimation. The name **X parallel** describes simultaneous modifier predictions. |
| Alexandrescu and Kirchhoff (2006). [Factored Neural Language Models](https://aclanthology.org/N06-2001/) | Maps word features into a continuous representation for neural prediction. The [X input layer](../experiments/plus/compositional.py) sums the embedding for the base and three modifier embeddings before the Transformer. Neutral modifiers contribute zero. |
| Berard, Calapodescu and Roux (2019). [Naver Labs Europe’s Systems for the WMT19 Machine Translation Robustness Task](https://aclanthology.org/W19-5361/) | Section 4.1 discusses case handling and encodes capitalization with extra tokens. X stores three case states and two spacing states in a single six-way shape field. It leaves unsupported spellings as ordinary pieces. |
| Samuel and Øvrelid (2023). [Tokenization with Factorized Subword Encoding](https://aclanthology.org/2023.findings-acl.890/) | Their Factorizer learns discrete triplets through vector quantization. The [X codec](../experiments/plus/xcodec.py) retains the existing B vocabulary and defines each field explicitly. Its `piece` method reconstructs bytes with table lookups and spelling operations. |

### How X learns endings

Goldsmith (2001), [Unsupervised Learning of the Morphology of a Natural Language](https://aclanthology.org/J01-2001/), examines how recurring combinations of stems and affixes reveal structure in unannotated text. X uses a narrower heuristic. It needs a reversible spelling operation on an existing B piece. A useful ending can be a fragment of a grammatical suffix or a frequent letter sequence in English.

The [`discover` function](../experiments/plus/xcodec.py) tries endings of one to six letters. At least three letters must remain in a known base. If the full word also exists in the vocabulary, the base must have a lower ID. A candidate needs eight different bases. Its score grows with suffix length and with the sum of log frequencies over those bases. This gives diminishing returns to many repetitions of a single spelling. See the [19 selected endings](../reports/x2/learned.json), [training counts](../reports/x2/data.json) and [exact score](x-training.md#what-changes-in-each-model).

### Adaptive packing

Jurafsky and Martin explain add-one smoothing in [Speech and Language Processing, chapter 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf). The [`fit_policy` function](../experiments/plus/xcodec.py) applies it to observed triples of ending, shape and mark in a separate training sample. For a triple seen `n` times among `N` positions and `K` observed triples, the estimated information content is `−log₂((n + 1) / (N + K))` bits.

The following thresholds are design choices for this experiment. They determine when to pack a span. They do not measure serialized file size.

| Modifier combination | Minimum number of B positions saved |
| --- | ---: |
| All three fields neutral | 0 |
| Seen with at least eight bases and estimated at 11 bits or less | 1 |
| Other combinations, including unseen ones | 2 |

When the spelling change falls below the threshold, the encoder keeps the B pieces. It can still attach a standalone punctuation mark to an eligible final piece. [Adaptive lookup table](../reports/x2/adaptive.json) · [Data split and exclusions](x-training.md#data-and-boundaries)

### Predicting all four fields

García-Martínez, Barrault and Bougares (2016), [Factored Neural Machine Translation Architectures](https://aclanthology.org/2016.iwslt-1.3/), predict a lemma and linguistic factors from a shared model. Burlot et al. (2017), [Word Representations in Factored Neural Machine Translation](https://aclanthology.org/W17-4703/), discuss the risk that separately predicted factors can disagree. X uses a B vocabulary entry as its base and masks unsupported operations for that entry.

Both X heads first predict the base from the Transformer state. Their difference is which decisions the next field can use.

| Prediction | [Serial head](../experiments/plus/compositional.py) conditions on | [Parallel head](../experiments/plus/xmodel.py) conditions on |
| --- | --- | --- |
| Ending | State and base | State and base |
| Shape | State, base and ending | State and base |
| Mark | State, base, ending and shape | State and base |

Training provides the correct earlier fields at each step. Generation uses the model’s choices. The model loss adds the negative log probabilities of all four fields, including neutral choices. Dividing the resulting total in bits by the number of input bytes gives a common unit for comparing X with flat B. Compare **X adaptive** and **X parallel** to isolate the output head, since both consume the same positions. [Matched Romanian runs](../reports/experiments.md#language-model-screen) · [Mixed-domain runs](../reports/x2/README.md#loss-by-source)

## Vocabulary learning and streaming

| Reference | Connection to this repository |
|---|---|
| Sennrich, Haddow and Birch (2016). [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/) | Explains how repeated pair merges learn a subword vocabulary. This is the starting point for the [BPE trainer](../src/rai_superbpe/train_bpe.py). |
| Radford et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | Section 2.2 describes byte-level BPE. The [RAI vocabulary](training.md#documents-and-vocabulary) retains all 256 byte symbols before adding learned merges. |
| Kudo (2018). [Subword Regularization](https://aclanthology.org/P18-1007/) | Introduces the unigram approach to subword segmentation. The [Lab controls](../data/controls/README.md) include a Unigram tokenizer alongside three BPEs trained from the same 60,000 articles. |
| Berglund and van der Merwe (2023). [Formalizing BPE Tokenization](https://arxiv.org/abs/2309.08715) | Covers merge order and incremental tokenization. Our [append implementation](runtime.md#exact-appends) seals verified boundaries, re-encodes the open suffix and reports which cached IDs to replace. |
| Schmidt, Tanner and Pinter (2026). [Faster Superword Tokenization](https://arxiv.org/abs/2604.05192) | Related work on accelerating **training** by aggregating candidate sequences. The [CPU figure](../reports/figures/runtime.svg) measures **encoding** with an already trained vocabulary. |

## Romanian data and evaluation

| Reference | Connection to this repository |
|---|---|
| Penedo et al. (2025). [FineWeb2](https://arxiv.org/abs/2506.20920) · Burchell et al. (2025). [HPLT v2](https://arxiv.org/abs/2503.10267) | Describe the two multilingual web corpora behind the Romanian partition. The [training data guide](training-data.md#source-datasets) records the configurations, filtering and measured shares. |
| Unicode Consortium. [Unicode Normalization Forms, UAX #15](https://www.unicode.org/reports/tr15/) | Defines NFC. The [Romanian normalizer](../src/rai_superbpe/text.py) also maps legacy `ş` and `ţ` to `ș` and `ț` explicitly. |
| Barbu Mititelu and Irimia (2016). [Linguistic Data Retrievable from a Treebank](https://aclanthology.org/2016.clib-1.3/) | Describes the Romanian dependency treebank. We map [Romanian-RRT](https://universaldependencies.org/treebanks/ro_rrt/index.html) word pairs into token spans for the [window analysis](linguistic.md#dependencies-and-sliding-windows). |
| Rust et al. (2021). [How Good is Your Tokenizer?](https://aclanthology.org/2021.acl-long.243/) | Studies language-specific tokenization in multilingual models. Our [G2 probe](../reports/linguistic/g2.md) counts tokens per whitespace-delimited word on four Romanian registers. |
| Schmidt et al. (2024). [Tokenization Is More Than Compression](https://aclanthology.org/2024.emnlp-main.40/) | Tests whether shorter sequences predict better downstream results. Compare our [token counts](../README.md#romanian-leaderboard) with [held-out loss](../reports/experiments.md#language-model-screen) to see how the rankings differ. |
| [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) · [WMT16 translation task](https://www.statmt.org/wmt16/translation-task.html) | Provide the [aligned translations and news](parallel.md) used for the bilingual tests. |
| Petrov et al. (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) · Ahia et al. (2023). [Do All Languages Cost the Same?](https://aclanthology.org/2023.emnlp-main.614/) | Motivate comparing translation lengths, character counts and input costs across languages. |
| Koehn (2004). [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/) | Background on paired bootstrap resampling. Our [compression intervals](evaluation.md#evidence-and-definitions) resample matched documents. The [loss comparison](benchmarks.md#equal-byte-language-model-proxy) resamples matched windows after averaging over seeds. |

### Paired efficiency and context tests

Alostad, H. and Almutairi, Y. (2026), [Evaluating LLM Tokenization Efficiency on Kuwaiti Dialect, MSA and Other Arabic Dialects](https://doi.org/10.3390/bdcc10100356), *Big Data and Cognitive Computing* 10(10), 356. [Full article](https://www.mdpi.com/2504-2289/10/10/356) · [Companion code](https://github.com/hanaalostad/KuwaitiTokenizationEval).

Equation 7 and section 3.7 motivate the [spelling overhead and paired tests](../reports/efficiency/README.md#paired-tests). We adapt the reference condition to normalized Romanian and compare two spelling transformations. The paper compares classification macro-F1 across eight models. Our [prediction and generation experiment](../reports/efficiency/README.md#rai-150m-at-four-prompt-lengths) instead varies the visible context of [Rai-150M-Base](https://huggingface.co/rai-llm/rai-150m-base/tree/9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a). Its released vocabulary stays fixed.

## The small language-model experiment

The matched Romanian runs share a [four-layer Transformer](../benchmarks/model.py). X adds field embeddings and output heads. The [mixed-domain experiment](x-training.md#decoder-and-loss) also tests a 12-layer model. These papers describe the components behind the [training protocol](benchmarks.md#equal-byte-language-model-proxy).

- **Attention.** Ainslie et al. (2023), [Grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/), and Su et al. (2021), [RoFormer](https://arxiv.org/abs/2104.09864). Four query heads share two key/value heads, and rotary embeddings encode position.
- **Normalization.** Zhang and Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), and Henry et al. (2020), [Query-Key Normalization for Transformers](https://aclanthology.org/2020.findings-emnlp.379/). This decoder applies RMSNorm to queries and keys within each head before the rotary transform.
- **Feed-forward layers.** Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). The four-layer model uses SwiGLU with a hidden width of 768.

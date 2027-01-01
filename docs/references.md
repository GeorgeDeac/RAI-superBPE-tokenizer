# Research behind RAI SuperBPE

[Liu et al. (2025), SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423) introduced the two-stage approach. The [RAI implementation](../README.md#how-superbpe-works) applies it to Romanian, with [rules for splitting words and learning phrases](training.md#how-the-second-stage-works). The [measurements](../README.md#romanian-leaderboard) come from this repository.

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

The [four-layer decoder](../benchmarks/model.py) keeps the architecture fixed across tokenizers. These papers describe the components behind the [training protocol](benchmarks.md#equal-byte-language-model-proxy).

- **Attention.** Ainslie et al. (2023), [Grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/), and Su et al. (2021), [RoFormer](https://arxiv.org/abs/2104.09864). Four query heads share two key/value heads, and rotary embeddings encode position.
- **Normalization.** Zhang and Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), and Henry et al. (2020), [Query-Key Normalization for Transformers](https://aclanthology.org/2020.findings-emnlp.379/). This decoder applies RMSNorm to queries and keys within each head before the rotary transform.
- **Feed-forward layers.** Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). Each decoder block uses the SwiGLU variant with a hidden width of 768.

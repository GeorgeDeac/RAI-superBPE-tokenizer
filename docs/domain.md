# SuperBPE B Domain

**Keep this experiment opt-in.** Seven extra terms shortened the 12 technical examples, yet made those sentences harder for Rai-150M to predict after matched continuation. Both seeds showed the same direction with the original tokenizer and with transferred SuperBPE B Unicode embeddings. The larger, frequency-selected vocabularies have compression measurements only.

[Measured BPB](../reports/domain/rai150m.json) · [Token counts and coverage](../reports/domain/compression.json) · [Fitted vocabulary](../reports/domain/vocab.json) · [Source notice](../data/domain/NOTICE)

The [short-answer and grammar results](../reports/g4/README.md) test three of the four arms after the same training runs.

## Matched Rai-150M continuation

![Two-seed mean technical and general bits per byte by tokenizer](../reports/domain/bpb.svg)

Lower bits per UTF-8 byte (BPB) is better. The general column pools all 240 Romanian excerpts by bytes. The two new checks use 14 sentences each, with two new contexts per term and a separate group without any of the seven terms.

| Seed | Tokenizer | Training tokens | Technical | New contexts | Other technical | General |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 12 | RAI BPE | 50,200 | 1.2258 | 1.4044 | 1.4258 | 1.5287 |
| 12 | RAI BPE +7 | 49,684 | 1.4140 | 1.5536 | 1.4325 | 1.5280 |
| 12 | SuperBPE B Unicode | 40,402 | 1.4392 | 1.7110 | 1.7374 | 2.0051 |
| 12 | SuperBPE B Domain +7 | 39,656 | 1.7022 | 1.9169 | 1.7411 | 2.0207 |
| 42 | RAI BPE | 50,526 | 1.1926 | 1.3998 | 1.4154 | 1.5313 |
| 42 | RAI BPE +7 | 50,023 | 1.3978 | 1.5515 | 1.4293 | 1.5289 |
| 42 | SuperBPE B Unicode | 40,753 | 1.4361 | 1.6818 | 1.6964 | 2.0119 |
| 42 | SuperBPE B Domain +7 | 40,009 | 1.6943 | 1.9438 | 1.7123 | 2.0119 |

Mean technical BPB rose by **0.1967** for RAI BPE and **0.2606** for SuperBPE B Unicode. On new contexts the penalties were 0.1505 and 0.2340. General BPB changed by −0.0016 and +0.0078 respectively. Two short continuations from one pretrained checkpoint give little evidence about such small general differences.

Before continuation the untouched checkpoint scored 1.6195 technical and 1.6933 general. Moving it to SuperBPE B Unicode immediately raised these to 2.2527 and 2.4052. This transfer cost remained substantial after 240 updates. Compare additions **within** a tokenizer family. A short transfer experiment cannot rank tokenizers trained from scratch or establish a production gain.

### Paired design

In [Fast Vocabulary Transfer](https://aclanthology.org/2022.emnlp-industry.41/), Gee et al. (2022) copy embeddings for shared tokens and average the embeddings of the source pieces for new tokens. The Rai-150M implementation checks the bytes of each token and handles partial UTF-8 sequences explicitly.

* Each run started from the local [Rai-150M-Base](https://huggingface.co/rai-llm/rai-150m-base/tree/9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a) checkpoint, a 12-layer Qwen3 with 239,890,432 parameters and tied embeddings. No additional pretraining checkpoint, adapters or frozen layers were used.
* All four arms used **96,519 physical vocabulary rows**, 240,421,888 parameters and 245,760 padded positions per seed. The dense projection computed every row. Inactive logits were masked before cross-entropy, leaving 96,000, 96,007, 96,512 and 96,519 active rows respectively. This matches the main tensor shapes and update count. It does not imply identical wall time or kernel-level FLOPs.
* RAI BPE used the checkpoint tokenizer. RAI BPE +7 added seven single-word tokens. Both SuperBPE runs started with the literal, unaligned SuperBPE B Unicode tokenizer `quota-both-B-unicode`. The transfer matched 72,278 rows by exact bytes, including all 128 verified controls. It averaged original embeddings for 24,185 retokenized pieces and used original byte rows for 49 incomplete UTF-8 fragments. Every reconstructed byte sequence was verified. Each new row was initialized by averaging the term's embeddings in its own tokenizer family, RAI BPE or SuperBPE B Unicode. The output head remained tied.
* Seeds 12 and 42 determine the sample order. Each update draws eight different rows without replacement within the batch, allowing reuse across batches. All arms consumed the same 1,920 rows per seed, **195,583** and **196,748** original bytes respectively. Order hashes and the exact per-term decompositions are in the [run report](../reports/domain/rai150m.json). The two seeds vary continuation sampling only.
* Training used a GeForce RTX 3090, PyTorch 2.8.0+cu126, Transformers 5.27.1, tokenizers 0.23.3, SDPA, BF16 autocast and FP32 master parameters. Fused AdamW ran at a constant 0.00002, weight decay 0.01 and gradient norm cap 1. Each row starts with BOS 0, predicts all content tokens, and has no EOS. Right padding carries zero loss. The loss is the sum of nonpadding negative log likelihoods divided by 8 × 128. No encoded row was truncated. BPB divides the summed evaluation loss in nats by ln(2) times the original byte count.
* An initial Rai-only run used a smaller projection. The table reports the full rerun with a common capacity across all eight runs. Optional saved BF16 checkpoints trim inactive rows after evaluation. The report scores the training models before this export.

### Proxy provenance and exclusions

The [upstream experiment](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/0a424058de8c0c0ea6bf46247cd7c0f6acb505dd7b900dec9945fda0b4e48add/experiments/proxy) trained small models from scratch. This experiment reuses its data and sampling protocol for a different question about pretrained adaptation. [Extracted constants](../data/domain/proxy.json) preserve its four templates, 12 evaluation sentences and seven terms exactly. They are `convertizorul`, `traductorul`, `termocuplul`, `electroventilul`, `debitmetrul`, `accelerometrul` and `excentricitatea`. The source is Apache-2.0, copyright 2026–2027 Romanian AI Initiative contributors. [Local additions](../data/domain/holdout.json) are separate from discovery and continuation.

The [preparation script](../training/domain_prepare.py) uses the first pinned Romanian Wikipedia 20231101 parquet shard, the tokenizer-bakeoff document manifest and held-out paragraph hashes. It excludes held-out wiki IDs, matching normalized documents, matching paragraphs of at least 40 characters and repeated Wikipedia excerpts. Upstream preparation normalizes and flattens excerpts to a maximum of 120 bytes at word boundaries. All subsequent tokenization preserves those input strings byte for byte.

Training includes 4,096 Wikipedia excerpts and all 1,792 synthetic rows. The four team letters and 16 hours give 256 rows per term. One template omits the hour, so retaining the upstream sampling weights gives 5,468 distinct strings among 5,888 rows. The 48 excerpts each from books, forums, legal, news and wiki plus 12 technical examples reproduce the complete upstream test split. SHA-256 checks match the published train, evaluation and terms files. No evaluation string is an exact continuation-training row. The technical terms deliberately recur across splits. Earlier pretraining overlap and near duplicates cannot be ruled out.

<a id="fitted-b-domain-tokenizer"></a>

## Fitted SuperBPE B Domain tokenizer

```python
from rai_superbpe.domain import load_domain

pilot = load_domain()  # The seven bare words used by the SuperBPE B Domain +7 pilot
tok = load_domain("reports/domain/vocab.json", budget=1024)
text = "Șurubul fixează accelerometrul.\n"
assert tok.decode(tok.encode(text).ids) == text
```

This [isolated module](../src/rai_superbpe/domain.py) has no entry in the main registry. It preserves all existing IDs. Literal input includes control spellings, combining marks, whitespace and legacy cedillas. Matching is case-sensitive and treats letters, numbers and underscores as word characters, with additional checks for combining marks and join controls. Each piece may include one explicit ASCII space. The seven bare pilot terms split the surrounding text at word boundaries, following the original vocabulary-extension design.

The [fitter](../training/domain_fit.py) reads only the 8,192-record prefix of the 65% training mix used for SuperBPE B Unicode coverage and the 5,888 proxy training rows. The prefix contains 6,222 Romanian web, 1,343 English, 313 code and 314 math records. It counts exact surfaces of 4–48 word characters containing a letter, excluding existing vocabulary entries and requiring at least three supporting rows. Repeated synthetic rows count separately. Eligible candidates are assigned by heuristic, in order, to technical vocabulary (synthetic source or technical stems), code identifiers, Romanian inflectional endings or the remaining pool. These labels are approximate. They are neither linguistic annotations nor evidence of domain expertise.

Candidates rank by supporting rows times estimated isolated token savings, then raw frequency, then lexical order. The four lists alternate until exhausted. The first 256 entries contain 64 from each list. Any budget **256 through 4,096** uses a stable prefix and appends IDs starting at 96,512. To initialize a resized, tied SuperBPE B Unicode embedding matrix, call `tok.initialize_embeddings(weights)` after copying the original rows. It writes the mean of each term's SuperBPE B Unicode pieces to the added row. With width 1,024 the largest budget adds 4,194,304 parameters. No trained model accompanies these larger vocabularies.

### Compression and ablations

The first sweep forced every word match and sometimes broke a longer SuperBPE piece. We then added a guard to the fitted tokenizer that only replaces a complete span of at least two SuperBPE B Unicode IDs, checking UTF-8 byte boundaries. This makes token count non-increasing by construction. The guard was chosen after seeing the initial sweep, so the comparison is exploratory. The pilot and both forced controls retain the original behavior.

![Held-out token savings by fitted vocabulary budget](../reports/domain/savings.svg)

Percent fewer tokens than SuperBPE B Unicode. Technical covers the original 12, New covers the 14 new contexts, Other covers the 14 technical sentences without the seven terms, and General pools the 240 proxy excerpts. RRT uses 729 Romanian treebank test sentences. A negative entry means more tokens. The last three omission controls refill the budget from the other lists.

| Added tokens | Technical | New | Other | General | RRT | RO web | EN | Code | Math |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 bare, pilot | 14.667 | 8.876 | 0 | 0 | 0 | 0.0001 | 0 | 0 | 0 |
| 7 with space, forced | 21.333 | 15.976 | 0 | 0 | 0 | 0.0002 | 0 | 0 | 0 |
| 256 | 21.333 | 15.385 | 0.645 | 0.189 | 0.019 | 0.027 | 0.006 | 0.007 | 0.002 |
| 512 | 21.333 | 15.385 | 0.645 | 0.189 | 0.050 | 0.050 | 0.017 | 0.019 | 0.012 |
| 1,024 | 21.333 | 15.385 | 0.645 | 0.344 | 0.082 | 0.099 | 0.043 | 0.052 | 0.050 |
| 2,048 | 21.333 | 15.385 | 0.645 | 0.567 | 0.151 | 0.175 | 0.074 | 0.127 | 0.071 |
| 4,096 | 21.333 | 15.385 | 0.645 | 0.825 | 0.327 | 0.372 | 0.165 | 0.204 | 0.173 |
| 256 forced | 21.333 | 15.976 | 0.645 | 0.155 | −0.038 | −0.043 | 0.001 | −0.016 | −0.001 |
| 4,096 forced | 21.333 | 14.793 | 0.645 | 0.206 | −0.823 | −0.650 | −0.567 | −0.216 | −0.379 |
| 256 by raw frequency | 21.333 | 15.385 | 0 | 0.137 | 0.006 | 0.013 | 0.012 | 0.013 | 0.020 |
| 256 random, seed 42 | 0 | 0 | 0 | 0 | 0.038 | 0.019 | 0.008 | 0.003 | 0.003 |
| 256 without technical | 0 | 0 | 0 | 0.189 | 0.006 | 0.022 | 0.008 | 0.013 | 0.004 |
| 256 without code | 21.333 | 15.385 | 0.645 | 0.189 | 0.031 | 0.035 | 0.012 | 0.001 | 0.004 |
| 256 without morphology | 21.333 | 15.385 | 0.645 | 0.120 | 0.025 | 0.024 | 0.013 | 0.014 | 0.003 |

All 16 occurrences of the seven terms in the 12 proxy sentences were covered. SuperBPE B Unicode used 150 tokens, the trained seven-word overlay 128, and every fitted budget 118. The space-prefixed seven-word control already reached 118. Removing technical candidates removed all savings on these sentences. Larger budgets did not help them further. Raw frequency sometimes beat balanced selection on code and math.

| Held-out set | Rows | SuperBPE B Unicode tokens | Tokens after adding 4,096 | Rows with a hit | Distinct added IDs used | Savings, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Technical | 12 | 150 | 118 | 12 | 7 | 17.808–24.837% |
| New contexts | 14 | 169 | 143 | 13 | 7 | 12.789–17.610% |
| Other technical | 14 | 155 | 154 | 1 | 1 | 0–1.974% |
| General | 240 | 5,821 | 5,773 | 27 | 27 | 0.528–1.171% |
| RRT | 729 | 15,915 | 15,863 | 42 | 42 | 0.226–0.430% |
| Romanian web | 1,526 | 878,875 | 875,606 | 917 | 1,476 | 0.341–0.407% |
| English | 230 | 183,361 | 183,058 | 110 | 145 | 0.140–0.195% |
| Code | 299 | 266,288 | 265,745 | 165 | 187 | 0.152–0.262% |
| Math | 195 | 245,128 | 244,704 | 58 | 73 | 0.061–0.372% |

The [benchmark](../benchmarks/domain.py) verifies the four external held-out files against [the corpus manifest](../data/training.json) and uses the [RRT test split](../data/ud/README.md). None of the 3,259 rows exactly matched a discovery row. Every variant round-tripped all 8,409,283 bytes without control IDs. Percentile intervals resample paired rows 1,000 times with seed 42. They describe this sample only. No claim is made about latency, generation quality or BPB for the fitted budgets.

### Comparison with other tokenizers

The [67-tokenizer leaderboard](../reports/leaderboards/technical.md) compares the same 40 sentences without fitting any new vocabulary. It separates the 12 target sentences from new contexts for the same words and sentences covering other technical terms.

![Technical compression across three groups of sentences](../reports/leaderboards/technical.svg)

## Reproduction

Run in the repository root with Python 3.12, the project test and LM dependencies and PyArrow. The machine used for these results had local copies of the [bakeoff corpus](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/1ad383a158c60275e8803e4ae505d7c3bcbbe2446bfd08ab0c4800c31f18b26a/corpus), the [Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ro), the training mix, the evaluation files and the checkpoint. Substitute equivalent local paths if necessary. Only the continuation command needs CUDA.

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:USE_HUB_KERNELS = '0'
$env:RAYON_NUM_THREADS = '4'
$python = '../.venv-audit/Scripts/python.exe'
$mix = '../results/audit/quota/sample.jsonl'
$wiki = '../results/audit/recovery/early_two_round/corpora/wikipedia/20231101.ro/train-00000-of-00002.parquet'
& $python training/domain_prepare.py --corpus ../upstream/tokenizer-bakeoff/corpus --wiki $wiki
& $python training/domain_fit.py --sample $mix --budget 4096
& $python -m benchmarks.domain --sample $mix --eval ../results/audit/recovery/eval
& $python training/domain_pilot.py --model ../upstream/rai-150m-base --save out/domain
& $python -m benchmarks.domain_figures
& $python -m pytest -q tests/test_domain.py
```

The [pilot](../training/domain_pilot.py) omits checkpoint export by default. The optional save directory receives `rai-{12,42}`, `unicode-{12,42}` and `domain-{12,42}` HF model directories for downstream checks, about 2.9 GB total. Load with `AutoModelForCausalLM.from_pretrained(path, local_files_only=True, use_kernels=False)` and the matching literal tokenizer. For RAI BPE, read the original JSON, disable normalization, set `encode_special_tokens=True` and use `add_special_tokens=False`. For SuperBPE B Unicode, use `load("quota-both-B-unicode", normalization="literal").raw_batch(...)`. For SuperBPE B Domain +7, use `load_domain().raw_batch(...)`. Add BOS explicitly when reproducing these scores. No scratch checkpoint, corpus excerpt file or registration change is part of the release.

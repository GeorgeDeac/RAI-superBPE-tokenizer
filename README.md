# RAI SuperBPE

**Romanian tokenizers for pretraining.** Train a byte-level BPE, learn merges across words, and compare the result against the released RAI tokenizer and multilingual references on identical documents.

[Quick start](#quick-start) · [All 56 results](#all-56-configurations) · [Training](docs/training.md) · [Offline explorer](reports/index.html) · [Evaluation](docs/evaluation.md) · [Model runs](reports/experiments.md) · [Licenses](THIRD_PARTY.md)

**SuperBPE takes the first 12 places by public token count.** On 3,126 complete Romanian documents, **quota A** used the fewest tokens at **2,235,267**, saving **15.73%** against RAI’s released 96k BPE. All twelve SuperBPE configurations use exactly 96,000 entries and round-trip every normalized document.

**The default for new experiments is quota B.** It spends just 6,644 more tokens than A across the corpus, keeps all 1,000 ASCII triples intact and saves 410,605 tokens versus the release. Keep the original tokenizer with existing checkpoints. Changing token IDs or boundaries changes what a model reads.

![Real token boundaries for a Romanian sentence across the released BPE, improved BPE and SuperBPE](reports/figures/segmentation.svg)

## Quick start

Python 3.11+ and `tokenizers==0.23.3` are enough to load models, encode text and run small training jobs. The package ships with **12 SuperBPE models and 13 BPEs**. All run offline after installation.

```sh
python -m pip install -e .
rai-superbpe list
rai-superbpe compare "Și-a luat o carte de la bibliotecă în 2026."
```

```python
from rai_superbpe import load, raw_batch

text = "Și-a luat o carte de la bibliotecă în 2026."
for name in ["ro70-baseline", "quota-both", "quota-both-B"]:
    tok = load(name)
    ids = raw_batch(tok, [text])[0]
    assert tok.decode(ids) == text
    print(name, len(ids))  # 15, 12, 9

tok = load()  # quota-both-B
prompt = tok.stream("Am plecat de")
previous = prompt.ids
delta = prompt.append(" la școală.")
delta.apply(previous)
assert previous == prompt.ids == tok.raw_batch(["Am plecat de la școală."])[0]
```

Use `raw_batch` or a stream for user text. They keep literal strings like `<|im_end|>` out of the control vocabulary. Use `tok.encode` for trusted templates and character offsets. See the [runtime guide](docs/runtime.md) for ChatML, reasoning, tools, KV updates, embedding initialization and alignment.

## The compression leaderboard

Each model sees 2,759 Wikipedia articles, 235 book documents and 132 legal documents. The benchmark preserves spacing and disables automatic BOS/EOS. Pooled totals count 1,601,151 whitespace-delimited words and 11,670,415 UTF-8 bytes. The table shows selected rows. The [full comparison](reports/comparison.md) includes every domain, paired intervals, vocabulary usage and CPU measurements.

![Pooled token counts on original Romanian text](reports/figures/public.svg)

<!-- short -->
| Tokenizer | Vocab | Public IDs ↓ | IDs/word ↓ | B/ID ↑ | W256 ↑ | G2 ↓ | P99 ↓ | Saved | Lossy docs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE A · quota** | 96,000 | 2,235,267 | 1.396 | 5.22 | 183.4 | 1.107 | 24 | +15.73% | 0 |
| **SuperBPE B · quota** | 96,000 | 2,241,911 | 1.400 | 5.21 | 182.8 | 1.121 | 24 | +15.48% | 0 |
| SuperBPE C · quota | 96,000 | 2,269,227 | 1.417 | 5.14 | 180.6 | 1.128 | 24 | +14.45% | 0 |
| Quota BPE · both | 96,000 | 2,531,339 | 1.581 | 4.61 | 161.9 | 1.263 | 28 | +4.57% | 0 |
| RO70 BPE · both | 96,000 | 2,538,805 | 1.586 | 4.60 | 161.5 | 1.254 | 28 | +4.29% | 0 |
| RAI 128k · RO70 | 128,000 | 2,595,127 | 1.621 | 4.50 | 157.9 | 1.253 | 28 | +2.16% | 0 |
| RAI 96k · released | 96,000 | 2,652,516 | 1.657 | 4.40 | 154.5 | 1.278 | 29 | +0.00% | 0 |
| RAI 64k · RO70 | 64,000 | 2,751,987 | 1.719 | 4.24 | 148.9 | 1.335 | 30 | -3.75% | 0 |
| Salamandra 2B | 256,000 | 3,032,028 | 1.894 | 3.85 | 135.2 | 1.607 | 35 | -14.31% | 0 |
| Neurograf 80k | 80,192 | 3,189,656 | 1.992 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| RAI Lab 300M | 32,768 | 3,359,883 | 2.098 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| Gemma 3 4B | 262,145 | 3,469,751 | 2.167 | 3.36 | 118.1 | 1.864 | 41 | -30.81% | 0 |
| EuroLLM 9B | 128,000 | 3,469,953 | 2.167 | 3.36 | 118.1 | 1.822 | 40 | -30.82% | 0 |
| Mistral Nemo · Tekken | 131,072 | 3,516,480 | 2.196 | 3.32 | 116.6 | 1.930 | 43 | -32.57% | 0 |
| Llama 3 8B | 128,256 | 3,817,562 | 2.384 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| Qwen 3 8B | 151,669 | 3,931,456 | 2.455 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |
<!-- /short -->

**Reading the columns** · IDs/word is fertility. B/ID is UTF-8 bytes per ID. W256 estimates words covered by 256 tokens. G2 is fertility on an independent set of 24 Romanian paragraphs. P99 measures dependency distance in tokens on Romanian RRT. Saved is the change against the released 96k tokenizer. Lossy docs counts full-document decoding failures. [Metric definitions](docs/evaluation.md)

### All 56 configurations

<details>
<summary>Expand the complete table, including historical fits, ablations and external references</summary>

<!-- all -->
| Tokenizer | Vocab | Public IDs ↓ | IDs/word ↓ | B/ID ↑ | W256 ↑ | G2 ↓ | P99 ↓ | Saved | Lossy docs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`quota-both-A`** | 96,000 | 2,235,267 | 1.396 | 5.22 | 183.4 | 1.107 | 24 | +15.73% | 0 |
| `ro70-both-A` | 96,000 | 2,239,366 | 1.399 | 5.21 | 183.0 | 1.102 | 23 | +15.58% | 0 |
| **`quota-both-B`** | 96,000 | 2,241,911 | 1.400 | 5.21 | 182.8 | 1.121 | 24 | +15.48% | 0 |
| `ro70-both-B` | 96,000 | 2,242,420 | 1.401 | 5.20 | 182.8 | 1.112 | 24 | +15.46% | 0 |
| `quota-both-C` | 96,000 | 2,269,227 | 1.417 | 5.14 | 180.6 | 1.128 | 24 | +14.45% | 0 |
| `ro70-both-C` | 96,000 | 2,271,295 | 1.419 | 5.14 | 180.5 | 1.118 | 24 | +14.37% | 0 |
| `quota-baseline-A` | 96,000 | 2,332,905 | 1.457 | 5.00 | 175.7 | 1.125 | 24 | +12.05% | 0 |
| `ro70-baseline-A` | 96,000 | 2,336,254 | 1.459 | 5.00 | 175.4 | 1.121 | 24 | +11.92% | 0 |
| `ro70-baseline-B` | 96,000 | 2,341,885 | 1.463 | 4.98 | 175.0 | 1.133 | 24 | +11.71% | 0 |
| `quota-baseline-B` | 96,000 | 2,342,521 | 1.463 | 4.98 | 175.0 | 1.136 | 24 | +11.69% | 0 |
| `quota-baseline-C` | 96,000 | 2,371,093 | 1.481 | 4.92 | 172.9 | 1.142 | 25 | +10.61% | 0 |
| `ro70-baseline-C` | 96,000 | 2,373,149 | 1.482 | 4.92 | 172.7 | 1.136 | 25 | +10.53% | 0 |
| `quota-both` | 96,000 | 2,531,339 | 1.581 | 4.61 | 161.9 | 1.263 | 28 | +4.57% | 0 |
| `ro70-both` | 96,000 | 2,538,805 | 1.586 | 4.60 | 161.5 | 1.254 | 28 | +4.29% | 0 |
| `quota-digits` | 96,000 | 2,547,233 | 1.591 | 4.58 | 160.9 | 1.268 | 28 | +3.97% | 0 |
| `ro70-digits` | 96,000 | 2,554,769 | 1.596 | 4.57 | 160.4 | 1.261 | 28 | +3.69% | 0 |
| `bpe-128k-ro70` | 128,000 | 2,595,127 | 1.621 | 4.50 | 157.9 | 1.253 | 28 | +2.16% | 0 |
| `bpe-128k-ro48` | 128,000 | 2,608,362 | 1.629 | 4.47 | 157.1 | 1.274 | 29 | +1.66% | 0 |
| `early-bpe-128k-ro70` | 128,000 | 2,620,677 | 1.637 | 4.45 | 156.4 | 1.257 | 28 | +1.20% | 0 |
| `quota-hyphen` | 96,000 | 2,629,904 | 1.643 | 4.44 | 155.9 | 1.277 | 29 | +0.85% | 0 |
| `ro70-hyphen` | 96,000 | 2,636,909 | 1.647 | 4.43 | 155.4 | 1.271 | 29 | +0.59% | 0 |
| `early-bpe-128k-ro48` | 128,000 | 2,644,439 | 1.652 | 4.41 | 155.0 | 1.278 | 29 | +0.30% | 0 |
| `quota-baseline` | 96,000 | 2,645,566 | 1.652 | 4.41 | 154.9 | 1.283 | 29 | +0.26% | 0 |
| `ro70-baseline` | 96,000 | 2,652,516 | 1.657 | 4.40 | 154.5 | 1.278 | 29 | +0.00% | 0 |
| `bpe-96k-ro48` | 96,000 | 2,670,829 | 1.668 | 4.37 | 153.5 | 1.308 | 29 | -0.69% | 0 |
| `early-bpe-96k-ro70` | 96,000 | 2,675,336 | 1.671 | 4.36 | 153.2 | 1.290 | 29 | -0.86% | 0 |
| `early-bpe-96k-ro48` | 96,000 | 2,705,268 | 1.690 | 4.31 | 151.5 | 1.312 | 30 | -1.99% | 0 |
| `bpe-64k-ro70` | 64,000 | 2,751,987 | 1.719 | 4.24 | 148.9 | 1.335 | 30 | -3.75% | 0 |
| `early-bpe-64k-ro70` | 64,000 | 2,770,865 | 1.731 | 4.21 | 147.9 | 1.338 | 30 | -4.46% | 0 |
| `bpe-64k-ro48` | 64,000 | 2,777,941 | 1.735 | 4.20 | 147.6 | 1.362 | 31 | -4.73% | 0 |
| `early-bpe-64k-ro48` | 64,000 | 2,808,976 | 1.754 | 4.15 | 145.9 | 1.372 | 31 | -5.90% | 0 |
| `salamandra-2b-256k` | 256,000 | 3,032,028 | 1.894 | 3.85 | 135.2 | 1.607 | 35 | -14.31% | 0 |
| `pilot-96k-both` | 96,000 | 3,080,807 | 1.924 | 3.79 | 133.0 | 1.342 | 28 | -16.15% | 0 |
| `pilot-96k-digits` | 96,000 | 3,096,415 | 1.934 | 3.77 | 132.4 | 1.347 | 29 | -16.74% | 0 |
| `lab-bpe-64k-aug5` | 64,512 | 3,173,031 | 1.982 | 3.68 | 129.2 | 1.411 | 30 | -19.62% | 0 |
| `pilot-96k-hyphen` | 96,000 | 3,179,953 | 1.986 | 3.67 | 128.9 | 1.357 | 29 | -19.88% | 0 |
| `neurograf-80k` | 80,192 | 3,189,656 | 1.992 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| `neurograf-80k-mapped` | 80,192 | 3,189,656 | 1.992 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| `pilot-96k-baseline` | 96,000 | 3,195,479 | 1.996 | 3.65 | 128.3 | 1.359 | 29 | -20.47% | 0 |
| `lab-unigram-32k-aug5` | 32,768 | 3,358,385 | 2.097 | 3.48 | 122.1 | 1.621 | 34 | -26.61% | 332 |
| `lab-rowiki-bpe32k` | 32,768 | 3,359,883 | 2.098 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| `rai-300m-bpe-32k` | 32,768 | 3,359,883 | 2.098 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| `lab-bpe-32k-noaug` | 32,768 | 3,360,855 | 2.099 | 3.47 | 122.0 | 1.544 | 32 | -26.70% | 0 |
| `lab-bpe-32k-aug5` | 32,768 | 3,363,326 | 2.101 | 3.47 | 121.9 | 1.546 | 32 | -26.80% | 0 |
| `pilot-32k-both` | 32,000 | 3,378,168 | 2.110 | 3.45 | 121.3 | 1.544 | 32 | -27.36% | 0 |
| `gemma-2-256k` | 256,000 | 3,378,865 | 2.110 | 3.45 | 121.3 | 1.834 | 40 | -27.38% | 0 |
| `pilot-32k-digits` | 32,000 | 3,390,441 | 2.118 | 3.44 | 120.9 | 1.546 | 32 | -27.82% | 0 |
| `gemma-3-4b-pt` | 262,145 | 3,469,751 | 2.167 | 3.36 | 118.1 | 1.864 | 41 | -30.81% | 0 |
| `eurollm-9b` | 128,000 | 3,469,953 | 2.167 | 3.36 | 118.1 | 1.822 | 40 | -30.82% | 0 |
| `pilot-32k-hyphen` | 32,000 | 3,470,240 | 2.167 | 3.36 | 118.1 | 1.555 | 33 | -30.83% | 0 |
| `pilot-32k-baseline` | 32,000 | 3,482,555 | 2.175 | 3.35 | 117.7 | 1.558 | 33 | -31.29% | 0 |
| `mistral-tekken-131k` | 131,072 | 3,516,480 | 2.196 | 3.32 | 116.6 | 1.930 | 43 | -32.57% | 0 |
| `llama-3-8b` | 128,256 | 3,817,562 | 2.384 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| `llama-3.1-128k` | 128,256 | 3,817,562 | 2.384 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| `qwen2.5-7b` | 151,665 | 3,931,456 | 2.455 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |
| `qwen3-152k` | 151,669 | 3,931,456 | 2.455 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |
<!-- /all -->

The 56 configurations include shared vocabularies and a second normalization policy for Neurograf. The lab Unigram fit has no complete byte fallback and fails on 332 public documents. Its length is not a lossless compression result. [Sources and aliases](THIRD_PARTY.md)

</details>

To filter, sort or compare two models, open [reports/index.html](reports/index.html) locally after cloning. The page embeds the measurements and works without a server. [Machine-readable metrics](reports/metrics.json) · [Per-document counts and ID hashes](reports/public.json)

The [Romanian spelling table](reports/comparison.md#rai108-and-romanian-spelling) also compares all 56 configurations on 108 questions with and without diacritics. Quota B uses 3,340 and 3,398 tokens respectively, compared with 4,127 and 4,146 for the released BPE.

## Choosing a 96k tokenizer

| Quota family | First stage | Added rules | Public tokens | Saved vs release | Triples / 1,000 | Public docs longer than parent |
|---|---:|---:|---:|---:|---:|---:|
| `quota-both` | 96k | 0 | 2,531,339 | 4.57% | 1,000 | — |
| `quota-both-A` | 64k | 32k | **2,235,267** | **15.73%** | 798 | 174 |
| **`quota-both-B`** | 80k | 16k | **2,241,911** | **15.48%** | **1,000** | 96 |
| `quota-both-C` | 88k | 8k | 2,269,227 | 14.45% | 1,000 | 50 |

- **A for compression.** A wins on the full public set. On the smaller [G2](reports/linguistic/g2.md) and [Romanian RRT](reports/linguistic/syntax.md) sets, `ro70-both-A` leads with 776 and 209,878 tokens respectively.
- **B for the next controlled run.** Against the release, B shortens 3,045 documents, ties on 38 and lengthens 43. Its 15.48% saving has a paired 95% interval of 14.38–16.56%. Against the improved quota parent the saving is 11.43% [10.53%, 12.35%]. After [collapsing repeated horizontal spaces](reports/figures/layout.svg) across all domains it still saves 11.60% against that parent.
- **C for fewer prefix changes.** C keeps a larger first stage. On the [public append probe](reports/linguistic/diagnostics.md), 11.4% of word-boundary continuations changed a prior ID, compared with 14.4% for B and 16.0% for A. All three support exact rollback.

### What changes in training

1. **Start from RAI byte BPE.** Reserve 128 controls, cover all 256 bytes and normalize Romanian cedillas after NFC. Choose standard splitting, left-to-right digit groups of up to three, letter runs joined by hyphens, or both. The normalizer preserves case and never guesses missing accents.
2. **Choose a mixture.** RO70 reproduces the original sample of 506,014 documents. Quota uses 515,238 documents with character targets of 65% Romanian web, 20% English, 10% code and 5% maths. The two samples also differ in overlap filtering. [Source counts](reports/context/mixtures.json) · [Quota manifest](reports/context/quota.json)
3. **Learn stage two.** Keep an exact BPE merge prefix, then count adjacent IDs across word boundaries. Require support from at least 100 documents for the full fits. Reject controls, numbers, partial UTF-8, sentence boundaries and duplicate spellings. Equal-frequency pairs break ties by ID. The cache writes EOS 1 exactly once per document as unsigned 32-bit integers.
4. **Account for the gain.** Quota B’s 80k prefix costs 43,819 extra tokens versus its 96k parent. The 16k rules remove 333,247 positions. Of these, 70.1% come from pieces with letters across whitespace, including ` de la` and ` a fost`. The net saving is **289,428 tokens**. [Merge diagnostics](reports/linguistic/diagnostics.md)

## Train your own

The example uses a small original corpus, keeps 424 of the first fit’s 448 entries and learns 24 new rules. Choose fresh output directories for each run.

```sh
python -m rai_superbpe.train bpe -i data/toy.txt -o out/bpe --vocab-size 448 --variant both
python -m rai_superbpe.train superbpe -i data/toy.txt -o out/super --parent out/bpe/tokenizer.json --cutoff 424 --vocab-size 448 --min-documents 2 --align-to out/bpe/tokenizer.json
rai-superbpe --path out/super compare "Am plecat de la școală."
```

Text, JSONL and gzip inputs work with the Python learner. The [training guide](docs/training.md) covers corpus mixing, overlap exclusions, caching, the existing large-corpus executable, alignment and exact model replay. The full source corpora stay with their respective providers.

## Runtime and model evidence

| Question | Measured result for quota B | Evidence |
|---|---|---|
| How fast is it on the same public batch? | Encode **5.10 MB/s** vs released BPE **5.73**. Decode **38.62 MB/s** vs **16.97**. | [All 56 CPU runs](reports/comparison.md#cpu-throughput) |
| What did the runtime changes buy? | Earlier SuperBPE **3.52 MB/s** → portable **4.10** → compiled **4.95** → pre-normalized **5.67** on a separate eight-set workload. | [Runtime plot](reports/figures/runtime.svg) |
| Can prompts be extended exactly? | **99.620%** of previous IDs reused on 14,633 continuations. A separate batch of 512 prompts took **34.0 ms** to extend vs **238.8 ms** to re-encode. | [Append trials](reports/experiment/streaming.json) |
| How much text fits? | About **183 words** per 256 tokens vs **155** for the release. Syntactic P99 fell from **29** to **24** tokens. | [UD plot](reports/figures/ud.svg) |
| Does it pass the curated gate? | All 12 SuperBPE models pass. B saves **41.27%** vs Llama 3, **35.39%** vs Gemma 3 and **35.39%** vs EuroLLM. | [Gate and intervals](reports/linguistic/gate.md) |
| Does it improve language-model loss? | Quota B averaged **2.8012 BPB** vs **2.7605** for its parent. The lowest mean was **2.7518** for `quota-baseline-C`. | [All 44 runs](reports/experiments.md#language-model-screen) |

**The evidence supports shorter sequences.** CPU encoding speed varies, and the 27.7M-parameter model screen used only two seeds and 1.57 MB of training text. All runs scored zero exact copying and addition answers. A fresh, matched-byte pretraining comparison on unseen text is still needed before choosing a production tokenizer. [Loss plot](reports/figures/quality.svg) · [Earlier RAI, RAI Lab and H-Net studies](reports/context/README.md)

## Stack and reproduction

| Component | Available here |
|---|---|
| Core | Python, Hugging Face Tokenizers, literal batches, trusted offsets, direct byte decoding, checked SHA-256 manifests |
| Optional CPU acceleration | NumPy normalization and a Cython/C++ ranked-pair merger with portable fallback |
| Training | Simple BPE, prefix expansion, deterministic Python learner, optional large-corpus trainer, ID alignment and composed embeddings |
| Streaming | Batched appends, stable control boundaries, ChatML, tool calls, explicit KV cropping and suffix updates |
| Evaluation | Paired resampling, domain and whitespace sensitivity, G2, spelling, clitics, syntax, prompt stability and content-only controls |
| Model experiments | PyTorch, Safetensors, optional Transformers cache tests, CPU smoke runs and BF16 CUDA benchmarks |
| Reporting | JSON evidence, generated Markdown, SVG figures and an offline HTML explorer |

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.public --models ro70-baseline quota-both-B --check
python -m benchmarks.linguistic --models ro70-baseline quota-both-B --check
python -m benchmarks.report --check
```

Remove `--models` and its names for the **44 offline configurations**. The other 12 measurements use 11 independently licensed external artifacts. Their hashes, per-document scores and intervals are included. [Replaying all 56](docs/evaluation.md) · [CPU, GPU and model commands](docs/benchmarks.md) · [Optional native build](docs/runtime.md)

The [package](src/rai_superbpe/) contains the runtime, training code and models. The [benchmarks](benchmarks/), [data](data/), [reports](reports/) and [tests](tests/) directories travel with this repository. No other checkout, proprietary service or hosted dashboard is required for the local suite.

## Credits and licensing

Built on the Romanian tokenizer work of [RAI](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab). The two-stage approach follows [SuperBPE](https://arxiv.org/abs/2503.13423). This repository implements its own Romanian split rules, merge constraints and streaming behavior.

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. Public evaluation documents, the UD treebank and Wikipedia-derived controls have separate terms. Keep the [NOTICE](NOTICE), [attributions](THIRD_PARTY.md) and data licenses when sharing.

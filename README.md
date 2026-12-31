# RAI SuperBPE

**Romanian tokenizers for pretraining.** Train a byte-level BPE, learn merges across words, and compare the result against the released RAI tokenizer and multilingual references on identical documents.

[Quick start](#quick-start) · [Figures](#figure-guide) · [Tokenizer names](#how-to-read-a-tokenizer-name) · [RO and EN · 65 configurations](#romanian-and-english-on-the-same-content) · [Romanian documents · 56 configurations](#all-56-configurations) · [Choosing a tokenizer](#choosing-a-96k-tokenizer) · [Loss chart](#how-to-read-the-loss-chart)

[Training data](docs/training-data.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Offline explorer](reports/index.html) · [Licenses](THIRD_PARTY.md) · [References](#references-and-further-reading)

**SuperBPE takes the first 12 places by public token count.** All twelve use 96,000 vocabulary entries and decode every normalized document exactly. On [2,009 Romanian–English translation pairs](#romanian-and-english-on-the-same-content), the default saves 18.72% of Romanian tokens and 15.72% of English tokens against RAI BPE 128k.

| Question | Tokenizer | Result |
|---|---|---|
| Which uses the fewest tokens on 3,126 Romanian documents? | **SuperBPE A · 65% Romanian · digits + hyphens** | 2,235,267 tokens, 15.73% fewer than the released BPE |
| Which does `load()` use for new experiments? | **SuperBPE B · 65% Romanian · digits + hyphens** | 15.48% fewer tokens and all 1,000 three-digit strings intact |
| Which gave the lowest mean loss in the small model experiment? | **SuperBPE C · 65% Romanian · standard** | 2.7518 bits per byte over two seeds with random embeddings |

The default spends 6,644 more tokens than the compression leader across the full corpus and saves 410,605 against **BPE 96k (released) · 70% Romanian · standard**. Keep the original tokenizer with existing checkpoints. Changing token IDs or boundaries changes what a model reads.

[![The same Romanian sentence takes 15 tokens with released BPE, 12 with the matching BPE parent and 9 with SuperBPE B.](reports/figures/segmentation.svg)](reports/figures/segmentation.svg)

The parent already keeps `Și-a` intact. SuperBPE B saves three more positions by encoding `·o·carte`, `·de·la` and `·în·` as one token each. The dots mark spaces.

## Figure guide

Open any figure at full size or follow the details to its data and method.

| Question | Figures | Details |
|---|---|---|
| What did the tokenizer learn, and from which texts? | [Token boundaries](reports/figures/segmentation.svg) · [Training mix](reports/figures/training-mix.svg) | [Dataset counts](docs/training-data.md#the-three-training-samples) |
| How much does Romanian cost relative to English? | [Paired translations](reports/figures/parallel.svg) · [Savings on two corpora](reports/figures/paired-savings.svg) | [65 configurations](reports/parallel/README.md) |
| What changes at equal vocabulary size, price or window length? | [Vocabulary sweep](reports/figures/vocabulary.svg) · [Cost and capacity](reports/figures/capacity.svg) | [Offline calculator](reports/parallel/index.html) |
| Do the savings survive changes in formatting? | [Original spacing](reports/figures/public.svg) · [Collapsed spacing](reports/figures/layout.svg) | [All 56 comparisons](reports/comparison.md#layout-sensitivity-and-coverage) |
| How does Romanian prose fit into a token window? | [G2 fertility](reports/figures/g2.svg) · [Dependency distances](reports/figures/ud.svg) | [Romanian probes](docs/linguistic.md#what-the-measurements-mean) |
| How fast is encoding, and how well does a model predict the text? | [CPU throughput](reports/figures/runtime.svg) · [Loss across seeds](reports/figures/quality.svg) | [Runtime and model runs](reports/experiments.md) |

## Quick start

Python 3.11+ and `tokenizers==0.23.3` are enough to load models, encode text and run small training jobs. The package ships with **12 SuperBPE models and 13 BPEs**. All run offline after installation.

```sh
python -m pip install -e .
rai-superbpe list
rai-superbpe compare "Și-a luat o carte de la bibliotecă în 2026."
```

```python
from rai_superbpe import display_name, load, raw_batch

text = "Și-a luat o carte de la bibliotecă în 2026."
for name in ["ro70-baseline", "quota-both", "quota-both-B"]:
    tok = load(name)
    ids = raw_batch(tok, [text])[0]
    assert tok.decode(ids) == text
    print(display_name(name), len(ids))  # 15, 12, 9

tok = load()  # SuperBPE B · 65% Romanian · digits + hyphens
prompt = tok.stream("Am plecat de")
previous = prompt.ids
delta = prompt.append(" la școală.")
delta.apply(previous)
assert previous == prompt.ids == tok.raw_batch(["Am plecat de la școală."])[0]
```

Use `raw_batch` or a stream for user text. They keep literal strings like `<|im_end|>` out of the control vocabulary. Use `tok.encode` for trusted templates and character offsets. See the [runtime guide](docs/runtime.md) for ChatML, reasoning, tools, KV updates, embedding initialization and alignment.

## How to read a tokenizer name

Read **SuperBPE B · 65% Romanian · digits + hyphens** from left to right. **SuperBPE B** specifies the algorithm and how it spends its vocabulary. **65% Romanian** describes the text used to learn the tokenizer. **Digits + hyphens** describes how the first stage divides text before learning merges. The same three fields appear in the plots, tables, command line and [offline explorer](reports/index.html).

### What the algorithm and letter mean

**BPE** stands for byte pair encoding. The tokenizer normalizes text, splits it into pieces, represents each piece as bytes and repeatedly merges frequent adjacent pairs within a piece. The released RAI tokenizer is **BPE 96k (released) · 70% Romanian · standard**. It is the reference for the “Saved” column.

**SuperBPE** adds a second learning stage. We keep the beginning of a trained BPE vocabulary and expand each discarded ID back into its constituent pieces. The second stage learns new adjacent pairs within each document, now allowing merges across spaces. Frequent Romanian expressions such as ` de la` and ` a fost` can become single tokens. Some entries capture parts of words or repeated whitespace. Counting every new entry as a whole phrase would overstate the effect.

| Tokenizer | First-stage entries retained | Second-stage entries learned | Final vocabulary |
|---|---:|---:|---:|
| BPE 96k | 96,000 | 0 | 96,000 |
| SuperBPE A | 64,000 | 32,000 | 96,000 |
| SuperBPE B | 80,000 | 16,000 | 96,000 |
| SuperBPE C | 88,000 | 8,000 | 96,000 |

The letters describe allocations. SuperBPE A has the most room for new merges. SuperBPE C retains the most first-stage spellings. All four include 128 reserved controls and a complete alphabet of 256 byte symbols within the first-stage count. The letter tells you nothing about a run's seed or its ranking.

### How the tokenizer training mixes differ

**The default SuperBPE B and its BPE parent learned from the same 515,238 documents.** The 65% Romanian recipe counts Unicode characters in the text supplied to the tokenizer trainer. Older figures used `Quota BPE` for ordinary BPE on this mix. The stable ID `quota` refers to source budgets. One Romanian page can contain words in other languages. Vocabulary allocation, language-model training and evaluation each have separate counts.

[![The default tokenizer used 35.62% FineWeb-2, 29.38% HPLT, 20% FineWeb-Edu, 10% CodeParrot-clean and 5% FineMath by character count. Bars compare the three training mixes.](reports/figures/training-mix.svg)](reports/figures/training-mix.svg)

The two Romanian sources supplied **1,298,713,852 of 1,998,021,121 characters**. They made up 76.08% of documents. The recipe assigned a single budget to Romanian web text, so the FineWeb-2 and HPLT shares above are measured outcomes. The same sample trained four BPE 96k and six SuperBPE variants.

| Displayed mix | Recipe ID | How the sample was built |
|---|---|---|
| **65% Romanian** | `quota` | Target 65% Romanian web, 20% educational English, 10% code and 5% maths. Screen for overlap, deduplicate and interleave sources to meet the targets. 515,238 documents. |
| **70% Romanian** | `ro70` | Target 70% Romanian web and 30% other text. Python came first (16.36%), then English (13.64%). The stream filled before maths. 506,014 documents. |
| **47.5% Romanian** | `ro48` | Historical BPE comparison. The remaining 52.5% included Python (16.36%), English (32.88%) and maths (3.26%). 469,255 documents. |

Changing the mix also changes document selection and filtering. To isolate the effect of SuperBPE, compare it with its **parent** BPE trained on the same sample with the same split rules. To measure the total change from today's release, compare with the released BPE.

[Counts by dataset, source versions and exclusions](docs/training-data.md) · [Machine-readable counts](reports/context/training-sources.json) · [Rebuild the samples](docs/training.md#rebuild-the-original-document-mixtures)

### What the split rules allow

These are boundaries **before** the first BPE merges. A piece can still become several token IDs. NFC normalization and conversion of Romanian cedillas (`ş ţ` → `ș ț`) apply to all these fits. They preserve case and leave missing diacritics alone.

| Split rules | ID fragment | `2026` before BPE | `mi-a` before BPE |
|---|---|---|---|
| standard | `baseline` | `2` + `0` + `2` + `6` | `mi` + `-a` |
| digits | `digits` | `202` + `6` | `mi` + `-a` |
| hyphens | `hyphen` | `2` + `0` + `2` + `6` | `mi-a` |
| digits + hyphens | `both` | `202` + `6` | `mi-a` |

Digit grouping takes up to three Unicode numeric characters from left to right. Hyphen joining allows letter runs linked by an ASCII hyphen. The BPE study tries all four rules. The SuperBPE study uses **standard** and **digits + hyphens** for each mix and each letter, giving 2 × 2 × 3 = 12 tokenizers.

### Matching old files to the new names

The CLI and Python APIs accept stable IDs. Use `rai-superbpe list` to see package names alongside them, `rai-superbpe list --ids-only` for scripts or `display_name(id)` in a notebook. The [complete index](docs/model-index.md) maps the 56 document comparisons, nine extra bilingual references and archived training runs.

| Saved ID or run key | Name in figures and tables | Interpretation |
|---|---|---|
| `ro70-baseline` | BPE 96k (released) · 70% Romanian · standard | Released reference |
| `quota-both` | BPE 96k · 65% Romanian · digits + hyphens | Parent of the default SuperBPE |
| `quota-both-B` | SuperBPE B · 65% Romanian · digits + hyphens | Default for new experiments |
| `quota-baseline-C` | SuperBPE C · 65% Romanian · standard | `baseline` identifies the split rule even on a SuperBPE run |
| `quota-both-B-composed` | SuperBPE B · 65% Romanian · digits + hyphens | Same tokenizer, composed model embeddings |

Archived model runs sometimes append `-BPE` to a parent ID. For example, `quota-both-BPE` used `quota-both`. The suffix `-composed` identifies a language-model initialization. Use the underlying tokenizer ID with `load()`. [How to read the loss chart](#how-to-read-the-loss-chart) explains why one tokenizer can have two rows.

In older reports, `Original B` with digits and hyphens corresponds to **SuperBPE B · 70% Romanian · digits + hyphens**. Its counterpart on the 65% mix is **SuperBPE B · 65% Romanian · digits + hyphens**. Both keep 80,000 first-stage entries. Check the mix and split rules before comparing two rows with the same letter.

The [original experiment records](reports/experiment/) keep their original keys and field values for reproducibility. In the archived `summary.json`, `group` identifies the training mix, `rule` the first-stage split, and `label` the BPE parent or SuperBPE allocation. In the [joined metrics](reports/metrics.json), `label` gives the complete display name.

### What the other names in the ranking mean

The Romanian document ranking covers **25 packaged tokenizers**, **19 historical controls** and **12 external configurations**. The first 44 work offline from this checkout. Only the 25 packaged tokenizers ship in the Python wheel.

| Label | What to compare |
|---|---|
| BPE 64k, 96k or 128k | The number is the vocabulary size. Match the training mix and split rules to compare sizes. The released 96k tokenizer is also the standard 70% Romanian parent. |
| Early BPE | Earlier RAI fits used about 137 million characters. Keep them separate from the later fits on about two billion characters, even at the same vocabulary size. |
| Pilot BPE | The eight Wikipedia pilots tested four split rules at 32k and 96k. The samples differ between sizes. Compare rules within a size. |
| Lab BPE and Lab Unigram | Romanian Wikipedia experiments. “5% stripped copies” means extra training examples with diacritics removed. “Full Wikipedia refit” identifies a separate reproduction of the tokenizer used by RAI Lab 300M. |
| Neurograf 80k | “Original” and “Romanian normalization” use the same tokenizer file. The second applies NFC and cedilla mapping. They tie on the already normalized public corpus. |
| External model names | A suffix such as 8B in Llama 3 8B describes the source model size. Read the **Vocab** column for the tokenizer size. These rows compare tokenizers without running the source language models. |

[Historical controls](data/controls/README.md) · [Sources and aliases](THIRD_PARTY.md) · [Earlier language-model results](reports/context/README.md)

## Romanian and English on the same content

**SuperBPE B uses about 19% fewer Romanian tokens and 15% fewer English tokens than its own BPE parent on both datasets.** Both tokenizers have 96,000 entries, use the same 65% Romanian training mix and split digits and hyphens the same way. This comparison isolates how they spend the vocabulary.

<!-- parallel -->
| Corpus | Pairs | B · RO | B · EN | RO vs EN | Saved vs parent · RO | Saved vs parent · EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLORES-200 | 2,009 | 47,984 | 46,006 | +4.30% | 18.69% [18.31, 19.09] | 14.92% [14.51, 15.32] |
| WMT16 news | 1,999 | 43,938 | 44,980 | -2.32% | 18.72% [18.25, 19.19] | 15.11% [14.42, 15.82] |
<!-- /parallel -->

**B · RO** and **B · EN** count all content tokens on each side. **RO vs EN** compares the translations within B. **Saved vs parent** compares B with its parent on identical text in one language. Brackets give 95% intervals from 10,000 paired resamples of whole articles. FLORES-200 covers 562 articles and WMT16 covers 93 news articles. We count each translation pair once per corpus.

[![Romanian and English tokens per sentence across 18 selected configurations, plus a separate test of repeated spaces in Romanian documents.](reports/figures/parallel.svg)](reports/figures/parallel.svg)

- **What happened to the 8.2% gap?** On FLORES, RAI BPE 128k uses 29.39 Romanian and 27.17 English tokens per sentence, a **+8.15%** gap. SuperBPE B uses **23.88** and **22.90**, a **+4.30%** gap. Compared with that 128k tokenizer, B saves **18.72% in Romanian** and **15.72% in English**. Against the released RAI BPE 96k, B saves **20.32% in Romanian**.
- **Does a smaller gap always win?** A tokenizer could narrow the gap by spending more tokens on English. On FLORES, SuperBPE A with 70% Romanian and digits + hyphens uses the fewest Romanian tokens (**47,055**). Its 65% counterpart uses the fewest English tokens (**45,610**). The default B balances compression with [other requirements](#choosing-a-96k-tokenizer).
- **Does the result depend on the text?** FLORES Romanian contains 12.62% more characters than English. B uses 7.39% fewer tokens per character in Romanian, so the sentence gap is still positive. On WMT16 the gap changes sign, while the savings against the parent stay similar. Keeping FLORES edge whitespace changes B’s gap from +4.30% to +4.50%.
- **What does the spacing panel measure?** We collapsed runs of horizontal whitespace on the separate 3,126-document Romanian corpus. Legal texts account for 98.88% of removed characters. B’s token count falls by 1.77%, RAI BPE 128k by 1.83% and Neurograf by 18.70%. The panel uses a logarithmic scale.

The bilingual study includes the existing 56 configurations and nine additional references. The 12 reference gaps from the community comparison agree to one decimal place with these reruns. The [file list](THIRD_PARTY.md#parallel-corpora-and-additional-references) records our choices where the chart used family names. Equal rounded gaps cannot establish identical revisions.

<details>
<summary><strong>How much does B save against each reference on both datasets?</strong></summary>

[![Romanian and English token savings for SuperBPE B against fourteen references on FLORES-200 and WMT16.](reports/figures/paired-savings.svg)](reports/figures/paired-savings.svg)

Against the ten multilingual references from Amazon Ergo through Kimi in the figure, B uses **39.69–52.19% fewer Romanian tokens** and **12.22–19.46% fewer English tokens** on FLORES. The WMT16 ranges are **39.54–51.33%** and **12.97–20.68%**. Each percentage compares two tokenizers on the same language.

</details>

<details>
<summary><strong>What if every tokenizer has the same number of content entries?</strong></summary>

[![WMT16 vocabulary pruning compares English and Romanian lengths and shows when SuperBPE A, B and C first diverge from their parent.](reports/figures/vocabulary.svg)](reports/figures/vocabulary.svg)

We measured **379 configurations across 12 curves** without retraining. At 80,174 content entries, the 65% Romanian A, B and C variants retain 16,302, 302 and zero second-stage entries respectively. They save **18.06%, 6.70% and 0%** on Romanian news relative to the same-sized BPE parent. C still shares every retained entry with its parent. At the full 95,872 content entries plus 128 reserved controls, B saves **18.72%**. [All measured sizes and intervals](reports/parallel/vocabulary.md)

</details>

<details>
<summary><strong>How do token counts translate into input cost and window capacity?</strong></summary>

[![Projected cost per million Romanian sentences and sentences per 8,192 input tokens at a common price of one dollar per million tokens.](reports/figures/capacity.svg)](reports/figures/capacity.svg)

At **USD 1 per million input tokens**, one million FLORES-like Romanian sentences would cost **USD 23.88** with B and **USD 29.39** with RAI BPE 128k. At 8,192 available input tokens the corresponding averages are **343.0 and 278.8 sentences**, or **23.03% more text** with B. Savings divide by the reference count. Capacity increases divide by B’s smaller count.

The [offline calculator](reports/parallel/index.html) lets you compare any two configurations, change the price and reserve space for a prompt or response. Download or clone the repository and open the HTML file locally. These projections assume the same price and input budget. Cost per correct answer and effective context length require trained models and matched tasks. The [loss experiment](#how-to-read-the-loss-chart) illustrates why the distinction matters.

</details>

[Shareable PNG · 2080 × 2210](reports/parallel/romanian-english.png) · [All 65 results and intervals](reports/parallel/README.md) · [Calculator](reports/parallel/index.html) · [Reproduction and assumptions](docs/parallel.md) · [Raw counts](reports/parallel/counts.json.gz) · [Statistics](reports/parallel/summary.json)

## The compression leaderboard

Each model sees 2,759 Wikipedia articles, 235 book documents and 132 legal documents. The benchmark preserves spacing and disables automatic BOS/EOS. Pooled totals count 1,601,151 whitespace-delimited words and 11,670,415 UTF-8 bytes. The table shows selected rows. The [full comparison](reports/comparison.md) includes every domain, paired intervals, vocabulary usage and CPU measurements.

[![On the original Romanian text, SuperBPE A uses 2,235,267 tokens and SuperBPE B uses 2,241,911.](reports/figures/public.svg)](reports/figures/public.svg)

<details>
<summary><strong>Spacing check</strong> · Does the gain come from long runs of spaces?</summary>

[![Token counts on the same documents after collapsing repeated horizontal whitespace. SuperBPE B uses 2,202,194 tokens.](reports/figures/layout.svg)](reports/figures/layout.svg)

Replace each run of two or more spaces, tabs or nonbreaking spaces with one space. Keep newlines and document boundaries. The default still saves **15.46%** against the released BPE (2,202,194 vs 2,604,996 tokens), close to **15.48%** with the original spacing. [Counts for every tokenizer](reports/comparison.md#layout-sensitivity-and-coverage)

</details>

<!-- short -->
| Tokenizer | Vocab | Public IDs ↓ | IDs/word ↓ | B/ID ↑ | W256 ↑ | G2 ↓ | P99 ↓ | Saved | Lossy docs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE A · 65% Romanian · digits + hyphens** | 96,000 | 2,235,267 | 1.396 | 5.22 | 183.4 | 1.107 | 24 | +15.73% | 0 |
| **SuperBPE B · 65% Romanian · digits + hyphens** | 96,000 | 2,241,911 | 1.400 | 5.21 | 182.8 | 1.121 | 24 | +15.48% | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 96,000 | 2,269,227 | 1.417 | 5.14 | 180.6 | 1.128 | 24 | +14.45% | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 96,000 | 2,531,339 | 1.581 | 4.61 | 161.9 | 1.263 | 28 | +4.57% | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 96,000 | 2,538,805 | 1.586 | 4.60 | 161.5 | 1.254 | 28 | +4.29% | 0 |
| BPE 128k · 70% Romanian · standard | 128,000 | 2,595,127 | 1.621 | 4.50 | 157.9 | 1.253 | 28 | +2.16% | 0 |
| BPE 96k (released) · 70% Romanian · standard | 96,000 | 2,652,516 | 1.657 | 4.40 | 154.5 | 1.278 | 29 | +0.00% | 0 |
| BPE 64k · 70% Romanian · standard | 64,000 | 2,751,987 | 1.719 | 4.24 | 148.9 | 1.335 | 30 | -3.75% | 0 |
| Salamandra 2B | 256,000 | 3,032,028 | 1.894 | 3.85 | 135.2 | 1.607 | 35 | -14.31% | 0 |
| Neurograf 80k · original | 80,192 | 3,189,656 | 1.992 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| RAI Lab 300M · released BPE 32,768 | 32,768 | 3,359,883 | 2.098 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| Gemma 3 4B | 262,145 | 3,469,751 | 2.167 | 3.36 | 118.1 | 1.864 | 41 | -30.81% | 0 |
| EuroLLM 9B | 128,000 | 3,469,953 | 2.167 | 3.36 | 118.1 | 1.822 | 40 | -30.82% | 0 |
| Mistral Nemo · Tekken | 131,072 | 3,516,480 | 2.196 | 3.32 | 116.6 | 1.930 | 43 | -32.57% | 0 |
| Llama 3 8B | 128,256 | 3,817,562 | 2.384 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| Qwen 3 8B | 151,669 | 3,931,456 | 2.455 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |
<!-- /short -->

### Reading the columns

| Column | Meaning | Example for SuperBPE B · 65% Romanian · digits + hyphens |
|---|---|---|
| **Vocab** and **Public IDs** | Vocab counts available entries. Public IDs counts every token emitted across the documents, including repetitions. | 96,000 entries produced 2,241,911 IDs. |
| **IDs/word** ↓ | Fertility divides the pooled token count by the pooled whitespace word count. | 2,241,911 / 1,601,151 ≈ 1.400 tokens per word. |
| **B/ID** ↑ | UTF-8 bytes of normalized input per emitted ID. | 11,670,415 / 2,241,911 ≈ 5.21 bytes per token. |
| **W256** ↑ | Estimated words in 256 tokens, calculated as 256 divided by unrounded fertility. Real windows vary by text. | About 183 words versus 155 for the released BPE. |
| **G2** ↓ | Tokens per word on 24 paragraphs across news, administration, forums and literature. | 789 IDs for 704 words, or 1.121 IDs per word. |
| **P99** ↓ | The 99th percentile of syntactic dependency distances in the Romanian Reference Trees corpus. Distance spans the first token of the earlier word to the last token of the later one. | 24 tokens. This describes local coverage without testing attention quality. |
| **Saved** | `100 × (1 − candidate IDs / released IDs)`. Negative values mean the sequence grew. | 15.48% fewer IDs than the release's 2,652,516. |
| **Lossy docs** | Count of documents whose decoded text differs from the normalized input. Check this before interpreting a low token count. | 0 failures across all 3,126 documents. |

The arrows show which direction means shorter text or greater coverage. The ratios depend on document lengths and whitespace. The [evaluation guide](docs/evaluation.md#evidence-and-definitions) gives the exact sampling and integrity checks.

### Romanian language probes

<details>
<summary><strong>G2 fertility</strong> · How many tokens do 704 Romanian words need?</summary>

[![Tokens per word across news, administration, forums and literature. The default uses 1.121 tokens per word and the release uses 1.278.](reports/figures/g2.svg)](reports/figures/g2.svg)

The default uses **789 tokens** and the released BPE uses **900** on the same 24 paragraphs. Each of the four domains contributes six paragraphs. The [domain table](reports/linguistic/g2.md#domains) shows how the result changes with the writing style.

</details>

<details>
<summary><strong>Romanian Reference Trees</strong> · How far apart are grammatically linked words?</summary>

[![The 99th percentile of dependency distances falls from 29 tokens with released BPE to 24 with SuperBPE B.](reports/figures/ud.svg)](reports/figures/ud.svg)

Across **208,940 dependencies**, the 99th percentile falls from **29 to 24 tokens**. A window of width 25 covers a distance of 24 because it includes the current token. The [window coverage table](reports/linguistic/syntax.md#window-misses) counts missed dependencies at several widths. Choosing an attention window still requires a model experiment.

</details>

### All 56 configurations

<details>
<summary>Expand the complete table, including historical fits, ablations and external references</summary>

<!-- all -->
| Tokenizer | Vocab | Public IDs ↓ | IDs/word ↓ | B/ID ↑ | W256 ↑ | G2 ↓ | P99 ↓ | Saved | Lossy docs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SuperBPE A · 65% Romanian · digits + hyphens** | 96,000 | 2,235,267 | 1.396 | 5.22 | 183.4 | 1.107 | 24 | +15.73% | 0 |
| SuperBPE A · 70% Romanian · digits + hyphens | 96,000 | 2,239,366 | 1.399 | 5.21 | 183.0 | 1.102 | 23 | +15.58% | 0 |
| **SuperBPE B · 65% Romanian · digits + hyphens** | 96,000 | 2,241,911 | 1.400 | 5.21 | 182.8 | 1.121 | 24 | +15.48% | 0 |
| SuperBPE B · 70% Romanian · digits + hyphens | 96,000 | 2,242,420 | 1.401 | 5.20 | 182.8 | 1.112 | 24 | +15.46% | 0 |
| SuperBPE C · 65% Romanian · digits + hyphens | 96,000 | 2,269,227 | 1.417 | 5.14 | 180.6 | 1.128 | 24 | +14.45% | 0 |
| SuperBPE C · 70% Romanian · digits + hyphens | 96,000 | 2,271,295 | 1.419 | 5.14 | 180.5 | 1.118 | 24 | +14.37% | 0 |
| SuperBPE A · 65% Romanian · standard | 96,000 | 2,332,905 | 1.457 | 5.00 | 175.7 | 1.125 | 24 | +12.05% | 0 |
| SuperBPE A · 70% Romanian · standard | 96,000 | 2,336,254 | 1.459 | 5.00 | 175.4 | 1.121 | 24 | +11.92% | 0 |
| SuperBPE B · 70% Romanian · standard | 96,000 | 2,341,885 | 1.463 | 4.98 | 175.0 | 1.133 | 24 | +11.71% | 0 |
| SuperBPE B · 65% Romanian · standard | 96,000 | 2,342,521 | 1.463 | 4.98 | 175.0 | 1.136 | 24 | +11.69% | 0 |
| SuperBPE C · 65% Romanian · standard | 96,000 | 2,371,093 | 1.481 | 4.92 | 172.9 | 1.142 | 25 | +10.61% | 0 |
| SuperBPE C · 70% Romanian · standard | 96,000 | 2,373,149 | 1.482 | 4.92 | 172.7 | 1.136 | 25 | +10.53% | 0 |
| BPE 96k · 65% Romanian · digits + hyphens | 96,000 | 2,531,339 | 1.581 | 4.61 | 161.9 | 1.263 | 28 | +4.57% | 0 |
| BPE 96k · 70% Romanian · digits + hyphens | 96,000 | 2,538,805 | 1.586 | 4.60 | 161.5 | 1.254 | 28 | +4.29% | 0 |
| BPE 96k · 65% Romanian · digits | 96,000 | 2,547,233 | 1.591 | 4.58 | 160.9 | 1.268 | 28 | +3.97% | 0 |
| BPE 96k · 70% Romanian · digits | 96,000 | 2,554,769 | 1.596 | 4.57 | 160.4 | 1.261 | 28 | +3.69% | 0 |
| BPE 128k · 70% Romanian · standard | 128,000 | 2,595,127 | 1.621 | 4.50 | 157.9 | 1.253 | 28 | +2.16% | 0 |
| BPE 128k · 47.5% Romanian · standard | 128,000 | 2,608,362 | 1.629 | 4.47 | 157.1 | 1.274 | 29 | +1.66% | 0 |
| Early BPE 128k · 70% Romanian · standard | 128,000 | 2,620,677 | 1.637 | 4.45 | 156.4 | 1.257 | 28 | +1.20% | 0 |
| BPE 96k · 65% Romanian · hyphens | 96,000 | 2,629,904 | 1.643 | 4.44 | 155.9 | 1.277 | 29 | +0.85% | 0 |
| BPE 96k · 70% Romanian · hyphens | 96,000 | 2,636,909 | 1.647 | 4.43 | 155.4 | 1.271 | 29 | +0.59% | 0 |
| Early BPE 128k · 47.5% Romanian · standard | 128,000 | 2,644,439 | 1.652 | 4.41 | 155.0 | 1.278 | 29 | +0.30% | 0 |
| BPE 96k · 65% Romanian · standard | 96,000 | 2,645,566 | 1.652 | 4.41 | 154.9 | 1.283 | 29 | +0.26% | 0 |
| BPE 96k (released) · 70% Romanian · standard | 96,000 | 2,652,516 | 1.657 | 4.40 | 154.5 | 1.278 | 29 | +0.00% | 0 |
| BPE 96k · 47.5% Romanian · standard | 96,000 | 2,670,829 | 1.668 | 4.37 | 153.5 | 1.308 | 29 | -0.69% | 0 |
| Early BPE 96k · 70% Romanian · standard | 96,000 | 2,675,336 | 1.671 | 4.36 | 153.2 | 1.290 | 29 | -0.86% | 0 |
| Early BPE 96k · 47.5% Romanian · standard | 96,000 | 2,705,268 | 1.690 | 4.31 | 151.5 | 1.312 | 30 | -1.99% | 0 |
| BPE 64k · 70% Romanian · standard | 64,000 | 2,751,987 | 1.719 | 4.24 | 148.9 | 1.335 | 30 | -3.75% | 0 |
| Early BPE 64k · 70% Romanian · standard | 64,000 | 2,770,865 | 1.731 | 4.21 | 147.9 | 1.338 | 30 | -4.46% | 0 |
| BPE 64k · 47.5% Romanian · standard | 64,000 | 2,777,941 | 1.735 | 4.20 | 147.6 | 1.362 | 31 | -4.73% | 0 |
| Early BPE 64k · 47.5% Romanian · standard | 64,000 | 2,808,976 | 1.754 | 4.15 | 145.9 | 1.372 | 31 | -5.90% | 0 |
| Salamandra 2B | 256,000 | 3,032,028 | 1.894 | 3.85 | 135.2 | 1.607 | 35 | -14.31% | 0 |
| Pilot BPE 96k · Wikipedia · digits + hyphens | 96,000 | 3,080,807 | 1.924 | 3.79 | 133.0 | 1.342 | 28 | -16.15% | 0 |
| Pilot BPE 96k · Wikipedia · digits | 96,000 | 3,096,415 | 1.934 | 3.77 | 132.4 | 1.347 | 29 | -16.74% | 0 |
| Lab BPE 64,512 · 5% stripped copies | 64,512 | 3,173,031 | 1.982 | 3.68 | 129.2 | 1.411 | 30 | -19.62% | 0 |
| Pilot BPE 96k · Wikipedia · hyphens | 96,000 | 3,179,953 | 1.986 | 3.67 | 128.9 | 1.357 | 29 | -19.88% | 0 |
| Neurograf 80k · original | 80,192 | 3,189,656 | 1.992 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| Neurograf 80k · Romanian normalization | 80,192 | 3,189,656 | 1.992 | 3.66 | 128.5 | 1.301 | 28 | -20.25% | 0 |
| Pilot BPE 96k · Wikipedia · standard | 96,000 | 3,195,479 | 1.996 | 3.65 | 128.3 | 1.359 | 29 | -20.47% | 0 |
| Lab Unigram 32,768 · 5% stripped copies | 32,768 | 3,358,385 | 2.097 | 3.48 | 122.1 | 1.621 | 34 | -26.61% | 332 |
| Lab BPE 32,768 · full Wikipedia refit | 32,768 | 3,359,883 | 2.098 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| RAI Lab 300M · released BPE 32,768 | 32,768 | 3,359,883 | 2.098 | 3.47 | 122.0 | 1.543 | 32 | -26.67% | 0 |
| Lab BPE 32,768 · no augmentation | 32,768 | 3,360,855 | 2.099 | 3.47 | 122.0 | 1.544 | 32 | -26.70% | 0 |
| Lab BPE 32,768 · 5% stripped copies | 32,768 | 3,363,326 | 2.101 | 3.47 | 121.9 | 1.546 | 32 | -26.80% | 0 |
| Pilot BPE 32k · Wikipedia · digits + hyphens | 32,000 | 3,378,168 | 2.110 | 3.45 | 121.3 | 1.544 | 32 | -27.36% | 0 |
| RoGemma 2 9B · OpenLLM-Ro | 256,000 | 3,378,865 | 2.110 | 3.45 | 121.3 | 1.834 | 40 | -27.38% | 0 |
| Pilot BPE 32k · Wikipedia · digits | 32,000 | 3,390,441 | 2.118 | 3.44 | 120.9 | 1.546 | 32 | -27.82% | 0 |
| Gemma 3 4B | 262,145 | 3,469,751 | 2.167 | 3.36 | 118.1 | 1.864 | 41 | -30.81% | 0 |
| EuroLLM 9B | 128,000 | 3,469,953 | 2.167 | 3.36 | 118.1 | 1.822 | 40 | -30.82% | 0 |
| Pilot BPE 32k · Wikipedia · hyphens | 32,000 | 3,470,240 | 2.167 | 3.36 | 118.1 | 1.555 | 33 | -30.83% | 0 |
| Pilot BPE 32k · Wikipedia · standard | 32,000 | 3,482,555 | 2.175 | 3.35 | 117.7 | 1.558 | 33 | -31.29% | 0 |
| Mistral Nemo · Tekken | 131,072 | 3,516,480 | 2.196 | 3.32 | 116.6 | 1.930 | 43 | -32.57% | 0 |
| Llama 3 8B | 128,256 | 3,817,562 | 2.384 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| RoLlama 3.1 8B · OpenLLM-Ro | 128,256 | 3,817,562 | 2.384 | 3.06 | 107.4 | 2.226 | 49 | -43.92% | 0 |
| Qwen 2.5 7B | 151,665 | 3,931,456 | 2.455 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |
| Qwen 3 8B | 151,669 | 3,931,456 | 2.455 | 2.97 | 104.3 | 2.247 | 49 | -48.22% | 0 |
<!-- /all -->

Some configurations share vocabularies. Lab Unigram 32,768 lacks complete byte fallback and fails on 332 public documents. Its length is not a lossless compression result. [Sources and aliases](THIRD_PARTY.md)

</details>

To filter, sort or compare two models, open [reports/index.html](reports/index.html) locally after cloning. The page embeds the measurements and works without a server. [Machine-readable metrics](reports/metrics.json) · [Per-document counts and ID hashes](reports/public.json)

The [Romanian spelling table](reports/comparison.md#rai108-and-romanian-spelling) also compares all 56 configurations on 108 passage and question pairs with and without diacritics. SuperBPE B · 65% Romanian · digits + hyphens uses 3,340 and 3,398 tokens respectively, compared with 4,127 and 4,146 for the released BPE. These are input lengths. The benchmark never scores the answers.

## Choosing a 96k tokenizer

Here the training mix and split rules stay fixed. “Triples” counts how many strings from `000` through `999` encode as a single ID. “Longer” counts documents that need more tokens than the **matching BPE parent**. Savings use the **released BPE** as the reference.

<!-- allocation -->
| Tokenizer | Public tokens | Saved vs release | Triples / 1,000 | Longer vs parent |
| --- | ---: | ---: | ---: | ---: |
| BPE 96k · 65% Romanian · digits + hyphens | 2,531,339 | 4.57% | 1,000 | — |
| SuperBPE A · 65% Romanian · digits + hyphens | 2,235,267 | 15.73% | 798 | 174 |
| **SuperBPE B · 65% Romanian · digits + hyphens** | 2,241,911 | 15.48% | 1,000 | 96 |
| SuperBPE C · 65% Romanian · digits + hyphens | 2,269,227 | 14.45% | 1,000 | 50 |
<!-- /allocation -->

- **SuperBPE A for compression.** The 65% Romanian version wins on the full public set. Its shorter first stage loses some three-digit entries. The second stage cannot relearn them because it excludes numeric pieces. On the smaller [G2](reports/linguistic/g2.md) and [Romanian RRT](reports/linguistic/syntax.md) sets, **SuperBPE A · 70% Romanian · digits + hyphens** leads with 776 and 209,878 tokens respectively.
- **SuperBPE B for the next controlled run.** Against the release, it shortens 3,045 documents, ties on 38 and lengthens 43. The 15.48% saving has a paired 95% interval of 14.38–16.56%. Against the matching parent the saving is 11.43% [10.53%, 12.35%]. After [collapsing repeated horizontal spaces](reports/figures/layout.svg) across all domains it still saves 11.60% against that parent.
- **SuperBPE C for fewer prefix changes.** On the [public append probe](reports/linguistic/diagnostics.md), 11.4% of word-boundary continuations changed a previous ID, compared with 14.4% for SuperBPE B and 16.0% for SuperBPE A. All three support exact rollback.

### Where the default saves 289,428 tokens

Starting from the 2,531,339 IDs of the matching parent, keeping only the first 80k entries costs **43,819 extra IDs**. The 16k second-stage rules then remove **333,247 positions**. The final count is 2,531,339 + 43,819 − 333,247 = **2,241,911**. Pieces containing letters across whitespace account for 70.1% of the positions removed. [Merge diagnostics](reports/linguistic/diagnostics.md)

The full fits require support from at least 100 documents per rule. The learner excludes controls, numeric pieces, incomplete UTF-8, blocked sentence separators and duplicate spellings. Equal-frequency pairs break ties by ID. The cache stores unsigned 32-bit IDs with exactly one EOS (ID 1) per document. [Second-stage algorithm](docs/training.md#how-the-second-stage-works)

## Train your own

The example uses a small original corpus, keeps 424 of the first fit’s 448 entries and learns 24 new rules. Choose fresh output directories for each run.

```sh
python -m rai_superbpe.train bpe -i data/toy.txt -o out/bpe --vocab-size 448 --variant both
python -m rai_superbpe.train superbpe -i data/toy.txt -o out/super --parent out/bpe/tokenizer.json --cutoff 424 --vocab-size 448 --min-documents 2 --align-to out/bpe/tokenizer.json
rai-superbpe --path out/super compare "Am plecat de la școală."
```

Text, JSONL and gzip inputs work with the Python learner. The [training guide](docs/training.md) covers corpus mixing, overlap exclusions, caching, the existing large-corpus executable, alignment and exact model replay. The full source corpora stay with their respective providers.

## Runtime and model evidence

The following measurements apply to **SuperBPE B · 65% Romanian · digits + hyphens**. Compare rates within each row because the timing workloads differ.

| Question | Result for the default tokenizer | Evidence |
|---|---|---|
| How fast is it on the same public batch? | Encode **5.10 MB/s** vs released BPE **5.73**. Decode **38.62 MB/s** vs **16.97**. | [All 56 CPU runs](reports/comparison.md#cpu-throughput) |
| What did the runtime changes buy? | Earlier SuperBPE **3.52 MB/s** → portable **4.10** → compiled **4.95** → pre-normalized **5.67** on a separate eight-set workload. | [Timing protocol](docs/benchmarks.md#cpu-and-streaming) |
| Can prompts be extended exactly? | **99.620%** of previous IDs reused on 14,633 continuations. A separate batch of 512 prompts took **34.0 ms** to extend vs **238.8 ms** to re-encode. | [Append trials](reports/experiment/streaming.json) |
| How much text fits? | About **183 words** per 256 tokens vs **155** for the release. Syntactic P99 fell from **29** to **24** tokens. | [Dependency distances](reports/linguistic/syntax.md) |
| Does it pass the curated gate? | All 12 SuperBPE models pass. The default saves **41.27%** vs Llama 3 8B, **35.39%** vs Gemma 3 4B and **35.39%** vs EuroLLM 9B. | [Gate and intervals](reports/linguistic/gate.md) |
| Does the default improve mean language-model loss? | With random embeddings it averaged **2.8012 BPB** vs **2.7605** for its matching BPE parent. Lower is better. | [All 44 runs](reports/experiments.md#language-model-screen) |

[![SuperBPE B encodes at 3.52 MB/s with offsets, 4.10 in portable mode, 4.95 with Cython and 5.67 with Cython on normalized input.](reports/figures/runtime.svg)](reports/figures/runtime.svg)

The fastest bar assumes the caller has already normalized the input. For raw text with the compiled extension, use the **4.95 MB/s** bar on this workload. [CPU and cache measurements](reports/experiments.md#cpu-and-cache-behavior)

**Prompt stability** has two denominators. The append probe asks how often a continuation changes *any* previous ID. The reuse measurement asks how many *individual IDs* remain reusable across a separate set of continuations. Changing one token at the end of a long prefix counts as one changed prompt while preserving nearly every ID. A streaming application must remove the changed suffix from its cache before appending the replacement IDs. [Streaming API](docs/runtime.md)

**The curated gate** requires at least 20% fewer pooled tokens than each of Llama 3 8B, Gemma 3 4B and EuroLLM 9B. It also checks exact decoding, preserved Romanian diacritics and zero control IDs in ordinary text. Passing applies to the public documents. Check the [domain results](reports/experiments.md) separately for English, code and maths.

## How to read the loss chart

**SuperBPE appears in 18 of the 22 rows.** The chart measures how well a small decoder predicts held-out text after training with each tokenizer. The compression leaderboard above counts how many IDs the tokenizer emits for a fixed text. A shorter sequence can still be harder for a model to predict.

[![Language-model loss across seeds for four BPE runs, twelve SuperBPE configurations and six SuperBPE repeats with composed embeddings](reports/figures/quality.svg)](reports/figures/quality.svg)

### From a row to a score

1. **Find a tokenizer.** Read the first three columns together. For the default, look for **SuperBPE B**, **65% Romanian**, **digits + hyphens**. The first three fields are identical in two rows. The fourth, **Embeddings**, tells you how each decoder started.
2. **Check the color and initialization.** The four blue rows are ordinary BPE with random embeddings. Twelve green rows cover all SuperBPE tokenizers with random embeddings. The six orange rows repeat the SuperBPE tokenizers using digits + hyphens with composed embeddings. That gives 16 distinct tokenizers, 22 training configurations and 44 trained models.
3. **Read the dots.** Each seed sets the random starting weights for a fresh decoder. The hollow dot is seed 42 and the filled dot is seed 73. Both use the same text windows. The distance between dots shows how much these two outcomes differed. It is not a confidence interval.
4. **Read the axis.** BPB means bits per UTF-8 byte. Add up the negative base-2 log probabilities of the correct next tokens, then divide by the number of bytes of held-out text. A model that assigns higher probability to the text needs fewer bits to encode it. Left is better. Bytes give a common denominator even when the tokenizers use different numbers of IDs.
5. **Compare like with like.** Rows are sorted by mean BPB across the two seeds. To isolate the vocabulary allocation, hold the mix, split rules and initialization fixed. To test composition, hold the tokenizer fixed and compare the two rows seed by seed. The [full table](reports/experiments.md#language-model-screen) also gives the score after stripping diacritics, the difference from the released BPE and the number of training IDs.

### What changes with composed embeddings

Each token ID indexes a row of numbers called an embedding. **Random** starts every row from a fresh random vector. **Composed** starts the same way, then updates each second-stage row using the vectors of the first-stage tokens that form it. For a merge made from `n` pieces the initial vector is `0.8 × sum(piece vectors) / √n + 0.6 × fresh vector`. The tokenizer, ID sequence and training bytes stay identical. Only the starting model weights change.

A separate runtime option, `load(aligned=True)`, permutes IDs so shared spellings keep their released IDs. The chart uses the original fit IDs. Even after alignment, the default replaces 23,757 vocabulary entries relative to the release. **Do not swap it into an existing checkpoint or reuse shards encoded with a different vocabulary.** [Runtime and alignment](docs/runtime.md)

### Worked comparison

The table shows selected rows. Each mean uses the unrounded scores in the [run archive](reports/experiment/proxy.json).

<!-- loss -->
| Tokenizer | Embeddings | Seed 42 | Seed 73 | Mean BPB ↓ |
| --- | ---: | ---: | ---: | ---: |
| BPE 96k (released) · 70% Romanian · standard | Random | 2.7551 | 2.7614 | 2.7582 |
| BPE 96k · 65% Romanian · digits + hyphens | Random | 2.7699 | 2.7512 | 2.7605 |
| SuperBPE A · 65% Romanian · digits + hyphens | Random | 2.8175 | 2.8194 | 2.8185 |
| SuperBPE B · 65% Romanian · digits + hyphens | Random | 2.7957 | 2.8067 | 2.8012 |
| SuperBPE B · 65% Romanian · digits + hyphens | Composed | 2.8028 | 2.7670 | 2.7849 |
| SuperBPE C · 65% Romanian · digits + hyphens | Random | 2.7874 | 2.7987 | 2.7931 |
| BPE 96k · 65% Romanian · standard | Random | 2.7690 | 2.7436 | 2.7563 |
| SuperBPE C · 65% Romanian · standard | Random | 2.7557 | 2.7479 | 2.7518 |
<!-- /loss -->

- **Default versus parent.** With random embeddings, SuperBPE B used 269,180 training IDs for the same text that took its parent 322,196 IDs. Its mean loss was higher by 0.0407 BPB. Compression alone did not predict the loss ranking.
- **Same tokenizer, different weights.** Composition lowered the default's mean from 2.8012 to 2.7849. The loss went up for seed 42 and down for seed 73. Two seeds give limited evidence about the average effect.
- **Lowest observed mean.** SuperBPE C with the standard split and 65% Romanian scored 2.7518 against 2.7563 for its matching parent. It won on seed 42 and lost on seed 73. This is a candidate for a larger test.

### Limits of the experiment

**All 44 decoders trained on FineWeb-2 only.** Each 27,724,544-parameter decoder saw the same 4,096 windows containing 1,571,728 UTF-8 bytes. The sampler took the first eligible windows in the Romanian training pool. The 65% tokenizer had seen 2,300 of their source documents during fitting. The 70% tokenizer had seen all 4,096. This shared training material makes it harder to attribute a difference between recipes to the Romanian percentage alone. [Source trace and overlap](docs/training-data.md#what-trained-the-small-language-models)

Evaluation pooled 64 separate held-out windows each from Romanian Wikipedia, books, legal text and the web. Matching bytes controls exposure to text. Token counts, padding and compute can still differ. All 44 runs scored zero exact answers on the digit-copy and addition probes. A larger matched-byte pretraining comparison on unseen text is needed before choosing a production tokenizer.

[Training protocol](docs/benchmarks.md#equal-byte-language-model-proxy) · [Run keys and seeds](docs/model-index.md#language-model-run-keys) · [Earlier RAI, RAI Lab and H-Net studies](reports/context/README.md)

## Stack and reproduction

| Component | Available here |
|---|---|
| Core | Python, Hugging Face Tokenizers, literal batches, trusted offsets, direct byte decoding, checked SHA-256 manifests |
| Optional CPU acceleration | NumPy normalization and a Cython/C++ ranked-pair merger with portable fallback |
| Training | Simple BPE, prefix expansion, deterministic Python learner, optional large-corpus trainer, ID alignment and composed embeddings |
| Streaming | Batched appends, stable control boundaries, ChatML, tool calls, explicit KV cropping and suffix updates |
| Evaluation | Paired resampling, domain and whitespace sensitivity, G2, spelling, clitics, syntax, prompt stability and content-only controls |
| Parallel texts | FLORES-200, WMT16, article bootstrap, matched vocabulary sizes and optional `tiktoken` adapters |
| Model experiments | PyTorch, Safetensors, optional Transformers cache tests, CPU smoke runs and BF16 CUDA benchmarks |
| Reporting | JSON evidence, generated Markdown, SVG figures, an offline explorer and a bilingual cost calculator |

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.public --models ro70-baseline quota-both-B --check
python -m benchmarks.linguistic --models ro70-baseline quota-both-B --check
python -m benchmarks.parallel_stats --check
python -m benchmarks.report --check
```

Remove `--models` and its names for the **44 offline configurations**. The other 12 measurements use 11 independently licensed external artifacts. Their hashes, per-document scores and intervals are included. [Replaying all 56](docs/evaluation.md) · [CPU, GPU and model commands](docs/benchmarks.md) · [Optional native build](docs/runtime.md)

The statistics command checks the bilingual results from stored token counts offline. The [parallel guide](docs/parallel.md) explains how to replay tokenization using external texts. To rebuild figures, tables, the [model index](docs/model-index.md) and both HTML tools from the saved evidence, run `python -m benchmarks.report`. The [name catalog](src/rai_superbpe/names.py) and [parallel reference list](data/parallel.json) supply the labels. Use `--check` to detect stale output without writing files.

The [package](src/rai_superbpe/) contains the runtime, training code and models. The [benchmarks](benchmarks/), [data](data/), [reports](reports/) and [tests](tests/) directories travel with this repository. No other checkout, proprietary service or hosted dashboard is required for the local suite.

## Credits and licensing

Built on the Romanian tokenizer work of [RAI](https://github.com/pax-k/rai) and [RAI Lab](https://github.com/ursuciprian/rai-lab). The [references below](#references-and-further-reading) connect the training and evaluation methods to the research behind them.

[Apache 2.0](LICENSE) covers the project code and primary tokenizer artifacts. Public evaluation documents, the UD treebank and Wikipedia-derived controls have separate terms. Keep the [NOTICE](NOTICE), [attributions](THIRD_PARTY.md) and data licenses when sharing.

## References and further reading

**[SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423)** by Alisa Liu, Jonathan Hayase, Valentin Hofmann, Sewoong Oh, Noah A. Smith and Yejin Choi (COLM 2025). The central idea is to learn subwords first and then allow merges across whitespace.

We use [Romanian split rules](#what-the-split-rules-allow) in the first stage. In the full fits, our [second-stage trainer](docs/training.md#how-the-second-stage-works) requires each merge to occur in at least 100 documents and restricts merges involving numbers or sentence boundaries. The [A, B and C allocations](#what-the-algorithm-and-letter-mean) and the measurements above come from this repository.

### Vocabulary learning and streaming

| Reference | Connection to this repository |
|---|---|
| Sennrich, Haddow and Birch (2016). [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/) | Explains how repeated pair merges learn a subword vocabulary. This is the starting point for the [BPE trainer](src/rai_superbpe/train_bpe.py). |
| Radford et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | Section 2.2 describes byte-level BPE. The [RAI vocabulary](docs/training.md#documents-and-vocabulary) retains all 256 byte symbols before adding learned merges. |
| Kudo (2018). [Subword Regularization](https://aclanthology.org/P18-1007/) | Introduces the unigram approach to subword segmentation. The [Lab controls](data/controls/README.md) include a Unigram tokenizer alongside three BPEs trained from the same 60,000 articles. |
| Berglund and van der Merwe (2023). [Formalizing BPE Tokenization](https://arxiv.org/abs/2309.08715) | Covers merge order and incremental tokenization. Our [append implementation](docs/runtime.md#exact-appends) seals verified boundaries, re-encodes the open suffix and reports which cached IDs to replace. |
| Schmidt, Tanner and Pinter (2026). [Faster Superword Tokenization](https://arxiv.org/abs/2604.05192) | Related work on accelerating **training** by aggregating candidate sequences. The [CPU figure](reports/figures/runtime.svg) measures **encoding** with an already trained vocabulary. |

### Romanian data and evaluation

| Reference | Connection to this repository |
|---|---|
| Penedo et al. (2025). [FineWeb2](https://arxiv.org/abs/2506.20920) · Burchell et al. (2025). [HPLT v2](https://arxiv.org/abs/2503.10267) | Describe the two multilingual web corpora behind the Romanian partition. The [training data guide](docs/training-data.md#source-datasets) records the configurations, filtering and measured shares. |
| Unicode Consortium. [Unicode Normalization Forms, UAX #15](https://www.unicode.org/reports/tr15/) | Defines NFC. The [Romanian normalizer](src/rai_superbpe/text.py) also maps legacy `ş` and `ţ` to `ș` and `ț` explicitly. |
| Barbu Mititelu and Irimia (2016). [Linguistic Data Retrievable from a Treebank](https://aclanthology.org/2016.clib-1.3/) | Describes the Romanian dependency treebank. We map [Romanian-RRT](https://universaldependencies.org/treebanks/ro_rrt/index.html) word pairs into token spans for the [window analysis](docs/linguistic.md#dependencies-and-sliding-windows). |
| Rust et al. (2021). [How Good is Your Tokenizer?](https://aclanthology.org/2021.acl-long.243/) | Studies language-specific tokenization in multilingual models. Our [G2 probe](reports/linguistic/g2.md) counts tokens per whitespace-delimited word on four Romanian registers. |
| Schmidt et al. (2024). [Tokenization Is More Than Compression](https://aclanthology.org/2024.emnlp-main.40/) | Tests whether shorter sequences predict better downstream results. Compare our [token counts](#the-compression-leaderboard) with [held-out loss](#how-to-read-the-loss-chart) to see how the rankings differ. |
| [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) · [WMT16 translation task](https://www.statmt.org/wmt16/translation-task.html) | Provide the [aligned translations and news](docs/parallel.md) used for the bilingual tests. |
| Petrov et al. (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) · Ahia et al. (2023). [Do All Languages Cost the Same?](https://aclanthology.org/2023.emnlp-main.614/) | Motivate comparing translation lengths, character counts and input costs across languages. |
| Koehn (2004). [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/) | Background on paired bootstrap resampling. Our [compression intervals](docs/evaluation.md#evidence-and-definitions) resample matched documents. The [loss comparison](docs/benchmarks.md#equal-byte-language-model-proxy) resamples matched windows after averaging over seeds. |

### The small language-model experiment

The [four-layer decoder](benchmarks/model.py) keeps the architecture fixed across tokenizers. These papers describe the components behind the [training protocol](docs/benchmarks.md#equal-byte-language-model-proxy).

- **Attention.** Ainslie et al. (2023), [Grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/), and Su et al. (2021), [RoFormer](https://arxiv.org/abs/2104.09864). Four query heads share two key/value heads, and rotary embeddings encode position.
- **Normalization.** Zhang and Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), and Henry et al. (2020), [Query-Key Normalization for Transformers](https://aclanthology.org/2020.findings-emnlp.379/). This decoder applies RMSNorm to queries and keys within each head before the rotary transform.
- **Feed-forward layers.** Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). Each decoder block uses the SwiGLU variant with a hidden width of 768.

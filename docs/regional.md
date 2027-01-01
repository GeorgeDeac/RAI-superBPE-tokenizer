# Regional vocabulary on frozen SuperBPE B Unicode

The six-language fit saved **15.55%** of tokens with 512 extra IDs and **20.40%** with 1,024 on the five regional FLORES translations pooled by token count. The Romanian-only fit saved 0.01% and 0.05% there. On Romanian documents the Romanian-only fit saved more. Use the mixed extension when passages in these languages matter to the workload.

[Per-language counts](../reports/regional/counts.csv) · [Frozen pairs and training hashes](../reports/regional/vocab.json) · [Source ranges](../reports/regional/sources.json) · [Overlap audit](../reports/regional/overlap.json)

The [default](training-data.md#how-the-98304-entries-were-built) uses the same 65% Romanian base fit. Only the regional vocabulary uses the separate Wikipedia sample. The builder skips pairs already covered by the Unicode upgrade and takes the next compatible pairs. This changes [how many pairs each language contributes](training-data.md#regional-pair-training) in the combined tokenizer.

The [combined experiment](../reports/selection/README.md#translation-held-out-text-and-proxy-training) added 1,280 Unicode rules alongside the 512 regional pairs and used Romanian normalization. That 98,304-entry tokenizer saved 15.88% across the same five languages. The table below isolates the regional pairs and preserves the original bytes.

## What changed

All five arms start with the same 96,512 IDs of `quota-both-B-unicode`. The two larger vocabulary sizes are 97,024 and 97,536. Only the added pairs were fitted. Both fits used **2,999,999 UTF-8 bytes**. The mixed arm rotates through Romanian, German, Hungarian, Ukrainian, Bulgarian and Serbian. The control devotes every slot to Romanian.

The table gives total content tokens. Each FLORES row combines 997 dev and 1,012 devtest sentences. Savings compare the mixed arm to the frozen base. The CSV also separates devtest totals.

| FLORES-200 side | Base | RO +512 | Mix +512 | Saved | RO +1,024 | Mix +1,024 | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| German | 107,028 | 106,984 | 99,767 | 6.78% | 106,742 | 97,651 | 8.76% |
| Hungarian | 129,151 | 129,123 | 115,360 | 10.68% | 129,032 | 110,572 | 14.39% |
| Ukrainian | 183,843 | 183,843 | 150,440 | 18.17% | 183,842 | 139,582 | 24.08% |
| Bulgarian | 169,941 | 169,941 | 141,930 | 16.48% | 169,940 | 131,529 | 22.60% |
| Serbian Cyrillic | 180,438 | 180,438 | 143,071 | 20.71% | 180,438 | 133,910 | 25.79% |
| **Five sides pooled** | **770,401** | **770,329** | **650,568** | **15.55%** | **769,994** | **613,244** | **20.40%** |
| Romanian | 47,978 | 47,933 | 47,967 | 0.02% | 47,875 | 47,958 | 0.04% |
| English | 46,002 | 45,997 | 45,998 | 0.01% | 45,987 | 45,996 | 0.01% |

On devtest alone, the five regional sides saved 15.52% and 20.40%. Across **all 204 FLORES language and script subsets**, savings were 0.85% and 1.16%. The mixed arm shortened at least one sentence on 150 subsets at +512 and 174 at +1,024.

| Romanian documents | Base | RO +512 | Mix +512 | RO +1,024 | Mix +1,024 |
|---|---:|---:|---:|---:|---:|
| Wikipedia | 1,088,770 | 1,082,757 | 1,085,988 | 1,079,544 | 1,084,738 |
| Books | 426,878 | 426,666 | 426,764 | 426,438 | 426,697 |
| Legal | 724,541 | 723,919 | 724,441 | 723,569 | 724,186 |
| Web | 878,875 | 878,607 | 878,583 | 878,331 | 878,407 |
| **Pooled** | **3,119,064** | **3,111,949** | **3,115,776** | **3,107,882** | **3,114,028** |

The main cost of reserving regional IDs is the Romanian compression forgone. At 512 IDs the mixed arm saves 0.105% across the four Romanian domains, versus 0.228% for Romanian alone. At 1,024 IDs the figures are 0.161% and 0.359%. Most of the Romanian-only savings come from Wikipedia, the same domain as the training data.

All **2,072,440 encodings** reconstructed the exact input bytes. No extension lengthened an input. The [evaluation](../training/regional_eval.py) encodes each of 414,488 inputs independently in literal mode for every arm. It checks the decoded string, concatenated token bytes, reserved IDs, ID range and length against the base. FLORES uses the [locked archive](../data/parallel.json) after stripping sentence edges. The Romanian FLORES count for SuperBPE B Unicode is two tokens higher than the [normalized leaderboard](../reports/leaderboards/domains.csv) because literal mode preserves the original spelling. The CSV reports incomplete UTF-8 pieces, shorter documents and SHA-256 of compact JSON length vectors with a final LF. Savings are `100 × (base − candidate) / base` on token totals.

## How the six languages share the vocabulary

The [fitter](../training/regional_fit.py) encodes each article once with SuperBPE B Unicode. Each language ranks adjacent token pairs by how many of its articles contain them, then by total occurrences. A pair seen in ten articles outranks one repeated hundreds of times in just three. The fitter cycles through the six lists, taking the highest-ranked unused candidate on each turn.

In [ByteSpan, Figure 5 and footnote 6](https://arxiv.org/pdf/2506.18639#page=7), Goriely et al. (2025) describe a similar round-robin allocation for spans discovered with a byte-level language model. [VoCap](https://aclanthology.org/2021.emnlp-main.257/), from Zheng et al. (2021), estimates a vocabulary size for each language. Our experiment gives each language the same opportunity to nominate a pair.

A pair nominated by one language can still save tokens in several others. [Limisiewicz et al. (2023)](https://aclanthology.org/2023.findings-acl.350/) study how language-specific vocabulary and shared tokens affect different downstream tasks. We measure the savings for each language in the [FLORES comparison](#what-changed).

The pair lists stay fixed throughout selection. [Purason et al. (2026)](https://aclanthology.org/2026.findings-eacl.341/) study a related way to extend an existing tokenizer by continuing BPE training and updating the candidates after each merge. In the [combined RAI tokenizer](training-data.md#regional-pair-training), the builder walks the saved list and skips pairs already covered by the 1,280 new Unicode rules. That changes the final language counts without changing the base fit.

The [follow-up allocation study](adaptive-regional.md) asks what changes if languages
share a pool of entries or receive credit for pairs used by several languages.
The [joint comparison](research.md#deciding-what-to-use) also refits equal rotation
after the Unicode extension, so the effect of training order can be measured separately.

## Data, licensing and exclusions

Training excerpts come from Wikipedia contributors in the six editions of [Wikimedia's 2023-11-01 snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa). The dataset card lists CC BY-SA 3.0 and GFDL. See [Wikimedia's reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content) for attribution and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) obligations on Wikipedia text. This repository stores pair IDs, aggregate evidence and hashes. The raw page data stays in the ignored cache. The [evaluation data notice](../THIRD_PARTY.md) covers the Romanian public sets and NLLB Team's FLORES-200 (CC BY-SA 4.0). The Romanian web split retains its source terms.

| Training arm | Articles | Characters | UTF-8 bytes |
|---|---:|---:|---:|
| Mixed · Romanian | 72 | 479,169 | 500,000 |
| Mixed · German | 41 | 491,702 | 500,000 |
| Mixed · Hungarian | 65 | 455,964 | 500,000 |
| Mixed · Ukrainian | 53 | 278,829 | 499,999 |
| Mixed · Bulgarian | 48 | 287,714 | 500,000 |
| Mixed · Serbian | 46 | 288,029 | 500,000 |
| **Mixed total** | **325** | **2,281,407** | **2,999,999** |
| **Romanian only** | **432** | **2,875,201** | **2,999,999** |

1. [Preparation](../training/regional_prepare.py) downloads the footer and first row group of shard zero in each edition. The twelve pinned ranges total 55,567,180 bytes. A server ignoring the byte range or serving a different digest fails the check. The initial pool includes 1,000 articles per language.
2. Sort by SHA-256 of `42/{language}/{page_id}`. Exclude Romanian Wikipedia IDs from the public sample and tokenizer-bakeoff manifest, matching normalized documents and paragraphs of at least 40 characters, repeated normalized articles and articles under 512 bytes. Keep original text up to 16,384 bytes per article. Stop at the language's byte budget, dropping any incomplete final code point. The Romanian mixed portion uses the beginning of the same selection as the larger control. The training hashes cover compact UTF-8 JSON arrays of page ID and excerpt pairs, with a final LF.
3. [Fitting](../training/regional_fit.py) counts adjacent frozen IDs inside each article. A pair needs support in at least three articles in the nominating language. Sort by decreasing article support, decreasing occurrence count and ascending ID pair. Require a new, complete UTF-8 sequence of letters with at most one leading ASCII space. Each language takes one turn per round, skipping collisions. In the standalone experiment, the first 512 pairs receive 86 Romanian, 86 German and 85 each of the other four nominations. A language nomination does not restrict where a pair may fire. The table keeps 128 reserve pairs beyond 1,024 for composition with other checkpoints.
4. The post-fit overlap audit examined 407,994 distinct FLORES sentences after Romanian normalization and whitespace folding. No complete training record matched. No sentence from the six study languages or English occurred inside an excerpt. Two three-byte rows in other subsets matched substrings, a short placeholder in Central Kurdish and a single Tifinagh character. The audit records their indices. No training paragraph matched any of the 64,234 public and web paragraph hashes. FLORES is absent from preparation and fitting.

These are exploratory compression results on one small, early-page Wikipedia sample. The comparison varies both the data mixture and the allocation by language. Equal byte totals leave different character and article counts. Exact screening cannot exclude paraphrases or overlap with the original base training. The experiment gives no estimate of downstream quality, encoding speed or savings on code-switched conversations.

## Build or replay

To reproduce the standalone 97,024-entry experiment, start with SuperBPE B Unicode. For the 98,304-entry default, use the [combined build](training.md#rebuild-the-default-tokenizer). The frozen extension needs no training cache or network. The destination must be new.

```python
from rai_superbpe import MODELS, UNICODE, load_path
from training.regional import extend_checkpoint

path = extend_checkpoint(MODELS / UNICODE, "out/upgrade/regional/demo", extra=512)
tok = load_path(path, normalization="literal")
assert tok.get_vocab_size() == 97_024
text = "La Cluj, München, Київ și Београд."
assert tok.decode(tok.raw_batch([text])[0]) == text
```

Pass `arm="mono"` for the Romanian-only control or `extra=1024` for the larger prefix. The [builder](../training/regional.py) also accepts a standalone compatible checkpoint after other upgrades. It resolves both operands by byte surface, skips missing operands or duplicate outputs, and appends the first compatible pairs. Alternatively, `regional_pairs(tokenizer, extra=512)` returns just the ordered pairs in an unaligned candidate's ID space. These tables measure the standalone extension on frozen SuperBPE B Unicode.

The builder materializes existing Unicode pairs in rank order ahead of the additions and extends any verified alignment by identity. The source manifest and alignment digests identify the previous measurements. New TSV rows use zero count fields because the nomination support in the frozen table precedes overlapping merges and does not measure applications on another checkpoint. A neural model would need additional embedding and output rows.

For the full replay we used Python 3.12.8, tokenizers 0.23.3 and PyArrow 27.0.0. The offline unit tests need only the test extras. Refitting or auditing also requires PyArrow and the two files `manifest.jsonl` and `heldout_paragraphs.sha256` from the [tokenizer-bakeoff corpus](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/tree/56c59b3dc29235e699e4c5f2d97d21a385bf1ce80e3f43b62448f46e5f7cc4c7/corpus). Pass `--corpus` to change the default sibling path. Evaluation reads the [pinned FLORES archive](parallel.md) at `out/parallel-inputs/flores.tgz` and the [supplemental Romanian web file](evaluation.md) with its [locked hash](../reports/experiment/input_hashes.json).

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests/test_regional.py
python -m pip install pyarrow==27.0.0
python -m training.regional_fit --download --check
python -m training.regional_eval --web heldout/web.jsonl --audit --check
python -m training.regional_eval --web heldout/web.jsonl --check
```

Omit `--check` to regenerate the corresponding artifact. After the first download, all three steps work offline.

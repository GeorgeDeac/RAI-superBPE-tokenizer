# Romanian tokenizer evaluation

The [word boundary study](morphology.md) compares 68 tokenizers on proposed surface
segmentations and a separate Romanian Reference Trees clitic sample. It reports precision,
recall, F1 and whether each vocabulary can express the intended segments.

[Stable IDs](model-index.md) · [Overview](../reports/linguistic/README.md) · [G2](../reports/linguistic/g2.md) · [Syntax](../reports/linguistic/syntax.md) · [Diagnostics](../reports/linguistic/diagnostics.md) · [Curated gate](../reports/linguistic/gate.md)

The G2 and dependency reports compare **59 configurations**. Of these, 28 ship with the tokenizer package. The repository also contains 19 experimental controls. Eleven external tokenizers and a second run of Neurograf with the Romanian spelling normalizer complete the comparison. Several references share a vocabulary or produce identical results. The gate and runtime diagnostics focus on the 28 packaged models.

## Reproduce the results

Run these commands from the repository root with Python 3.11 or newer. The benchmark extra provides NumPy. Neither GPU hardware nor a compiled extension is required.

```sh
python -m pip install -e ".[bench]"
python -m benchmarks.linguistic --models ro70-baseline quota-both-B-unicode-regional --check
python -m benchmarks.linguistic --check
```

The first run selects **BPE 96k (released) · 70% Romanian · standard** and the default **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens**. The second runs the 47 local G2 and UD configurations and all 28 gate and diagnostic rows offline. Each writes four JSON files, four tables and an index under `out/linguistic/`. Use `--output` to change this directory. The `--check` option compares the selected rows and protocol metadata with the published JSON. A mismatch stops the run before writing results.

To reproduce the external rows, place each pinned tokenizer at `external/<name>/tokenizer.json` according to [external.json](../src/rai_superbpe/external.json), observing the individual licenses. The loader verifies each checksum. **Neurograf 80k · Romanian normalization** reuses the file for **Neurograf 80k · original**. To regenerate Markdown from existing results, use the second command below.

```sh
python -m benchmarks.linguistic --external-dir external --check
python -m benchmarks.linguistic --render-only --output reports/linguistic
```

### Reproduce the 1.4 update

The deterministic comparisons retain the previous 58 rows and measure the new default on the same inputs. With the previous release’s `reports/` directory at `out/previous/`, these commands reproduce the complete comparisons without loading the external models.

```sh
python -m benchmarks.public --models quota-both-B-unicode-regional --extend out/previous/public.json --check --output out/public.json
python -m benchmarks.supplement --models quota-both-B-unicode-regional --extend out/previous/rai108.json --check --output out/rai108.json
python -m benchmarks.linguistic --models quota-both-B-unicode-regional --extend out/previous/linguistic --check --output out/linguistic
```

`--extend` rejects mismatched input metadata, overlapping model IDs and incomplete rosters. The diagnostic and gate files grow from 27 to 28 rows. The other four files grow from 58 to 59. With `--check`, the retained rows and new measurements must match the published reports. For [throughput](../reports/leaderboards/throughput.md), measure the entire field in one run with `python -m benchmarks.throughput --external-dir external --repeats 5`.

## What the measurements mean

### G2

The [G2 probes and attribution](../data/g2/README.md) include 24 paragraphs across four domains. The six paragraphs within each domain are joined with newlines. The four strings contain 704 whitespace-delimited words. Each tokenizer processes the original input with its own normalization rules and automatic special tokens disabled. Fertility is total tokens divided by total words. Compression is original UTF-8 bytes divided by total tokens. Both ratios weight domains by their underlying counts.

The 16 spelling controls compare complete ID sequences for legacy cedillas and canonically decomposed Unicode against the modern comma-below spelling. Diacritic stripping measures the relative change in the full paragraph token count. The 20 minimal pairs measure distinct encodings. These tests cannot establish whether a model understands the difference in meaning.

Each of 30 clitic or hyphenated forms and 48 related word forms occurs once in a separate set of 49 sentences. Counting all overlapping tokens preserves repeated byte-fallback offsets. A token can cover part of another word. The first-ID sharing field counts four-form groups with at most two distinct initial IDs. It is a segmentation heuristic and can increase when an encoder splits more words. Context and isolated values are reported separately.

### Dependencies and sliding windows

The [Romanian-RRT treebank](../data/ud/README.md) is bundled under CC BY-SA 4.0. Train, development and test are pooled for descriptive statistics. There is no model fitting here. The parser reconstructs sentences from integer CoNLL-U word rows and `SpaceAfter=No`. It skips multiword headers, empty nodes and root arcs. In this revision there are 9,524 sentences, 218,464 syntactic words and 208,940 arcs.

Token offsets live in the original sentence. Every word maps to its first and last overlapping token indices. Distance is the largest index minus the smallest across both endpoints. A dependency fits a single causal window of width W exactly when its distance is **less than W**, since W includes the current token. The JSON gives exact misses alongside rounded coverage for windows 16 to 512, overall and by relation family. Percentiles use the nearest index to `p × (n − 1)` with p in [0, 1]. Sentences per 256 tokens is 256 divided by the unrounded mean length.

Hyphens flanked by letters are counted separately inside and between syntactic words. A crossing requires one token to span both letters. Shorter distances and more shared tokens describe the input representation. Selecting an attention window still requires tests on the model and longer contexts.

### Merge verification and robustness

For each SuperBPE model, the benchmark independently expands full-budget BPE parent IDs down to the stage-one cutoff. It verifies those IDs against both direct stage-one encoding and expansion of the final IDs on every public document. A heap replays the lowest-ranked pair with leftmost tie breaking on the first 32 documents of each domain. The learned phrase rules obey the training exclusions. For SuperBPE B Reuse the audit replays the two-token replacements after the ranked merges.

The 512 original SuperBPE B Unicode rules join incomplete UTF-8 fragments into complete text. SuperBPE B Unicode + regional preserves those ranks and adds 1,280 Unicode rules. Each new rule completes one Unicode scalar, optionally with a leading space, or builds a shared UTF-8 prefix used by a later rule. The audit checks those conditions separately, then checks the final 512 regional merges against the text exclusions.

An occurrence of a final token containing k stage-one pieces saves k − 1 IDs. The across-word category requires a letter on each side of whitespace inside that token. The histogram must account for the entire reduction from stage one. A full-size BPE parent has more ordinary BPE rules than the truncated first stage, so the net gain against that parent can be smaller.

The prefix test shuffles the public documents with seed 77. For each boundary type it takes the first eligible match per document, up to 500. It compares a prefix of at most 120 characters to the same prefix extended by 40 characters. Rollback counts IDs after the longest exact shared prefix. These short append tests use a different sample from the extended streaming benchmarks.

Numeric checks use 500 copy and 500 addition templates from seed 30, including zero-padded digit strings. Every text must round-trip and SuperBPE must preserve stage-one digit grouping. The literal-control check encodes all 128 control strings together as ordinary content.

The [29-tokenizer prefix comparison](../reports/leaderboards/context.md#rollback-rate-by-cut) repeats the same five cuts and also measures the IDs needed after reuse. The separate [three-digit ranking](../reports/leaderboards/numbers.md) counts how many isolated strings from `000` through `999` fit in one token.

### Curated gate

The gate uses the 3,126 [public documents](../data/public/LICENSE) after package normalization, in Wikipedia, legal, books order. It reads [pinned per-document reference counts](../data/g2/README.md) so external tokenizer files are optional. A model must use at least 20% fewer tokens than **each** of Llama 3 8B, Gemma 3 4B and EuroLLM 9B on the pooled documents. Each domain must preserve diacritics and round-trip exactly. The local check also rejects reserved control IDs in ordinary text. Additional web and English holdouts are outside this curated decision.

Reduction is `1 − sum(candidate) / sum(reference)`. For each comparison, Python's seeded random generator draws 1,000 paired document resamples with replacement, using seed 0. The lower and upper endpoints are sorted zero-based indices 24 and 974. The threshold uses the point estimate. Each result also includes an independent measurement after collapsing runs of spaces, tabs or nonbreaking spaces. This layout check has no effect on the verdict.

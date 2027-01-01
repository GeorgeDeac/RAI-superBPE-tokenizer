# Romanian tokenizer evaluation

[Stable IDs](model-index.md) · [Overview](../reports/linguistic/README.md) · [G2](../reports/linguistic/g2.md) · [Syntax](../reports/linguistic/syntax.md) · [Diagnostics](../reports/linguistic/diagnostics.md) · [Curated gate](../reports/linguistic/gate.md)

The G2 and dependency reports compare **58 flat tokenizers and four structured X configurations**. The flat panel contains 27 packaged models, 19 experimental controls, 11 external tokenizers and a second run of Neurograf with the Romanian spelling normalizer. The diagnostics and gate tables cover the 27 packaged models and all four X configurations. Only the packaged models receive a gate verdict.

One position holds a flat ID or a complete **SuperBPE+ X** tuple with a base ID, ending, shape and mark. The X rows use the fixed, learned, adaptive and parallel configurations in that order. All four use the 96,512 base IDs of SuperBPE B Unicode. Parallel uses the adaptive tokenizer with a different prediction head, so the two rows share measurements. The tables order flat tokenizers separately. A shorter sequence can still require more bits or more computation per position.

## Reproduce the results

Run these commands from the repository root with Python 3.11 or newer. The benchmark extra provides NumPy. Neither GPU hardware nor a compiled extension is required.

```sh
python -m pip install -e ".[bench]"
python -m benchmarks.linguistic --models ro70-baseline quota-both-B-unicode --check
python -m benchmarks.linguistic --check
```

The first run selects **BPE 96k (released) · 70% Romanian · standard** and **SuperBPE B Unicode · 65% Romanian · digits + hyphens**. The second runs the 46 local flat G2 and UD configurations and all 27 packaged gate and diagnostic rows offline. Each writes four flat JSON files, four reports and an index under `out/linguistic/`. Use `--output` to change this directory. The `--check` option compares the selected flat rows and protocol metadata with the published JSON. A mismatch stops the run before writing results.

The renderer adds the four X rows whenever all packaged models are present. It reads [X coverage](../reports/structured/coverage.json) for G2, UD, prompt and number probes and [X packing and gate measurements](../reports/linguistic/x.json) for the public-document checks. Smaller runs show only the selected models. [X evaluation](x-eval.md) describes how to rebuild the Unicode coverage report. The following command independently measures packing, document integrity, layout sensitivity and paired reductions on the bundled public corpus. It verifies the ordered tuple hashes against that report, checks the published X measurements and writes `out/linguistic/x.json`.

```sh
python -m benchmarks.xlinguistic --check
```

To reproduce the external rows, place each pinned tokenizer at `external/<name>/tokenizer.json` according to [external.json](../src/rai_superbpe/external.json), observing the individual licenses. The loader verifies each checksum. **Neurograf 80k · Romanian normalization** reuses the file for **Neurograf 80k · original**. To regenerate Markdown from existing results, use the second command below.

```sh
python -m benchmarks.linguistic --external-dir external --check
python -m benchmarks.linguistic --render-only --output reports/linguistic
```

## What the measurements mean

### G2

The [G2 probes and attribution](../data/g2/README.md) include 24 paragraphs across four domains. The six paragraphs within each domain are joined with newlines. The four strings contain 704 whitespace-delimited words. Flat tokenizers use their own normalization rules. X uses the Romanian normalization of its SuperBPE B Unicode base. Automatic special tokens are disabled. Fertility is total positions divided by total words. Compression is original UTF-8 bytes divided by total positions. Both ratios weight domains by their underlying counts.

The 16 spelling controls compare complete sequences for legacy cedillas and canonically decomposed Unicode against the modern comma-below spelling. Each original string goes straight to the tokenizer. X equality requires all four fields to match. All four X configurations have **100% parity** on both controls with the default Romanian normalization. Using `normalization="literal"` preserves each spelling and gives **0% parity** on both. The [coverage report](../reports/structured/coverage.json) records the default values under `g2` and only the differing literal metrics under `g2.literal_changes`.

Diacritic stripping measures the relative change in the full paragraph position count. The 20 minimal pairs measure distinct encodings. These tests cannot establish whether a model understands the difference in meaning.

Each of 30 clitic or hyphenated forms and 48 related word forms occurs once in a separate set of 49 sentences. Counting all overlapping positions preserves repeated byte-fallback offsets. A position can cover part of another word. The first-ID sharing field counts four-form groups with at most two distinct initial IDs or tuples. It is a segmentation heuristic and can increase when an encoder splits more words. Context and isolated values are reported separately.

### Dependencies and sliding windows

The [Romanian-RRT treebank](../data/ud/README.md) is bundled under CC BY-SA 4.0. Train, development and test are pooled for descriptive statistics. There is no model fitting here. The parser reconstructs sentences from integer CoNLL-U word rows and `SpaceAfter=No`. It skips multiword headers, empty nodes and root arcs. In this revision there are 9,524 sentences, 218,464 syntactic words and 208,940 arcs.

Offsets refer to the original sentence in both modes. G2 uses X’s `encode_with_offsets` and UD uses `encode_batch_with_offsets`. The evaluator checks the returned tuples against ordinary encoding and verifies each span against the outer character offsets of its consecutive B pieces. The check includes repeated offsets for fragments of a UTF-8 character. Normalization changes one UD sentence. Literal encoding adds two positions for B and each X variant, with the same dependency-distance statistics.

Every word maps to its first and last overlapping positions. Distance is the largest index minus the smallest across both endpoints. A dependency fits a single causal window of width W exactly when its distance is **less than W**, since W includes the current position. The JSON gives exact misses alongside rounded coverage for windows 16 to 512, overall and by relation family. Percentiles use the nearest index to `p × (n − 1)` with p in [0, 1]. Sentences per 256 positions is 256 divided by the unrounded mean length.

Hyphens flanked by letters are counted separately inside and between syntactic words. A crossing requires one position to span both letters. Shorter distances and more shared positions describe the input representation. Selecting an attention window still requires tests on the model and longer contexts.

### Merge verification and robustness

For each flat SuperBPE model, the benchmark independently expands full-budget BPE parent IDs down to the stage-one cutoff. It verifies those IDs against both direct stage-one encoding and expansion of the final IDs on every public document. A heap replays the lowest-ranked pair with leftmost tie breaking on the first 32 documents of each domain. The learned phrase rules obey the training exclusions. For B Unicode the audit separately checks that the 512 additional rules join incomplete UTF-8 fragments into complete text. For B Reuse it replays the two-token replacements after the ranked merges.

An occurrence of a final token containing k stage-one pieces saves k − 1 IDs. The across-word category requires a letter on each side of whitespace inside that token. The histogram must account for the entire reduction from stage one. A full-size BPE parent has more ordinary BPE rules than the truncated first stage, so the net gain against that parent can be smaller.

X starts from the final IDs of **SuperBPE B Unicode · 65% Romanian · digits + hyphens**. Its packing step has no ranked pair rules. A tuple covering k B IDs saves k − 1 positions. The packing histogram counts spans with k ≥ 2 and reconciles their savings with the reduction from 2,240,189 B Unicode IDs. The five most frequent packed tuples and the number of distinct packed types cover only these spans. Modified positions include every nonzero ending, shape or mark, even for one-to-one rewrites.

The prefix test shuffles the public documents with seed 77. For each boundary type it takes the first eligible match per document, up to 500. It compares a prefix of at most 120 characters to the same prefix extended by 40 characters. Rollback counts positions after the longest exact shared prefix. A change to any tuple field counts as a change to that position. Reuse pools only the five short append groups. The extended streaming sample is separate.

Numeric checks use 500 copy and 500 addition templates from seed 30, including zero-padded digit strings. Every text must round-trip. Flat SuperBPE must preserve stage-one digit grouping and X must preserve the B digit groups in its base fields. The literal-control check encodes all 128 control strings together as ordinary content.

### Curated gate

The gate uses the 3,126 [public documents](../data/public/LICENSE) after package normalization, in Wikipedia, legal, books order. It reads [pinned per-document reference counts](../data/g2/README.md) so external tokenizer files are optional. A packaged model must use at least 20% fewer flat IDs than **each** of Llama 3 8B, Gemma 3 4B and EuroLLM 9B on the pooled documents. Each domain must preserve diacritics and round-trip exactly. The local check also rejects reserved control IDs in ordinary text. Additional web and English holdouts are outside this curated decision.

X receives the same integrity checks, including the control check on each base ID. The audit compares the tuples returned by the default batch encoder with the packing of the matching B IDs, then checks the ordered tuple hashes against X coverage. Its rows compare positions with the reference lengths. Each position also carries three modifier fields, so the flat-ID gate verdict is left blank (—). X rows do not enter the pass count.

Reduction is `1 − sum(candidate) / sum(reference)`. For each comparison, Python's seeded random generator draws 1,000 paired document resamples with replacement, using seed 0. The lower and upper endpoints are sorted zero-based indices 24 and 974. The threshold uses the point estimate. Each result also includes an independent measurement after collapsing runs of spaces, tabs or nonbreaking spaces. This layout check has no effect on the verdict.

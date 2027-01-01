# Tokenizer names and stable IDs

Use the ID column for commands, artifact paths and saved JSON keys. The 28 package entries load with `load(id)`. Historical controls live in `data/controls`. See [sources](../THIRD_PARTY.md) for external references. Both Neurograf variants use one file.

The BPE reference and the SuperBPE default are different tokenizers. **BPE 96k (released) · 70% Romanian · standard** is the reference for savings. **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens** loads by default. Use **BPE 96k · 65% Romanian · digits + hyphens** to compare the default with its own single-stage parent.

Three extensions share the 96k SuperBPE B fit. **SuperBPE B Reuse** keeps all 96,000 IDs. **SuperBPE B Unicode** appends 512 IDs for a total of 96,512. **SuperBPE B Unicode + regional** adds 1,280 Unicode rules and 512 regional merges for a total of 98,304. Its 65% Romanian label describes the base fit. The final 512 merges use a [separate Wikipedia sample](training-data.md#regional-pair-training). See the [document counts](../reports/comparison.md#coverage-variants-of-superbpe-b) and [translation counts](../reports/parallel/README.md#how-the-coverage-variants-compare-with-superbpe-b).

| Tokenizer | Stable ID | Source |
| --- | ---: | ---: |
| SuperBPE A · 65% Romanian · digits + hyphens | `quota-both-A` | Package |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | `quota-both-B-unicode-regional` | Package |
| SuperBPE A · 70% Romanian · digits + hyphens | `ro70-both-A` | Package |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | `quota-both-B-unicode` | Package |
| SuperBPE B · 65% Romanian · digits + hyphens | `quota-both-B` | Package |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | `quota-both-B-reuse` | Package |
| SuperBPE B · 70% Romanian · digits + hyphens | `ro70-both-B` | Package |
| SuperBPE C · 65% Romanian · digits + hyphens | `quota-both-C` | Package |
| SuperBPE C · 70% Romanian · digits + hyphens | `ro70-both-C` | Package |
| SuperBPE A · 65% Romanian · standard | `quota-baseline-A` | Package |
| SuperBPE A · 70% Romanian · standard | `ro70-baseline-A` | Package |
| SuperBPE B · 70% Romanian · standard | `ro70-baseline-B` | Package |
| SuperBPE B · 65% Romanian · standard | `quota-baseline-B` | Package |
| SuperBPE C · 65% Romanian · standard | `quota-baseline-C` | Package |
| SuperBPE C · 70% Romanian · standard | `ro70-baseline-C` | Package |
| BPE 96k · 65% Romanian · digits + hyphens | `quota-both` | Package |
| BPE 96k · 70% Romanian · digits + hyphens | `ro70-both` | Package |
| BPE 96k · 65% Romanian · digits | `quota-digits` | Package |
| BPE 96k · 70% Romanian · digits | `ro70-digits` | Package |
| BPE 128k · 70% Romanian · standard | `bpe-128k-ro70` | Package |
| BPE 128k · 47.5% Romanian · standard | `bpe-128k-ro48` | Package |
| Early BPE 128k · 70% Romanian · standard | `early-bpe-128k-ro70` | Historical |
| BPE 96k · 65% Romanian · hyphens | `quota-hyphen` | Package |
| BPE 96k · 70% Romanian · hyphens | `ro70-hyphen` | Package |
| Early BPE 128k · 47.5% Romanian · standard | `early-bpe-128k-ro48` | Historical |
| BPE 96k · 65% Romanian · standard | `quota-baseline` | Package |
| BPE 96k (released) · 70% Romanian · standard | `ro70-baseline` | Package |
| BPE 96k · 47.5% Romanian · standard | `bpe-96k-ro48` | Package |
| Early BPE 96k · 70% Romanian · standard | `early-bpe-96k-ro70` | Historical |
| Early BPE 96k · 47.5% Romanian · standard | `early-bpe-96k-ro48` | Historical |
| BPE 64k · 70% Romanian · standard | `bpe-64k-ro70` | Package |
| Early BPE 64k · 70% Romanian · standard | `early-bpe-64k-ro70` | Historical |
| BPE 64k · 47.5% Romanian · standard | `bpe-64k-ro48` | Package |
| Early BPE 64k · 47.5% Romanian · standard | `early-bpe-64k-ro48` | Historical |
| Salamandra 2B | `salamandra-2b-256k` | External |
| Pilot BPE 96k · Wikipedia · digits + hyphens | `pilot-96k-both` | Historical |
| Pilot BPE 96k · Wikipedia · digits | `pilot-96k-digits` | Historical |
| Lab BPE 64,512 · 5% stripped copies | `lab-bpe-64k-aug5` | Historical |
| Pilot BPE 96k · Wikipedia · hyphens | `pilot-96k-hyphen` | Historical |
| Neurograf 80k · original | `neurograf-80k` | External |
| Neurograf 80k · Romanian normalization | `neurograf-80k-mapped` | External |
| Pilot BPE 96k · Wikipedia · standard | `pilot-96k-baseline` | Historical |
| Lab Unigram 32,768 · 5% stripped copies | `lab-unigram-32k-aug5` | Historical |
| Lab BPE 32,768 · full Wikipedia refit | `lab-rowiki-bpe32k` | Historical |
| RAI Lab 300M · released BPE 32,768 | `rai-300m-bpe-32k` | External |
| Lab BPE 32,768 · no augmentation | `lab-bpe-32k-noaug` | Historical |
| Lab BPE 32,768 · 5% stripped copies | `lab-bpe-32k-aug5` | Historical |
| Pilot BPE 32k · Wikipedia · digits + hyphens | `pilot-32k-both` | Historical |
| RoGemma 2 9B · OpenLLM-Ro | `gemma-2-256k` | External |
| Pilot BPE 32k · Wikipedia · digits | `pilot-32k-digits` | Historical |
| Gemma 3 4B | `gemma-3-4b-pt` | External |
| EuroLLM 9B | `eurollm-9b` | External |
| Pilot BPE 32k · Wikipedia · hyphens | `pilot-32k-hyphen` | Historical |
| Pilot BPE 32k · Wikipedia · standard | `pilot-32k-baseline` | Historical |
| Mistral Nemo · Tekken | `mistral-tekken-131k` | External |
| Llama 3 8B | `llama-3-8b` | External |
| RoLlama 3.1 8B · OpenLLM-Ro | `llama-3.1-128k` | External |
| Qwen 2.5 7B | `qwen2.5-7b` | External |
| Qwen 3 8B | `qwen3-152k` | External |

## Additional paired references

These 9 references expand the 59-row document study to [68 bilingual configurations](../reports/parallel/README.md). Use these IDs with `python -m benchmarks.parallel --models`. See the [source lock](../data/parallel.json) for exact revisions.

| Tokenizer | Stable ID |
| --- | ---: |
| Amazon Ergo | `ergo` |
| Gemma 4 31B IT | `gemma4` |
| Qwen4 35B A3B · compat | `qwen4` |
| NemoChonk Nano 95B A7B Preview | `mistral5` |
| Inkling 2 Mini | `inkling` |
| GLM 5.4 | `glm54` |
| DeepSeek V4.1 Flash | `deepseek` |
| Kimi K3.1 Pro | `kimi` |
| OpenAI o200k_base | `o200k` |

## Language-model run keys

[The loss chart](../reports/experiments.md#language-model-screen) separates the tokenizer from the embedding initialization. Each run key has two seeds, 42 and 73. The archive adds `-BPE` to parent IDs and `-composed` to eight runs that change the embedding initialization. Use the plain tokenizer ID for encoding. The released BPE also accepts `bpe-96k-ro70`.

| Tokenizer | Embeddings | Archived key |
| --- | ---: | ---: |
| BPE 96k · 70% Romanian · digits + hyphens | Random | `ro70-both-BPE` |
| SuperBPE A · 70% Romanian · digits + hyphens | Random | `ro70-both-A` |
| SuperBPE A · 70% Romanian · digits + hyphens | Composed | `ro70-both-A-composed` |
| SuperBPE B · 70% Romanian · digits + hyphens | Random | `ro70-both-B` |
| SuperBPE B · 70% Romanian · digits + hyphens | Composed | `ro70-both-B-composed` |
| SuperBPE C · 70% Romanian · digits + hyphens | Random | `ro70-both-C` |
| SuperBPE C · 70% Romanian · digits + hyphens | Composed | `ro70-both-C-composed` |
| BPE 96k (released) · 70% Romanian · standard | Random | `ro70-baseline-BPE` |
| SuperBPE A · 70% Romanian · standard | Random | `ro70-baseline-A` |
| SuperBPE B · 70% Romanian · standard | Random | `ro70-baseline-B` |
| SuperBPE C · 70% Romanian · standard | Random | `ro70-baseline-C` |
| BPE 96k · 65% Romanian · digits + hyphens | Random | `quota-both-BPE` |
| SuperBPE A · 65% Romanian · digits + hyphens | Random | `quota-both-A` |
| SuperBPE A · 65% Romanian · digits + hyphens | Composed | `quota-both-A-composed` |
| SuperBPE B · 65% Romanian · digits + hyphens | Random | `quota-both-B` |
| SuperBPE B · 65% Romanian · digits + hyphens | Composed | `quota-both-B-composed` |
| SuperBPE C · 65% Romanian · digits + hyphens | Random | `quota-both-C` |
| SuperBPE C · 65% Romanian · digits + hyphens | Composed | `quota-both-C-composed` |
| BPE 96k · 65% Romanian · standard | Random | `quota-baseline-BPE` |
| SuperBPE A · 65% Romanian · standard | Random | `quota-baseline-A` |
| SuperBPE B · 65% Romanian · standard | Random | `quota-baseline-B` |
| SuperBPE C · 65% Romanian · standard | Random | `quota-baseline-C` |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | Random | `quota-both-B-reuse` |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | Composed | `quota-both-B-reuse-composed` |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | Random | `quota-both-B-unicode` |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | Composed | `quota-both-B-unicode-composed` |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | Random | `quota-both-B-unicode-regional` |
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | Composed | `quota-both-B-unicode-regional-composed` |

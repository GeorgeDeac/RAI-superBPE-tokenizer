# Sources, attribution and distribution

The primary [license](LICENSE) is Apache 2.0. Preserve the [notice](NOTICE). A Git checkout also contains data under separate terms. The [source lock](data/sources.json) records repository and artifact revisions. The [training data guide](docs/training-data.md#source-datasets) and [input record](data/training.json) distinguish observed dataset versions from the original unpinned streams. The five base training corpora and the separate regional Wikipedia sample remain external. Consult their database, packaging and underlying content terms before reuse.

| Material | Origin and changes | Terms |
|---|---|---|
| RAI controls, split rules, normalization, ChatML template, released BPE, 64k/128k controls and historical recipes | [pax-k/rai](https://github.com/pax-k/rai/tree/16431bd151066d091f3fdf2b36875141c19779f5) and [RAI tokenizer demo](https://huggingface.co/spaces/rai-llm/rai-tokenizer-demo/tree/7ee5d9b55265ee5c731c4edc4888971a9ea621c7). Training and evaluation adapted to one package with new split variants, stage-two learning and streaming. The Transformers adapter uses a modified template to separate trusted controls from literal content. | Apache 2.0, Copyright 2026–2027 rai contributors |
| G2 probes, syntax analysis, reference models and hardware benchmarks | [ursuciprian/rai-lab](https://github.com/ursuciprian/rai-lab/tree/e4485c861e30e808355e2a3860c5dc68e41a0b99). Extracted fixtures and adapted the harnesses for explicit controls, contextual forms, configuration selection and paired scoring. | [Apache 2.0](data/g2/LICENSE) |
| RAI108 | [ursuciprian/rai-diacritics-108](https://huggingface.co/datasets/ursuciprian/rai-diacritics-108/tree/373d9a9c518624bf33efd90c04e20ca8c3d2a75f), unchanged [108 examples](data/rai108/test.jsonl). | [Apache 2.0](data/rai108/LICENSE) |
| Regional vocabulary training | [Wikimedia Wikipedia, November 2023](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa). The last 512 merges use [excerpts from 325 articles across six editions](docs/training-data.md#regional-pair-training). | Wikipedia contributors. [Source terms and attribution](docs/regional.md#data-licensing-and-exclusions) |
| Public Wikipedia, books and legal | [RAI held-out sets](https://github.com/pax-k/rai/tree/16431bd151066d091f3fdf2b36875141c19779f5/eval/tokenizer), unchanged. Romanian Wikipedia and Wikisource contributors. [Manifest](data/public/manifest.json) | [CC BY-SA 4.0](data/public/LICENSE) |
| Romanian Reference Trees | [UD Romanian-RRT](data/ud/README.md), unchanged after decompression. Full acknowledgments in [TREEBANK.md](data/ud/TREEBANK.md). | [CC BY-SA 4.0](data/ud/LICENSE.txt) |
| Additional tokenizer fits | [19 controls](data/controls/README.md). Historical RAI models reconstructed from source. Lab and pilot artifacts independently fitted from Romanian Wikipedia. | Apache 2.0 for early RAI fits. CC BY-SA 4.0 for Wikipedia-derived Lab and pilot controls. |

The [model index](docs/model-index.md) maps the display names in the reports to stable IDs. The tokenizer wheel contains the 28 [bundled tokenizers](src/rai_superbpe/models/) and their [verification hashes](src/rai_superbpe/checksums.json). Evaluation data, historical controls and reports live in the source checkout. The full web, English, code, maths and Wikipedia training dumps, original neural checkpoints, compiler outputs, caches and external tokenizer JSONs are excluded. Consult each source’s current terms before obtaining or redistributing those artifacts.

## External references

[external.json](src/rai_superbpe/external.json) records the exact file URLs and SHA-256 digests. The license hints describe metadata at the time of collection. Base-model terms may still apply. The loader reads local Tokenizers JSON only and never executes model repository code. To rerun all rows, obtain each authorized JSON and place it in `external/<key>/tokenizer.json`. No secret or token belongs in Git.

| Tokenizer | Stable ID | Identity |
|---|---|---|
| Neurograf 80k · original | `neurograf-80k` | [Neurograf 160M Base](https://huggingface.co/Neurograf/Neurograf-160M-Base), converted by RAI to a Tokenizers JSON for comparison |
| Neurograf 80k · Romanian normalization | `neurograf-80k-mapped` | Same local file with NFC and Romanian cedilla substitution enabled for the probes |
| RAI Lab 300M · released BPE 32,768 | `rai-300m-bpe-32k` | [ursuciprian/rai-300m-ro-base](https://huggingface.co/ursuciprian/rai-300m-ro-base), released Wikipedia tokenizer |
| Llama 3 8B | `llama-3-8b` | [NousResearch/Meta-Llama-3-8B](https://huggingface.co/NousResearch/Meta-Llama-3-8B) |
| RoLlama 3.1 8B · OpenLLM-Ro | `llama-3.1-128k` | [OpenLLM-Ro/RoLlama3.1-8b-Instruct](https://huggingface.co/OpenLLM-Ro/RoLlama3.1-8b-Instruct) |
| RoGemma 2 9B · OpenLLM-Ro | `gemma-2-256k` | [OpenLLM-Ro/RoGemma2-9b-Instruct](https://huggingface.co/OpenLLM-Ro/RoGemma2-9b-Instruct) |
| Gemma 3 4B | `gemma-3-4b-pt` | [axolotl-mirrors/gemma-3-4b-pt](https://huggingface.co/axolotl-mirrors/gemma-3-4b-pt) |
| Mistral Nemo · Tekken | `mistral-tekken-131k` | [mistralai/Mistral-Nemo-Base-2407](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407), Tokenizers export |
| Qwen 2.5 7B | `qwen2.5-7b` | [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) |
| Qwen 3 8B | `qwen3-152k` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| Salamandra 2B | `salamandra-2b-256k` | [BSC-LT/salamandra-2b](https://huggingface.co/BSC-LT/salamandra-2b) |
| EuroLLM 9B | `eurollm-9b` | [utter-project/EuroLLM-9B](https://modelscope.cn/models/utter-project/EuroLLM-9B), ModelScope snapshot |

The Llama pair and Qwen pair each yield tied public counts. The two Neurograf policies see pre-normalized public input. The released RAI Lab 300M tokenizer shares all learned IDs and merges with Lab BPE 32,768 · full Wikipedia refit (`lab-rowiki-bpe32k`). Its post-processor differs. A row is a configuration, so these ties do not represent independent replications.

## Parallel corpora and additional references

The [bilingual report](reports/parallel/README.md) includes token counts and numeric summaries. Obtain the translations separately under the applicable upstream terms. [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Consult the [WMT16 translation task](https://www.statmt.org/wmt16/translation-task.html) for the newstest2016 data and source information. This repository excludes those archives and the external tokenizer files.

The [parallel lock](data/parallel.json) gives the exact input URLs, digests and license hints. The study also uses the original Neurograf and Llama 3 files above and RAI BPE 128k. The community figure abbreviates several tokenizer families. These are the specific files used for the nine additional comparisons.

| Reference | ID | Upstream tokenizer |
|---|---|---|
| Amazon Ergo | `ergo` | [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) |
| Gemma 4 31B IT | `gemma4` | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) |
| Qwen4 35B A3B · compat | `qwen4` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), compatibility export |
| OpenAI o200k_base | `o200k` | [tiktoken](https://github.com/openai/tiktoken) split pattern and OpenAI byte ranks |
| NemoChonk Nano 95B A7B Preview | `mistral5` | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), Tekken file used for the chart’s “Mistral 5 Nano” comparison |
| Inkling 2 Mini | `inkling` | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| GLM 5.4 | `glm54` | [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) |
| DeepSeek V4.1 Flash | `deepseek` | [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) |
| Kimi K3.1 Pro | `kimi` | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), ranks and statically parsed pattern |

## Shared evaluation inputs

- [FLORES+ replay](docs/flores-plus.md) records the source revisions and terms for the public bake-off comparison and the locally matched devtest texts. We publish counts and statistics. The EuroLLM-9B tokenizer file and sentence texts are excluded.
- [Romanian register pairs](data/romanian_pairs/README.md) documents the 631 synthetic pairs, external pilot and Inference Lab export. The 26 upstream pairs are fetched separately from [PR #4](https://github.com/Romanian-AI-Initiative/tokenizer-bakeoff/pull/4).
- The [technical pilot notice](data/domain/NOTICE) credits the Apache-2.0 bake-off templates, terms, evaluation sentences and adaptation scripts. The [domain experiment](docs/domain.md) documents the Wikipedia and corpus inputs. Rebuild them locally under the source terms.
- [G4 sources and method](docs/g4.md) identify the upstream pairs and archived scores used for validation. No upstream G4 prompts, generated text, base model weights or adapted model weights are distributed here.

## Software and research

The core package uses [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers). Optional dependencies include tiktoken, NumPy, Cython, PyTorch, Transformers, Safetensors, pytest and Hypothesis. See [pyproject.toml](pyproject.toml). Dependency binaries are installed separately.

[SuperBPE](https://arxiv.org/abs/2503.13423) motivates learning beyond word boundaries. [H-Net](https://arxiv.org/abs/2507.07955) appears in the [historical comparisons](reports/context/README.md). Token counts here do not benchmark language models mentioned only as architecture references.

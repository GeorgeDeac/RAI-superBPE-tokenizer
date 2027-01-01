# Training the Rai-150M architecture from scratch

[Six runs and domain scores](../reports/scratch/summary.json) · [Per-window and per-question records](../reports/scratch/scores.json.gz) · [Training](../training/scratch.py) · [Verification](../benchmarks/scratch.py)

**RAI BPE 96k had the lowest held-out loss after 256 updates.** The balanced refit improved on SuperBPE B Unicode in both seeds. It used 64 more training tokens than SuperBPE B Unicode on the same 1,571,728 bytes. This short run measures early learning. It leaves the ranking after full pretraining open.

![Original and stripped text after 256 training updates](../reports/selection/scratch.svg)

| Tokenizer | Training tokens per seed | BPB · seed 42 | BPB · seed 73 | Mean BPB ↓ | Mean BPB without diacritics ↓ |
|---|---:|---:|---:|---:|---:|
| RAI BPE 96k | 329,772 | 2.69134 | 2.69120 | **2.69127** | **2.80521** |
| SuperBPE B Unicode | 269,142 | 2.78532 | 2.77982 | 2.78257 | 2.89961 |
| SuperBPE B balanced refit | 269,206 | 2.77502 | 2.77379 | 2.77441 | 2.89065 |

| Difference on original text | Mean BPB change | Paired 95% window interval |
|---|---:|---:|
| SuperBPE B Unicode minus RAI BPE 96k | +0.09130 | +0.07862 to +0.10492 |
| SuperBPE B balanced refit minus RAI BPE 96k | +0.08314 | +0.07028 to +0.09683 |
| SuperBPE B balanced refit minus SuperBPE B Unicode | −0.00816 | −0.01061 to −0.00585 |

The largest mean improvements over SuperBPE B Unicode came from legal text (0.01492 BPB) and books (0.01250 BPB). RAI BPE had the lowest two-seed mean in all four domains. Training alone took 37–48 seconds per run, 249 seconds in total. The runs were sequential and timing varied with system load.

**Short answers did not distinguish the models.** All six runs scored 0/1,152 under both strict and accepted grading. All 6,912 generations reached the 16-token limit without a newline or EOS. Each run produced between 1 and 23 distinct decoded outputs across all questions. The shorter SuperBPE prompts saved input tokens (92,854 with the SuperBPE B balanced refit and 92,875 with SuperBPE B Unicode versus 100,579 with RAI BPE 96k per seed), but this training budget produced no usable evidence about downstream accuracy.

## What was held constant?

Each run started from the [Rai-150M-Base configuration](https://huggingface.co/rai-llm/rai-150m-base/blob/9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a/config.json). We checked its SHA-256 and constructed a fresh `Qwen3ForCausalLM` with random weights. We loaded no pretrained weights and transferred no embeddings. The two seeds, 42 and 73, changed initialization alone. Within each seed, all three full initial parameter hashes matched. Each trained model had a different hash.

The decoder has 12 layers, width 1,024, 8 query heads, 4 key/value heads, 128 dimensions per head, QK normalization, a 2,816-wide SwiGLU, RoPE with θ = 500,000 and a 4,096-token context limit. The only size change from the released configuration was a shared 96,512-row tied vocabulary to accommodate both SuperBPE tokenizers. All six models had 240,414,720 parameters including 98,828,288 tied embedding parameters. RAI BPE uses the first 96,000 rows. Its remaining 512 logits were masked before softmax in training, evaluation and generation. All models used the original tokenizer IDs without alignment or composition.

The [balanced refit](../training/selection.py) kept SuperBPE B Unicode’s 80,000-entry first stage and 512 Unicode repairs. It selected 16,000 second-stage merges from a 32,000-rule pool using training evidence about survival under edits, Romanian word forms and word boundaries. The selection replaced 780 original rules. The two SuperBPE arms therefore give a closer comparison of merge selection than either comparison against RAI BPE.

We reproduced the [historical equal-byte windows](training-data.md#what-trained-the-small-language-models) and checked the ordered UTF-8 digests against the [archived inputs](../reports/experiment/proxy.json). Each model saw the same 4,096 distinct Romanian FineWeb-2 documents in the same order, one window per document. The sampler uses seed 127, caps each window at 384 UTF-8 bytes and discards a partial final character. Training windows have at least 350 bytes. Exact duplicate windows and matches to either evaluation condition are excluded. Literal tokenization had to round-trip and emit no control IDs.

Each run took 256 updates of 16 windows, or **1,571,728 training bytes**. Fused AdamW used β = (0.9, 0.95), weight decay 0.1 and global gradient norm clipping at 1. The learning rate rose linearly to 0.0004 over 16 steps, held through step 192, then fell linearly to 0.00002. We used PyTorch 2.8.0+cu126, Transformers 5.27.1, SDPA and BF16 autocast with FP32 master parameters on one RTX 3090. The optimizer minimized mean cross-entropy over content tokens in each batch. Right padding rounded each batch up to a multiple of eight positions. Token totals, padded positions and compute therefore varied even though the number of updates and input bytes matched.

## How to read the scores

The primary score is the sum of held-out negative log probabilities in bits divided by the total UTF-8 bytes. Lower BPB is better. BOS predicts the first token. We score every content token once and exclude padding and EOS. There are 64 held-out windows each from Wikipedia, books, legal text and Romanian web, totaling 93,176 bytes. The paired evaluation with Romanian diacritics stripped contains 89,483 bytes. Paired 95% intervals average the two seeds per window first, then resample the same 256 windows with replacement across tokenizers for 1,000 draws using seed 42. The intervals measure variation across sampled windows only.

For the [local G4 short-answer follow-up](g4.md#short-answers), we ran all 1,152 answerable prompts from 576 pairs with the same four worked examples. Greedy generation used BF16 weights, up to 16 output tokens, EOS stopping and suppression of the other control IDs. We graded the first line with the existing strict and accepted match rules. This probe is separate from the G4 minimal-pair task.

### Limits

The released model trained on 3 billion reference tokens from multiple sources. These short Romanian runs measure early learning on a common byte budget. They cannot establish convergence, long-context performance or the best tokenizer after full pretraining. The [earlier vocabulary-transfer results](g4.md) start from a pretrained model and answer a different question.

Tokenizer training also differed. The original 70% Romanian tokenizer sample included all 4,096 decoder training documents, while the 65% sample included 2,300. This overlap concerns decoder **training** text. The comparison between RAI BPE and SuperBPE combines changes in fitting data, split rules and vocabulary construction. Two seeds give limited evidence about run-to-run variation.

## Reproduce

Replay the published statistics on CPU from the repository root. The archive retains window bits, token and byte counts, training curves, parameter fingerprints and redacted per-question results. It excludes text, raw generations and weights.

```sh
python -m pip install -e ".[bench]"
python -m benchmarks.scratch --check
```

For fresh training, install a CUDA build of PyTorch and the LM dependencies. Supply the pinned configuration above and the [historical training and web inputs](training-data.md#verify-the-counts). The selection command builds the balanced bundle from the archived training evidence. Skip that command if the bundle already exists. The script refuses to overwrite a completed trial. Each model is trained and scored in memory.

```sh
python -m pip install -e ".[lm]"
python -m benchmarks.romanian_pairs build --download
python -m training.selection --out out/upgrade/refit --recipes balanced
python -m training.scratch --config ../upstream/rai-150m-base/config.json --train ../results/audit/recovery/parts/ro.jsonl --extra-domains ../results/audit/recovery/eval --candidate out/upgrade/refit/balanced --out out/scratch-replay
python -m benchmarks.scratch --source out/scratch-replay --train ../results/audit/recovery/parts/ro.jsonl --extra-domains ../results/audit/recovery/eval --candidate out/upgrade/refit/balanced --out out/scratch-report
python -m benchmarks.scratch --check --out out/scratch-report
```

Passing `--source` regrades the raw generations before redaction. Adding `--train` and `--extra-domains` reconstructs the ordered windows and checks batch, evaluation and prompt lengths using portable encoders. A new GPU run can differ numerically, including timing and final weight hashes. The figures in the archive refer to the measured runs only.

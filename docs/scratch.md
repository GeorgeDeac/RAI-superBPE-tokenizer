# Training the Rai-150M architecture from scratch

[Eight runs and domain scores](../reports/scratch/summary.json) · [Per-window and per-question records](../reports/scratch/scores.json.gz) · [Training](../training/scratch.py) · [Verification](../benchmarks/scratch.py)

**RAI BPE 96k had the lowest held-out loss after 256 updates** at 2.68678 bits per byte (BPB). SuperBPE B Unicode + regional led the three SuperBPE tokenizers at 2.77508 BPB. It used 60,677 fewer training tokens per seed than RAI BPE 96k (18.40% fewer) on the same 1,571,728 bytes. This short run measures early learning. It leaves the ranking after full pretraining open.

![Original and stripped text after 256 training updates](../reports/selection/scratch.svg)

| Tokenizer | Training tokens per seed | BPB · seed 42 | BPB · seed 73 | Mean BPB ↓ | Mean BPB without diacritics ↓ |
|---|---:|---:|---:|---:|---:|
| RAI BPE 96k | 329,772 | 2.68748 | 2.68608 | **2.68678** | **2.79668** |
| SuperBPE B Unicode | 269,142 | 2.78828 | 2.78046 | 2.78437 | 2.90213 |
| SuperBPE B balanced refit | 269,206 | 2.79084 | 2.77740 | 2.78412 | 2.90100 |
| SuperBPE B Unicode + regional | **269,095** | 2.78245 | 2.76772 | 2.77508 | 2.89405 |

| Difference on original text | Mean BPB change | Paired 95% window interval |
|---|---:|---:|
| SuperBPE B Unicode minus RAI BPE 96k | +0.09759 | +0.08484 to +0.11157 |
| SuperBPE B balanced refit minus RAI BPE 96k | +0.09734 | +0.08487 to +0.11106 |
| SuperBPE B Unicode + regional minus RAI BPE 96k | +0.08830 | +0.07553 to +0.10238 |
| SuperBPE B balanced refit minus SuperBPE B Unicode | −0.00025 | −0.00250 to +0.00183 |
| SuperBPE B Unicode + regional minus SuperBPE B Unicode | −0.00928 | −0.01182 to −0.00666 |
| SuperBPE B Unicode + regional minus SuperBPE B balanced refit | −0.00903 | −0.01180 to −0.00638 |

RAI BPE 96k had the lowest two-seed mean in all four domains. SuperBPE B Unicode + regional improved on SuperBPE B Unicode in both seeds, with the largest mean reductions in books (0.01463 BPB) and Wikipedia (0.01108 BPB). SuperBPE B balanced refit scored worse than SuperBPE B Unicode at seed 42 and better at seed 73. Its paired interval includes zero. We computed differences before rounding the displayed means.

**Short answers did not distinguish the models.** All eight runs scored 0/1,152 under both strict and accepted grading. All 9,216 generations reached the 16-token limit without a newline or EOS. Five runs repeated one decoded output for every question. SuperBPE B Unicode + regional saved 7,724 prompt tokens per seed compared with RAI BPE 96k. The shorter inputs yielded no measurable gain in answer accuracy.

| Tokenizer | G4 input tokens per seed, including BOS | Distinct outputs · seed 42 | Distinct outputs · seed 73 |
|---|---:|---:|---:|
| RAI BPE 96k | 100,579 | 63 | 1 |
| SuperBPE B Unicode | 92,875 | 1 | 17 |
| SuperBPE B balanced refit | 92,854 | 1 | 1 |
| SuperBPE B Unicode + regional | 92,855 | 1 | 19 |

## What was held constant?

Each run started from the [Rai-150M-Base configuration](https://huggingface.co/rai-llm/rai-150m-base/blob/9f8cf0dc50568a07ee6d65f01e64c20fe9cd6a6a/config.json). We checked its SHA-256 and constructed a fresh `Qwen3ForCausalLM` with random weights. We loaded no pretrained weights and transferred no embeddings. The two seeds, 42 and 73, changed initialization alone. Within each seed, all four initial parameter hashes matched. Each trained model had a different hash.

The decoder has 12 layers, width 1,024, 8 query heads, 4 key/value heads, 128 dimensions per head, QK normalization, a 2,816-wide SwiGLU, RoPE with θ = 500,000 and a 4,096-token context limit. We sized the tied embedding table for the largest vocabulary. All eight models had **98,304 rows and 242,249,728 parameters**, including 100,663,296 tied embedding parameters. All models used the original tokenizer IDs without alignment or composition. We masked unused logits before softmax in training, evaluation and generation.

| Tokenizer | Active rows | Masked rows |
|---|---:|---:|
| RAI BPE 96k | 96,000 | 2,304 |
| SuperBPE B Unicode | 96,512 | 1,792 |
| SuperBPE B balanced refit | 96,512 | 1,792 |
| SuperBPE B Unicode + regional | 98,304 | 0 |

**SuperBPE B Unicode + regional** is the packaged v1.4.0 default. It preserves the IDs of SuperBPE B Unicode and appends 1,280 [Unicode](unicode-upgrade.md) and 512 [regional](regional.md) entries. This comparison measures the combined effect of the additional token choices and the larger active vocabulary.

Only **38 of the 1,792 appended IDs** appeared in training. Re-encoding the 4,096 windows with the portable tokenizer yielded 45 occurrences across 33 windows per seed. Some new tokens replace more than two old ones, so the net saving was 47 training tokens. The short run gives little evidence about how well a decoder could learn the new entries with more exposure.

The [SuperBPE B balanced refit](../training/selection.py) kept SuperBPE B Unicode’s 80,000-entry first stage and 512 Unicode repairs. It selected 16,000 second-stage merges from a 32,000-rule pool using training evidence about survival under edits, Romanian word forms and word boundaries. The selection replaced 780 original rules. Comparing these two 96,512-entry tokenizers isolates merge selection at a fixed vocabulary size.

We reproduced the [historical equal-byte windows](training-data.md#what-trained-the-small-language-models) and checked the ordered UTF-8 digests against the [archived inputs](../reports/experiment/proxy.json). Each model saw the same 4,096 distinct Romanian FineWeb-2 documents in the same order, one window per document. The sampler uses seed 127, caps each window at 384 UTF-8 bytes and discards a partial final character. Training windows have at least 350 bytes. Exact duplicate windows and matches to either evaluation condition are excluded. Literal tokenization had to round-trip and emit no control IDs.

Each run took 256 updates of 16 windows, or **1,571,728 training bytes**. Fused AdamW used β = (0.9, 0.95), weight decay 0.1 and global gradient norm clipping at 1. The learning rate rose linearly to 0.0004 over 16 steps, held through step 192, then fell linearly to 0.00002. We used PyTorch 2.8.0+cu126, Transformers 5.27.1, SDPA and BF16 autocast with FP32 master parameters on one RTX 3090. The optimizer minimized mean cross-entropy over content tokens in each batch. Right padding rounded each batch up to a multiple of eight positions. Token totals, padded positions and compute therefore varied even though the number of updates and input bytes matched.

Training alone took 38–41 seconds per run, 319 seconds in total. The runs were sequential and timing varied with system load.

## How to read the scores

The primary score is the sum of held-out negative log probabilities in bits divided by the total UTF-8 bytes. Lower BPB is better. BOS predicts the first token. We score every content token once and exclude padding and EOS. There are 64 held-out windows each from Wikipedia, books, legal text and Romanian web, totaling 93,176 bytes. The paired evaluation with Romanian diacritics stripped contains 89,483 bytes. Paired 95% intervals average the two seeds per window first, then resample the same 256 windows with replacement across tokenizers for 1,000 draws using seed 42. The intervals measure variation across sampled windows only.

For the [local G4 short-answer follow-up](g4.md#short-answers), we ran all 1,152 answerable prompts from 576 pairs with the same four worked examples. Greedy generation used BF16 weights, up to 16 output tokens, EOS stopping and suppression of the other control IDs. We graded the first line with the existing strict and accepted match rules. This probe is separate from the G4 minimal-pair task.

### Limits

The released model trained on 3 billion reference tokens from multiple sources. These short Romanian runs measure early learning on a common byte budget. They cannot establish convergence, long-context performance or the best tokenizer after full pretraining. The [earlier vocabulary-transfer results](g4.md) start from a pretrained model and answer a different question.

Tokenizer training also differed. The original 70% Romanian tokenizer sample included all 4,096 decoder training documents, while the 65% sample included 2,300. This overlap concerns decoder **training** text. The comparison between RAI BPE 96k and the SuperBPE tokenizers combines changes in fitting data, split rules and vocabulary construction. Two seeds give limited evidence about run-to-run variation.

The [v1.3 summary](../reports/scratch/v1.3/summary.json) and [redacted scores](../reports/scratch/v1.3/scores.json.gz) cover six earlier runs with a 96,512-row table. Increasing the shared table size changed the initial weights, so we trained fresh decoders for all four tokenizers. Use the eight current runs for paired differences.

## Reproduce

Replay the current and v1.3 statistics on CPU from the repository root. The archives retain window bits, token and byte counts, training curves, parameter fingerprints and redacted per-question results. They exclude text, raw generations and weights.

```sh
python -m pip install -e ".[bench]"
python -m benchmarks.scratch --check
```

For fresh training, install a CUDA build of PyTorch and the LM dependencies. Supply the pinned configuration above and the [historical training and web inputs](training-data.md#verify-the-counts). The selection command builds SuperBPE B balanced refit from the archived training evidence. Skip that command if the bundle already exists. The `--candidate` path selects this refit only. The other three tokenizers come from the installed package. The script refuses to overwrite a completed trial. Each model is trained and scored in memory.

```sh
python -m pip install -e ".[lm]"
python -m benchmarks.romanian_pairs build --download
python -m training.selection --out out/upgrade/refit --recipes balanced
python -m training.scratch --config ../upstream/rai-150m-base/config.json --train ../results/audit/recovery/parts/ro.jsonl --extra-domains ../results/audit/recovery/eval --candidate out/upgrade/refit/balanced --out out/scratch-replay
python -m benchmarks.scratch --source out/scratch-replay --train ../results/audit/recovery/parts/ro.jsonl --extra-domains ../results/audit/recovery/eval --candidate out/upgrade/refit/balanced --out out/scratch-report
python -m benchmarks.scratch --check --out out/scratch-report
```

Passing `--source` regrades the raw generations before redaction. Adding `--train` and `--extra-domains` reconstructs the ordered windows, checks batch, evaluation and prompt lengths using portable encoders, and counts occurrences of IDs 96,512–98,303 in training. A new GPU run can differ numerically, including timing and final weight hashes. The figures in the archive refer to the measured runs only.

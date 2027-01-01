# Reproducing the Rust evaluation

Run the [build steps](../../docs/rust-native.md) first. Use a fresh directory for exports after changing any checkpoint, wheel or model definition. Set `RAYON_NUM_THREADS=6` for the CPU timing runs. The current measurements use the Windows x86-64 build of Tokenizers 0.23.3+superbpe.2 with Python 3.12.8 and Transformers 5.27.1. The Linux workflow builds its own wheel.

## Native tokenizer

```sh
python -m pip install psutil
python -m pytest -q tests native/hf/test_superbpe.py
python -m benchmarks.rust_native --all --workers 4 --exports out/rust/exports
python -m benchmarks.rust_native --normalization literal --all --workers 2 --count 4096 --exports out/rust-literal/exports --parallel-dir out/parallel-inputs
python -m benchmarks.rust_speed --all --exports out/rust/exports --repeats 5 --output out/rust/speed.json
python -m benchmarks.rust_memory --exports out/rust/exports
python -m benchmarks.runtime streaming --stream-backend rust --models quota-both-B quota-both-B-reuse quota-both-B-unicode --extra-domains data/local/eval --out out/rust
python -m benchmarks.hf_parity --all --rust-exports out/rust/exports
python -m benchmarks.rust_report --check
```

The first benchmark command works with the bundled data. The literal run above includes the pinned FLORES and WMT archives. Omit `--parallel-dir` to use just the bundled data. Keep separate export directories for the two modes. The runner compares each export to a portable tokenizer in the same mode and requires literal decoding to reproduce its inputs exactly. Some groups, including the three public corpora, are already normalized by the dataset loader. Generated inputs include legacy cedillas and decomposed accents. Literal results default to `out/rust-literal/parity.json`. The published tables use Romanian normalization.

The streaming command also needs the pinned web data under `data/local/eval`. To reproduce the full 23 groups, pass the same optional inputs as for the [stock compiler](../native-json/README.md). The runner verifies corpus hashes and writes each result after the corresponding variant succeeds. The report generator compares input counts and stress hashes against the stock record. The `--check` command above checks the committed tables. To render a new report from local measurements, run the following with the three data directories available.

```sh
python -m benchmarks.rust_native --all --workers 4 --exports out/rust/exports --extra-domains data/local/eval --lab-wiki data/local/clean.jsonl --parallel-dir out/parallel-inputs
python -m benchmarks.rust_report --directory out/rust
```

## Normalization checks

The Romanian rerun reproduced all 3,304,896 [archived comparisons](parity.json) with zero mismatches. For all 14 configurations in both learned and aligned order, `tokenizer.json` and `tokenizer_config.json` were byte-identical to the previous exports. The new `rust_native.json` records the selected mode. A separate Transformers replay matched the public document ID digests for every configuration.

The [literal run](parity-literal.json) passed **516,740 comparisons with zero mismatches**. Each of the 14 configurations saw 32,814 inputs from 18 groups and 4,096 generated inputs. Both ID layouts passed on each input, which counts once per configuration. Both layouts also passed the 128 control checks and trusted ChatML insertion.

On the 3,126 public documents, B Unicode used 2,240,189 tokens in both modes. On the trimmed FLORES inputs, Romanian normalization used 47,976 tokens for Romanian and 45,998 for English. Literal mode used 47,978 and 46,002 respectively.

The Windows Rust library passed 222 tests. The Python suite passed 282 tests and skipped one optional Cython test. That test passed in a separate Cython build alongside the two normalization checks. The later regression test for older stock exports passed separately. The independent loader passed on all three learned-order B profiles in both modes. The throughput, memory and streaming reruns passed their output checks. The published timing tables retain the earlier measurements because the reruns shared the CPU with other evaluations.

## v1.3.0 regression coverage

- The Windows library run passed 222 tests with parity-aware BPE enabled. The isolated wheel environment passed 214 Python tests, including all 18 native integration and binding tests. The 21 skips involved optional framework or serving dependencies. A separate 31-test run with PyTorch included the runtime benchmark smoke tests and repeated the native and coverage checks. They exercise native encodings, trusted controls, pair boundaries, offsets, padding, truncation, incremental decoding, prompt rollback, aligned IDs and invalid repair rejection.
- The [standalone check](../../tools/check_rust.py) loaded, saved and reloaded the learned-order B Unicode, B Reuse and previous 96k B folders with no RAI imports or remote code. The earlier `+superbpe.1` wheel rejected the Reuse JSON. Stock Tokenizers 0.23.3 cannot load the SuperBPE model type.
- The [parity run](parity.json) covers all 28 exports. It compares normal and fast Tokenizers batches and Transformers batches in each layout with a portable reference. Both B profiles also have direct checks for every coverage rule. All 12 original fits reproduced their previous per-domain ID digests and generated-family token counts. A separate Transformers replay matched each configuration’s public document digests over 3,126 texts.
- The CPU and retained-memory numbers apply to the standalone export on this host. The Rust-backed RAI wrapper also holds the Python bundle for expansion, optional control handling and cache helpers. Its memory use differs. These runs do not establish GPU serving compatibility or model quality for the coverage profiles.

## Historical checks with the first Rust wheel

The rest of this page records the earlier `+superbpe.1` work on the original 12 fits. It predates the two coverage profiles and the v1.3.0 default. The following Linux, GPU, serving and model-training results were not repeated with the new wheel.

The [stock controls](../native-json/README.md#historical-and-generated-checks) used Tokenizers 0.23.3. We rebuilt the offline refinement program from all 12 vocabularies and reproduced the saved rules byte for byte. The early split and merge experiments, historical compiler checks and generated stress results reproduced the published numbers. All 12 Rust variants used the same stress strings, with no verifier in the execution path. The previous B export measured 7,344,298 bytes for the standalone JSON.

### Earlier regression coverage

- The original 190 repository tests passed in the unchanged environment. **All 199 tests passed** with the Rust build, including seven RAI integration checks and the two independent binding tests. This run included the optional tensor, ONNX, Datasets, Trainer and serving dependencies.
- Rust library checks with the parity-aware BPE feature passed on Windows and Linux (221 tests per platform). The Linux Tokenizers `make test` target passed 260 tests including documentation, with three ignored by upstream. The Python binding and serialization suite passed 176 upstream cases with `RUN_SLOW=1`, plus two binding tests included in the contribution patch. These suites overlap.
- The [public and linguistic comparisons](../comparison.md) and extended-domain checks matched the published data. The [paired RO–EN runs](../parallel/README.md) reproduced the 65-tokenizer comparison, spacing checks, vocabulary sweep and paired statistics. We reran the [CPU, streaming, CUDA and model projections](../../docs/benchmarks.md) and the existing adapter and JSON timing suites. Timings depend on the machine and other workloads.
- The wheel and source distribution passed strict Twine checks. The installed package loaded all 12 existing Hub checkpoints online and offline. Those snapshots use the standard RAI adapter. A separate clean-environment check loaded, decoded, saved and reloaded the new B export without the RAI package.
- The [Transformers parity runner](../../benchmarks/hf_parity.py) replayed the 3,126 public documents with the original Python adapter, fast export and registered fast class. The commands below now select all 14 configurations. The table records the earlier 12-fit run.

```sh
python -m benchmarks.hf_parity --all --engine vllm --rust-exports out/rust/exports
python -m benchmarks.hf_parity --all --engine sglang --rust-exports out/rust/exports
```

### Serving checks

| Linux environment | Transformers | Standard fast adapter | Rust export with remote code disabled | Reused prefix |
|---|---|---|---|---:|
| vLLM 0.36.0 | 5.27.1 | 12 / 12 | 12 / 12 | 256 tokens |
| SGLang 1.0.1 | 5.19.0 | 12 / 12 | 12 / 12 | 268 tokens |

Both engine loaders reproduced the public document ID digests and decoded every document. The Rust runs also checked all 128 control spellings through the engine loaders. Each isolated environment first used its stock Tokenizers wheel (0.23.3 for vLLM, 0.23.2 for SGLang), then installed the local Linux wheel with `--no-deps`. The loaders can log model-configuration probes for a tokenizer-only folder. The parity checks verify which model actually loaded.

The [live GPU tests](../../benchmarks/serve_check.py) ran separately against the scripted fixture with token-ID input and the existing RAI gateway. Both passed text and chat completions, reasoning, tools, server-sent events and corrected-prefix reuse. Prefix reuse is a property of that serving test. These measurements do not benchmark native Rust prompt streaming or end-to-end inference latency.

### Earlier model training rerun

The existing [44 proxy training runs](../experiments.md) use the original tokenizer pipeline. Their role here is to check the earlier results independently of the Rust export. All 22 configurations used the same two seeds, input hashes, token counts and padded positions as the [saved experiment](../experiment/proxy.json). Of the 44 trained model checkpoints, 39 reproduced the same SHA-256. Five changed, four also differed on auxiliary probes. The largest absolute change in a two-seed mean was 0.00243 bits per byte. [Changed checkpoints and measurements](proxy-changes.json)

This rerun does not establish a model-quality gain from changing tokenizer implementations. The Rust benchmark compares token IDs on identical text. It leaves the model weights and the tokenizer training recipe unchanged.

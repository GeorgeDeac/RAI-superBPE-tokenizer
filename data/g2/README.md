# Romanian linguistic probes and gate counts

## G2

[probes.json](probes.json) contains the Romanian paragraphs, legacy spelling controls, clitic forms, inflection groups and minimal pairs from the [RAI Lab G2 tokenizer evaluation](https://github.com/ursuciprian/rai-lab/blob/e4485c861e30e808355e2a3860c5dc68e41a0b99/benchmarks/ro_tokenizer_bakeoff_g2.py), under [Apache 2.0](LICENSE). The text lists were extracted as JSON. The revised evaluation adds 49 Romanian sentences covering the same 78 forms exactly once. These sentences are separate from the 24 domain paragraphs.

The [G2 evaluator](../../benchmarks/g2.py) and [syntax evaluator](../../benchmarks/syntax.py) adapt that evaluation and [RAI Lab's UD analysis](https://github.com/ursuciprian/rai-lab/blob/e4485c861e30e808355e2a3860c5dc68e41a0b99/benchmarks/ro_ud_swa_analysis.py) for local tokenizers, content-only IDs, contextual offsets and checked local data. The treebank has its [own license](../ud/README.md).

## Paired gate counts

[gate_counts.json](gate_counts.json) stores measured token counts per document for three reference tokenizers, **Llama 3 8B**, **Gemma 3 4B** and **EuroLLM 9B**. The [model index](../../docs/model-index.md) lists the exact IDs for these names. It contains no tokenizer weights or text. The [gate](../../benchmarks/gate.py) adapts the [RAI tokenizer gate](https://github.com/pax-k/rai/blob/16431bd151066d091f3fdf2b36875141c19779f5/src/rai/tokenizer_gate.py) (Apache 2.0) to the three [public corpora](../public/LICENSE). See [external.json](../../src/rai_superbpe/external.json) for the exact tokenizer sources and checksums.

Each array follows the input JSONL file order. The original and whitespace-collapsed arrays are paired. Each normalized corpus digest covers its UTF-8 documents joined by a single zero byte. Model SHA-256 values refer to the unmodified tokenizer JSON files.

To remeasure the three arrays from the repository root with locally supplied reference tokenizers, run `python -m benchmarks.gate --external-dir external --output gate_counts.check.json`. The output should be byte-identical to the checked-in file. See [methods](../../docs/linguistic.md) for directory layout and interpretation.

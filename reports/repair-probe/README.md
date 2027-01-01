# Emoji stress test with and without repair

**Diagnostic only.** The forced arm reserves 28 of 1,280 slots for the 14 missing characters in the test alphabet, bare and after a space. Each variant keeps 512 regional slots. The forced arm is discarded after scoring.

![Partial-token counts on clean and edited passages](seeds.svg)

The cells below show partial tokens / all tokens. The same 288 clean passages are reused. Seeds change the edit sites and replacements. They do not add independent documents.

| Tokenizer | Repair | Clean | Seed 7242 | Seed 31017 | Seed 20844 |
|---|---|---:|---:|---:|---:|
| SuperBPE B Unicode + regional | Off | 22 / 47,863 | 814 / 52,070 | 830 / 52,149 | 852 / 52,154 |
| SuperBPE B Unicode + regional | On | 0 / 47,863 | 792 / 52,070 | 808 / 52,149 | 830 / 52,154 |
| SuperBPE B optimized + regional | Off | 22 / 47,863 | 814 / 52,070 | 830 / 52,149 | 852 / 52,154 |
| SuperBPE B optimized + regional | On | 0 / 47,863 | 792 / 52,070 | 808 / 52,149 | 830 / 52,154 |
| SuperBPE B forced emoji diagnostic | Off | 22 / 47,863 | 22 / 51,674 | 22 / 51,745 | 22 / 51,739 |
| SuperBPE B forced emoji diagnostic | On | 0 / 47,863 | 0 / 51,674 | 0 / 51,745 | 0 / 51,739 |

Repair handles the 22 fragments in the clean passages. The forced allocation handles the inserted emoji. See [outside-alphabet results](../optimized-unicode/README.md) for what happens on other Unicode 16 emoji and [counts and input hashes](counts.json) for each trial.

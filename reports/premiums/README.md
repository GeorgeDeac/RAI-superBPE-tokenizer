# Byte and token premiums on FLORES-200

[All 204 variants](languages.md) · [Language CSV](premiums.csv) · [Script CSV](scripts.csv) · [Intervals and totals](summary.json) · [Method and replay](../../docs/premiums.md)

Romanian takes **18.82% more UTF-8 bytes** than English for the same 2,009 sentences (305,821 vs 257,386). With the v1.4 default, **SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens**, it takes **4.29% more tokens** (47,965 vs 45,994). That works out to **12.23% fewer tokens per byte**.

Divide the translation’s total input bytes by English bytes for the **byte premium**. Do the same with content tokens for the **token premium**, using each tokenizer’s own English total. Dividing the second ratio by the first gives **relative tokens per byte**. At 1× the rates match.

![Byte and token ratios for Romanian and five regional languages](regional.svg)

## Romanian and the five other languages in the regional fit

The first three ratios compare translations with English under the default. The last column compares absolute counts on each language with **SuperBPE B Unicode · 65% Romanian · digits + hyphens**. The default adds both [Unicode coverage and regional merges](../../docs/regional.md). Brackets give pointwise 95% intervals from 10,000 paired resamples of 562 source articles.

| Language | Byte premium | Token premium | Relative tokens/byte | Tokens saved vs previous profile |
|---|---:|---:|---:|---:|
| Romanian | 1.188× [1.181, 1.195] | 1.043× [1.037, 1.049] | 0.878× [0.872, 0.883] | 0.023% [0.008, 0.040] |
| English | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | 0.009% [0.000, 0.020] |
| German | 1.186× [1.179, 1.193] | 2.168× [2.144, 2.192] | 1.828× [1.811, 1.844] | 6.827% [6.656, 7.000] |
| Hungarian | 1.156× [1.148, 1.164] | 2.504× [2.473, 2.533] | 2.166× [2.144, 2.187] | 10.835% [10.640, 11.029] |
| Ukrainian | 1.870× [1.858, 1.882] | 3.250× [3.215, 3.284] | 1.738× [1.721, 1.754] | 18.699% [18.516, 18.879] |
| Bulgarian | 1.895× [1.884, 1.907] | 3.076× [3.042, 3.109] | 1.623× [1.608, 1.637] | 16.760% [16.594, 16.925] |
| Serbian Cyrillic | 1.804× [1.794, 1.815] | 3.094× [3.062, 3.125] | 1.715× [1.699, 1.730] | 21.141% [20.981, 21.299] |

German and Romanian differ by only 527 input bytes, yet German uses 2.08× as many tokens. The biggest saving among these languages is on Serbian Cyrillic. Even there, the default still needs over three tokens for each English token on average.

## Romanian counts and multilingual coverage

The default uses the fewest tokens on both Romanian and English in this panel. **Gemma 4 31B IT** uses the fewest overall (20,639,725). **OpenAI o200k_base** is shortest on the most variants (87 of 204). The chart compares those two references with the default. Romanian is the only non-English point below the default’s equal-rate line.

![Byte and token premiums for the default and two external leaders](premiums.svg)

**Neurograf 80k · original** uses the fewest Romanian tokens among external references. Its Romanian token premium is 0.873× because English takes 67,941 tokens. The default still uses 19.09% fewer Romanian tokens. Compare both totals.

Rows are ordered by Romanian tokens. The median gives each of the 203 non-English variants one vote. The last column counts the variants among all 204 with the fewest tokens, including ties.

| Tokenizer | RO tokens | EN tokens | RO token premium | RO relative tokens/byte | Median token premium | Shortest |
|---|---:|---:|---:|---:|---:|---:|
| SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens | 47,965 | 45,994 | 1.043× | 0.878× | 2.673× | 2 |
| SuperBPE B Unicode · 65% Romanian · digits + hyphens | 47,976 | 45,998 | 1.043× | 0.878× | 2.712× | 0 |
| SuperBPE B · 65% Romanian · digits + hyphens | 47,984 | 46,006 | 1.043× | 0.878× | 2.780× | 0 |
| SuperBPE B Reuse · 65% Romanian · digits + hyphens | 47,984 | 46,006 | 1.043× | 0.878× | 2.780× | 0 |
| Neurograf 80k · original | 59,284 | 67,941 | 0.873× | 0.734× | 1.913× | 0 |
| RAI BPE 96k (released) | 60,224 | 55,784 | 1.080× | 0.909× | 2.301× | 0 |
| RAI Lab 300M · released BPE 32,768 | 65,804 | 74,483 | 0.883× | 0.744× | 1.772× | 0 |
| Salamandra 2B | 71,070 | 57,776 | 1.230× | 1.035× | 1.924× | 36 |
| EuroLLM 9B | 80,759 | 56,342 | 1.433× | 1.206× | 1.879× | 1 |
| RoGemma 2 9B · OpenLLM-Ro | 81,973 | 52,856 | 1.551× | 1.305× | 1.861× | 23 |
| Gemma 4 31B IT | 83,210 | 52,995 | 1.570× | 1.321× | 1.838× | 42 |
| OpenAI o200k_base | 85,347 | 52,409 | 1.628× | 1.371× | 1.750× | 87 |
| Mistral Nemo · Tekken | 87,094 | 54,305 | 1.604× | 1.350× | 1.931× | 10 |
| DeepSeek V4.1 Flash | 98,001 | 52,736 | 1.858× | 1.564× | 2.074× | 3 |
| Llama 3 8B | 98,863 | 52,963 | 1.867× | 1.571× | 2.119× | 0 |
| Qwen 3 8B | 100,092 | 53,876 | 1.858× | 1.564× | 2.115× | 0 |

## How the rate varies by script

The last three columns compare tokens per byte with each tokenizer’s English rate. Each script pools its variants and repeats the English reference once per variant. Latin includes Romanian and English. The table covers every script with multiple variants. The [full table](scripts.csv) includes singletons and all 16 tokenizers.

| Script | Variants | Byte premium | Default token premium | Default rate | Gemma 4 31B IT rate | OpenAI o200k_base rate |
|---|---:|---:|---:|---:|---:|---:|
| Latin (`Latn`) | 127 | 1.124× | 2.488× | 2.215× | 1.601× | 1.548× |
| Arabic (`Arab`) | 22 | 1.638× | 4.779× | 2.917× | 1.107× | 1.135× |
| Cyrillic (`Cyrl`) | 12 | 1.914× | 3.842× | 2.007× | 1.010× | 0.914× |
| Devanagari (`Deva`) | 10 | 2.535× | 6.192× | 2.442× | 0.615× | 0.710× |
| Bengali (`Beng`) | 3 | 2.650× | 11.304× | 4.265× | 0.719× | 0.850× |
| Ethiopic (`Ethi`) | 2 | 1.741× | 8.965× | 5.151× | 1.272× | 3.388× |
| Traditional Han (`Hant`) | 2 | 0.876× | 3.303× | 3.770× | 1.258× | 1.593× |
| Hebrew (`Hebr`) | 2 | 1.667× | 4.325× | 2.594× | 1.310× | 1.051× |
| Myanmar (`Mymr`) | 2 | 3.746× | 20.386× | 5.442× | 1.005× | 1.481× |
| Tifinagh (`Tfng`) | 2 | 2.295× | 11.907× | 5.189× | 2.095× | 4.432× |
| Tibetan (`Tibt`) | 2 | 3.494× | 19.532× | 5.590× | 1.130× | 2.461× |

Across the ten Devanagari variants, translations take 2.54× the bytes of English. The same text takes 6.19× the English tokens with the default and 1.56× with Gemma 4 31B IT.

Script labels come from FLORES. The variants differ in language, translation and training exposure. These totals cannot isolate a script effect or predict model quality.

## Scope and verification

We adapt [Liang et al., TOFU, figure 5](https://arxiv.org/html/2612.35311v1) to the combined [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) dev and devtest splits. Each tokenizer sees the same trimmed sentences. We divide by input bytes before tokenizer-specific normalization. In 33 variants, the [coverage study](../coverage/domains.md) records different byte totals after normalization. The CSV files also give those ratios for the five local tokenizers. The [leaderboard](../leaderboards/domains.md) records no unknown IDs or remaining reconstruction failures on this panel after normalization. Some decoded strings differ from the input.

Run the following command from the checkout with the `[bench]` extra installed. The [replay guide](../../docs/premiums.md) also covers verification against the pinned archive.

```sh
python -m benchmarks.premiums --check
```

# Romanian surface segmentations · independent AI-assisted review

I examined all 256 rows of [forms.tsv](forms.tsv) against the [surface conventions](../../docs/morphology.md) and [scorer](../../benchmarks/morphology.py). I saw the proposed answers. This was an independent AI-assisted inspection, with no blind human annotation or adjudication. The panel remains a synthetic pilot awaiting Romanian linguistic review.

**One spelling needs a decision before reuse.** I found no unambiguous misplaced cut under the stated conventions. Several cuts depend on the intended reading or on how much internal structure the task asks a reviewer to mark.

Reviewed file SHA-256 `ec9bae55df787c6a9bcc782a4ce78f59e0cead2e04e9bc5511f78ea48dc0b597`

## Likely item selection error

**`ro236` · `port|voce`** reconstructs the supplied spelling. DOOM 3 lists *portavoce*. MDA2 records *portvoce* as a rare variant. A panel intended to test contemporary standard compounds risks testing recognition of a rare spelling here. [Dictionary entries for *portavoce* and *portvoce*](https://dexonline.ro/intrare/portavoce/44326)

For that scope I recommend `EXCLUDE` with the spelling issue in `note`. The current sheet must preserve the word. In a future revision, [`port|cuțit`](https://dexonline.ro/definitie/portcu%C8%9Bit) would preserve the `port-` pattern of `ro233`–`ro235` with a documented second constituent. Switching to `porta|voce` would change the first constituent. If rare variants are intentional, retain `ro236` and document that choice.

Rarity alone need not trigger exclusion. For `ro242` DOOM 3 explicitly lists *radioemisiune* in the sense ‘radio programme’ and marks it rare. Keep `radio|emisiune` for that reading. [DOOM 3 entries for *radioemisiune* and *radioemisie*](https://dexonline.ro/definitie/radioemisiune)

## Analyses for adjudication

These are alternatives to discuss after independent annotation. A vertical bar marks a proposed surface cut.

- **`ro093` · `che|i`.** Retain this for the plural of *cheie* ‘key’. The same spelling can be the singular noun *chei* ‘quay’, plural *cheiuri*, with no internal cut under the bare-stem rule. Record the lemma in the notes or exclude the item if context must resolve the reading. [Plural patterns for *cheie*](https://revistatransilvania.ro/wp-content/uploads/2023/11/RT8-2023-Bors.pdf#page=2) and [DEX entry for *chei*](https://dexonline.ro/definitie/chei/844943)
- **`ro156` · `hotăr|âți`.** Keep the proposed cut for *voi hotărâți* ‘you decide’. In *oameni hotărâți* ‘determined people’, the adjective *hotărât* has the masculine plural `hotărâț|i`. The same ambiguity affects `ro144` *citiți* and `ro154` *învățați*. Ask which reading each reviewer used.
- **`ro171` · `dez|gheța`.** The contrast with *îngheța* supports a visible prefix and a shared remainder. Ask whether a bound base is allowed here. The inherited verb need not have been formed by adding *dez-* to an independent modern verb. If the task requires a free base, prefer exclusion. [DEX entry for *dezgheța*](https://dexonline.ro/definitie/dezghe%C8%9Ba)
- **`ro228` · `bine|cuvântare` and `ro243` · `radio|difuzare`.** Both expose a recognizable initial element. A reviewer targeting the last derivational step could instead choose `binecuvânta|re` and `radiodifuza|re`, using the corresponding verbs as bases. Specify whether the task seeks that step or the internal compound join. [DEX on *binecuvântare*](https://dexonline.ro/definitie/binecuv%C3%A2ntare) and [MDA2 on *radiodifuzare*](https://dexonline.ro/definitie/radiodifuzare)
- **`ro231` · `primă|vară` and `ro239` · `auto|mobil`.** Ask speakers whether they identify the two parts in the modern words for ‘spring’ and ‘car’. An inherited season name and a French loan may be treated as whole lexical bases. If speakers cannot motivate the join, exclude the item from a transparent-compound set. Etymology alone cannot settle present-day segmentation. [DEX on *primăvară*](https://dexonline.ro/definitie/prim%C4%83var%C4%83) and [*automobil*](https://dexonline.ro/definitie/automobil)

## Checks across all eight groups

Each group contains 32 distinct forms. Every row reconstructs its spelling, has one role per piece and follows the proposed hyphen convention. Counts below cover each spelling once.

| Group and IDs | Cuts | What to check |
|---|---:|---|
| Bare stems `ro001`–`ro032` | 0 | Read `ro008` *pui* as a noun (‘chick’). The verb in *tu pui* invites a different analysis. Keep zero endings unmarked. |
| Singular `ro033`–`ro064` | 32 | Keep the final written vowel separate in `ro038` `cart\|e` and `ro053` `școal\|ă`. The plural may change the stem. |
| Plural `ro065`–`ro096` | 32 | Preserve observed alternations in `ro065` `braz\|i`, `ro090` `școl\|i` and `ro092` `cărț\|i`. No underlying letters need restoring. |
| Article `ro097`–`ro128` | 44 | Compare replacement in `ro105` `cas\|a` with retention of *e* in `ro110` `carte\|a`. Keep `ului` together in `ro113`–`ro116`. In `ro121`–`ro124`, each successive *i* has a role, plural then article. |
| Verb `ro129`–`ro160` | 32 | Preserve one ending block even where finer analysis is possible. For `ro143`, `cit\|i\|m` separates the theme vowel and person ending, adding a cut to the proposed `cit\|im`. |
| Derivation `ro161`–`ro192` | 34 | Compare `ro183` `frăț\|ie` and `ro188` `frăț\|esc`. Confirm that `ro192` `ne\|înțeleger\|i\|le` deliberately includes both inflectional cuts while leaving the internal nominalization whole. |
| Clitics `ro193`–`ro224` | 32 | The 16 preceding and 16 following pronouns take the hyphen with them. Preserve the whole host in `ro217` `vedeți\|-vă` even though a conjugation task could split it. |
| Compounds `ro225`–`ro256` | 36 | Confirm that combining forms qualify, *de* stands alone in `ro253`–`ro254`, and the extra cuts in `ro255` `electro\|ventil\|ului` and `ro256` `auto\|străz\|i` intentionally expose inflection. Compare `ro095` `străz\|i`. |

## Implications for scoring and human review

The 242 cuts become 484 targets across the isolated and leading-space inputs. Both contexts repeat the same linguistic decision. The scorer pools internal UTF-8 byte cuts, so longer analyses contribute more targets. Extra cuts in bare stems still reduce precision. For `ro209` `dă|-mi`, the target is byte 3. A cut only at byte 4 after the hyphen counts as one extra and one missed cut even though `joins` records success. Keep the 47 Romanian Reference Trees syntactic-word examples separate.

Changing a boundary can also change which tokenizers have all the proposed pieces in their vocabulary. Compare full-panel scores on the same revision. Each tokenizer’s covered subset can contain different words.

Give two Romanian-speaking reviewers separate `--review-sheet` exports and conventions illustrated with words outside the panel. Withhold this document, the proposed answers and tokenizer results until both sheets are complete. Ask reviewers to note the lemma, reading and competing analysis where relevant. The sheet omits category and roles, and `--check-review` reports differing segmentations and exclusions. Read notes even when the cuts agree.

Report exclusions separately, then measure exact agreement and boundary F1 between reviewers on jointly retained spellings once each. Reconcile disputes, record reasons and freeze a new revision before rescoring. Removing a row alone would violate the loader’s 32-per-group requirement.

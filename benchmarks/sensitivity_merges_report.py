"""English tables and SVG rebuilt from the aggregate merge audit."""

from rai_superbpe import DEFAULT, display_name
from rai_superbpe.names import label_for

from .figures import BLUE, GOLD, INK, MUTED, PINE, Chart
from .parallel_figures import line, whisker
from .romanian_pairs_report import TOPICS


def figure(data):
    models = data["models"]
    title = "Which learned merges survive an edit?"
    bottom = 142 + len(models) * 42
    c = Chart(
        bottom + 90,
        title,
        "Survival of all learned applications and those in unchanged spans, "
        "with 95% paired family intervals. Last column counts intact words with changed tokens.",
    )
    c.label(24, 40, title, 26, INK, 700)
    c.label(1016, 39, "RAI SuperBPE", 20, PINE, 700, "end")
    c.label(24, 70, "450 synthetic Romanian pairs   /   90 template families   /   Standard → variant", 17, MUTED)
    c.label(24, 111, "Tokenizer", 15, MUTED, 600)
    c.label(463, 111, "All merges", 15, BLUE, 650, "middle")
    c.label(724, 111, "On unchanged text", 15, PINE, 650, "middle")
    c.label(1015, 111, "Words affected", 15, GOLD, 650, "end")
    c.box(10, 142 + list(models).index(DEFAULT) * 42, 1020, 41, "#d5eee7")
    panels = [(420, 60, 85, 5, "rules_survival_pct", BLUE), (670, 90, 100, 2, "context_survival_pct", PINE)]
    for left, lo, hi, step, key, color in panels:
        for tick in range(lo, hi + 1, step):
            x = left + (tick - lo) * 153 / (hi - lo)
            line(c, x, 143, x, bottom)
            c.label(x, 135, tick, 13, MUTED, anchor="middle")
    for i, (name, model) in enumerate(models.items()):
        y = 163 + i * 42
        item = label_for(name)
        c.label(24, y - 2, item.title, 15, INK, 700 if name == DEFAULT else 600)
        c.label(24, y + 14, item.detail, 13, MUTED)
        for left, lo, hi, _, key, color in panels:
            values = model["intervals"][key]
            scale = 153 / (hi - lo)
            whisker(c, lambda v, x=left, a=lo, s=scale: x + (v - a) * s, y, values, color)
            c.label(left + 213, y + 5, f"{values[0]:.1f}%", 15, color, 650, "end")
        t = model["totals"]
        c.label(1015, y + 5, f"{t['first_words_changed']} → {t['final_words_changed']}", 16, GOLD, 650, "end")
    c.label(
        24,
        bottom + 31,
        "Whiskers show 95% family bootstrap intervals. Scales differ. Each binary merge saves one ID.",
        15,
        MUTED,
    )
    c.label(
        24,
        bottom + 59,
        "Last column shows how many of 3,740 intact words change tokenization at the first stage and in the final output.",
        15,
        MUTED,
    )
    return c.svg()


def markdown(data):
    models = data["models"]
    default = models[DEFAULT]
    d = default["totals"]
    ci = default["intervals"]
    tails = default["tails"]

    def spread(key):
        values = [model["intervals"][key][0] for model in models.values()]
        return f"{min(values):.1f}–{max(values):.1f}%"

    def band(key, digits=2):
        point, lo, hi = ci[key]
        return f"{point:+.{digits}f} (95% interval {lo:+.{digits}f} to {hi:+.{digits}f})"

    lost = d["rules_standard"] - d["rules_survived"]
    gained = d["rules_variant"] - d["rules_survived"]
    no_op = default["by_phenomenon"]["cedilla"]
    edited = (d["rules_survived"] - no_op["rules_survived"]) / (d["rules_standard"] - no_op["rules_standard"])
    lines = [
        f"""# How Romanian edits change learned merges and cache reuse

[Aggregate counts and intervals](merges.json) · [Figure](merges.svg) · [Dataset and review status](../../data/romanian_pairs/README.md)

Across {len(models)} configurations, **{spread("rules_survival_pct")}** of learned merges in the standard prompts survive at the corresponding location in the variant. Restrict the denominator to unchanged spans and survival rises to **{spread("context_survival_pct")}**. Most losses therefore come from rewriting the characters inside a merge. Some unchanged words still pick up different tokens.

![Learned merge survival and changes on intact words](merges.svg)

## What changed for {display_name(DEFAULT)}?

- **{d["rules_survived"]} of {d["rules_standard"]}** learned rule applications survive ({ci["rules_survival_pct"][0]:.1f}%, 95% interval {ci["rules_survival_pct"][1]:.1f}–{ci["rules_survival_pct"][2]:.1f}%). Of {lost} losses, {d["rules_lost_edit"]} intersect edits and {d["rules_lost_context"]} are wholly on unchanged text. The variant gains {gained} applications, {d["rules_gained_edit"]} across edits and {d["rules_gained_context"]} on unchanged text. Among visible tokens spanning multiple words, {d["multi_survived"]} of {d["multi_standard"]} survive.
- **Learned merges save {d["rules_standard"]} IDs on the standard prompts and {d["rules_variant"]} on the variants.** First-stage totals rise from {d["first_standard"]:,} to {d["first_variant"]:,} ({d["first_variant"] - d["first_standard"]:+}). The variants lose {lost - gained} net savings from learned merges but save {d["coverage_savings_variant"]} IDs through added Unicode rules. The final gap is {d["final_variant"] - d["final_standard"]:+} ({d["final_standard"]:,} → {d["final_variant"]:,}). The paired change in learned savings per pair is {band("learned_savings_change_per_pair", 3)}. Learned savings fall on {d["savings_down"]} pairs, rise on {d["savings_up"]} and stay level on {d["savings_same"]}. Equal savings can hide replacement merges.
- **{d["final_words_changed"]} of {d["intact_words"]:,} intact words** change tokenization in {d["final_pairs_word_change"]} pairs, up from {d["first_words_changed"]} words at the first stage. The difference in percentage points is {band("words_change_pp")}. The 95th percentile of the distance reached into unchanged text rises from {tails["first_reach_chars"]["p95"]} to {tails["final_reach_chars"]["p95"]} characters. Both maxima are {tails["final_reach_chars"]["maximum"]}.
- **{d["final_invalidated"]:,} old IDs lose cache reuse** across the {d["pairs"]} pairs. Of these, {d["final_invalidated_edit"]} overlap edits, {d["final_invalidated_context"]} change on unchanged spans and {d["final_invalidated_stable"]:,} still match locally but follow a broken prefix. The minimum token edit distance totals {d["final_id_edits"]:,}. Shorter final sequences reduce evictions by {d["first_invalidated"] - d["final_invalidated"]} IDs, a change per pair of {band("invalidated_change")}. They roll back more bytes of common text ({d["final_rollback_bytes"]} versus {d["first_rollback_bytes"]}).
- **Append-only replay** removes {d["final_append_removed"]} prefix IDs across {2 * d["pairs"]} branches versus {d["first_append_removed"]} at stage one. The change per branch is {band("append_removed_change", 3)}. This experiment starts from the shared text alone. It answers a different question from replacing a completed prompt.

## Which occurrences survive?

Each cell gives survivors / standard occurrences. **Rules** include nested binary merges. **Final** counts only visible learned tokens. **Multiword** further requires overlap with at least two word spans on both sides for survival. Some learned tokens join punctuation or spaces to a single word. **Context** restricts rules to uninterrupted equal spans. The two loss columns partition all lost rules.

| Tokenizer | Rules | Final | Multiword | Context | Lost at edits | Lost in context |
|---|---:|---:|---:|---:|---:|---:|"""
    ]
    for model in models.values():
        t = model["totals"]
        rates = [f"{t[key + '_survived']} / {t[key + '_standard']}" for key in ("rules", "roots", "multi")]
        lines.append(
            f"| {model['label']} | {' | '.join(rates)} | {t['rules_survived']} / "
            f"{t['rules_standard'] - t['rules_lost_edit']} | {t['rules_lost_edit']} | {t['rules_lost_context']} |"
        )
    lines.append("""
## What does the second stage save?

Counts run from standard to variant. Each configuration uses its own first-stage tokenizer. The last column gives the paired mean change in learned savings per pair and its 95% interval. The added rules for SuperBPE B Unicode + regional saved one ID on each of ten chat variants and two on each of five punctuation variants. All 20 savings came from emoji. No regional pair or boundary repair fired on these inputs.

| Tokenizer | First-stage IDs | Final IDs | Learned IDs saved | Additional IDs saved | Learned savings change per pair |
|---|---:|---:|---:|---:|---:|""")
    for model in models.values():
        t = model["totals"]
        cells = [
            f"{t[k + '_standard']:,} → {t[k + '_variant']:,}"
            for k in ("first", "final", "rules", "coverage_savings")
        ]
        value, low, high = model["intervals"]["learned_savings_change_per_pair"]
        lines.append(f"| {model['label']} | {' | '.join(cells)} | {value:+.3f} [{low:+.3f}, {high:+.3f}] |")
    lines.append("""
## How far does an edit travel?

Every cell compares **first stage → final output**. Words are intact words with changed tokens. Reach is the 95th percentile in characters. The remaining columns total token operations, shared prefix IDs, invalidated old IDs, lost common-prefix bytes and IDs removed during append replay.

| Tokenizer | Words | Reach | Min edits | Prefix | Invalidated | Bytes lost | Append removals |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for model in models.values():
        cells = []
        for k in (
            "words_changed",
            "reach_chars",
            "id_edits",
            "prefix_ids",
            "invalidated",
            "rollback_bytes",
            "append_removed",
        ):
            keys = [stage + "_" + k for stage in ("first", "final")]
            values = [model["tails"][s]["p95"] if k == "reach_chars" else model["totals"][s] for s in keys]
            cells.append(" → ".join(f"{v:,}" for v in values))
        lines.append(f"| {model['label']} | {' | '.join(cells)} |")
    lines.append(f"""
### How much of a prompt can other tokenizers reuse?

The [29-tokenizer comparison](../leaderboards/context.md#replacing-completed-prompts) uses final IDs so it also covers tokenizers without a second merge stage. The right side shows the same 450 rewrites. The left side shows a separate set of 2,500 appends. Prefill counts the new IDs a model would process after reusing the matching prefix.

![Earlier IDs replaced after appends and intact words affected by rewrites](../leaderboards/context-cache.svg)

## Where do savings change for {display_name(DEFAULT)}?

The 45 legacy cedilla pairs become identical under Romanian normalization. Excluding them gives {edited:.1%} rule survival over 405 changed pairs. Topic totals are descriptive. A small number of repeated templates can dominate a row.

| Intervention | Pairs | Rules, standard → variant | Survived | Lost in context | Affected words, first → final |
|---|---:|---:|---:|---:|---:|""")
    for topic, t in default["by_phenomenon"].items():
        lines.append(
            f"| {TOPICS[topic]} | {t['pairs']} | {t['rules_standard']} → {t['rules_variant']} | "
            f"{t['rules_survived']} | {t['rules_lost_context']} | {t['first_words_changed']} → {t['final_words_changed']} |"
        )
    lines.append("""
## Measurement and limits

1. Select the 450 synthetic pairs labeled equivalent. Labels await independent review. Apply Romanian normalization and encode as ordinary text with the verified portable bundles. Align code points by minimum unit-cost Levenshtein distance, breaking ties from the left in match, substitution, deletion, insertion order. Repeated characters can admit other valid alignments. Project exact runs to UTF-8 byte positions, including partial characters. A span touching replaced or deleted text or crossing an insertion is edited. Mapping in reverse classifies gains.
2. Walk each final ID's binary tree, including nested rules absorbed by later merges. For the regional bundle, split the original fit from the appended rules at the manifest’s `unicode_upgrade.zero_counts_from_id` (96,000). Count only fitted applications in survival rates. A survivor needs the same ID at the exact projected byte span in the same pair. A repeated ID elsewhere gets no credit. Verify expansion to stage one and reconcile every length reduction with fitted and appended merges. Boundary repairs preserve length. All counts refer to individual occurrences.
3. Use the paired dataset's shared word expression, including hyphenated words and decimal numbers. Require a whole equal word with matching boundaries on both sides. A word changes if any overlapping old token fails the exact span and ID test, including tokens extending outside that word. Reach is the farthest unchanged character covered by a changed old token, measured to the nearest edit within its equal run, adjacent = 1. Use zero if none. Percentiles use the higher observed value.
4. Compare complete sequences by minimum unit-cost ID edits. For a full causal KV cache retain only the longest identical ID prefix. Invalidated = old length minus retained IDs. Prefill = new length minus retained IDs. Bytes lost = common UTF-8 prefix length minus bytes carried by retained IDs. Separately stream the longest common normalized character prefix and append each side's remaining text once, including empty suffixes. Check both the stream output and cache update against offline encoding. Compare with re-encoding the same prefixes at stage one.
5. Draw 5,000 paired bootstrap replicates of 90 whole template families with replacement within each of 14 phenomena, seed 20270101. Keep both sides, stages and configurations together. Recompute pooled ratios or means on each draw. Intervals use the 2.5th and 97.5th percentiles. They describe template variation under this fixed mixture. Related families may still be dependent. No simultaneous ranking, traffic estimate, model quality, latency or measured cache memory is implied.

## Reproduce offline

Run from the repository root with the benchmark dependencies and `PYTHONPATH=src`. The first command rewrites the three artifacts. The second recomputes them and checks exact bytes without writing.

```sh
python -m benchmarks.sensitivity_merges
python -m benchmarks.sensitivity_merges --check
python -m pytest -q tests/test_sensitivity_merges.py
```

The JSON stores additive totals, including sums of per-pair reach, and the same counts per phenomenon. Tails give per-pair percentiles and maxima. Interval arrays contain the estimate, lower and upper limits. No prompt text or token sequences are exported.""")
    return "\n".join(lines)

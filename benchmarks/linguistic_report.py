"""Render linked comparisons from the four machine-readable result files."""
import os

from rai_superbpe import DEFAULT, REGIONAL, UNICODE, display_name
from rai_superbpe.names import COVERAGE
from .common import ROOT
from .gate import BASELINES, ORDER
from .syntax import FAMILIES, WINDOWS

PAGES = {
    "g2": "Romanian G2",
    "syntax": "Dependency distances",
    "diagnostics": "Merges and robustness",
    "gate": "Curated gate",
}


def table(columns, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([line(columns), line(["---"] + ["---:"] * (len(columns) - 1)),
                      *(line(r) for r in rows)])


def model(name):
    label = display_name(name)
    return f"**{label}**" if name == DEFAULT else label


def overview(results):
    probes, ud, gate, diagnostics = (results[k]["models"] for k in ("g2", "syntax", "gate", "diagnostics"))
    g = min(probes, key=lambda n: probes[n]["overall"]["tokens"])
    u = min(ud, key=lambda n: ud[n]["tokens"])
    total = sum(v["pass"] for v in gate.values())
    if g == u:
        yield (
            f"**{display_name(g)}** produced the shortest sequences on both benchmarks, with "
            f"{probes[g]['overall']['tokens']:,} tokens for {probes[g]['overall']['words']:,} G2 words "
            f"and {ud[u]['tokens']:,} tokens on Romanian-RRT. "
            f"**{total} of {len(gate)}** packaged models met the curated gate."
        )
    else:
        yield (
            f"**{display_name(g)}** used the fewest G2 tokens ({probes[g]['overall']['tokens']:,}). "
            f"**{display_name(u)}** had the shortest Romanian-RRT encoding ({ud[u]['tokens']:,} tokens). "
            f"**{total} of {len(gate)}** packaged models met the curated gate."
        )
    yield table(["Evaluation", "Configurations", "Data"], (
        [f"[{title}]({key}.md)", len(results[key]["models"]), f"[JSON]({key}.json)"]
        for key, title in PAGES.items()
    ))
    yield "## Packaged models"
    yield (
        "Ordered by G2 token count. "
        "Clitics and inflections count tokens overlapping a form in its sentence. "
        "The last two columns measure dependency distance and missed arcs in a 64-token window."
    )
    names = sorted(gate, key=lambda n: (probes[n]["overall"]["tokens"], n))
    yield table(["Tokenizer", "G2 tokens", "Tokens/word", "Clitics", "Inflections", "UD tokens", "P99", "Missed @64"], (
        [model(n), probes[n]["overall"]["tokens"], f"{probes[n]['overall']['tok_per_word']:.4f}",
         f"{probes[n]['in_sentence']['clitics_tok_per_form']:.2f}",
         f"{probes[n]['in_sentence']['inflection_tok_per_form']:.2f}", f"{ud[n]['tokens']:,}",
         ud[n]["overall"]["p99"], ud[n]["overall"]["missed"]["64"]] for n in names
    ))
    if DEFAULT in diagnostics and "stage2" in diagnostics[DEFAULT]:
        parent = diagnostics[DEFAULT]["stage2"]["parent"]
        if parent in probes:
            a, b = probes[DEFAULT]["in_sentence"], probes[parent]["in_sentence"]
            yield (
                f"{model(DEFAULT)} uses "
                f"{1 - ud[DEFAULT]['tokens'] / ud[parent]['tokens']:.2%} fewer UD tokens than "
                f"{model(parent)}. Their clitic means are {a['clitics_tok_per_form']:.2f} and "
                f"{b['clitics_tok_per_form']:.2f} respectively. A shorter sentence can still "
                "leave a particular word split across more pieces."
            )
    yield (
        "G2 uses a small set of written examples. UD pools three treebank splits to measure "
        "token distances. Neither measures model accuracy. A configuration can share the "
        "same vocabulary or output as another reference."
    )


def g2(data):
    rows = sorted(data["models"].items(), key=lambda p: (p[1]["overall"]["tokens"], p[0]))
    yield (
        f"{data['paragraphs']} paragraphs across four domains. Each domain is encoded as one "
        "newline-joined string with automatic special tokens disabled. The overall ratios pool "
        "counts before division. Lower tokens per word and higher bytes per token mean shorter text."
    )
    yield "[Domains](#domains) · [Forms](#forms) · [Spelling](#spelling)"
    yield table(["Tokenizer", "Vocab", "Tokens", "Tokens/word ↓", "Bytes/token ↑", "Words/1k tokens ↑"], (
        [model(n), f"{r['vocab_size']:,}", f"{r['overall']['tokens']:,}",
         f"{r['overall']['tok_per_word']:.4f}", f"{r['overall']['bytes_per_tok']:.3f}",
         f"{r['words_per_1000_tok']:.1f}"] for n, r in rows
    ))
    yield "## Domains"
    yield "Tokens per whitespace-delimited word. The mixed-language forum texts include English technical terms."
    domains = ("news_economy", "legislation_admin", "forums_romgleza", "literature_classic")
    yield table(["Tokenizer", "News", "Administration", "Forums", "Literature"], (
        [model(n), *(f"{r['by_domain'][k]['tok_per_word']:.4f}" for k in domains)] for n, r in rows
    ))
    yield "## Forms"
    yield (
        f"The same {data['clitics']} clitic and hyphen probes and {data['groups']} groups of four "
        f"related forms appear alone and in {data['contexts']} sentences. Counts include every "
        "overlapping token, even if it also covers a neighbouring word. The ≤2 columns give "
        "the share of clitic probes using at most two tokens."
    )
    yield table(["Tokenizer", "Clitic alone", "≤2 alone", "Clitic in text", "≤2 in text", "Inflect. alone", "Inflect. in text"], (
        [model(n), *(x for view in ("isolated", "in_sentence") for x in
                     (f"{r[view]['clitics_tok_per_form']:.2f}", f"{r[view]['clitics_le2_tok_pct']:.1f}%")),
         *(f"{r[v]['inflection_tok_per_form']:.2f}" for v in ("isolated", "in_sentence"))] for n, r in rows
    ))
    yield "## Spelling"
    yield (
        f"ID parity compares {data['spelling_pairs']} modern sentences to legacy cedillas and "
        "to decomposed Unicode (NFD). Δ tokens compares legacy and modern counts, or the "
        "full G2 set with and without diacritics. Positive means the altered text costs more. "
        f"Distinct measures how many of {data['minimal_pairs']} minimal pairs retain different IDs."
    )
    yield table(["Tokenizer", "Cedilla parity", "NFD parity", "Δ legacy", "Δ stripped", "Distinct"], (
        [model(n), f"{r['cedilla_exact_id_match_pct']:.1f}%", f"{r['nfd_exact_id_match_pct']:.1f}%",
         f"{r['cedilla_token_inflation_pct']:+.2f}%", f"{r['overall']['strip_diac_inflation_pct']:+.2f}%",
         f"{r['minimal_pair_distinct_pct']:.1f}%"] for n, r in rows
    ))


def syntax(data):
    rows = sorted(data["models"].items(), key=lambda p: (p[1]["tokens"], p[0]))
    yield (
        f"Romanian-RRT contains **{data['sentences']:,} sentences**, {data['syntactic_words']:,} "
        f"syntactic words and {data['dependency_arcs']:,} non-root arcs in the pinned splits. "
        "Distance runs from the first token of the earlier word to the last token of the later "
        "word. Both endpoints can share a single token, giving distance zero."
    )
    yield "[Window misses](#window-misses) · [Relations](#relations) · [Hyphens](#hyphens)"
    yield table(["Tokenizer", "Tokens", "Mean/sent.", "Mean dist.", "P95", "P99", "P99.9", "Max", "Dist. 0"], (
        [model(n), f"{r['tokens']:,}", f"{r['mean_sentence_tokens']:.2f}", f"{r['overall']['mean']:.2f}",
         *(r["overall"][k] for k in ("p95", "p99", "p99_9", "max")), f"{r['same_token_arcs']:,}"] for n, r in rows
    ))
    yield "## Window misses"
    yield (
        "A causal sliding window of W tokens includes the current token. The table counts arcs "
        "with distance ≥ W. Exact counts show rare misses even when percentage coverage rounds "
        "to 100%. These are single-layer distances within sentences."
    )
    yield table(["Tokenizer", *(f"W = {w}" for w in WINDOWS)], (
        [model(n), *(f"{r['overall']['missed'][str(w)]:,}" for w in WINDOWS)] for n, r in rows
    ))
    yield "## Relations"
    yield "99th-percentile token distance by dependency family. Subtypes inherit the main relation."
    yield table(["Tokenizer", "Clitics / aux.", "Nominal", "Verbal args.", "Clauses", "Other"], (
        [model(n), *(r["by_family"][k]["p99"] for k in (*FAMILIES, "other"))] for n, r in rows
    ))
    yield "## Hyphens"
    groups = ("between_words", "within_word")
    a, b = (rows[0][1]["hyphens"][k] for k in groups)
    yield (
        f"A token crosses a hyphen when it covers both surrounding letters. Among letter-flanked "
        f"hyphens, {a:,} fall at syntactic word boundaries and {b:,} inside a word. Crossing "
        "can reduce fragmentation while combining distinct syntactic words."
    )
    yield table(["Tokenizer", "Between words", "Share", "Within a word", "Share"], (
        [model(n), *(x for k in groups for x in
                     (f"{r['crossed'][k]:,}", f"{r['crossed'][k]/r['hyphens'][k]:.2%}"))] for n, r in rows
    ))


def diagnostics(data):
    models = data["models"]
    tails = [(n, r["stage2"]) for n, r in models.items() if "stage2" in r]
    tails.sort(key=lambda p: p[1]["final_tokens"])
    if tails:
        yield "## Second-stage savings"
        yield (
            "Each merge replaces two IDs with one. **Gross savings** compare final IDs to the "
            "shorter-vocabulary stage-one encoder. **Across words** counts those savings "
            "attributed to final tokens containing letters on both sides of whitespace. "
            "The [curated gate](gate.md) compares complete tokenizers."
        )
        yield table(["Tokenizer", "Stage one", "Final", "Gross savings", "Across words", "Tail types used", "Max width"], (
            [model(n), f"{r['stage1_tokens']:,}", f"{r['final_tokens']:,}", f"{sum(r['savings'].values()):,}",
             f"{r['savings']['letters_across_whitespace'] / sum(r['savings'].values()):.1%}",
             f"{r['types_used']:,} / {r['rules']:,}", r["max_width"]] for n, r in tails
        ))
        if any(n in models for n in COVERAGE):
            yield (
                "SuperBPE B Unicode includes 512 additional merge rules. SuperBPE B Reuse moves the boundary between two "
                "tokens while keeping both positions, so it adds no tail entries or token savings."
            )
        if REGIONAL in models and UNICODE in models:
            previous = models[UNICODE]["stage2"]
            current = models[REGIONAL]["stage2"]
            yield (
                "SuperBPE B Unicode + regional adds 1,280 Unicode rules and 512 regional merges to SuperBPE B Unicode. "
                f"On the same {current['verified_documents']:,} documents these save "
                f"{previous['final_tokens'] - current['final_tokens']:,} more tokens."
            )
        yield (
            f"All {sum(r['verified_documents'] for _, r in tails):,} model-document pairs matched "
            "both stage-one expansions, from the full BPE parent and from the final SuperBPE IDs. "
            f"An independent priority queue reproduced {sum(r['rank_replays'] for _, r in tails):,} "
            "complete encodings. Width counts stage-one pieces."
        )
        yield "### Frequent merges"
        yield "The five most frequent final stage-two tokens per model. The visible ␠ marks an ordinary space."
        yield table(["Tokenizer", "First", "Second", "Third", "Fourth", "Fifth"], (
            [model(n), *(f"`{m['text'].replace(' ', '␠')}` {m['n']:,}" for m in r["most_used"][:5])] for n, r in tails
        ))

    yield "## Prefix stability"
    first = next(iter(models.values()))
    yield (
        "Each percentage is the fraction of appends that change at least one previous ID. "
        "The prefix has at most 120 characters and the continuation adds 40. Prefix reuse pools "
        "unchanged prefix IDs across all five groups. Max is the largest rollback in tokens."
    )
    yield " · ".join(f"{key.capitalize()} ({r['n']:,})" for key, r in first["prompts"].items())

    def prefix_row(name, row):
        prompts = row["prompts"].values()
        reuse = 1 - sum(r["rolled_back_ids"] for r in prompts) / sum(r["previous_ids"] for r in prompts)
        return [model(name), *(f"{r['changed'] / r['n']:.1%}" for r in prompts),
                f"{reuse:.2%}", max(r["max_rollback"] for r in prompts)]

    yield table(["Tokenizer", "Word", "Inside", "Sentence", "Colon", "Newline", "Prefix reuse", "Max"], (
        prefix_row(n, r) for n, r in sorted(models.items())
    ))
    yield (
        "The left side of the [29-tokenizer comparison](../leaderboards/context.md#prefix-reuse-on-public-text) "
        "uses the same 2,500 appends. The right side covers a separate test of 450 Romanian rewrites. "
        "Prefill counts the new IDs after the matching prefix."
    )
    yield "![Rollback and prefill on appends and rewrites](../leaderboards/context-cache.svg)"
    yield "## Literal controls and numbers"
    yield (
        f"Every model encoded all {first['literal_controls']} control strings as content and decoded "
        f"{first['numeric_templates']:,} numeric templates exactly. SuperBPE also preserved the digit "
        "groups produced by each stage-one model. These checks test tokenization only. "
        "The tokenizer never has to predict or calculate a result."
    )
    yield (
        "The [three-digit comparison](../leaderboards/numbers.md) tests each string from `000` through `999` "
        "in isolation. It counts how many fit in one token across 68 tokenizers."
    )
    yield "![Isolated numbers that fit in a single token and total tokens used](../leaderboards/numbers.svg)"


def gate(data):
    rows = sorted(data["models"].items(), key=lambda p: p[1]["tokens"])
    yield (
        f"**{sum(r['pass'] for _, r in rows)} of {len(rows)} passed.** The curated check requires "
        f"at least {data['threshold']:.0%} fewer pooled tokens than each reference tokenizer, exact round "
        "trips, preserved Romanian diacritics and no emitted control IDs. This run covers "
        "Wikipedia, legal texts and books only. It makes no claim about web or English holdouts."
    )
    yield (
        f"Each cell gives the point reduction and a 95% paired interval from {data['resamples']:,} "
        "document resamples. Only the point estimate enters the threshold test. Positive values "
        "mean fewer tokens."
    )

    def interval(v):
        return f"{v['reduction']:.2%} [{v['lo']:.2%}, {v['hi']:.2%}]"

    yield table(["Tokenizer", "Tokens", *map(display_name, BASELINES), "Result"], (
        [model(n), f"{r['tokens']:,}", *(interval(r["vs"][b]["original"]["curated"]) for b in BASELINES),
         "Pass" if r["pass"] else "**Fail**"] for n, r in rows
    ))
    for name, row in rows:
        if not row["pass"]:
            reasons = ". ".join(row["fail_reasons"])
            for key in BASELINES:
                reasons = reasons.replace(key, display_name(key))
            yield f"{model(name)} failed. {reasons}."

    yield "## Domain checks"
    yield (
        "Domain columns give characters per token. Errors count failed document round trips. "
        "Δ diacritics sums the absolute difference in letter counts by domain. The final column "
        "counts documents that emitted any control ID."
    )
    yield table(["Tokenizer", "Wikipedia", "Legal", "Books", "Errors", "Δ diacritics", "Controls"], (
        [model(n), *(f"{r['domains'][d]['chars_per_token']:.3f}" for d in ORDER),
         sum(d["roundtrip_failures"] for d in r["domains"].values()),
         sum(abs(d["diacritics_in"] - d["diacritics_out"]) for d in r["domains"].values()),
         sum(d["docs_with_control_ids"] for d in r["domains"].values())] for n, r in rows
    ))
    yield "## Layout sensitivity"
    yield (
        "Runs of at least two spaces, tabs or nonbreaking spaces become one ordinary space. "
        "Newlines remain. The table gives pooled token reductions on those same documents, "
        "outside the gate decision."
    )
    yield table(["Tokenizer", "Collapsed tokens", *map(display_name, BASELINES)], (
        [model(n), f"{r['collapsed_tokens']:,}",
         *(f"{r['vs'][b]['collapsed']['curated']['reduction']:.2%}" for b in BASELINES)] for n, r in rows
    ))


def pages(directory, results):
    """Generate the same linked reports for the full release or a benchmark subset."""
    documents = {}
    pages = {"README": ("Romanian tokenizer evaluation", overview(results))}
    for key, func in (("g2", g2), ("syntax", syntax), ("diagnostics", diagnostics), ("gate", gate)):
        pages[key] = (PAGES[key], func(results[key]))
    try:
        methods = os.path.relpath(ROOT / "docs/linguistic.md", directory).replace(os.sep, "/")
        index = os.path.relpath(ROOT / "docs/model-index.md", directory).replace(os.sep, "/")
    except ValueError:  # output on a separate Windows drive
        methods = None
    for stem, (title, body) in pages.items():
        links = ["[Overview](README.md)"] if stem != "README" else []
        links.extend(f"[{label}]({k}.md)" for k, label in PAGES.items() if k != stem)
        if methods:
            links.append(f"[Methods]({methods})")
            links.append(f"[Stable IDs]({index})")
        if stem != "README":
            links.append(f"[JSON]({stem}.json)")
        key = ("Romanian shares describe the base training mix by character count. "
               "SuperBPE A, SuperBPE B and SuperBPE C reserve 32k, 16k and 8k of their 96k entries for second-stage merges. ")
        if any(n in results["g2"]["models"] for n in COVERAGE):
            key += "SuperBPE B Reuse changes boundaries using existing IDs. SuperBPE B Unicode adds 512 IDs to the SuperBPE B vocabulary. "
        if REGIONAL in results["g2"]["models"]:
            key += "SuperBPE B Unicode + regional keeps all 96,512 earlier IDs and adds 1,280 Unicode rules and 512 pairs learned separately from six Wikipedia editions, for a total of 98,304. "
        key += f"In the tables, bold marks the package default, **{display_name(DEFAULT)}**, when present."
        documents[directory / f"{stem}.md"] = "\n\n".join([f"# {title}", " · ".join(links), key, *body])
    return documents


def render(directory, results):
    for path, text in pages(directory, results).items():
        path.write_bytes((text + "\n").encode())

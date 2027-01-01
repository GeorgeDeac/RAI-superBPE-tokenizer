"""Render linked comparisons from the flat snapshots and structured X evidence."""
import os

from rai_superbpe import DEFAULT, available, display_name
from rai_superbpe.names import COVERAGE
from .common import ROOT, read
from .gate import BASELINES, ORDER
from .syntax import FAMILIES, WINDOWS
from .xlinguistic import COVERAGE as X_COVERAGE, PUBLISHED
from .xvariants import X_KEYS, coverage_key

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


def structured(results):
    """Attach the published X measurements only to runs with the complete packaged panel."""
    packaged = set(available())
    if any(not packaged.issubset(results[topic]["models"]) for topic in PAGES):
        return {}
    coverage, audit = read(X_COVERAGE), read(PUBLISHED)
    if (coverage["tokenizer"] != DEFAULT or coverage["inputs"]["g2"] != results["g2"]["sha256"]
            or coverage["inputs"]["ud"] != results["syntax"]["file_sha256"]
            or coverage["protocol"].get("normalization") != "romanian" or audit.get("normalization") != "romanian"
            or any(results["gate"][k] != v for k, v in audit.items() if k not in ("models", "normalization"))
            or results["diagnostics"]["normalized_sha256"] != audit["normalized_sha256"]):
        raise ValueError("Incompatible X linguistic inputs or gate protocol")
    base = coverage["models"]["B"]
    if (any(base[k][field] != value for k in ("g2", "syntax")
            for field, value in results[k]["models"][DEFAULT].items())
            or base["public"]["positions"] != results["gate"]["models"][DEFAULT]["tokens"]
            or base["public"]["positions"] != results["diagnostics"]["models"][DEFAULT]["stage2"]["final_tokens"]):
        raise ValueError("SuperBPE B Unicode differs from the X reference")
    rows = {}
    for name in X_KEYS:
        key = coverage_key(name)
        row, extra = coverage["models"][key], audit["models"][key]
        if (row["public"]["positions"] != extra["positions"]
                or any(row[k]["vocab_size"] != base[k]["vocab_size"] for k in ("g2", "syntax"))
                or any(row["domains"][d][k] != extra["domains"][d][k]
                       for d in ORDER for k in ("positions", "ids_sha256"))):
            raise ValueError(f"Inconsistent X measurements for {name}")
        rows[name] = dict(row, audit=extra)
    return rows


def overview(results, x):
    probes, ud, gate, diagnostics = (results[k]["models"] for k in ("g2", "syntax", "gate", "diagnostics"))
    g = min(probes, key=lambda n: probes[n]["overall"]["tokens"])
    u = min(ud, key=lambda n: ud[n]["tokens"])
    total = sum(v["pass"] for v in gate.values())
    if g == u:
        yield (
            f"**{display_name(g)}** used the fewest flat IDs on both benchmarks, with "
            f"{probes[g]['overall']['tokens']:,} tokens for {probes[g]['overall']['words']:,} G2 words "
            f"and {ud[u]['tokens']:,} tokens on Romanian-RRT. "
            f"**{total} of {len(gate)}** packaged models met the curated gate."
        )
    else:
        yield (
            f"**{display_name(g)}** used the fewest flat G2 IDs ({probes[g]['overall']['tokens']:,}). "
            f"**{display_name(u)}** used the fewest flat Romanian-RRT IDs ({ud[u]['tokens']:,}). "
            f"**{total} of {len(gate)}** packaged models met the curated gate."
        )
    if x:
        probes = {**probes, **{n: r["g2"] for n, r in x.items()}}
        ud = {**ud, **{n: r["syntax"] for n, r in x.items()}}
        yield (
            f"**{model('x-learned')}** used {probes['x-learned']['overall']['tokens']:,} positions "
            f"on G2 and {ud['x-learned']['tokens']:,} on Romanian-RRT. "
            f"It missed {ud['x-learned']['overall']['missed']['64']} arcs at width 64, "
            f"compared with {ud[DEFAULT]['overall']['missed']['64']} for its SuperBPE B Unicode base."
        )
    yield table(["Evaluation", "Flat", "Structured", "Flat data"], (
        [f"[{title}]({key}.md)", len(results[key]["models"]), len(x), f"[JSON]({key}.json)"]
        for key, title in PAGES.items()
    ))
    yield "## Packaged models and structured X" if x else "## Packaged models"
    yield (
        "Packaged models are ordered by G2 token count. "
        "Clitics and inflections count positions overlapping a form in its sentence. "
        "The last two columns measure dependency distance and missed arcs in a 64-position window."
    )
    names = sorted(gate, key=lambda n: (probes[n]["overall"]["tokens"], n))
    names.extend(x)
    yield table(["Tokenizer", "G2 positions", "Pos./word", "Clitics", "Inflections", "UD positions", "P99", "Missed @64"], (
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
        "distances in positions. Neither measures model accuracy. A configuration can share the "
        "same vocabulary or output as another reference."
    )


def g2(data, x):
    rows = sorted(data["models"].items(), key=lambda p: (p[1]["overall"]["tokens"], p[0]))
    rows.extend((n, r["g2"]) for n, r in x.items())
    yield (
        f"{data['paragraphs']} paragraphs across four domains. Each domain is encoded as one "
        "newline-joined string with automatic special tokens disabled. The overall ratios pool "
        "counts before division. Fewer positions per word and more bytes per position mean shorter sequences."
    )
    if x:
        yield (
            f"For X, vocabulary size counts only the {data['models'][DEFAULT]['vocab_size']:,} base IDs. "
            "The ending, shape and mark fields are separate. X and SuperBPE B Unicode both "
            "apply Romanian normalization by default."
        )
    yield "[Domains](#domains) · [Forms](#forms) · [Spelling](#spelling)"
    yield table(["Tokenizer", "Vocab", "Positions", "Pos./word ↓", "Bytes/pos. ↑", "Words/1k pos. ↑"], (
        [model(n), f"{r['vocab_size']:,}", f"{r['overall']['tokens']:,}",
         f"{r['overall']['tok_per_word']:.4f}", f"{r['overall']['bytes_per_tok']:.3f}",
         f"{r['words_per_1000_tok']:.1f}"] for n, r in rows
    ))
    yield "## Domains"
    yield "Positions per whitespace-delimited word. The mixed-language forum texts include English technical terms."
    domains = ("news_economy", "legislation_admin", "forums_romgleza", "literature_classic")
    yield table(["Tokenizer", "News", "Administration", "Forums", "Literature"], (
        [model(n), *(f"{r['by_domain'][k]['tok_per_word']:.4f}" for k in domains)] for n, r in rows
    ))
    yield "## Forms"
    yield (
        f"The same {data['clitics']} clitic and hyphen probes and {data['groups']} groups of four "
        f"related forms appear alone and in {data['contexts']} sentences. Counts include every "
        "overlapping position, even if it also covers a neighbouring word. The ≤2 columns give "
        "the share of clitic probes using at most two positions."
    )
    yield table(["Tokenizer", "Clitic alone", "≤2 alone", "Clitic in text", "≤2 in text", "Inflect. alone", "Inflect. in text"], (
        [model(n), *(x for view in ("isolated", "in_sentence") for x in
                     (f"{r[view]['clitics_tok_per_form']:.2f}", f"{r[view]['clitics_le2_tok_pct']:.1f}%")),
         *(f"{r[v]['inflection_tok_per_form']:.2f}" for v in ("isolated", "in_sentence"))] for n, r in rows
    ))
    yield "## Spelling"
    yield (
        f"Exact sequence parity compares {data['spelling_pairs']} modern sentences to legacy cedillas and "
        "to decomposed Unicode (NFD). Δ compares legacy and modern counts, or the "
        "full G2 set with and without diacritics. Positive means the altered text costs more. "
        f"Distinct measures how many of {data['minimal_pairs']} minimal pairs retain different encodings."
    )
    if x:
        yield (
            "The benchmark passes each original spelling to X and compares every tuple field. All four X variants "
            "have 100% parity with the default Romanian normalization and 0% parity with "
            "`normalization=\"literal\"`, which preserves the original spelling."
        )
    yield table(["Tokenizer", "Cedilla parity", "NFD parity", "Δ legacy", "Δ stripped", "Distinct"], (
        [model(n), f"{r['cedilla_exact_id_match_pct']:.1f}%", f"{r['nfd_exact_id_match_pct']:.1f}%",
         f"{r['cedilla_token_inflation_pct']:+.2f}%", f"{r['overall']['strip_diac_inflation_pct']:+.2f}%",
         f"{r['minimal_pair_distinct_pct']:.1f}%"] for n, r in rows
    ))


def syntax(data, x):
    rows = sorted(data["models"].items(), key=lambda p: (p[1]["tokens"], p[0]))
    rows.extend((n, r["syntax"]) for n, r in x.items())
    yield (
        f"Romanian-RRT contains **{data['sentences']:,} sentences**, {data['syntactic_words']:,} "
        f"syntactic words and {data['dependency_arcs']:,} non-root arcs in the pinned splits. "
        "Distance runs from the first position of the earlier word to the last position of the later "
        "word. Both endpoints can share a position, giving distance zero."
    )
    yield "[Window misses](#window-misses) · [Relations](#relations) · [Hyphens](#hyphens)"
    yield table(["Tokenizer", "Positions", "Mean/sent.", "Mean dist.", "P95", "P99", "P99.9", "Max", "Dist. 0"], (
        [model(n), f"{r['tokens']:,}", f"{r['mean_sentence_tokens']:.2f}", f"{r['overall']['mean']:.2f}",
         *(r["overall"][k] for k in ("p95", "p99", "p99_9", "max")), f"{r['same_token_arcs']:,}"] for n, r in rows
    ))
    yield "## Window misses"
    yield (
        "A causal sliding window of W positions includes the current position. The table counts arcs "
        "with distance ≥ W. Exact counts show rare misses even when percentage coverage rounds "
        "to 100%. These are single-layer distances within sentences."
    )
    yield table(["Tokenizer", *(f"W = {w}" for w in WINDOWS)], (
        [model(n), *(f"{r['overall']['missed'][str(w)]:,}" for w in WINDOWS)] for n, r in rows
    ))
    yield "## Relations"
    yield "99th-percentile distance in positions by dependency family. Subtypes inherit the main relation."
    yield table(["Tokenizer", "Clitics / aux.", "Nominal", "Verbal args.", "Clauses", "Other"], (
        [model(n), *(r["by_family"][k]["p99"] for k in (*FAMILIES, "other"))] for n, r in rows
    ))
    yield "## Hyphens"
    groups = ("between_words", "within_word")
    a, b = (rows[0][1]["hyphens"][k] for k in groups)
    yield (
        f"A position crosses a hyphen when it covers both surrounding letters. Among letter-flanked "
        f"hyphens, {a:,} fall at syntactic word boundaries and {b:,} inside a word. Crossing "
        "can reduce fragmentation while combining distinct syntactic words."
    )
    yield table(["Tokenizer", "Between words", "Share", "Within a word", "Share"], (
        [model(n), *(x for k in groups for x in
                     (f"{r['crossed'][k]:,}", f"{r['crossed'][k]/r['hyphens'][k]:.2%}"))] for n, r in rows
    ))


def frequent(rows):
    return table(["Tokenizer", "First", "Second", "Third", "Fourth", "Fifth"], (
        [model(n), *(f"`{m['text'].replace(' ', '␠')}` {m['n']:,}" for m in r["most_used"][:5])] for n, r in rows
    ))


def diagnostics(data, x):
    models = data["models"]
    tails = [(n, r["stage2"]) for n, r in models.items() if "stage2" in r]
    tails.sort(key=lambda p: p[1]["final_tokens"])
    if tails:
        yield "## Second-stage savings"
        yield (
            "For flat SuperBPE, each merge replaces two IDs with one. **Gross savings** compare final IDs to the "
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
                "The Unicode count includes 512 additional merge rules. Reuse moves the boundary between two "
                "tokens while keeping both positions, so it adds no tail entries or token savings."
            )
        yield (
            f"All {sum(r['verified_documents'] for _, r in tails):,} model-document pairs matched "
            "both stage-one expansions, from the full BPE parent and from the final SuperBPE IDs. "
            f"An independent priority queue reproduced {sum(r['rank_replays'] for _, r in tails):,} "
            "complete encodings. Width counts stage-one pieces."
        )
        yield "### Frequent merges"
        yield "The five most frequent final stage-two tokens per model. The visible ␠ marks an ordinary space."
        yield frequent(tails)

    if x:
        base = models[DEFAULT]["stage2"]["final_tokens"]
        yield "## Structured X packing"
        yield (
            f"X starts from the {base:,} final IDs of {model(DEFAULT)} on the same documents. "
            "It packs whole spans into tuples, so there is no additional ranked merge table. "
            "Each packed position covers at least two B IDs. The table counts these positions, "
            "their distinct tuple types and their maximum width in B IDs. Modified positions "
            "include all tuples with a nonzero modifier, even those covering just one B ID."
        )
        yield table(["Tokenizer", "B IDs", "Positions", "Positions saved", "Packed", "Types", "Max width", "Modified"], (
            [model(n), f"{base:,}", f"{r['public']['positions']:,}", f"{base - r['public']['positions']:,}",
             f"{r['public']['collapsed_spans']:,}", f"{r['audit']['packed_types']:,}",
             max(map(int, r["audit"]["widths"])), f"{r['public']['modified']:,}"] for n, r in x.items()
        ))
        yield "### Frequent packed spans"
        yield "The five most frequent tuples covering multiple B IDs, shown as decoded text and occurrence count."
        yield frequent((n, r["audit"]) for n, r in x.items())

    yield "## Prefix stability"
    first = next(iter(models.values()))
    yield (
        "Each boundary column gives the fraction of appends that change at least one previous position. "
        "The prefix has at most 120 characters and the continuation adds 40. Reuse pools "
        "unchanged positions across all five groups. Max is the largest rollback in positions."
    )
    if x:
        yield "For X, a change to any tuple field ends the reusable prefix at that position."
    yield " · ".join(f"{key.capitalize()} ({r['n']:,})" for key, r in first["prompts"].items())

    def prefix_row(name, row):
        prompts = [row["prompts"][key] for key in first["prompts"]]
        unit = "positions" if name in x else "ids"
        reuse = 1 - sum(r[f"rolled_back_{unit}"] for r in prompts) / sum(r[f"previous_{unit}"] for r in prompts)
        return [model(name), *(f"{r['changed'] / r['n']:.1%}" for r in prompts),
                f"{reuse:.2%}", max(r["max_rollback"] for r in prompts)]

    yield table(["Tokenizer", "Word", "Inside", "Sentence", "Colon", "Newline", "Reuse", "Max"], (
        prefix_row(n, r) for n, r in [*sorted(models.items()), *x.items()]
    ))
    yield "## Literal controls and numbers"
    yield (
        f"Every packaged model encoded all {first['literal_controls']} control strings as content "
        f"and decoded {first['numeric_templates']:,} numeric templates exactly. Flat SuperBPE also "
        "preserved the digit groups produced by each stage-one model. These checks test "
        "tokenization only. The tokenizer never has to predict or calculate a result."
    )
    if x:
        yield (
            "X control checks examine the base ID. Each string from 000 to 999 fits in one position "
            "for all four X configurations. The table compares digit groups against stage one for "
            "flat SuperBPE and against B for X. A dash means there is no second stage to check."
        )
        numbers = [
            [model(n), r["literal_controls"], f"{r['numeric_templates']:,}", f"{r['numeric_tokens']:,}",
             0 if r["stage2_grouping_checked"] else "—", r["numeric_roundtrip_failures"]]
            for n, r in sorted(models.items())
        ]
        for name, row in x.items():
            r = row["numbers"]
            numbers.append([model(name), r["literal_controls"], f"{r['templates']:,}", f"{r['template_positions']:,}",
                            r["digit_grouping_changes"], r["round_trip_failures"]])
        yield table(["Tokenizer", "Literal controls", "Templates", "Template positions",
                     "Group changes", "Round-trip errors"], numbers)


def gate(data, x):
    flat = sorted(data["models"].items(), key=lambda p: p[1]["tokens"])
    yield (
        f"**{sum(r['pass'] for _, r in flat)} of {len(flat)} flat tokenizers passed.** The curated check requires "
        f"at least {data['threshold']:.0%} fewer pooled tokens than each reference tokenizer, exact round "
        "trips, preserved Romanian diacritics and no emitted control IDs. This run covers "
        "Wikipedia, legal texts and books only. It makes no claim about web or English holdouts."
    )
    yield (
        f"Each cell gives the point reduction and a 95% paired interval from {data['resamples']:,} "
        "document resamples. Only the point estimate enters the threshold test. Positive values "
        "mean fewer positions."
    )
    if x:
        yield (
            "The flat-ID threshold does not apply to structured X (—). Its reductions compare "
            "sequence lengths against the same references using the same paired draws. "
            "The integrity checks below still apply, with reserved IDs checked in the base field."
        )

    rows = [(n, dict(
        positions=r["tokens"], collapsed_positions=r["collapsed_tokens"], domains=r["domains"],
        vs={b: {view: entry["curated"] for view, entry in r["vs"][b].items()} for b in BASELINES},
        result="Pass" if r["pass"] else "**Fail**",
    )) for n, r in flat]
    rows.extend((n, row["audit"]) for n, row in x.items())

    def interval(v):
        return f"{v['reduction']:.2%} [{v['lo']:.2%}, {v['hi']:.2%}]"

    yield table(["Tokenizer", "Positions", *map(display_name, BASELINES), "Flat gate"], (
        [model(n), f"{r['positions']:,}", *(interval(r["vs"][b]["original"]) for b in BASELINES),
         r.get("result", "—")] for n, r in rows
    ))
    for name, row in flat:
        if not row["pass"]:
            reasons = ". ".join(row["fail_reasons"])
            for key in BASELINES:
                reasons = reasons.replace(key, display_name(key))
            yield f"{model(name)} failed. {reasons}."

    yield "## Domain checks"
    yield (
        "Domain columns give characters per position. Errors count failed document round trips. "
        "Δ diacritics sums the absolute difference in letter counts by domain. The final column "
        "counts documents that emitted any control ID."
    )
    yield table(["Tokenizer", "Wikipedia", "Legal", "Books", "Errors", "Δ diacritics", "Controls"], (
        [model(n), *(f"{r['domains'][d]['chars_per_position' if n in x else 'chars_per_token']:.3f}" for d in ORDER),
         sum(d["roundtrip_failures"] for d in r["domains"].values()),
         sum(abs(d["diacritics_in"] - d["diacritics_out"]) for d in r["domains"].values()),
         sum(d["docs_with_control_ids"] for d in r["domains"].values())] for n, r in rows
    ))
    yield "## Layout sensitivity"
    yield (
        "Runs of at least two spaces, tabs or nonbreaking spaces become one ordinary space. "
        "Newlines remain. The table gives pooled position reductions on those same documents, "
        "outside the gate decision."
    )
    yield table(["Tokenizer", "Collapsed positions", *map(display_name, BASELINES)], (
        [model(n), f"{r['collapsed_positions']:,}",
         *(f"{r['vs'][b]['collapsed']['reduction']:.2%}" for b in BASELINES)] for n, r in rows
    ))


def pages(directory, results):
    """Generate the same linked reports for the full release or a benchmark subset."""
    documents = {}
    x = structured(results)
    pages = {"README": ("Romanian tokenizer evaluation", overview(results, x))}
    for key, func in (("g2", g2), ("syntax", syntax), ("diagnostics", diagnostics), ("gate", gate)):
        pages[key] = (PAGES[key], func(results[key], x))
    try:
        methods = os.path.relpath(ROOT / "docs/linguistic.md", directory).replace(os.sep, "/")
        index = os.path.relpath(ROOT / "docs/model-index.md", directory).replace(os.sep, "/")
        coverage = os.path.relpath(ROOT / "reports/structured/coverage.json", directory).replace(os.sep, "/")
        audit = os.path.relpath(ROOT / "reports/linguistic/x.json", directory).replace(os.sep, "/")
    except ValueError:  # output on a separate Windows drive
        methods = None
    for stem, (title, body) in pages.items():
        links = ["[Overview](README.md)"] if stem != "README" else []
        links.extend(f"[{label}]({k}.md)" for k, label in PAGES.items() if k != stem)
        if methods:
            links.append(f"[Methods]({methods})")
            links.append(f"[Stable IDs]({index})")
        if stem != "README":
            links.append(f"[Flat JSON]({stem}.json)")
        if x and methods:
            links.extend([f"[X coverage]({coverage})", f"[X packing and gate]({audit})"])
        key = ("Romanian shares refer to the tokenizer training mix by character count. "
               "SuperBPE A, B and C reserve 32k, 16k and 8k of their 96k entries for second-stage merges. ")
        if any(n in results["g2"]["models"] for n in COVERAGE):
            key += "B Reuse changes boundaries using existing IDs. B Unicode adds 512 IDs to B’s vocabulary. "
        key += f"In the tables, bold marks the package default, **{display_name(DEFAULT)}**, when present."
        if x:
            key += (
                "\n\nOne position holds one flat ID or a structured X tuple (base, ending, shape, mark). "
                "The four X rows follow the flat rows and use SuperBPE B Unicode as their base. "
                "X parallel and X adaptive use the same encoding and tie on all input measurements. "
                "Position counts measure sequence length only."
            )
        documents[directory / f"{stem}.md"] = "\n\n".join([f"# {title}", " · ".join(links), key, *body])
    return documents


def render(directory, results):
    for path, text in pages(directory, results).items():
        path.write_bytes((text + "\n").encode())

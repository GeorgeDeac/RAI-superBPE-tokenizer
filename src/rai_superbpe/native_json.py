"""Experimental stock Tokenizers compiler with a bounded offline boundary program.

Splits and merge priorities interact. The bounded tests below are approximations,
so exact checkpoint tokenization must continue to use both trained stages.
"""

from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from . import DEFAULT, SuperBPE, display_name, load
from .boundary_fst import DEFAULT_PROGRAM, apply_boundaries, closure, saved_program
from .export_hf import _notice

COMPILER_VERSION = 2


def _escape(text):
    return re.escape(text).replace(r"\ ", " ")


def _choice(branches):
    return branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"


def _trie(words):
    """Emit longest-first paths. Fold siblings with equivalent tails into a class."""
    root = {}
    for word in sorted(words):
        node = root
        for char in word:
            node = node.setdefault(char, {})
        node[None] = {}

    def emit(node):
        tails = defaultdict(list)
        for char, child in node.items():
            if char is not None:
                tails[emit(child)].append(_escape(char))
        if not tails:
            return ""
        branches = [
            (chars[0] if len(chars) == 1 else "[" + "".join(chars) + "]") + tail
            for tail, chars in tails.items()
        ]
        pattern = _choice(branches)
        return "(?:" + pattern + ")?" if None in node else pattern

    return emit(root)


def _word_end(text):
    return r"(?!\p{L})" if text[-1].isalpha() else ""


def _literal(tokenizer, strings):
    return tokenizer.encode_batch_fast(strings, add_special_tokens=False)


def _suffix_guards(engine, stems):
    # A short word can begin with a single stage-one letter despite there
    # being a longer token with that prefix. Query the actual stage-one BPE
    # for possible continuations, independently of the indentation depth.
    fragments = [engine._pieces[i].decode("utf-8", "replace") for i in engine.perm[128 : engine.cutoff]]
    short = [s for s in fragments if s.isalpha() and len(s) <= 3]
    guards = {}
    for stem in sorted(stems):
        initial = engine._raw.encode(" " + stem, add_special_tokens=False).ids
        # A word can exist with its leading space but lack a standalone suffix.
        continuations = sorted(
            set(short)
            | {s[2:] for s in fragments if s.startswith(" " + stem) and len(s) <= 5 and s[2:].isalpha()}
        )
        rows = _literal(engine._raw, [" " + stem + s for s in continuations])
        rejected = [
            s for s, row in zip(continuations, rows, strict=True) if row.ids[: len(initial)] != initial
        ]
        # A long identifier can continue at a case transition, e.g. qName.
        # A short prefix that cannot extend the first token also needs no veto.
        first = {s[2] for s in fragments if s.startswith(" " + stem) and len(s) > 2 and s[2].isalpha()}
        long_word = _trie(first) + r"\p{L}{3}" if first else r"\p{L}{4}"
        guards[stem] = long_word + ("|" + _trie(rejected) + r"(?!\p{L})" if rejected else "")
    return guards, [s for s in short if len(s) == 1]


def _competition(edges, left, limit, depth):
    """Earlier right-hand merges can preempt this pair or be preempted in turn."""
    choices = defaultdict(set)
    for rank, right, word in edges.get(left, ()):
        if rank >= limit:
            break
        if not word.strip() or "\ufffd" in word:
            continue
        guard = _word_end(word)
        if depth:
            earlier = _competition(edges, right, rank, depth - 1)
            if earlier:
                guard += "(?!" + earlier + ")"
        choices[guard].add(word)
    return "|".join(_trie(words) + tail for tail, words in sorted(choices.items()))


def _indentation(engine, surfaces, edges):
    indented = {
        s: i
        for i, s in surfaces.items()
        if i >= engine.cutoff
        and s.startswith(("  ", "\t\t"))
        and "\ufffd" not in s
        and (s.strip() or " " in s)
    }
    stems = {s.strip() for s in indented if len(s.strip()) == 1 and s.strip().isalpha()}
    guards, letters = _suffix_guards(engine, stems)
    prefixes = {surfaces[engine.parts[i][-1]] for i in indented.values()}
    extensions = defaultdict(set)
    for j in range(128, engine.cutoff):
        word = surfaces[j]
        for size in range(1, len(word)):
            if word[:size] in prefixes:
                extensions[word[:size]].add(word[size:])
    # Share guards between different indentation widths. Longer literals
    # have priority, including when a short token is a prefix of a phrase.
    groups = defaultdict(set)
    comma_blank = next(
        (
            rank
            for rank, (l, r) in enumerate(engine.rules, engine.cutoff)
            if surfaces[l] == "," and surfaces[r] == " "
        ),
        len(surfaces),
    )
    for surface, i in indented.items():
        last = engine.parts[i][-1]
        veto = set()
        for rank, right, text in edges.get(last, ()):
            if rank >= i:
                break
            if text.startswith(" ") and text.strip():
                veto.add(_escape(text) + _word_end(text))
            if text == " ":
                veto.add(r" (?=\z|\p{N}| \S)")
            if text == ")":
                earlier = _competition(edges, right, rank, 1)
                veto.add(r"\)(?![\r\n]" + ("|" + earlier if earlier else "") + ")")
        if surface.endswith(" "):
            veto.add(r"\S")
        elif surface[-1].isalpha():
            veto.add(guards.get(surface.strip(), r"\p{Ll}" if surface[-1].islower() else r"\p{L}"))
        else:
            # Leave punctuation runs such as Markdown fences and closing
            # tags intact when the next character continues the run.
            prefix = surfaces[last]
            longer = extensions[prefix]
            if longer:
                # When a newline binds to the last punctuation mark first,
                # the apparent extension may not consume the current prefix.
                extensions_here = defaultdict(set)
                for tail in longer:
                    suffix = ""
                    if len(tail) == 1 and not tail.isspace():
                        test = engine._raw.encode(prefix + tail + "\n").ids
                        if surfaces[test[0]] == prefix:
                            suffix = r"(?!\n)"
                    extensions_here[suffix].add(tail)
                for suffix, tails in extensions_here.items():
                    veto.add(_trie(tails) + suffix)
            # A learned punctuation + word pair can take priority over the
            # indentation, even when the word is a prefix of a longer word.
            if len(surface) == 3 and surface.startswith("  "):
                continuations = {
                    text for rank, _, text in edges.get(last, ()) if rank < i and text.isalpha()
                }
                if continuations:
                    veto.add(_trie(continuations) + r"(?!\p{L})")
        # A preceding comma can take the first blank before the
        # indentation pair becomes eligible.
        if not surface.startswith("   ") and comma_blank < i:
            veto.add(r"(?<=," + _escape(surface) + ")")
        groups[(len(surface.lstrip(" \t")), "|".join(sorted(veto)))].add(surface)
    terms = [_trie(groups[k]) + ("(?!" + k[1] + ")" if k[1] else "") for k in sorted(groups, reverse=True)]
    return r"(?<![ \t])(?=  |\t\t)" + _choice(terms), letters


def _hyphens(engine, surfaces, letters):
    # Only the hyphen-aware recipes allow a word-internal hyphen.
    after = r"(?<= -)(?=\p{L})"
    joined = {surfaces[r] for l, r in engine.rules if surfaces[l] == " -" and surfaces[r][0].isalpha()}
    if joined:
        after += "(?!" + _trie(joined) + r"(?!\p{L}))"
    if r"(?:-\p{L}+)" not in engine._split_pattern:
        return after
    prefixes = {
        surfaces[left]
        for left, right in engine.rules
        if surfaces[right] == "-" and surfaces[left][-1].isalpha()
    }
    guards = []
    for prefix in sorted(prefixes):
        if len(prefix) > 1:
            guards.append("(?<!" + _escape(prefix) + ")")
            continue
        # A standalone last letter can itself be the left half of a dash rule.
        guards.append(r"(?<!\A" + _escape(prefix) + ")")
        guards.append(r"(?<![^\p{L} ]" + _escape(prefix) + ")")
        if prefix.isupper():
            guards.append(r"(?<!\p{Lu}" + _escape(prefix) + ")")
        previous = [s for s in letters if surfaces[engine._raw.encode(" " + s + prefix).ids[-1]] == prefix]
        if previous:
            guards.append("(?<! " + _trie(previous) + _escape(prefix) + ")")
    return r"(?<=\p{L})(?=-(?!\p{L}))" + "".join(guards) + "|" + after


def _punctuation(engine, surfaces):
    # Protect learned bridges in markup, code and mathematics such as </a
    # and }\right. Elsewhere two punctuation characters form a boundary.
    exceptions = defaultdict(set)
    for left, right in engine.rules:
        a, b = surfaces[left], surfaces[right]
        if (
            len(a) >= 2
            and b[0].isalpha()
            and "\ufffd" not in a + b
            and all(not c.isalnum() and not c.isspace() for c in a[-2:])
        ):
            exceptions[a[-2:]].add(b)
    veto = "".join(
        "(?!(?<=" + _escape(a) + ")" + _trie(words) + ")" for a, words in sorted(exceptions.items())
    )
    return r"(?<=[^\p{N}\p{L}\s]{2})(?=\p{L})" + veto


def _boundaries(engine, surfaces):
    edges = defaultdict(list)
    for rank, (left, right) in enumerate(engine.rules, engine.cutoff):
        edges[left].append((rank, right, surfaces[right]))
    indents, letters = _indentation(engine, surfaces, edges)
    return "|".join(
        (
            indents,
            r"(?<=,)(?=  \s)",
            r"(?<![^\s\p{L}\p{N}]),  (?=\p{N})",
            _hyphens(engine, surfaces, letters),
            r"(?<=\s)(?=[^\S\r\n]\S)",
            r"(?<= [_.])(?=\p{L})",
            _punctuation(engine, surfaces),
        )
    )


def _flat_spec(engine, pattern):
    spec = json.loads(engine.base.to_str())
    model = spec["model"]
    model["vocab"] = engine.get_vocab()
    model["ignore_merges"] = False  # A direct vocabulary hit could emit a reserved control.
    model["merges"].extend(
        [[engine.id_to_token(engine.perm[a]), engine.id_to_token(engine.perm[b])] for a, b in engine.rules]
    )
    steps = spec["pre_tokenizer"]["pretokenizers"]
    steps[0]["pattern"]["Regex"] = engine._split_pattern.split("|")[1]
    steps.insert(
        0, {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}
    )
    return spec


def _alternate_merges(engine, spec, surfaces):
    """Append only routes to existing trained phrase IDs, preserving the original ranks."""
    vocab, merges = spec["model"]["vocab"], spec["model"]["merges"]
    initial = len(merges)
    known = set(map(tuple, merges))
    targets = [
        (engine.perm[i], s)
        for i, s in surfaces.items()
        if i >= engine.cutoff
        and "\ufffd" not in s
        and ("  " in s or "\t\t" in s or re.match(r"[^\w\s]{2}", s))
    ]
    gold = engine.raw_batch([s for _, s in targets])
    wanted = [
        (idx, s)
        for (idx, s), row in zip(targets, gold, strict=True)
        if row == [idx] or (s.endswith("  ") and engine.raw_batch([s + "1"])[0][0] == idx)
    ]
    phrases = set(engine.perm[engine.cutoff :])
    for _ in range(8):
        tok = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
        tok.encode_special_tokens = True
        rows = _literal(tok, [s for _, s in wanted])
        failed = [row.ids for (idx, _), row in zip(wanted, rows, strict=True) if row.ids != [idx]]
        extra = set()
        for ids in failed:
            pieces = [engine.id_to_token(i) for i in ids]
            for a, b in itertools.pairwise(pieces):
                if (a, b) not in known and vocab.get(a + b) in phrases:
                    extra.add((a, b))
        if not extra:
            if tok.get_vocab() != engine.get_vocab():
                raise ValueError("Compiler changed the vocabulary")
            return tok, {
                "alternate_merges": len(merges) - initial,
                "phrase_probes": len(wanted),
                "unresolved_phrases": len(failed),
            }
        known.update(extra)
        # Alternate routes must not change order when only the embedding rows
        # are permuted. Rank them by learned ID, then by the constituent pair.
        ranks = {idx: rank for rank, idx in enumerate(engine.perm)}
        merges.extend([list(pair) for pair in sorted(extra, key=lambda p: (ranks[vocab["".join(p)]], p))])
    raise ValueError("Alternate merge compilation did not converge")


def compile_json(engine, *, refine=True, program=DEFAULT_PROGRAM):
    """Build an approximate single-stage candidate and its compilation statistics."""
    if not isinstance(engine, SuperBPE):
        raise TypeError("Expected a trained two-stage SuperBPE tokenizer")
    if engine.repair_boundaries:
        raise ValueError("Boundary repair requires the two-stage export with repair_boundaries=True.")
    if engine.coverage or "unicode_upgrade" in engine.manifest:
        raise ValueError("Coverage profiles require the two-stage export. Use export-hf --fast.")
    surfaces = {i: engine.decode([idx], skip_special_tokens=False) for i, idx in enumerate(engine.perm)}
    pattern = _boundaries(engine, surfaces)
    tok, report = _alternate_merges(engine, _flat_spec(engine, pattern), surfaces)
    if not refine:
        return tok, dict(report, regex_chars=len(pattern))
    record = saved_program(engine, program)
    tok, routes = closure(engine, tok, contextual_whitespace=record.get("contextual_whitespace", False))
    stats = apply_boundaries(engine, tok, record["decisions"], pattern)
    report["initial_unresolved_phrases"] = report.pop("unresolved_phrases")
    return tok, dict(
        report,
        **routes,
        **stats,
        version=COMPILER_VERSION,
        rules_sha256=engine.manifest["rules_sha256"],
        stage1_sha256=engine.manifest["stage1_sha256"],
    )


def check_export(folder, engine, *, program=DEFAULT_PROGRAM):
    """Prevent accidentally evaluating an older compiler or boundary program."""
    from .runtime import _sha

    if engine.repair_boundaries:
        raise ValueError("Boundary repair requires the two-stage export with repair_boundaries=True.")
    if engine.coverage or "unicode_upgrade" in engine.manifest:
        raise ValueError("Coverage profiles require the two-stage export. Use export-hf --fast.")
    folder = Path(folder)
    stats = json.loads((folder / "compiler.json").read_bytes())
    if (
        stats.get("version") != COMPILER_VERSION
        or stats.get("normalization", "romanian") != engine.normalization
        or stats.get("rules_sha256") != engine.manifest["rules_sha256"]
        or stats.get("stage1_sha256") != engine.manifest["stage1_sha256"]
        or stats.get("program_sha256") != _sha(Path(program))
        or stats.get("tokenizer_sha256") != _sha(folder / "tokenizer.json")
        or stats.get("config_sha256") != _sha(folder / "tokenizer_config.json")
    ):
        raise ValueError("Stale or changed stock export. Rebuild in a fresh directory.")
    return stats


def _validate(folder, engine, controls):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if not tokenizer.is_fast or tokenizer.get_vocab() != engine.get_vocab():
        raise ValueError("Vocabulary drift after loading the export")
    if not tokenizer.split_special_tokens or tokenizer(
        controls, add_special_tokens=False
    ).input_ids != engine.raw_batch(controls):
        raise ValueError("The installed Transformers version did not preserve literal controls")
    for i, control in enumerate(controls):
        if (
            tokenizer.decode([i], skip_special_tokens=True)
            or tokenizer.decode([i], skip_special_tokens=False) != control
        ):
            raise ValueError(f"Incorrect decoding for control {i}")


def export_native_json(
    output, *, name=DEFAULT, aligned=False, normalization="romanian", allow_approximate=False, program=DEFAULT_PROGRAM,
    repair_boundaries=False,
):
    """Write stock HF files to a new directory. No checkpoint is changed or uploaded."""
    if not allow_approximate:
        raise ValueError("Set allow_approximate=True to acknowledge that IDs can differ")
    if repair_boundaries:
        raise ValueError("Boundary repair requires the two-stage export-hf command")
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"Choose a new directory. {target} already exists.")
    from transformers import PreTrainedTokenizerFast

    engine = load(name, aligned=aligned, normalization=normalization)
    backend, stats = compile_json(engine, program=program)
    controls = [engine.id_to_token(i) for i in range(128)]
    # AddedToken recognition and decode skipping are independent policies.
    # The former is a runtime flag in Tokenizers and is saved in HF config only.
    hf = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        split_special_tokens=True,
        padding_side="left",
        bos_token=controls[0],
        eos_token=controls[1],
        pad_token=controls[2],
        extra_special_tokens=controls[3:],
        clean_up_tokenization_spaces=False,
        model_input_names=["input_ids", "attention_mask"],
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp) / "candidate"
        hf.save_pretrained(folder)
        _validate(folder, engine, controls)
        for filename in ("LICENSE", "NOTICE"):
            (folder / filename).write_bytes(_notice(filename))
        from .runtime import _sha

        meta = dict(
            model=name,
            aligned=aligned,
            normalization=normalization,
            approximate=True,
            **stats,
            program_sha256=_sha(Path(program)),
            tokenizer_sha256=_sha(folder / "tokenizer.json"),
            config_sha256=_sha(folder / "tokenizer_config.json"),
        )
        notice = ""
        if meta["program_sha256"] != _sha(DEFAULT_PROGRAM):
            meta["custom_program"] = True
            notice = (
                "**Custom calibration.** Evaluate on independent inputs before drawing conclusions.\n\n"
            )
        (folder / "compiler.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        (folder / "README.md").write_text(
            f"# Experimental RAI {display_name(name)}\n\n{notice}"
            "Approximate single-stage tokenization. IDs and offsets can differ from the trained "
            "two-stage model. Use for evaluation only. See compiler.json for the ID layout.\n\n"
            "Load this directory with AutoTokenizer.from_pretrained('.', trust_remote_code=False). "
            "Keep tokenizer_config.json for literal control spellings. A bare Tokenizer.from_file "
            "requires encode_special_tokens=True after every reload. Do not tokenize a rendered chat "
            "as one string. Use rai_superbpe.native_json.native_chat_ids for trusted ChatML.\n",
            encoding="utf-8",
        )
        folder.rename(target)
    return stats


def native_chat_ids(tokenizer, messages, *, tools=None, add_generation_prompt=False):
    """Return one ChatML ID sequence. Only the local trusted template inserts control IDs."""
    from uuid import uuid4

    from .rai_chat import chat_batch
    from .stream import _ROLES

    if not tokenizer.split_special_tokens:
        raise ValueError("Chat requires split_special_tokens=True")
    if not messages or any(m.get("role") not in _ROLES for m in messages):
        raise ValueError("Expected messages with valid ChatML roles")
    for msg in messages:
        if not isinstance(msg.get("content", ""), str):
            raise TypeError("Expected text content")
        if msg["role"] != "assistant" and (msg.get("reasoning_content") or msg.get("tool_calls")):
            raise ValueError("Only assistant messages carry reasoning or tool calls")
    marker = uuid4().hex
    template = Path(__file__).with_name("chat_template.jinja").read_text(encoding="utf-8")
    rendered = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        chat_template=template,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        sanitize_control_tokens=False,
        rai_marker=marker,
    )

    class Literal:
        token_to_id = staticmethod(tokenizer.backend_tokenizer.token_to_id)

        @staticmethod
        def raw_batch(texts):
            rows = (
                tokenizer(texts, add_special_tokens=False, split_special_tokens=True).input_ids
                if texts
                else []
            )
            if any(i < 128 for row in rows for i in row):
                raise ValueError("Reserved ID emitted while encoding literal chat data")
            return rows

    return chat_batch(Literal(), [rendered], marker, False, False)[0]["input_ids"]

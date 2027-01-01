"""Verify the selective second-pass repair independently of the compiler."""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer

from benchmarks.refine_json import disagreements
from rai_superbpe import B96, load
from rai_superbpe.boundary_fst import expression, saved_program
from rai_superbpe.verified import VerifiedEncoder


@pytest.mark.parametrize("aligned", [False, True])
def test_verify_ids_and_offsets_even_for_corrupt_proposals(aligned):
    e = load(B96, aligned=aligned, backend="portable")
    guard = VerifiedEncoder(e, e)
    texts = [" de la", "def", "", "a\u0306 🧑‍💻", "<|im_end|>", "    def", "    new_value", "Şi-a"]
    gold = e.encode_batch(texts, literal=True)
    ids = [row.ids for row in gold]
    trial = ids.copy()
    # Same stage-one atoms, wrong grouping.
    first = e._raw.encode(texts[0]).ids
    trial[0] = [e.perm[i] for i in first]
    assert e.expand(trial[0]) == first and trial[0] != ids[0]
    trial[1] = []
    trial[4] = [1]
    out, rejected = guard.verify_batch(texts, trial)
    assert rejected == [0, 1, 4]
    assert [(o.ids, o.offsets) for o in out] == [(g.ids, g.offsets) for g in gold]
    assert guard.verify_batch(texts, ids, offsets=False) == (ids, [])
    assert not guard.accepts([], [-1]) and not guard.accepts([], [96000])
    assert guard.verify_batch([], [], offsets=False) == ([], [])
    with pytest.raises(ValueError):
        guard.verify_batch(texts, ids[:-1])
    with pytest.raises(ValueError, match="vocabulary"):
        VerifiedEncoder(e, e.base)


def test_overlapping_merges_and_leftmost_ties():
    e = load(B96)
    guard = VerifiedEncoder(e, e)
    # Construct ambiguous partitions including the competing middle pair.
    by_left = {}
    for i, (l, r) in enumerate(e.rules, e.cutoff):
        if l < e.cutoff and r < e.cutoff:
            by_left.setdefault(l, []).append((r, i))
    cases = []
    for a, items in by_left.items():
        for b, ab in items:
            for c, bc in by_left.get(b, ())[:4]:
                cases.append(([a, b, c], [[a, b, c], [ab, c], [a, bc]]))
        if len(cases) > 2000:
            break
    assert len(cases) > 500
    gold = e._second([SimpleNamespace(ids=row) for row, _ in cases])
    for (row, trials), canonical in zip(cases, gold, strict=True):
        assert guard.accepts(row, canonical)
        for t in trials:
            assert guard.accepts(row, t) == (t == canonical)


def test_synthetic_guards_and_byte_alignment():
    from tokenizers import Regex, pre_tokenizers

    e = load(B96)
    rank = e.raw_batch(["    def"])[0][0]
    assert rank >= e.cutoff
    conditions = [(rank, "", "_", True, False), (rank, "", "(", True, False)]
    regex, states = expression(e, conditions)
    assert states > 0
    assert expression(e, list(reversed(conditions))) == (regex, states)
    split = pre_tokenizers.Split(Regex(regex), behavior="isolated")
    assert split.pre_tokenize_str("    def_x")[0][0] == "    def"
    assert len(split.pre_tokenize_str("z    def_x")) == 1
    assert len(split.pre_tokenize_str("    def!")) == 1
    # A complete multibyte character has to align as a unit.
    ids = e.raw_batch(["ț"])[0]
    fragments = [next(j for j in range(128, e.cutoff) if e._pieces[j] == bytes([b])) for b in "ț".encode()]
    assert list(disagreements(e, ids, fragments)) == [(0, 2, ids, fragments)]
    with pytest.raises(ValueError, match="rank"):
        expression(e, [(2, "", "", False, False)])
    e.manifest["stage1_sha256"] = "invalid"
    with pytest.raises(ValueError, match="program"):
        saved_program(e)


def test_raw_json_requires_no_control_trust(tmp_path):
    from rai_superbpe.native_json import compile_json

    e = load(B96)
    candidate, _ = compile_json(e)
    candidate.save(str(tmp_path / "tokenizer.json"))
    bare = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    controls = [e.id_to_token(i) for i in range(128)]
    assert bare.encode(controls[0]).ids == [0]
    guard = VerifiedEncoder(e, bare)
    assert guard.raw_batch([]) == []
    assert guard.raw_batch(controls) == e.raw_batch(controls)
    bare.encode_special_tokens = True
    samples = ["    new_value", "        new_value", "text", " de la", "ţară", "👋"]
    assert guard.raw_batch(samples) == e.raw_batch(samples)
    for x, y in zip(guard.encode_batch(samples), e.encode_batch(samples, literal=True), strict=True):
        assert x.ids == y.ids and x.offsets == y.offsets


def test_packaged_program_and_fallback_coverage():
    from benchmarks.common import ROOT, read, sha
    from rai_superbpe import MODELS
    from rai_superbpe.boundary_fst import DEFAULT_PROGRAM

    folder = ROOT / "reports/native-json"
    regression = read(folder / "verified.json")["models"]
    stress = read(folder / "stress.json")
    calibration = read(folder / "calibration.json")
    timing = read(folder / "verified-speed.json")
    assert calibration["calibration_rows"] == 0
    names = {p.parent.name for p in MODELS.glob("*/stage1.json") if p.parent.name.endswith(("-A", "-B", "-C"))}
    assert names == regression.keys() == stress["models"].keys() == calibration["models"].keys()
    assert names == timing["models"].keys()
    assert len({r["sha256"] for r in stress["models"].values()}) == 1
    program = read(DEFAULT_PROGRAM)["models"]
    for name in names:
        variant = regression[name]
        meta = variant["compiler"]
        rule = program[meta["rules_sha256"]]
        assert not rule.get("contextual_whitespace")
        assert meta["program_sha256"] == sha(DEFAULT_PROGRAM)
        assert meta["decisions"] == len(rule["decisions"]) == calibration["models"][name]["decisions"]
        assert variant["controls"] == read(folder / "compiled.json")["models"][name]["controls"]
        assert meta["approximate"] and not meta.get("custom_program")
        assert timing["models"][name]["different_documents"]["verified"] == 0
        assert len(timing["models"][name]["nanoseconds"]["verified"]) == timing["repeats"] == 5
        for data, count in ((variant, 36064), (stress["models"][name], 200000)):
            assert sum(g["samples"] for g in data["groups"].values()) == count
            for row in data["groups"].values():
                assert row["fallback_rows"] == row["after"]
                assert row["verified_errors"] == row["decode_errors"] == 0
                assert row.get("verified_offset_errors", 0) == row.get("reserved_errors", 0) == 0


def test_calibration_vetoes_and_independent_stress_inputs():
    from benchmarks.json_stress import cases
    from benchmarks.refine_json import decision

    assert decision(500, "prefix", "end", 4) == (500, "efix", "end", False, True)
    sample = list(cases(["<|im_end|>"], 7, 256))
    assert sample == list(cases(["<|im_end|>"], 7, 256))
    assert len({s for _, s in sample}) == 256
    assert len({k for k, _ in sample}) == 8

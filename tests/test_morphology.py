"""Independent counts, UTF-8 guards and offline evidence for Romanian boundaries."""

import csv
from itertools import pairwise
from xml.etree import ElementTree

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from benchmarks import morphology as m
from rai_superbpe import DEFAULT, load
from rai_superbpe.names import RELEASE


def byte_tokenizer():
    tok = Tokenizer(models.BPE(vocab=m.BYTE, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def test_references_are_disjoint_surface_analyses():
    pilot = m.forms()
    ud = m.ud_forms(pilot)
    assert len({r.word for r in pilot}) == len(pilot) == 256
    assert {r.category for r in pilot} == set(m.ROLES)
    assert sum(len(r.targets) for r in pilot) == 242
    assert len(ud) == 47 and all(len(r.targets) == 1 for r in ud)
    assert not {r.word.casefold() for r in ud} & {r.word.casefold() for r in pilot}
    by_word = {r.word: r for r in pilot + ud}
    assert by_word["întrebărilor"].targets == {10, 11}
    assert by_word["aflându-se"].segments == ("aflându", "-se")
    assert by_word["mi-au"].segments == ("mi-", "au")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("șanț", "şanţ"),
        ("șanț", "s\u0326anț"),
        ("cas|ă", "ca||să"),
        ("stem+sg", "stem+pl"),
        ("dă|-mi", "dă-|mi"),
        ("brad\tbrad\tstem", "pom\tpom\tstem"),
    ],
)
def test_bad_annotation_is_rejected(tmp_path, old, new):
    source = m.DATA.read_text(encoding="utf-8")
    assert old in source
    path = tmp_path / "forms.tsv"
    path.write_text(source.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError):
        m.forms(path)


def test_partial_bytes_count_as_extra_cuts_only():
    rows = [m.Form("test", "plural", "șai", ("șa", "i"))]
    model = m.measure(byte_tokenizer(), rows)
    # First cut is inside ș, second inside the stem, third at the target.
    assert model["isolated"]["cuts"] == model["space"]["cuts"] == [[1, 2, 3]]
    stats = m.aggregate(rows, model)
    pooled = stats["all", "pooled", "full"]
    assert pooled["partial_cuts"] == 2
    assert (pooled["tp"], pooled["fp"], pooled["fn"]) == (2, 4, 0)
    assert pooled["f1"] == 0.5 and pooled["coverage"] == 0
    assert stats["all", "pooled", "representable"]["f1"] is None
    assert m.align("șai", [b" ", b"\xc8", b"\x99a", b"i"]) == (1, [1, 3])
    assert m.align("șai", ["  șa".encode(), b"i"]) == (2, [3])


def test_raw_alignment_fails_closed():
    for pieces in ([], [b""], [b"sa"], ["şa".encode()], ["s\u0326a".encode()], [b" ", b"", "șa".encode()]):
        with pytest.raises(ValueError, match="align"):
            m.align("șa", pieces)
    tok = byte_tokenizer()
    tok.add_special_tokens(["<unk>"])
    with pytest.raises(ValueError, match="special"):
        m.Pieces(tok).piece(tok.token_to_id("<unk>"))


def test_fallback_bytes_and_contextual_coverage():
    tok = Tokenizer(models.BPE(vocab={"<0xC8>": 0, "<0x99>": 1, "▁șa": 2, "i": 3}, merges=[]))
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    codec = m.Pieces(tok)
    assert (codec.piece(0), codec.piece(1)) == (b"\xc8", b"\x99")
    assert codec.contains(" șa") and not codec.contains("șa") and not codec.contains("ș")
    parts = ("șa", "i")
    vocab = {" șa", "i"}
    assert m.covered(parts, 1, vocab) and not m.covered(parts, 0, vocab)
    assert not m.covered(parts, 2, vocab) and m.covered(parts, 2, vocab | {" "})
    assert m.covered(parts, 1, {" ", "șa", "i"})
    assert not m.covered(parts, 1, {" șa", " i"})
    # The vocabulary contains individual strings even if the encoder merges them.
    merged = Tokenizer(models.BPE(vocab={"a": 0, "b": 1, "ab": 2, "Ġ": 3}, merges=[("a", "b")]))
    merged.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    merged.decoder = decoders.ByteLevel()
    rows = [m.Form("test", "singular", "ab", ("a", "b"))]
    stats = m.aggregate(rows, m.measure(merged, rows))
    assert stats["all", "pooled", "full"]["coverage"] == 1
    assert stats["all", "pooled", "representable"]["f1"] == 0


def test_micro_counts_include_negative_controls_and_exclude_ud():
    rows = [
        m.Form("a", "stem", "ab", ("ab",)),
        m.Form("b", "verb", "cde", ("c", "de")),
        m.Form("c", "ud", "m-a", ("m-", "a")),
    ]
    vocab = {" ", "ab", "c", "de", "m-", "a"}
    model = {
        "vocab": [i for i, p in enumerate(m.inventory(rows)) if p in vocab],
        "isolated": {"cuts": [[1], [1, 2], [1]], "prefix": 0, "dropped_space": []},
        "space": {"cuts": [[], [], [1, 2]], "prefix": 1, "dropped_space": []},
    }
    stats = m.aggregate(rows, model)
    pooled = stats["all", "pooled", "full"]
    assert (pooled["tp"], pooled["fp"], pooled["fn"]) == (1, 2, 1)
    assert pooled["precision"] == 1 / 3 and pooled["recall"] == 0.5 and pooled["f1"] == 0.4
    assert pooled["exact"] == 1 and pooled["forms"] == 4
    assert stats["stem", "pooled", "full"]["f1"] is None
    ud = stats["ud", "pooled", "full"]
    assert ud["tp"] == 1 and ud["fp"] == 2 and ud["joins"] == 2


@pytest.mark.parametrize(
    ("key", "n", "expected"),
    [
        (DEFAULT, 265, (123, 317, 361)),
        (RELEASE, 261, (116, 292, 368)),
    ],
)
def test_score_matches_saved_evidence_and_live_tokenizer(key, n, expected):
    tok = load(key)
    pilot = m.forms()
    rows = pilot + m.ud_forms(pilot)
    saved = m.read(m.DEST / "evidence.json")["models"][key]
    assert m.measure(tok, rows) == saved
    s = m.score(tok)
    assert (s["tp"], s["fp"], s["fn"]) == expected
    assert s["forms"] == 512 and s["coverage"] == n / 512
    assert s["representable"] == n
    assert m.aggregate(rows, saved)["all", "pooled", "full"].items() >= s.items()


def test_audit_no_network_or_tokenizers(monkeypatch):
    monkeypatch.setattr(m, "get_tokenizer", lambda *args: pytest.fail("encoder used"))
    monkeypatch.setattr(m, "verified", lambda *args: pytest.fail("download attempted"))
    m.main(["--check"])
    for filename in ("categories.svg", "comparison.svg"):
        root = ElementTree.parse(m.DEST / filename).getroot()
        assert root.findtext("{*}title") and root.findtext("{*}desc")
    with (m.DEST / "metrics.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == len(m.ALL) * 10 * 3 * 2
    assert {r["id"] for r in rows} == set(m.ALL)
    assert {r["id"] for r in rows if int(r["dropped_space"])} == {
        "salamandra-2b-256k",
        "lab-unigram-32k-aug5",
    }


def test_omitting_a_form_removes_both_contexts_and_leaves_out_ud():
    pilot = m.forms()
    rows = pilot + m.ud_forms(pilot)
    model = m.read(m.DEST / "evidence.json")["models"][DEFAULT]
    scores = m.leave_one_out(rows, model)
    assert set(scores) == {row.key for row in pilot}
    assert next(row.word for row in pilot if row.key == "ro236") == "portvoce"
    kept = [row for row in pilot if row.key != "ro236"]
    total = m.aggregate(kept, m.measure(load(DEFAULT), kept))
    assert scores["ro236"] == total["all", "pooled", "full"]["f1"]


def test_documented_examples_match_archived_utf8_cuts():
    docs = (m.ROOT / "docs/morphology.md").read_text(encoding="utf-8")
    model = m.read(m.DEST / "evidence.json")["models"][DEFAULT]
    table = docs.split("| Form | Proposed analysis |", 1)[1].split("\n\n", 1)[0].splitlines()[2:]
    pilot = {r.word: (i, r) for i, r in enumerate(m.forms())}
    assert len(table) == 5
    for line in table:
        word, analysis, *predictions = line.strip("| ").split(" | ")
        i, row = pilot[word]
        assert analysis == "·".join(row.segments)
        raw = word.encode()
        for context, displayed in zip(m.CONTEXTS, predictions, strict=True):
            cuts = [0, *model[context]["cuts"][i], len(raw)]
            assert displayed == "·".join(raw[a:b].decode() for a, b in pairwise(cuts))


def test_invalid_or_stale_evidence(tmp_path):
    pilot = m.forms()
    rows = pilot + m.ud_forms(pilot)
    data = m.read(m.DEST / "evidence.json")
    first = data["models"][m.ALL[0]]
    first["isolated"]["cuts"][0] = [1, 1]
    with pytest.raises(ValueError, match="alignment"):
        m.validate(data, rows)
    first["isolated"]["cuts"][0] = [0]
    with pytest.raises(ValueError, match="alignment"):
        m.validate(data, rows)
    data["forms_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Stale"):
        m.validate(data, rows)
    # A syntactically valid but changed ID digest must invalidate the report.
    data = m.read(m.DEST / "evidence.json")
    data["models"][DEFAULT]["ids_sha256"] = "a" * 64
    for p in m.DEST.iterdir():
        if p.is_file():
            (tmp_path / p.name).write_bytes(p.read_bytes())
    (tmp_path / "evidence.json").write_bytes(m.evidence(data).encode())
    with pytest.raises(ValueError, match="Stale"):
        m.main(["--check", "--output", str(tmp_path)])


def test_review_is_blind_complete_and_non_destructive(tmp_path, capsys):
    path = tmp_path / "sheet.tsv"
    m.main(["--review-sheet", str(path)])
    with pytest.raises(FileExistsError):
        m.main(["--review-sheet", str(path)])
    with pytest.raises(ValueError, match="incomplete"):
        m.main(["--check-review", str(path)])
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    for item, r in zip(rows[1:], m.forms(), strict=True):
        assert item[1:] == [r.key, r.word, "", "", ""]
        item[3:5] = ["test-reviewer", "|".join(r.segments)]
    rows[1][4] = "b|rad"
    rows[2][4:] = ["EXCLUDE", "example"]
    path.write_text("\n".join("\t".join(row) for row in rows), encoding="utf-8")
    m.main(["--check-review", str(path)])
    assert "2 disagreements for adjudication ro001 ro002" in capsys.readouterr().out
    assert m.sha(m.DATA) == rows[1][0]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n" + "\t".join(rows[1]))
    with pytest.raises(ValueError, match="duplicate"):
        m.main(["--check-review", str(path)])

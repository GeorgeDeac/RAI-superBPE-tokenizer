"""Compatibility and byte conservation for the experimental Unicode tail."""
import csv
import json
import random
import shutil
from hashlib import sha256
from itertools import islice
from pathlib import Path

import pytest

from rai_superbpe import B96, UNICODE, MODELS, load, load_path, normalize
from rai_superbpe.runtime import _complete
from training.unicode_upgrade import (
    BASE, BUDGETS, PADDED_BUDGETS, SOURCE, extend_checkpoint, extension_rules,
)


@pytest.fixture(scope="module")
def base():
    return load(UNICODE)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return extend_checkpoint(SOURCE, tmp_path_factory.mktemp("unicode") / "extended", max(BUDGETS))


@pytest.fixture(scope="module")
def upgraded(folder):
    return load_path(folder)


def test_original_ids_and_rank_order(base, upgraded, folder):
    assert upgraded.get_vocab_size() == BASE + max(BUDGETS)
    assert upgraded._surface[:BASE] == base._surface
    assert upgraded.parts[:BASE] == base.parts
    assert upgraded.rules[:len(base.rules)] == base.rules
    meta = upgraded.manifest
    provenance = meta["unicode_upgrade"]
    assert meta["min_documents"] == 0
    assert provenance["source_min_documents"] == base.manifest["min_documents"]
    assert provenance["source_coverage"] == base.manifest["coverage"]
    assert provenance["source_rules_sha256"] == base.manifest["rules_sha256"]
    assert provenance["zero_counts_from_id"] == 96_000
    assert (folder / "rules.tsv").read_bytes().startswith((MODELS / B96 / "rules.tsv").read_bytes())
    assert sum(provenance["families"].values()) == max(BUDGETS)
    regenerated = list(islice(extension_rules(base), max(BUDGETS)))
    assert [(a, b) for a, b, _ in regenerated] == upgraded.rules[len(base.rules):]
    for extra in BUDGETS + PADDED_BUDGETS:
        assert {family for _, _, family in regenerated[:extra]} == set(provenance["families"])


def test_every_rule_consumes_only_fragments_and_every_scalar_is_reachable(upgraded):
    forms, ids = [], []
    for i in range(BASE, upgraded.get_vocab_size()):
        a, b = upgraded.rules[i - upgraded.cutoff]
        assert 128 <= a < i and 128 <= b < upgraded.cutoff
        x, y = upgraded._pieces[a], upgraded._pieces[b]
        assert not _complete(x) and not _complete(y)
        assert upgraded._pieces[i] == x + y
        if _complete(x + y):
            text = (x + y).decode()
            assert len(text.removeprefix(" ")) == 1
            assert normalize(text) == text and "\ufffd" not in text
            forms.append(text)
            ids.append(i)
        else:
            with pytest.raises(UnicodeDecodeError, match="unexpected end of data"):
                (x + y).decode()
    assert len(forms) > 1800
    assert upgraded.raw_batch(forms) == [[i] for i in ids]
    assert all(enc.offsets == [(0, len(text))]
               for enc, text in zip(upgraded.encode_batch(forms, literal=True), forms, strict=True))


def test_mixed_windows_alignment_backends_and_normalization(base, upgraded, folder):
    # Mix complete tokens, partial prefixes, unknown scripts, controls, numbers
    # and Romanian composing marks at changing boundaries.
    rng = random.Random(9711)
    alphabet = "A<09țȋ\u0306ş\u0327 \t\n🙂🤖🔥🚀👍🏿\u200d👩💻🎉🇷🇴❤\ufe0f∫₀ℝІї۞あ和汉𐍈\ufffd\0"
    texts = ["", "Text în limba română.", "Știință și natură", "a\u0306 Țară. <|im_end|> 👩🏽‍💻", "ş\u0327\u0327"]
    texts += ["".join(rng.choices(alphabet, k=rng.randrange(1, 96))) for _ in range(512)]
    texts += [f"Iași {upgraded.decode([i])} 123!\n"
              for i in range(BASE, upgraded.get_vocab_size()) if _complete(upgraded._pieces[i])]
    old, new = base.raw_batch(texts), upgraded.raw_batch(texts)
    assert new == load_path(folder, backend="portable").raw_batch(texts)
    aligned = load_path(folder, aligned=True)
    assert aligned.perm[:BASE] == load(UNICODE, aligned=True).perm
    assert aligned.perm[BASE:] == list(range(BASE, BASE + max(BUDGETS)))
    assert aligned.raw_batch(texts) == [list(map(aligned.perm.__getitem__, row)) for row in new]
    for text, before, after in zip(texts, old, new, strict=True):
        assert [x for i in after for x in (upgraded.parts[i] if i >= BASE else (i,))] == before
        assert len(after) <= len(before)
        # Repeated cedillas can distinguish the saved two-pass normalizer
        # from normalize(). The extension must reproduce the saved behavior.
        original = base.base.normalizer.normalize_str(text)
        assert upgraded.decode(after, False) == base.decode(before, False) == original
        assert b"".join(map(upgraded._pieces.__getitem__, after)) == original.encode()
        assert min(after, default=128) >= 128
        if all(_complete(base._pieces[i]) for i in before):
            assert before == after
    literal = load_path(folder, normalization="literal")
    assert [literal.decode(row, False) for row in literal.raw_batch(texts)] == texts
    assert literal.encode("<|im_end|>").ids == [4]
    stream, current, prefix = upgraded.stream(), [], ""
    for ch in "România. În Iaşi 👋👩🏿‍💻 💡\nȚară <|im_end|> 🇪🇺":
        stream.append(ch).apply(current)
        prefix += ch
        assert current == upgraded.raw_batch([prefix])[0]


def test_refit_with_different_rules_and_no_alignment(tmp_path, upgraded):
    refit = tmp_path / "refit"
    refit.mkdir()
    shutil.copyfile(MODELS / B96 / "stage1.json", refit / "stage1.json")
    rows = (MODELS / B96 / "rules.tsv").read_bytes().splitlines()
    rows[-2], rows[-1] = rows[-1], rows[-2]
    blob = b"\n".join(rows)  # Deliberately omit the final newline.
    (refit / "rules.tsv").write_bytes(blob)
    meta = json.loads((SOURCE / "manifest.json").read_bytes())
    meta["rules_sha256"] = sha256(blob).hexdigest()
    (refit / "manifest.json").write_text(json.dumps(meta))
    path = extend_checkpoint(refit, tmp_path / "candidate", 256)
    tok = load_path(path)
    assert tok._surface[:BASE] == load_path(refit)._surface
    assert tok._surface[BASE:] == upgraded._surface[BASE:BASE + 256]
    assert tok.manifest["unicode_upgrade"]["source_rules_sha256"] == meta["rules_sha256"]
    assert (refit / "rules.tsv").read_bytes() == blob
    assert not (path / "alignment.json").exists()
    with pytest.raises(FileExistsError):
        extend_checkpoint(refit, path, 256)


def test_reject_incompatible_input(tmp_path):
    with pytest.raises(ValueError, match="extra IDs"):
        extend_checkpoint(SOURCE, tmp_path / "bad", 255)
    with pytest.raises(ValueError, match="original 512 pairs"):
        extend_checkpoint(MODELS / B96, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_archived_experiments_match_nested_rules(folder):
    root = Path(__file__).resolve().parents[1] / "reports" / "unicode-upgrade"
    rules = (folder / "rules.tsv").read_bytes().splitlines(keepends=True)
    usage = json.loads((root / "usage.json").read_bytes())
    coverage = json.loads((SOURCE / "manifest.json").read_bytes())["coverage"]
    assert usage["prefix_sha256"] == coverage["prefix_sha256"]
    assert usage["records"] == coverage["training_records"]
    for prefix, budgets in (("", BUDGETS), ("diagnostic-", BUDGETS + PADDED_BUDGETS)):
        models = json.loads((root / (prefix + "models.json")).read_bytes())
        assert set(map(int, models)) == {0, *budgets}
        for extra in budgets:
            data = b"".join(rules[:len(rules) - max(BUDGETS) + extra])
            assert models[str(extra)]["rules_sha256"] == sha256(data).hexdigest()
            assert models[str(extra)]["vocab"] == BASE + extra
            observed = usage["models"][str(extra)]
            assert 0 < observed["ids_with_10_hits"] <= observed["active_ids"] <= extra
            assert observed["active_ids"] <= observed["new_tokens"] < observed["tokens"]
        rows = {}
        with (root / (prefix + "counts.csv")).open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                assert int(row["longer"]) == int(row["more_partial"]) == 0
                assert int(row["docs"]) > 0
                groups = rows.setdefault(row["domain"], {})
                assert int(row["extra"]) not in groups
                groups[int(row["extra"])] = row
        assert {"web", "code", "maths", "noise-emoji-100"} <= rows.keys()
        assert sum(int(group[0]["docs"]) for group in rows.values()) == (10_676 if prefix else 431_948)
        if prefix:
            assert sum(int(group[0]["docs"]) for key, group in rows.items()
                       if key.startswith("uts51-")) == 2 * 3781
        else:
            assert {"ron_Latn", "ukr_Cyrl", "stress", "wiki", "books", "legal"} <= rows.keys()
        for group in rows.values():
            assert set(group) == {0, *budgets}
            for metric in ("tokens", "partial", "splits"):
                values = [int(group[n][metric]) for n in sorted(group)]
                assert values == sorted(values, reverse=True)

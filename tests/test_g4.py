"""Independent checks for G4 scoring and published generation results."""
import math
from types import SimpleNamespace

import pytest

from benchmarks import g4, g4_report
from benchmarks.parallel import read_counts


@pytest.mark.parametrize("text", ["4.850", "4 850", "4\u00a0850", "4\u202f850", "4850,00.", "4850\nlater"])
def test_accepts_romanian_number(text):
    assert g4.grade(text, "4850", "ro-RO")["correct"]


@pytest.mark.parametrize("text", ["4.85", "4,850", "48 50", "4.850 lei", "4.850,1", "4850..", "", "1.234 567"])
def test_no_partial_number(text):
    assert not g4.grade(text, "4850", "ro-RO")["correct"]


def test_grade_first_line_and_sensitive_identifiers():
    assert g4.grade(" şcoală.\naltceva", "Școală") == dict(answer="școală.", correct=True, strict=False)
    assert g4.grade("01.01.2027", "01.01.2027")["strict"]
    assert not g4.grade("api", "API", case_sensitive=True)["correct"]
    assert not g4.grade("\nAPI", "API")["correct"]
    for expected, locale in [("", ""), ("1,2,3", "ro-RO"), ("1", "other")]:
        with pytest.raises(ValueError):
            g4.grade("1", expected, locale)


def test_diacritic_collision_and_pair_direction():
    pair = dict(a="fata", b="fată", correct="b", review=dict(original="valid", stripped="valid"))
    assert g4.form(pair, "original") == (("fată", "fata"), False, "valid")
    assert g4.form(pair, "stripped") == (("fata", "fata"), False, "collision")
    with pytest.raises(ValueError):
        g4.form(pair, "unknown")


def test_summed_and_byte_preferences_can_differ():
    a = dict(bytes_utf8=2, tokens=1, logp_sum=-2)
    b = dict(bytes_utf8=6, tokens=2, logp_sum=-3)
    result = g4.margin(a, b)
    assert result["preference_sum"] == "correct" and result["preference_per_byte"] == "incorrect"
    assert result["margin"] == -g4.margin(b, a)["margin"]
    assert g4.margin(a, a)["preference_sum"] == "tie"
    for bad in [dict(tokens=0), dict(bytes_utf8=0), dict(logp_sum=float("nan"))]:
        with pytest.raises(ValueError):
            g4.margin(a | bad, b)


def test_bos_predicts_first_token_without_eos():
    torch = pytest.importorskip("torch")

    class Model:
        device = "cpu"

        def __call__(self, x, use_cache):
            assert not use_cache and x.tolist() == [[0, 128]]
            return SimpleNamespace(logits=torch.zeros((1, 2, 131)))

    tok = SimpleNamespace(raw_batch=lambda texts: [[128, 129], [128, 130]],
                          decode=lambda ids, **kwargs: "da" if ids[-1] == 129 else "nu")
    pair = dict(id="1", family="test", a="da", b="nu", correct="a", review=dict(original="valid", stripped="valid"))
    rows = g4.grammar(Model(), tok, [pair])
    assert len(rows) == 2
    for row in rows:
        assert row["correct"]["logp"] == pytest.approx([-math.log(131)] * 2)
        assert row["unchanged_without_diacritics"] and row["preference_sum"] == "tie"


def test_replay_public_results():
    data = read_counts(g4.REPORT / "scores.json.gz")
    stats = g4_report.summarize(data)
    assert [stats[k]["qa"]["correct"] for k in g4.RUNS] == [481, 516, 320, 305, 473, 319, 309]
    assert all(v["qa"]["n"] == 1152 for v in stats.values())
    assert all(v["grammar"]["preference_sum"]["matched"] == 10 for v in stats.values())
    assert all(v["correct"] == 0 for run in stats.values() for v in run["retrieval"].values())
    assert g4_report.markdown(stats) == (g4.REPORT / "README.md").read_text("utf8")
    assert g4_report.figure(stats) + "\n" == (g4.REPORT / "answers.svg").read_text("utf8")


@pytest.mark.parametrize("change", ["duplicate", "likelihood", "truncated", "weights", "raw"])
def test_reject_damaged_archive(change):
    data = read_counts(g4.REPORT / "scores.json.gz")
    run = data["runs"]["released"]
    if change == "duplicate":
        run["answers"][0] = run["answers"][1]
    elif change == "likelihood":
        run["grammar"][0]["correct"]["logp"][0] -= 1
    elif change == "truncated":
        run["answers"][0].update(correct=True, complete_line=False)
    elif change == "weights":
        run["weights"] = "wrong"
    else:
        run["answers"][0]["raw"] = "private"
    with pytest.raises(ValueError):
        g4_report.summarize(data)

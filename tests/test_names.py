"""Readable tokenizer names must agree with the files and experiment results."""
import sys
import xml.etree.ElementTree as ET
from collections import Counter

from benchmarks.common import EXPERIMENT, ROOT, read
from rai_superbpe import DEFAULT, MODELS, available, display_name
from rai_superbpe.__main__ import main
from rai_superbpe.names import BUDGETS, RELEASE, initialization, label_for
from rai_superbpe.train_mix import SHARES


def test_catalog_covers_the_comparison_and_legacy_ids():
    metrics = read(ROOT / "reports/metrics.json")
    assert len(set(map(display_name, metrics))) == len(metrics) == 56
    assert display_name(DEFAULT) == "SuperBPE B · 65% Romanian · digits + hyphens"
    assert display_name("quota-baseline-C") == "SuperBPE C · 65% Romanian · standard"
    assert display_name("bpe-96k-ro70") == display_name(RELEASE) == display_name("ro70-baseline-BPE")
    assert display_name("quota-both-BPE") == display_name("quota-both")
    assert display_name(DEFAULT + "-composed") == display_name(DEFAULT) + " · composed embeddings"
    index = (ROOT / "docs/model-index.md").read_text(encoding="utf-8")
    comparison = (ROOT / "reports/comparison.md").read_text(encoding="utf-8")
    for key, row in metrics.items():
        name = display_name(key)
        assert row["label"] == name and name in comparison
        assert f"| {name} | `{key}` |" in index
        assert "quota" not in name.lower() and "baseline" not in name.lower()


def test_superbpe_names_match_parent_recipes_and_vocabulary_budgets():
    seen = Counter()
    for path in MODELS.glob("*/stage1.json"):
        key = path.parent.name
        manifest = read(path.parent / "manifest.json")
        letter = key.rsplit("-", 1)[1]
        prefix, learned = BUDGETS[letter]
        assert manifest["cutoff"] == prefix * 1000
        assert manifest["rules"] == learned * 1000
        assert manifest["vocab"] == (prefix + learned) * 1000 == 96000
        label = label_for(key)
        assert label.title == f"SuperBPE {letter}"
        assert label.detail == label_for(manifest["parent"]).detail
        recipe, split = manifest["parent"].split("-")
        shares = SHARES[recipe]
        assert label.mixture == f"{shares.get('ro', shares.get('ro_web'))}% Romanian"
        assert label.split == {"baseline": "standard", "both": "digits + hyphens"}[split]
        seen[letter] += 1
    assert seen == {"A": 4, "B": 4, "C": 4}


def test_loss_plot_and_table_match_archived_runs():
    trials = read(EXPERIMENT / "proxy.json")["models"]
    figure = ET.parse(ROOT / "reports/figures/quality.svg")
    plotted = figure.findall("{*}g")
    assert len(plotted) == len(trials) == 22
    report = (ROOT / "reports/experiments.md").read_text(encoding="utf-8")
    counts = Counter()
    for group, key in zip(plotted, sorted(trials, key=lambda k: trials[k]["mean_bpb"]), strict=True):
        name, init = label_for(key).text, initialization(key)
        scores = {run["seed"]: run["bpb"] for run in trials[key]["runs"]}
        assert set(scores) == {42, 73}
        assert group.findtext("{*}title") == f"{name} · {init.lower()} embeddings"
        assert len(group.findall("{*}circle")) == 2
        fields = [node.text for node in group.findall("{*}text")]
        mean = f"{(scores[42] + scores[73]) / 2:.4f}"
        assert " · ".join(fields[:3]) == name
        assert fields[3:] == [init, mean]
        assert f"| {name} | {init} | {scores[42]:.4f} | {scores[73]:.4f} | {mean} |" in report
        counts[name.split()[0], init] += 1
    assert counts == {("BPE", "Random"): 4, ("SuperBPE", "Random"): 12, ("SuperBPE", "Composed"): 6}


def test_cli_lists_descriptions_and_preserves_id_only_output(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "list"])
    main()
    rows = capsys.readouterr().out.splitlines()
    for key, row in zip(available(), rows, strict=True):
        assert row.rsplit(maxsplit=1) == [display_name(key), key]
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "list", "--ids-only"])
    main()
    assert capsys.readouterr().out.splitlines() == available()

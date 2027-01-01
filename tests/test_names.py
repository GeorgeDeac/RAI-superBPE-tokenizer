"""Readable tokenizer names must agree with the files and experiment results."""
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

from benchmarks.common import EXPERIMENT, ROOT, read
from rai_superbpe import B96, DEFAULT, MODELS, available, display_name
from rai_superbpe.__main__ import main
from rai_superbpe.names import BUDGETS, COVERAGE, RELEASE, initialization, label_for
from rai_superbpe.train_mix import SHARES


def markdown_prose(path):
    markdown = path.read_text(encoding="utf-8")
    prose = re.sub(r"^(`{3}|~{3}).*?^\1\s*$", "", markdown, flags=re.M | re.S)
    return re.sub(r"`[^`\n]*`|\]\([^)]+\)", "", prose)


def project_markdown():
    yield from ROOT.glob("*.md")
    for folder in ("docs", "reports", "data", "deployment"):
        yield from (ROOT / folder).rglob("*.md")


def test_docs_keep_legacy_names_in_code_and_paths_only():
    # Commands, filenames and the ID index must stay copyable. Visible prose,
    # headings and link labels should describe the tokenizer instead.
    legacy = re.compile(r"\b(?:quotas?|ro70|ro48|baseline|original [ABC])\b", re.I)
    for path in project_markdown():
        prose = markdown_prose(path)
        assert not legacy.search(prose), path.relative_to(ROOT)


def test_docs_use_full_superbpe_names():
    # A can be an article, C can name a language and Unicode can refer to the
    # standard. Check ambiguous words in model lists and comparison contexts.
    shorthand = re.compile(
        r"(?<!SuperBPE )\bB\b|(?<!SuperBPE )\bC\b(?!\+\+| API\b)"
        r"|(?<!SuperBPE )\bA\b(?=\s*(?:[,./|’]|and\b|at \d|variants?\b|vs\b))"
        r"|(?<!SuperBPE\+ )\bX\b"
        r"|(?<!SuperBPE B )\bReuse\b"
        r"|(?<!SuperBPE B )\bUnicode\b(?= (?:vs\b|adds\b|uses\b|ranks?\b|ranked\b|shortened\b|·))"
        r"|\bSuperBPE SuperBPE\b"
    )
    for path in project_markdown():
        for line in markdown_prose(path).splitlines():
            assert not shorthand.search(line), (path.relative_to(ROOT), line)


def test_report_tables_use_the_catalog():
    reports = ROOT / "reports"
    labels = set(map(display_name, read(reports / "metrics.json")))
    for path in [*reports.glob("*.md"), *(reports / "linguistic").glob("*.md")]:
        for table in path.read_text(encoding="utf-8").split("\n\n"):
            if not table.startswith(("| Tokenizer |", "| Reference tokenizer |")):
                continue
            for row in table.splitlines()[2:]:
                first = row.split("|", 2)[1].strip().strip("*")
                assert first in labels, (path, first)


def test_catalog_covers_the_comparison_and_legacy_ids():
    metrics = read(ROOT / "reports/metrics.json")
    assert len(set(map(display_name, metrics))) == len(metrics) == 59
    assert display_name(DEFAULT) == "SuperBPE B Unicode + regional · 65% Romanian base · digits + hyphens"
    assert display_name(B96) == "SuperBPE B · 65% Romanian · digits + hyphens"
    assert display_name("quota-baseline-C") == "SuperBPE C · 65% Romanian · standard"
    assert display_name("bpe-96k-ro70") == display_name(RELEASE) == display_name("ro70-baseline-BPE")
    assert display_name("quota-both-BPE") == display_name("quota-both")
    assert display_name(B96 + "-composed") == display_name(B96) + " · composed embeddings"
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
        if key == DEFAULT:
            assert manifest["vocab"] == 98304 and manifest["cutoff"] == 80000
            assert manifest["unicode_upgrade"]["extra"] == 1280
            assert manifest["regional"]["extra"] == 512
            continue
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


def test_coverage_names_and_budgets_match_the_shared_b_fit():
    base = read(MODELS / B96 / "manifest.json")
    assert set(COVERAGE) == {"quota-both-B-reuse", "quota-both-B-unicode"}
    for key in COVERAGE:
        manifest = read(MODELS / key / "manifest.json")
        mode = key.removeprefix(B96 + "-")
        label = label_for(key)
        assert label.title == f"SuperBPE B {mode.title()}"
        assert label.detail == label_for(B96).detail
        assert manifest["coverage"]["mode"] == mode
        extra = 512 if mode == "unicode" else 0
        assert manifest["vocab"] == 96000 + extra
        assert manifest["rules"] == 16000 + extra
        for field in ("parent", "cutoff", "stage1_sha256", "rules_sha256", "train_sha256"):
            assert manifest[field] == base[field]


def test_loss_plot_and_table_match_archived_runs():
    trials = read(EXPERIMENT / "proxy.json")["models"]
    coverage = read(ROOT / "reports/coverage/proxy.json")["models"]
    trials.update({k: coverage[k] for base in COVERAGE for k in (base, base + "-composed")})
    regional = read(ROOT / "reports/default/proxy.json")["models"]
    trials.update({k: regional[k] for k in (DEFAULT, DEFAULT + "-composed")})
    for trial in regional.values():
        for run in trial["runs"]:
            summary = read(ROOT / "reports/default" / run["file"])
            assert summary["sha256"] == run["sha256"]
            assert summary["params"]["seed"] == run["seed"]
    figure = ET.parse(ROOT / "reports/figures/quality.svg")
    plotted = figure.findall("{*}g")
    assert len(plotted) == len(trials) == 28
    assert set(COVERAGE) <= set(trials)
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
    assert counts == {("BPE", "Random"): 4, ("SuperBPE", "Random"): 15, ("SuperBPE", "Composed"): 9}


def test_cli_lists_descriptions_and_preserves_id_only_output(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "list"])
    main()
    rows = capsys.readouterr().out.splitlines()
    for key, row in zip(available(), rows, strict=True):
        assert row.rsplit(maxsplit=1) == [display_name(key), key]
    monkeypatch.setattr(sys, "argv", ["rai-superbpe", "list", "--ids-only"])
    main()
    assert capsys.readouterr().out.splitlines() == available()

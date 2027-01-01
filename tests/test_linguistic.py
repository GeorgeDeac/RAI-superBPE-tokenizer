"""Fast checks of the offline Romanian evaluations and published results."""
import gzip
import hashlib
import re
from types import SimpleNamespace

import pytest
from tokenizers import processors

from benchmarks import diagnostics, g2, gate, linguistic, linguistic_report, robustness, syntax
from benchmarks.common import ROOT, read, sha
from benchmarks.public import EXTRA, PATCH, extend
from rai_superbpe import B96, DEFAULT, EXTERNAL, REGIONAL, UNICODE, available, load
from rai_superbpe.names import COVERAGE


def published(topic):
    return read(linguistic.REPORTS / f"{topic}.json")


def test_g2_includes_repeated_offsets_and_rejects_gaps():
    encoding = SimpleNamespace(ids=[1, 2, 3, 4], offsets=[(0, 2), (2, 3), (2, 3), (3, 7)])
    assert g2.span_ids(encoding, 2, 4) == [2, 3, 4]
    encoding.offsets = [(0, 2), (2, 3), (2, 3), (4, 7)]
    with pytest.raises(ValueError, match="coverage"):
        g2.span_ids(encoding, 2, 5)


def test_content_only_with_automatic_bos():
    tok = load("ro70-baseline")
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 0)]
    )
    assert tok.encode("școală").ids[0] == 0
    probes = g2.load_probes()
    result = g2.evaluate(tok, probes)
    assert result == published("g2")["models"]["ro70-baseline"]
    assert result["overall"]["words"] == 704
    assert result["overall"]["tokens"] == 900
    probes["context_sentences"].append(probes["context_sentences"][0])
    with pytest.raises(ValueError, match="Duplicate context"):
        g2.evaluate(tok, probes)


def test_ud_reconstruction_and_strict_window_edges():
    source = """# sent_id = test
1-2\tși-a\t_\t_\t_\t_\t_\t_\t_\t_
1\tși-\t_\t_\t_\t_\t3\texpl:poss\t_\tSpaceAfter=No
2\ta\t_\t_\t_\t_\t3\taux\t_\t_
2.1\tascuns\t_\t_\t_\t_\t_\t_\t_\t_
3\tluat\t_\t_\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t_\t_\t_\t_\t3\tpunct\t_\t_
"""
    sentence, = syntax.parse_conllu(source)
    assert sentence.text == "și-a luat."
    assert sentence.hyphens == [(2, "between_words")]
    assert sentence.arcs == [(1, 3, "clitics_aux"), (2, 3, "clitics_aux"), (4, 3, "other")]
    offsets = [(0, 4), (4, 7), (7, 9), (9, 10)]
    assert syntax.align(sentence.words, offsets) == {1: (0, 0), 2: (0, 0), 3: (1, 2), 4: (3, 3)}
    with pytest.raises(ValueError, match="overlapping"):
        syntax.align(sentence.words, offsets[1:])
    summary = syntax.summarize([0, 15, 16, 32])
    assert summary["coverage_pct"]["16"] == 50.0
    assert summary["missed"]["32"] == 1
    assert summary["missed"]["64"] == 0


def test_ud_checksum_failure(tmp_path):
    first = next(iter(syntax.SHA256))
    (tmp_path / (first + ".gz")).write_bytes(gzip.compress(b"changed"))
    with pytest.raises(ValueError, match="checksum"):
        syntax.load_sentences(tmp_path)


def test_rank_oracle_and_rollbacks():
    assert diagnostics.replay([1, 1, 1], {(1, 1): 3}) == [3, 1]
    assert diagnostics.replay([1, 2, 3], {(1, 2): 5, (2, 3): 4, (1, 4): 6}) == [6]
    assert diagnostics.replay([], {}) == []
    assert robustness.rollback([3, 4, 5], [3, 4, 5, 6]) == 0
    assert robustness.rollback([3, 4, 5], [3, 7]) == 2
    assert robustness.rollback([3, 4, 5], [3, 4]) == 1


def test_default_unicode_prefixes_and_regional_ranks():
    tok = load()
    assert DEFAULT == REGIONAL
    assert diagnostics.phrase_rules(tok) == tok.rules[:16000] + tok.rules[-512:]
    first = 96512 - tok.cutoff
    original = tok.rules[first]
    tok.rules[first] = tok.rules[-1]
    with pytest.raises(ValueError, match="Non-fragment"):
        diagnostics.phrase_rules(tok)
    tok.rules[first] = original
    tok.manifest["regional"]["source_vocab"] += 1
    with pytest.raises(ValueError, match="rule ranges"):
        diagnostics.phrase_rules(tok)


@pytest.mark.parametrize("topic", ["public", "rai108", "g2", "syntax", "gate", "diagnostics"])
def test_pinned_extension_requires_matching_protocol_and_disjoint_rosters(topic):
    complete = published(topic) if topic in linguistic_report.PAGES else read(ROOT / f"reports/{topic}.json")
    old = {**complete, "models": dict(complete["models"])}
    new = {**complete, "models": {REGIONAL: old["models"].pop(REGIONAL)}}
    packaged = topic in {"gate", "diagnostics"}
    assert extend(new, old, packaged=packaged) == complete
    assert REGIONAL not in old["models"]
    with pytest.raises(ValueError, match="metadata"):
        extend({**new, "tokenizers": "changed"}, old, packaged=packaged)
    with pytest.raises(ValueError, match="overwrite"):
        extend(new, complete, packaged=packaged)
    old["models"].pop(UNICODE)
    with pytest.raises(ValueError, match="roster"):
        extend(new, old, packaged=packaged)


def test_gate_threshold_layout_and_integrity():
    def counts(n):
        return {key: {d: [n] for d in gate.ORDER} for key in ("original", "collapsed")}

    refs = {b: counts(10) for b in gate.BASELINES}
    checks = {d: dict(roundtrip_failures=0, docs_with_control_ids=0, diacritics_in=1, diacritics_out=1)
              for d in gate.ORDER}
    exact = counts(8)
    exact["collapsed"]["legal"] = [15]
    assert gate.score(exact, checks, refs)["pass"]
    assert not gate.score(counts(9), checks, refs)["pass"]
    checks["wiki"]["diacritics_out"] = 0
    assert not gate.score(counts(7), checks, refs)["pass"]
    assert gate.WHITESPACE.sub(" ", "a  b\n\t\u00a0c") == "a b\n c"
    with pytest.raises(ValueError, match="paired"):
        gate.paired([1], [1, 2])


def test_snapshot_inputs_and_model_coverage():
    g, s = published("g2"), published("syntax")
    gate_data, audit = published("gate"), published("diagnostics")
    packaged = set(available())
    assert len(g["models"]) == 59 and len(packaged) == 28
    assert set(g["models"]) == set(s["models"]) == packaged | set(EXTRA) | set(EXTERNAL) | {PATCH}
    assert set(gate_data["models"]) == set(audit["models"]) == packaged
    assert g["models"][REGIONAL]["vocab_size"] == s["models"][REGIONAL]["vocab_size"] == 98304
    assert g["models"][REGIONAL]["overall"]["tokens"] == 789
    assert s["models"][REGIONAL]["tokens"] == 212885
    assert gate_data["models"][REGIONAL]["pass"]
    assert sum(row["pass"] for row in gate_data["models"].values()) == 27
    assert g["sha256"] == sha(g2.PROBES)
    assert gate_data["baseline_counts_sha256"] == sha(gate.FIXTURE)
    assert s["file_sha256"] == syntax.SHA256
    for path, digest in syntax.SHA256.items():
        with gzip.open(syntax.UD / (path + ".gz")) as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    for row in s["models"].values():
        assert row["overall"]["count"] == sum(f["count"] for f in row["by_family"].values()) == 208940
        assert row["hyphens"] == {"between_words": 3140, "within_word": 469}
    for name, row in audit["models"].items():
        assert ("stage2" in row) == row["stage2_grouping_checked"]
        if "stage2" in row:
            tail = row["stage2"]
            assert tail["cutoff"] + tail["rules"] == g["models"][name]["vocab_size"]
            assert tail["stage1_tokens"] - sum(tail["savings"].values()) == tail["final_tokens"]
            assert tail["verified_documents"] == 3126 and tail["rank_replays"] == 96
            assert tail["final_tokens"] == gate_data["models"][name]["tokens"]
    base = audit["models"][B96]["stage2"]
    for name in (*COVERAGE, REGIONAL):
        tail = audit["models"][name]["stage2"]
        assert tail["parent"] == base["parent"]
        assert tail["stage1_tokens"] == base["stage1_tokens"]
    old, new = (audit["models"][k]["stage2"] for k in (UNICODE, REGIONAL))
    assert new["rules"] - old["rules"] == 1792
    assert old["final_tokens"] - new["final_tokens"] == 3570


def test_curated_gate_matches_independent_public_counts():
    public = read(ROOT / "reports/public.json")["models"]
    fixture = read(gate.FIXTURE)["baselines"]
    for name in gate.BASELINES:
        counts = fixture[name]["counts"]
        for domain in gate.ORDER:
            row = public[name]["domains"][domain]
            assert counts["original"][domain] == row["counts"]
            assert sum(counts["collapsed"][domain]) == row["collapsed"]
    for name, result in published("gate")["models"].items():
        assert result["tokens"] == public[name]["tokens"]
        assert result["collapsed_tokens"] == public[name]["collapsed"]
        assert sum(d["roundtrip_failures"] for d in result["domains"].values()) == public[name]["failures"]


def test_report_rebuild_and_links(tmp_path, monkeypatch):
    results = {key: published(key) for key in linguistic_report.PAGES}
    monkeypatch.setattr(linguistic_report, "ROOT", tmp_path)
    folder = tmp_path / "reports" / "linguistic"
    folder.mkdir(parents=True)
    linguistic_report.render(folder, results)
    for name in ("README", *results):
        saved = linguistic.REPORTS / f"{name}.md"
        assert (folder / saved.name).read_bytes() == saved.read_bytes()
        for href in re.findall(r"\]\(([^)#]+)\)", saved.read_text(encoding="utf-8")):
            assert (saved.parent / href).is_file()
    results["syntax"]["models"]["ro70-baseline"]["tokens"] += 1
    with pytest.raises(ValueError, match="ro70-baseline"):
        linguistic.verify(results)

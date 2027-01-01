"""Audit the standalone explorer and cross-check its browser encoder."""
import csv
import json
import random
import shutil
import subprocess
from xml.etree import ElementTree

import pytest

from benchmarks import unicode_explorer as explorer
from benchmarks.common import ROOT, read
from rai_superbpe import DEFAULT, display_name, load, raw_batch
from rai_superbpe.names import RELEASE

REPORT = explorer.DEST


@pytest.fixture(scope="module")
def evidence():
    html = (REPORT / "index.html").read_text(encoding="utf-8")
    payload = html.split('<script type="application/json" id="evidence">')[1].split("</script>")[0]
    return json.loads(payload)


def test_standalone_page_and_integration(evidence):
    html = (REPORT / "index.html").read_text(encoding="utf-8")
    assert html == explorer.page(evidence)
    assert "unicode-explorer/index.html" in (REPORT.parent / "index.html").read_text(encoding="utf-8")
    assert "unicode-explorer/index.html" in (ROOT / "benchmarks/explorer.html").read_text(encoding="utf-8")
    assert all(s not in html for s in ("fetch(", "innerHTML", "<script src=", "XMLHttpRequest"))
    assert "</script><img" not in explorer.page({"input": "</script><img src=x>"})
    assert tuple(evidence["models"]) == (*explorer.LOCAL, *explorer.REFERENCES)
    assert evidence["examples"] == explorer.EXAMPLES
    for key, model in evidence["models"].items():
        name = DEFAULT if key == explorer.REPAIRED else key
        assert model["name"].startswith(display_name(name))
        assert len(model["ids"]) == 2*len(evidence["rows"]) + len(explorer.EXAMPLES)
        assert all(0 <= token < model["size"] for row in model["ids"] for token in row)


def test_all_observed_characters_and_weights(evidence):
    rows, meta = explorer.inventory()
    assert rows == evidence["rows"] and meta == evidence["corpus"]
    assert sum(x["docs"] for x in meta.values()) == 3126
    assert len({r["char"] for r in rows}) == len(rows) == 951
    assert sum(any(r["counts"]) for r in rows) == 655
    assert [sum(c) for c in zip(*(entry["counts"] for entry in rows), strict=True)] == [
        meta[k]["chars"] for k in explorer.PUBLIC
    ]
    assert {r["group"] for r in rows} >= {"Latin", "Greek", "Cyrillic", "Arabic", "Han", "Emoji"}
    index = dict(explorer.counts(evidence))
    table = (REPORT / "coverage.csv").read_text(encoding="utf-8")
    assert table == explorer.coverage(index)
    assert len(list(csv.DictReader(table.splitlines()))) == len(index)
    svg = (REPORT / "coverage.svg").read_text(encoding="utf-8")
    assert svg.rstrip() == explorer.overview(index)
    assert ElementTree.fromstring(svg).tag.endswith("svg")
    for model in evidence["models"]:
        for context in ("bare", "space"):
            all_rows = index[model, context, "All"]
            assert all_rows["occurrences"] == 11107095
            for field in ("probes", "whole", "single_token", "occurrences", "whole_occurrences"):
                assert all_rows[field] == sum(row[field] for (key, ctx, group), row in index.items()
                                              if key == model and ctx == context and group != "All")
    old, new = (index[key, "space", "All"] for key in (DEFAULT, explorer.REPAIRED))
    assert (old["whole"], new["whole"]) == (679, 698)
    assert old["single_token"] == new["single_token"] == 594
    assert new["whole_occurrences"] - old["whole_occurrences"] == 225


def test_references_reconstruct_native_normalized_text(evidence):
    inputs = explorer.probes(evidence["rows"])
    saved = explorer.references(inputs)
    assert saved == read(REPORT / "references.json")
    for key, record in saved["models"].items():
        assert explorer.reference_model(key, record, inputs) == evidence["models"][key]
        broken = {**record, "ids": [[]] + record["ids"][1:]}
        with pytest.raises(ValueError, match="Invalid reference observation"):
            explorer.reference_model(key, broken, inputs)
    with pytest.raises(ValueError, match="Refresh reference probes"):
        explorer.references(inputs[:-1])


def test_repairs_and_literal_bytes_are_measured(evidence):
    inputs = explorer.probes(evidence["rows"])
    ordinary, repaired = (evidence["models"][k] for k in (DEFAULT, explorer.REPAIRED))
    assert len(repaired["repairs"]) == 550
    assert not ordinary["repairs"]
    assert all(len(a)==len(b) for a, b in zip(ordinary["ids"], repaired["ids"], strict=True))
    index = inputs.index(" Ь")
    assert ordinary["ids"][index] == [3109, 233]
    assert repaired["ids"][index] == [348, 96370]
    assert {3109, 233} <= set(ordinary["partial"])
    assert {348, 96370}.isdisjoint(repaired["partial"])
    assert set(ordinary["ids"][inputs.index("\ufffd")]).isdisjoint(ordinary["partial"])
    assert ordinary["ids"][inputs.index("ş")] == ordinary["ids"][inputs.index("ș")]
    assert ordinary["literal"][str(inputs.index("ş"))] != ordinary["ids"][inputs.index("ș")]
    assert min(ordinary["ids"][inputs.index(explorer.EXAMPLES["Literal controls"])]) >= 128
    assert ordinary["ids"][inputs.index(explorer.EXAMPLES["Across words"])] == [80002, 7035]


@pytest.mark.skipif(not shutil.which("node"), reason="Node is optional for browser-engine parity")
def test_browser_replay_matches_runtime(evidence):
    """Run the exact shipped JS on recorded inputs and fresh mixed-script strings."""
    rng = random.Random(2027)
    alphabet = " de la !‐-.,098ŞşȚăßαЬक中🇷🇴👩🏽‍💻\0\r\n\t\u0085\ufeff\u200b\u0327\u0315\u0301"
    texts = [
        "", "   ", "a-b-c 12345678", " de la de la", " în cazul în care", " Ь Ь",
        "Ș\u0327\u0327", "\u1100\u1161 \u212b", "\ufeff<|end_of_text|> Şi-a",
        "👩🏽‍💻\u2067אב\u2069", " </script><img src=x> \ufffd", "a" * 256,
    ] + ["".join(rng.choices(alphabet, k=50)) for _ in range(32)]
    expected = {}
    for key in (explorer.REPAIRED, RELEASE):
        tok = load(DEFAULT, repair_boundaries=True) if key == explorer.REPAIRED else load(key)
        assert raw_batch(tok, explorer.probes(evidence["rows"])) == evidence["models"][key]["ids"]
        expected[key] = {"output": raw_batch(tok, texts)}
        if key == explorer.REPAIRED:
            expected[key]["first"] = raw_batch(tok.base, texts)
        del tok

    html = (REPORT / "index.html").read_text(encoding="utf-8")
    engine = html.split('<script id="engine">')[1].split("</script>")[0]
    script = (
        "const assert=require('node:assert/strict');\n"
        "const html=require('node:fs').readFileSync('reports/unicode-explorer/index.html','utf8');\n"
        """const document={getElementById:()=>({textContent:html.split('id="evidence">')[1].split('</script>')[0]})};\n"""
        + engine + "\nconst fresh=" + json.dumps([texts, expected]) + ";\n" + """
const ids=nodes=>nodes.map(node=>node.id);
for (const [key,model] of Object.entries(D.models)) {
  for (const literal of [false,true]) {
    probes.forEach((text,i)=>{
      const trace=inspect(model,text,literal);
      assert.deepEqual(ids(trace.output),observed(model,i,literal));
      assert.equal(trace.output.some(n=>decode(n.bytes)===null), status(model,i,literal)==="split");
      if (!model.program) { assert.ok(trace.archived); return; }
      assert.ok(!trace.archived,key+" "+text);
      assert.deepEqual(ids(frame(trace,trace.steps.length)),ids(trace.output));
      assert.equal(decode(trace.output.flatMap(node=>node.bytes)),trace.target);
    });
  }
  if (!model.program) assert.equal(inspect(model,"unmeasured example",false), null);
  const local=fresh[1][key];
  if (!local) continue;
  fresh[0].forEach((text,i)=>{
    const trace=replay(model,text,false);
    assert.deepEqual(ids(trace.output),local.output[i]);
    if (local.first) assert.deepEqual(ids(trace.first),local.first[i]);
    for (const [step,event] of trace.steps.entries()) {
      assert.deepEqual(ids(frame(trace,step).slice(event.at,event.at+2)),ids(event.children));
      assert.deepEqual(event.children.flatMap(n=>n.bytes),event.after.flatMap(n=>n.bytes));
      if(event.stage==="Repair") assert.deepEqual(event.after.map(t=>t.slot),[0,1]);
    }
  });
}
"""
    )
    subprocess.run(["node", "-"], cwd=ROOT, input=script.encode(), timeout=60, check=True)

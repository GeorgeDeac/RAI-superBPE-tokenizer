"""Verify the Hub catalog upgrade without downloading any files."""
import json
import re
from pathlib import Path

import pytest

from rai_superbpe import B96, DEFAULT, MODELS, REGIONAL, UNICODE, display_name
from rai_superbpe.names import COVERAGE


def original_catalog():
    from tools.prepare_hub import variant_path

    rows = []
    for path in sorted(MODELS.glob("*/stage1.json")):
        name = path.parent.name
        if name == REGIONAL:
            continue
        folder = variant_path(name, B96)
        rows.append({"id": name, "subfolder": folder})
    return {"default": B96, "variants": rows}


def test_hub_release_preserves_previous_folders_and_adds_regional_default():
    pytest.importorskip("transformers", minversion="5.27.1")
    from tools.prepare_hub import PROFILE_PATHS, ROOT, release_rows

    original = original_catalog()
    rows = release_rows(original, release=True)
    assert len(original["variants"]) == 12 and len(rows) == 15
    assert DEFAULT == REGIONAL
    by_id = {r["id"]: r["subfolder"] for r in rows}
    assert by_id[B96] == "variants/ro65-digits-hyphens-b"
    assert by_id[UNICODE] == "variants/ro65-digits-hyphens-b-unicode"
    assert by_id[DEFAULT] == ""
    assert PROFILE_PATHS[REGIONAL] == "variants/ro65-digits-hyphens-b-unicode-regional"
    assert by_id[COVERAGE[0]] == "variants/ro65-digits-hyphens-b-reuse"
    assert by_id["ro70-baseline-C"] == "variants/ro70-standard-c"
    assert len(set(by_id.values())) == 15
    assert [r["id"] for r in rows[-3:]] == [*COVERAGE, REGIONAL]
    old_rows = [*rows[:-1], dict(rows[-1], name="old display label")]
    published = {"default": DEFAULT, "variants": old_rows}
    assert release_rows(published, release=True) == rows
    assert release_rows(published, release=False) == old_rows
    assert rows[-1] == {"name": display_name(REGIONAL), "id": REGIONAL, "subfolder": "",
                        "vocabulary": 98_304, "stage1": 80_000, "stage2": 18_304}
    card = (ROOT / "deployment/huggingface/model-card.md").read_text(encoding="utf-8")
    for row in rows[-3:]:
        meta = json.loads((MODELS / row["id"] / "manifest.json").read_bytes())
        assert row["stage1"] + row["stage2"] == row["vocabulary"] == meta["vocab"]
        assert PROFILE_PATHS[row["id"]] in card


@pytest.mark.parametrize("revision,root,count", [
    ("v1.1.0", B96, 12), ("v1.2.0", B96, 14), ("v1.3.0", UNICODE, 14), ("v1.4.0", REGIONAL, 15),
    ("v1.5.0", REGIONAL, 15),
])
def test_catalog_upgrade_and_runtime_only_updates(revision, root, count):
    pytest.importorskip("transformers", minversion="5.27.1")
    from tools.check_hub import catalog_rows
    from tools.prepare_hub import PROFILE_PATHS, release_rows, variant_path

    latest = release_rows(original_catalog(), release=True)
    rows = [dict(r, subfolder=variant_path(r["id"], root)) for r in latest[:count]]
    catalog = {"default": root, "variants": rows}
    before = json.dumps(catalog)
    assert release_rows(catalog, release=True) == latest
    assert release_rows(catalog, release=False) == rows
    checked = catalog_rows(catalog, revision)
    assert checked[:count] == rows
    assert [r["subfolder"] for r in checked[count:]] == ([] if root == B96 else [PROFILE_PATHS[root]])
    assert json.dumps(catalog) == before


def test_release_rejects_incomplete_and_duplicate_catalogs():
    pytest.importorskip("transformers", minversion="5.27.1")
    from tools.prepare_hub import release_rows

    latest = release_rows(original_catalog(), release=True)
    for rows in (latest[:-1], latest[:-2] + latest[-1:], latest + latest[-1:]):
        with pytest.raises(ValueError, match="Catalog does not match"):
            release_rows({"default": REGIONAL, "variants": rows}, release=True)


def test_default_figures_are_optional(tmp_path, monkeypatch):
    pytest.importorskip("transformers", minversion="5.27.1")
    from tools import prepare_hub

    monkeypatch.setattr(prepare_hub, "ROOT", tmp_path)
    required = prepare_hub.asset_sources()
    assert not any(name.startswith("default-") for name in required)
    highlights = tmp_path / "reports/default"
    highlights.mkdir(parents=True)
    (highlights / "regional.svg").touch()
    (highlights / "timings.json").touch()
    assert prepare_hub.asset_sources() == {**required, "default-regional": "default/regional"}


def test_release_instructions_match_version():
    import tomllib

    from tools.check_hub import REVISION

    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if "dev" in version:
        pytest.skip("Unreleased development version")
    assert REVISION == "v" + version
    for path in ("README.md", "PACKAGE.md", "deployment/huggingface/model-card.md"):
        text = (root / path).read_text(encoding="utf-8")
        assert re.findall(r"RAI-superBPE-tokenizer\.git@(v[\d.]+)", text) == ["v" + version]
        assert set(re.findall(r'revision\s*=\s*"(v[\d.]+)"', text)) == {REVISION}
        if path != "PACKAGE.md":
            assert f"## Changelog\n\n### What changed in {REVISION}" in text


@pytest.mark.parametrize("folder", ["", "../escape", "/absolute", "variants/../escape", "variants/duplicate"])
def test_release_rejects_bad_paths(folder):
    pytest.importorskip("transformers", minversion="5.27.1")
    from tools.prepare_hub import release_rows

    catalog = original_catalog()
    catalog["variants"][1]["subfolder"] = folder
    with pytest.raises(ValueError, match="Unexpected catalog path"):
        release_rows(catalog, release=True)

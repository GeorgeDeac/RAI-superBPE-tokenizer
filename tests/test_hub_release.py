"""Verify the Hub catalog upgrade without downloading any files."""
import json
import re
from pathlib import Path

import pytest

from rai_superbpe import B96, DEFAULT, MODELS
from rai_superbpe.names import COVERAGE


def original_catalog():
    from tools.prepare_hub import variant_path

    rows = []
    for path in sorted(MODELS.glob("*/stage1.json")):
        name = path.parent.name
        folder = variant_path(name, B96)
        rows.append({"id": name, "subfolder": folder})
    return {"default": B96, "variants": rows}


def test_hub_release_keeps_original_entries_and_adds_complete_coverage_catalog():
    pytest.importorskip("transformers", minversion="5.27.1")
    from tools.prepare_hub import PROFILE_PATHS, ROOT, release_rows

    original = original_catalog()
    rows = release_rows(original, release=True)
    assert len(rows) == 14
    by_id = {r["id"]: r["subfolder"] for r in rows}
    assert by_id[B96] == "variants/ro65-digits-hyphens-b"
    assert by_id[DEFAULT] == ""
    assert by_id[COVERAGE[0]] == "variants/ro65-digits-hyphens-b-reuse"
    assert by_id["ro70-baseline-C"] == "variants/ro70-standard-c"
    assert len(set(by_id.values())) == 14
    legacy = original_catalog()
    assert original == legacy
    legacy["variants"].extend(dict(r, subfolder=PROFILE_PATHS[r["id"]]) for r in rows[-2:])
    assert release_rows(legacy, release=True) == rows
    assert release_rows(legacy, release=False) == legacy["variants"]
    assert [r["id"] for r in rows[-2:]] == list(COVERAGE)
    assert release_rows({"default": DEFAULT, "variants": rows}, release=True) == rows
    assert release_rows(original, release=False) == original["variants"]
    card = (ROOT / "deployment/huggingface/model-card.md").read_text(encoding="utf-8")
    for row in rows[-2:]:
        meta = json.loads((MODELS / row["id"] / "manifest.json").read_bytes())
        assert row["stage1"] + row["stage2"] == row["vocabulary"] == meta["vocab"]
        assert PROFILE_PATHS[row["id"]] in card


def test_release_instructions_match_version():
    import tomllib

    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if "dev" in version:
        pytest.skip("Unreleased development version")
    for path in ("README.md", "PACKAGE.md", "deployment/huggingface/model-card.md"):
        text = (root / path).read_text(encoding="utf-8")
        assert re.findall(r"RAI-superBPE-tokenizer\.git@(v[\d.]+)", text) == ["v" + version]


@pytest.mark.parametrize("folder", ["", "../escape", "/absolute", "variants/../escape", "variants/duplicate"])
def test_release_rejects_bad_paths(folder):
    pytest.importorskip("transformers", minversion="5.27.1")
    from tools.prepare_hub import release_rows

    catalog = original_catalog()
    catalog["variants"][0]["subfolder"] = "variants/duplicate"
    catalog["variants"][1]["subfolder"] = folder
    with pytest.raises(ValueError, match="Unexpected catalog path"):
        release_rows(catalog, release=True)

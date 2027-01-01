"""Build a reviewable Transformers 5.27.1 patch and a disposable test copy.

Never edits site-packages. No network calls, installed RAI package or saved
weights are needed to prepare the integration.
"""
import argparse
import difflib
from importlib.metadata import distribution
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/rai_superbpe"
TARGET = "5.27.1"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Review the integration point {old!r} before exporting")
    return text.replace(old, new)


def changes(source):
    auto = "models/auto/tokenization_auto.py"
    original = (source / auto).read_text(encoding="utf-8")
    anchor = '        ("rag", "RagTokenizer"),\n'
    entry = '        ("rai-superbpe", "RAISuperBPETokenizer" if is_tokenizers_available() else None),\n'
    yield auto, original, replace_once(original, anchor, anchor + entry)
    prefix = "models/rai_superbpe/"
    yield prefix + "__init__.py", "", (
        '"""Romanian two-stage byte pair encoding."""\n'
        'from .tokenization_rai_fast import RAISuperBPETokenizerFast\n\n'
        '# Resolve existing tokenizer_config.json names without a migration.\n'
        'RAISuperBPETokenizer = RAISuperBPETokenizerFast\n'
    )
    for name in ("runtime.py", "stream.py", "rai_chat.py", "tokenization_rai.py", "tokenization_rai_fast.py"):
        text = (PACKAGE / name).read_text(encoding="utf-8")
        if name == "tokenization_rai.py":
            # The bundled catalog belongs to the standalone package. In the
            # library integration only the resolved checkpoint files are used.
            text = '"""Two-stage RAI tokenizer bundles."""\n' + text[text.index("from importlib"):]
            text = text[:text.index("    @classmethod\n    def from_rai")] + text[text.index("    def __init__"):]
            start = text.index("        # Transformers' default includes")
            stop = text.index("    def save_vocabulary", start)
            text = (text[:start] + "        return (*file_names, *self.save_vocabulary(save_directory))\n\n"
                    + text[stop:])
            # The integrated tokenizer uses the library mapping on reload.
            start = text.index("        # register_for_auto_class resolves")
            text = text[:start] + text[text.index("        return super().save_pretrained", start):]
        compile(text, name, "exec")
        yield prefix + name, "", "# SPDX-License-Identifier: Apache-2.0\n" + text
    yield prefix + "chat_template.jinja", "", (PACKAGE / "chat_template.jinja").read_text(encoding="utf-8")


def prepare(dest):
    dist = distribution("transformers")
    if dist.version != TARGET:
        raise ValueError(f"Expected Transformers {TARGET}, got {dist.version}")
    source = Path(dist.locate_file("transformers"))
    dest.mkdir(parents=True, exist_ok=False)
    copy = dest / "src/transformers"
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    with (dest / "rai-superbpe.patch").open("w", encoding="utf-8", newline="\n") as out:
        for name, old, new in changes(source):
            path = copy / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(new, encoding="utf-8", newline="\n")
            rel = "src/transformers/" + name
            out.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                               "a/" + rel if old else "/dev/null", "b/" + rel))
    print("Prepared", copy, "and", dest / "rai-superbpe.patch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)

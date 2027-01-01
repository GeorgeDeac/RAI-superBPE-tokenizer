"""Launch the experiment tools from an editable source checkout."""
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    if not (root / "benchmarks/runner/__main__.py").is_file() or not (root / "data/public").is_dir():
        raise SystemExit('rai-bench needs the source checkout. Run python -m pip install -e ".[analysis]" there.')
    sys.path.insert(0, str(root))
    from benchmarks.runner.__main__ import main as run
    return run()

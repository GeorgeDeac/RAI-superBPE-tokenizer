"""Read a pinned Wikipedia row group per language, with no FLORES dependency."""

import json
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from benchmarks.common import ROOT, read, sha
from rai_superbpe import normalize
from training.domain_prepare import digest, paragraph_hashes

REPORT = ROOT / "reports/regional"
CACHE = ROOT / "out/upgrade/regional"
CORPUS = ROOT.parent / "upstream/tokenizer-bakeoff/corpus"
SOURCES = read(REPORT / "sources.json")
LANGS = ("ro", "de", "hu", "uk", "bg", "sr")
BYTES = 500_000


def fetch(path, url, spec, *, tail, download):
    """Never silently download a full shard if a server ignores Range."""
    size = spec["bytes"]
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        span = f"-{size}" if tail else f"0-{size - 1}"
        request = Request(url, headers={"Range": f"bytes={span}"})
        with urlopen(request, timeout=90) as response:
            if response.status != 206:
                raise ValueError(f"Expected HTTP partial content for {path.name}")
            data = response.read(size + 1)
        if len(data) != size or sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"Unexpected download for {path.name}")
        path.write_bytes(data)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Pass --download to fetch the pinned ranges.")
    if path.stat().st_size != size or sha(path) != spec["sha256"]:
        raise ValueError(f"Corrupt cache file {path}")
    return path


def wikipedia(lang, download):
    import pyarrow.parquet as pq

    spec = SOURCES["files"][lang]
    url = (f"https://huggingface.co/datasets/{SOURCES['dataset']}/resolve/"
           f"{SOURCES['revision']}/{spec['path']}")
    tail = fetch(CACHE / f"{lang}.header", url, spec["tail"], tail=True, download=download)
    first = fetch(CACHE / f"{lang}.first", url, spec["prefix"], tail=False, download=download)
    # Original offsets still apply to the prefix. Supply the footer separately.
    with pq.ParquetFile(first, metadata=pq.read_metadata(tail)) as parquet:
        return parquet.read_row_group(0, columns=["id", "text"], use_threads=False).to_pylist()


def exclusions(corpus: Path):
    for name, expected in SOURCES["exclude_sha256"].items():
        if sha(corpus / name) != expected:
            raise ValueError(f"Different holdout file {name}")
    manifest = [json.loads(row) for row in (corpus / "manifest.jsonl").read_bytes().splitlines()]
    ids = {row["source_id"] for row in manifest if row["domain"] == "wiki"}
    documents = {row["sha256_normalised"] for row in manifest}
    paragraphs = set((corpus / "heldout_paragraphs.sha256").read_text(encoding="utf-8").splitlines())
    for name, expected in SOURCES["public_sha256"].items():
        path = ROOT / f"data/public/{name}.jsonl"
        if sha(path) != expected:
            raise ValueError(f"Different public input {name}")
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            if name == "wiki":
                ids.add(row["id"])
            text = normalize(row["text"])
            documents.add(digest(text))
            paragraphs.update(paragraph_hashes(text))
    return ids, documents, paragraphs


def select(rows, lang, blocked, limit):
    """Select whole articles or prefixes in deterministic page order, up to limit bytes."""
    ids, documents, paragraphs = blocked
    seen = set()
    result = []
    for row in sorted(rows, key=lambda r: digest(f"42/{lang}/{r['id']}")):
        if lang == "ro" and row["id"] in ids:
            continue
        text = normalize(row["text"])
        key = digest(text)
        if key in documents or key in seen or paragraph_hashes(text) & paragraphs:
            continue
        raw = row["text"].encode()
        if len(raw) < 512:
            continue
        seen.add(key)
        # Only the very last code point of a byte-limited prefix can be incomplete.
        snippet = raw[:min(16_384, limit)].decode(errors="ignore")
        result.append((row["id"], snippet))
        limit -= len(snippet.encode())
        if limit < 4:
            return result
    raise ValueError(f"Insufficient eligible articles in {lang}")


def samples(corpus=CORPUS, download=False):
    blocked = exclusions(corpus)
    mixed = {}
    for lang in LANGS:
        rows = wikipedia(lang, download)
        mixed[lang] = select(rows, lang, blocked, BYTES)
        if lang == "ro":
            mono = select(rows, lang, blocked, len(LANGS) * BYTES)
    return {"mixed": mixed, "mono": {"ro": mono}}

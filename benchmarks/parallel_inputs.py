"""Pinned parallel texts and tokenizer-only references. No remote code execution."""
from __future__ import annotations

import ast
import base64
import csv
from dataclasses import dataclass
from pathlib import Path
import re
import tarfile
import tempfile
from urllib.request import urlopen

from tokenizers import Tokenizer

from .common import ROOT, read, sha

LOCK = read(ROOT / "data/parallel.json")
REFS = LOCK["references"]


def verified(path, spec, download):
    if not path.is_file() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "download"
            with urlopen(spec["url"], timeout=90) as response, stage.open("wb") as out:
                while data := response.read(1024 * 1024):
                    out.write(data)
            if sha(stage) != spec["sha256"]:
                raise ValueError(f"Unexpected download for {path.name}")
            stage.replace(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Supply the pinned file or use --download.")
    if sha(path) != spec["sha256"]:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path


@dataclass
class Pairs:
    ro: list[str]
    en: list[str]
    articles: list[str]
    strata: list[str]

    def __post_init__(self):
        if not (len(self.ro) == len(self.en) == len(self.articles) == len(self.strata) > 0):
            raise ValueError("Unaligned parallel data")
        if any(not t.strip() for side in (self.en, self.ro, self.articles, self.strata) for t in side):
            raise ValueError("Empty sentence or article key")


def parse_sgm(lines):
    keys, rows, origins = [], [], []
    doc = None
    for line in lines:
        if line.startswith("<doc "):
            attrs = dict(re.findall(r'(\w+)="([^"]+)"', line))
            doc, lang = attrs["docid"], attrs["origlang"]
        elif line == "</doc>":
            doc = None
        elif line.startswith("<seg "):
            match = re.fullmatch(r'<seg id="(\d+)">(.*)</seg>', line)
            if not match or doc is None or lang not in {"ro", "en"}:
                raise ValueError("Malformed WMT segment")
            keys.append((doc, match[1]))
            rows.append(match[2])
            origins.append(lang)
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated WMT segment key")
    return keys, rows, origins


def member(archive, path):
    with archive.extractfile(path) as f:
        return f.read().decode("utf-8").splitlines()


def corpora(folder, download=False):
    archives = {k: verified(folder / f"{k}.tgz", spec, download) for k, spec in LOCK["archives"].items()}
    ro, en, docs, splits = [], [], [], []
    with tarfile.open(archives["flores"]) as archive:
        root = "./flores200_dataset/"
        for split, expected in (("dev", 997), ("devtest", 1012)):
            meta = csv.DictReader(member(archive, root + f"metadata_{split}.tsv"), delimiter="\t")
            urls = [row["URL"] for row in meta]
            if len(urls) != expected:
                raise ValueError(f"Wrong FLORES {split} metadata size")
            for side, lang in ((ro, "ron"), (en, "eng")):
                batch = member(archive, root + f"{split}/{lang}_Latn.{split}")
                if len(batch) != expected:
                    raise ValueError(f"Wrong FLORES {lang} {split} size")
                side.extend(batch)
            docs.extend(urls)
            splits.extend([split] * expected)
    with tarfile.open(archives["wmt"]) as archive:
        rk, wr, orig = parse_sgm(member(archive, "test/newstest2016-enro-ref.ro.sgm"))
        ek, we, source = parse_sgm(member(archive, "test/newstest2016-enro-src.en.sgm"))
        if rk != ek or orig != source or len(rk) != 1999:
            raise ValueError("WMT article, segment or translation direction mismatch")
    return {
        "flores": Pairs([s.strip() for s in ro], [s.strip() for s in en], docs, splits),
        "raw": Pairs(ro, en, docs, splits),
        "wmt": Pairs(wr, we, [doc for doc, _ in rk], orig),
    }


def pattern_from_source(source):
    # Read only the pinned list of literal regex strings. Never import model code.
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pat_str" for t in node.targets):
            pieces = ast.literal_eval(node.value.args[0])
            return "|".join(pieces)
    raise ValueError("Kimi tokenizer pattern missing")


def reference(name, folder, download=False):
    spec = REFS[name]
    if name not in {"o200k", "kimi", "mistral5"}:
        path = verified(folder / (name + ".json"), spec, download)
        return Tokenizer.from_file(str(path))

    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    if name == "o200k":
        path = verified(folder / "o200k.tiktoken", spec, download)
        # Reuse the installed split pattern with the verified local ranks.
        from tiktoken_ext.openai_public import o200k_base
        import inspect
        source = inspect.getsource(o200k_base)
        pattern = pattern_from_source(source)
        ranks = load_tiktoken_bpe(str(path), expected_hash=spec["sha256"])
    elif name == "kimi":
        path = verified(folder / "kimi.tiktoken", spec, download)
        pattern = pattern_from_source(verified(folder / "kimi-pattern.txt", spec["pattern_source"], download).read_text(encoding="utf-8"))
        ranks = load_tiktoken_bpe(str(path), expected_hash=spec["sha256"])
    else:
        config = read(verified(folder / "mistral5.json", spec, download))
        pattern = config["config"]["pattern"]
        ranks = {base64.b64decode(t["token_bytes"], validate=True): t["rank"] for t in config["vocab"]}
        if len(ranks) != config["config"]["default_vocab_size"] - config["config"]["default_num_special_tokens"]:
            raise ValueError("Unexpected Tekken vocabulary")
    return tiktoken.Encoding(name, pat_str=pattern, mergeable_ranks=ranks, special_tokens={})

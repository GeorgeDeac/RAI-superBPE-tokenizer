"""SuperBPE+ X. Research-only structured positions above the frozen default B."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from importlib.util import find_spec
import math
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
from typing import NamedTuple

from rai_superbpe import B96, DEFAULT, load
from benchmarks import common, proxy

# Stable wire order. Zero always means "unchanged". Keep diacritics in the stem.
ENDINGS = ("", "ul", "le", "ii", "lor", "lui", "ele", "ile", "uri", "ului",
           "ilor", "elor", "urile", "urilor", "ând", "ind", "esc", "ești", "ește", "ează")
SHAPES = ("unchanged", "initial", "upper", "bare", "bare_initial", "bare_upper")
MARKS = ("", ",", ".", ":", ";", "!", "?", "…")
MODIFIERS = (ENDINGS, SHAPES, MARKS)
WORD = re.compile(r" ?[a-zA-ZăâîșțĂÂÎȘȚ]+")
DEST = common.ROOT / "reports" / "plus"

# The base is the low digit of packed X IDs. Only these two fit-ID layouts
# are supported. In particular, a same-sized alternative is not interchangeable.
BASE_VOCABS = {B96: 96_000, DEFAULT: 96_512}


def resolve_base(base_name=None, vocab_size=None):
    """Recover a missing checkpoint identity from its decoder vocabulary."""
    if base_name is None:
        if vocab_size is None:
            return DEFAULT
        base_name = next((name for name, size in BASE_VOCABS.items() if size == vocab_size), None)
    if (base_name not in BASE_VOCABS or (vocab_size is not None and
            (type(vocab_size) is not int or BASE_VOCABS[base_name] != vocab_size))):
        raise ValueError(f"Unsupported X base or vocabulary mismatch: {base_name!r}, {vocab_size!r}")
    return base_name


class Position(NamedTuple):
    base: int
    ending: int = 0
    shape: int = 0
    mark: int = 0


class CompositionalTokenizer:
    """Pack only whole B spans. Decode with no offset map, lexicon fit or side text."""

    def __init__(self, base_name=DEFAULT, *, backend="portable", normalization="romanian"):
        self.normalization = normalization
        self.base_name = resolve_base(base_name)
        self.b = self._load_base(backend)
        resolve_base(self.base_name, self.b.get_vocab_size())
        # A B piece can be an incomplete code point. Never store U+FFFD in its place.
        self.pieces = self.b._pieces
        self.words = {}
        self.lexicon = {}
        self.marks = {}
        self.complete = [False] * self.b.get_vocab_size()
        self.allowed = [(False, False, False)] * self.b.get_vocab_size()
        for i in range(128, len(self.pieces)):
            try:
                s = self.pieces[i].decode()
            except UnicodeDecodeError:
                continue
            self.complete[i] = True
            if s in MARKS:
                self.marks[i] = MARKS.index(s)
            if WORD.fullmatch(s):
                self.words[i] = s
                if s.startswith(" ") and s.islower():
                    self.lexicon[s[1:]] = i
            lexical = i in self.words and s.startswith(" ") and s.islower()
            self.allowed[i] = (lexical and len(s) >= 4, lexical, s[-1].isalnum())

    def _load_base(self, backend):
        return load(self.base_name, backend=backend, normalization=self.normalization)

    def normalize(self, text):
        """Return the exact text represented by this codec, using the frozen B policy."""
        normalizer = self.b.base.normalizer
        return text if normalizer is None else normalizer.normalize_str(text)

    def _factor(self, surface):
        word = surface.removeprefix(" ")
        lower = word.lower()
        if word == lower:
            case = 0
        elif word == lower.capitalize():
            case = 1
        elif word == lower.upper():
            case = 2
        else:
            return None
        shape = case + 3 * (word == surface)
        full = self.lexicon.get(lower)
        # Try endings in fixed inventory order, requiring an earlier-ranked
        # stem when the full lowercase word is in the lexicon.
        for k, ending in enumerate(ENDINGS[1:], 1):
            if lower.endswith(ending) and len(lower) >= 3 + len(ending):
                stem = self.lexicon.get(lower[:-len(ending)])
                if stem is not None and (full is None or stem < full):
                    return Position(stem, k, shape)
        if full is not None:
            return Position(full, 0, shape)
        return None

    def spans(self, ids):
        """Yield (position, exclusive B end index), retaining B boundaries on fallback."""
        i = 0
        while i < len(ids):
            token = ids[i]
            if token < 128 or token >= len(self.pieces):
                raise ValueError("Expected literal B content IDs")
            j = i + 1
            word = self.words.get(token)
            pos = None
            if word and (word.startswith(" ") or i == 0 or not self.allowed[ids[i-1]][2]):
                while j < len(ids) and (tail := self.words.get(ids[j])) and not tail.startswith(" "):
                    j += 1
                pos = self._factor("".join(self.words[t] for t in ids[i:j]))
            if pos is None:
                pos, j = Position(token), i + 1
            if j < len(ids) and ids[j] in self.marks and self.allowed[pos.base][2]:
                pos = pos._replace(mark=self.marks[ids[j]])
                j += 1
            yield pos, j
            i = j

    def encode_batch(self, texts):
        rows = self.b.raw_batch(texts)
        return [[pos for pos, _ in self.spans(ids)] for ids in rows]

    def encode_batch_with_offsets(self, texts):
        """Project each X span onto original character offsets from its B pieces."""
        out = []
        # User content never opts into control recognition, in either spelling mode.
        for base in self.b.encode_batch(texts, literal=True):
            offsets, start = base.offsets, 0
            row, spans = [], []
            for pos, end in self.spans(base.ids):
                row.append(pos)
                spans.append((offsets[start][0], offsets[end - 1][1]))
                start = end
            out.append((row, spans))
        return out

    def encode_with_offsets(self, text):
        return self.encode_batch_with_offsets([text])[0]

    def encode(self, text):
        return self.encode_batch([text])[0]

    def piece(self, pos):
        base, ending, shape, mark = pos
        if not 128 <= base < len(self.pieces):
            raise ValueError("Invalid content base")
        for value, options, enabled in zip((ending, shape, mark), MODIFIERS, self.allowed[base]):
            if not 0 <= value < len(options) or (value and not enabled):
                raise ValueError("Invalid modifier")
        raw = self.pieces[base]
        if ending or shape:
            word = raw[1:].decode() + ENDINGS[ending]
            if shape % 3 == 1:
                word = word.capitalize()
            elif shape % 3 == 2:
                word = word.upper()
            raw = ("" if shape >= 3 else " ").encode() + word.encode()
        return raw + MARKS[mark].encode()

    def decode(self, positions):
        return b"".join(map(self.piece, positions)).decode()


if find_spec("torch") is not None:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from benchmarks.model import ModelConfig, RAILanguageModel, build_rope

    class CompositionalLM(RAILanguageModel):
        """One transformer step per position, then a short conditional chain."""

        def __init__(self, cfg, tokenizer):
            if cfg.vocab_size != len(tokenizer.pieces):
                raise ValueError("X uses the complete B vocabulary")
            super().__init__(cfg)
            self.base_name = resolve_base(tokenizer.base_name, cfg.vocab_size)
            d = cfg.n_embd
            self.register_buffer("allowed", torch.tensor(tokenizer.allowed), persistent=False)
            self.register_buffer("complete", torch.tensor(tokenizer.complete), persistent=False)
            self.features = nn.ModuleList()
            self.heads = nn.ModuleList()
            for options in MODIFIERS:
                emb = nn.Embedding(len(options), d, padding_idx=0)
                nn.init.normal_(emb.weight[1:], std=.02)
                self.features.append(emb)
                self.heads.append(nn.Linear(d, len(options)))

        def embed(self, x):
            h = self.tok_emb(x[..., 0])
            for i, emb in enumerate(self.features, 1):
                h = h + emb(x[..., i])
            return h

        def hidden(self, x):
            if x.size(1) > self.cfg.seq_len:
                raise ValueError("Context exceeded")
            h = self.embed(x)
            rope = build_rope(x.size(1), self.cfg.n_embd // self.cfg.n_head,
                              self.cfg.rope_theta, x.device)
            for block in self.blocks:
                h = block(h, *rope)
            return self.norm_f(h)

        def modifiers(self, h, base, targets=None):
            """Condition each decision only on history and earlier target fields."""
            prefix = self.tok_emb(base)
            allowed = self.allowed[base]
            for i, (head, emb) in enumerate(zip(self.heads, self.features)):
                logits = head(h + F.layer_norm(prefix, (self.cfg.n_embd,)))
                logits[..., 1:] = logits[..., 1:].masked_fill(~allowed[..., i, None], -torch.inf)
                choice = logits.argmax(-1) if targets is None else targets[..., i].clamp_min(0)
                yield logits, choice
                prefix = prefix + emb(choice)

        def forward(self, x, targets):
            """Return joint NLL in nats at each position. All padding contributes zero."""
            h = self.hidden(x)
            base = targets[..., 0]
            loss = _nll(self.lm_head(h), base)
            for i, (logits, _) in enumerate(self.modifiers(h, base.clamp_min(0), targets[..., 1:]), 1):
                loss = loss + _nll(logits, targets[..., i])
            return loss

        @torch.inference_mode()
        def generate(self, prompt, steps):
            """Greedy base then modifiers. Input/output are lists of content positions."""
            if steps < 0:
                raise ValueError("Expected a nonnegative number of positions")
            seq = [Position(0), *prompt]
            for _ in range(steps):
                x = torch.tensor([seq[-self.cfg.seq_len:]], device=self.tok_emb.weight.device)
                h = self.hidden(x)[:, -1]
                # Only generation restricts base IDs to whole UTF-8 content
                # pieces. The training/evaluation softmax still covers all B IDs.
                base = self.lm_head(h).masked_fill(~self.complete, -torch.inf).argmax(-1)
                values = [base, *(v for _, v in self.modifiers(h, base))]
                seq.append(Position(*torch.stack(values, -1)[0].tolist()))
            return seq[1:]


def _nll(logits, labels):
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").reshape_as(labels)


def _x_batches(tok, samples, protocol, device):
    groups = {}
    for domain, texts in samples.items():
        group = groups[domain] = []
        for i in range(0, len(texts), protocol.batch_size):
            docs = [tok.normalize(text) for text in texts[i:i+protocol.batch_size]]
            rows = tok.encode_batch(docs)
            if any(not row or tok.decode(row) != doc for row, doc in zip(rows, docs, strict=True)):
                raise ValueError(f"{domain} failed to round-trip")
            lengths = list(map(len, rows))
            width = 8 * math.ceil(max(lengths) / 8)
            if width > protocol.width:
                raise ValueError(f"{domain} exceeds the model context")
            x = torch.zeros((len(rows), width, 4), dtype=torch.long)
            x[:, 1:, 0] = 2
            y = torch.full_like(x, -100)
            for j, row in enumerate(rows):
                y[j, :len(row)] = torch.tensor(row)
                x[j, 1:len(row)] = y[j, :len(row)-1]
            group.append((x.to(device), y.to(device), lengths, [len(s.encode()) for s in docs]))
    return groups


def _losses(net, x, y):
    if isinstance(net, CompositionalLM):
        return net(x, y)
    return _nll(net(x), y)


MICRO_BATCH = 4


def _trial(kind, groups, seed, tok, cfg, device, peak_lr=.002, save_dir=None):
    from benchmarks.proxy_model import precision
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    net = (CompositionalLM(cfg, tok) if kind == "X" else RAILanguageModel(cfg)).to(device)
    train = groups["train"]
    opt = torch.optim.AdamW(net.parameters(), lr=peak_lr, betas=(.9, .95), weight_decay=.1,
                           fused=device == "cuda")
    curve = []
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    for step, (x, y, lengths, _) in enumerate(train, 1):
        lr = peak_lr * min(step / 20, 1., .1 + .9 * (len(train) - step) / 64)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        ce = 0.
        for a, b in zip(x.split(MICRO_BATCH), y.split(MICRO_BATCH), strict=True):
            with precision(device):
                loss = _losses(net, a, b).sum() / sum(lengths)
            loss.backward()
            ce = ce + loss.detach()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step == 1 or step % 16 == 0:
            curve.append(dict(step=step, lr=lr, ce=ce.item()))
            if not math.isfinite(curve[-1]["ce"]):
                raise ValueError("Nonfinite training loss")
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    del opt
    hashes = {}
    if save_dir is not None:
        from safetensors.torch import save_model, load_model
        save_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = save_dir / f"{kind}-{seed}.safetensors"
        temporary = checkpoint.with_suffix(".tmp")
        save_model(net, str(temporary))
        temporary.replace(checkpoint)
        hashes["checkpoint_sha256"] = common.sha(checkpoint)
        del net
        net = CompositionalLM(cfg, tok) if kind == "X" else RAILanguageModel(cfg)
        load_model(net, str(checkpoint))
        net.to(device)
    net.eval()
    windows = {}
    with torch.inference_mode():
        for domain, group in groups.items():
            if domain == "train":
                continue
            rows = windows[domain] = []
            for x, y, lengths, nbytes in group:
                with precision(device):
                    bits = torch.cat([
                        _losses(net, a, b).double().sum(-1) / math.log(2)
                        for a, b in zip(x.split(MICRO_BATCH), y.split(MICRO_BATCH), strict=True)
                    ]).tolist()
                rows.extend(zip(bits, nbytes, strict=True))
    for pool, suffix in (("public_web", ""), ("plain", "_plain")):
        windows[pool] = [row for d in common.PUBLIC + ("web",) for row in windows[d + suffix]]
    bpb = {key: sum(v for v, _ in rows) / sum(n for _, n in rows) for key, rows in windows.items()}
    peak = torch.cuda.max_memory_reserved() if device == "cuda" else None
    print(kind, seed, round(elapsed, 2), "s", bpb["public_web"], "BPB", peak, "bytes", flush=True)
    return dict(seed=seed, parameters=net.param_count(), train_s=elapsed, peak_reserved_bytes=peak,
                train_ce=curve, bpb=bpb, **hashes), windows


def language_proxy(train, extra_domains, device="cuda", seeds=(42, 73), *, large=False, base_name=DEFAULT):
    from benchmarks.proxy_model import batches
    from .lm import model_config
    import tokenizers

    if device == "cuda":
        common.require_cuda()
        # Leave headroom for the driver and other applications.
        torch.cuda.set_per_process_memory_fraction(
            min(1., ((7680 if large else 3750) * 1024**2) / torch.cuda.get_device_properties(0).total_memory))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require distinct seeds")
    protocol = proxy.Protocol()
    cfg = model_config("large" if large else "proxy", protocol, base_name=base_name)
    peak_lr = .001 if large else .002
    save_dir = common.ROOT / "out/plus" / ("x-large" if large else "x-small")
    samples, meta = proxy.sample_inputs(common.domains(extra_domains, proxy=True),
                                        common.texts(train), protocol)
    if meta != common.read(common.EXPERIMENT / "proxy.json")["inputs"]:
        raise ValueError("Expected historical Romanian proxy windows")
    tok = CompositionalTokenizer(base_name=base_name)
    models, readings = {}, {}
    for key in ("B", "X"):
        print("Preparing", key, flush=True)
        groups = (batches(tok.b, samples, protocol, device) if key == "B" else
                  _x_batches(tok, samples, protocol, device))
        positions = {name: sum(sum(batch[2]) for batch in group) for name, group in groups.items()}
        runs, readings[key] = [], []
        for seed in seeds:
            run, windows = _trial(key, groups, seed, tok, cfg, device, peak_lr, save_dir)
            runs.append(run)
            readings[key].append(windows)
        models[key] = dict(positions=positions, train_padded=sum(x.shape[0]*x.shape[1] for x, *_ in groups["train"]),
                           runs=runs, mean_bpb={d: mean(r["bpb"][d] for r in runs) for d in runs[0]["bpb"]})
    paired = {d: proxy.paired_delta([w[d] for w in readings["X"]], [w[d] for w in readings["B"]])
              for d in readings["B"][0]}
    return dict(
        tokenizer=tok.base_name, backend=tok.b.backend, tokenizers=tokenizers.__version__,
        torch=torch.__version__, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        protocol=asdict(protocol), config=asdict(cfg), inputs=meta, matches_historical_inputs=True,
        method="Same B fit IDs, random tied initialization and byte windows. AdamW as in benchmarks.proxy_model, "
               "BF16 autocast on CUDA. Sum microbatch NLLs divided by true positions in the full batch. "
               "BOS to final content position, no EOS. X pays for base, ending, shape and mark including nulls. "
               "BPB is sum of held-out bits divided by original UTF-8 bytes within each view.",
        microbatch=MICRO_BATCH, peak_lr=peak_lr, models=models, x_minus_b=paired,
        limitations=["Short proxy. Extra modifier parameters and different position counts.",
                     "Paired 95% intervals resample windows 1000 times after averaging seeds, not training runs.",
                     "Scores canonical encodings, without marginalizing other representations of the same text.",
                     "Training seconds are incidental on a shared device."],
    )


def _measure(tok, texts, expected, observed):
    """Audit the bytes consumed by each feature tuple against actual B spans."""
    counts = Counter(dict(b_positions=0, b_literal_positions=0, x_positions=0, b_changed=0,
                          round_trip_failures=0, feature_collisions=0, span_mismatches=0,
                          shorter=0, same=0, longer=0, modified=0, collapsed_spans=0,
                          lexical_savings=0, mark_savings=0, endings=0, shapes=0, marks=0))
    for start in range(0, len(texts), 64):
        batch = texts[start:start+64]
        default = tok.b.raw_batch(batch)
        literal = tok.b.raw_batch(batch, normalized=True)
        if list(map(len, default)) != expected[start:start+64]:
            raise ValueError("Default B differs from archived per-input counts")
        for text, baseline, ids in zip(batch, default, literal, strict=True):
            counts["b_changed"] += tok.b.decode(baseline, False) != text
            row, previous = [], 0
            for pos, end in tok.spans(ids):
                source = b"".join(tok.pieces[i] for i in ids[previous:end])
                counts["feature_collisions"] += observed.setdefault(pos, source) != source
                counts["span_mismatches"] += tok.piece(pos) != source
                counts["modified"] += any(pos[1:])
                counts["endings"] += bool(pos.ending)
                counts["shapes"] += bool(pos.shape)
                counts["marks"] += bool(pos.mark)
                counts["collapsed_spans"] += end - previous > 1
                counts["lexical_savings"] += end - previous - 1 - bool(pos.mark)
                counts["mark_savings"] += bool(pos.mark)
                row.append(pos)
                previous = end
            counts["round_trip_failures"] += tok.decode(row) != text
            counts["b_positions"] += len(baseline)
            counts["b_literal_positions"] += len(ids)
            counts["x_positions"] += len(row)
            counts["shorter" if len(row) < len(baseline) else
                   "longer" if len(row) > len(baseline) else "same"] += 1
    counts.update(inputs=len(texts), utf8_bytes=sum(len(t.encode()) for t in texts))
    return counts


def _rates(counts):
    return dict(counts, savings_pct=100 * (1 - counts["x_positions"] / counts["b_positions"]),
                modified_pct=100 * counts["modified"] / counts["x_positions"])


def coverage(inputs, *, base_name=DEFAULT):
    from benchmarks import parallel, parallel_inputs, public

    tok = CompositionalTokenizer(base_name=base_name)
    observed = {}
    docs, meta = public.corpus()
    archived = common.read(common.ROOT / "reports/public.json")
    if meta != archived["corpus"]:
        raise ValueError("Unexpected public corpus")
    domains = {}
    total = Counter()
    for name, texts in docs.items():
        counts = _measure(tok, texts, archived["models"][tok.base_name]["domains"][name]["counts"], observed)
        total.update(counts)
        domains[name] = _rates(counts)
        print(name, domains[name]["savings_pct"], flush=True)
    sets = parallel_inputs.corpora(inputs)
    archived = parallel.read_counts(parallel.DEST / "counts.json.gz")
    paired = {}
    for name, pairs in sets.items():
        by_lang = paired[name] = {}
        if parallel.identify(pairs) != archived["inputs"][name]:
            raise ValueError("Unexpected parallel inputs")
        for lang in ("ro", "en"):
            expected = archived["models"][tok.base_name][name][lang]["counts"]
            by_lang[lang] = _rates(_measure(tok, getattr(pairs, lang), expected, observed))
        for model in ("b", "x"):
            key = model + "_positions"
            by_lang[model + "_ro_en_gap_pct"] = 100 * (by_lang["ro"][key] / by_lang["en"][key] - 1)
    aliases = Counter(observed.values())
    return dict(
        tokenizer=tok.base_name, backend=tok.b.backend,
        method="Verified B against archived per-input counts. Public documents use benchmark normalization. "
               "Parallel inputs keep original bytes. X bypasses B normalization. "
               "Compare each X tuple with its source B bytes across all datasets, including raw FLORES.",
        limitations=["Positions are structured predictions, not flat IDs or storage bytes.",
                     "Endings are orthographic guesses, not morphological analyses.",
                     "The same bytes may admit multiple encodings. Only tuple-to-byte conflicts are collisions.",
                     "Raw and stripped FLORES are overlapping views. No additive sample-size claim."],
        public_inputs=meta, parallel_archives=archived["archives"], public=_rates(total),
        domains=domains, parallel=paired,
        observed_feature_tuples=len(observed), distinct_span_bytes=len(aliases),
        spans_with_multiple_encodings=sum(n > 1 for n in aliases.values()),
        distinct_bases=len({p.base for p in observed}),
        bases_per_ending={ending: len({p.base for p in observed if p.ending == i})
                          for i, ending in enumerate(ENDINGS) if i},
        shapes=SHAPES, marks=MARKS,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    audit = modes.add_parser("coverage")
    audit.add_argument("--inputs", type=Path, required=True)
    lm = modes.add_parser("proxy")
    for subparser in (lm, audit):
        subparser.add_argument("--base", choices=tuple(BASE_VOCABS), default=DEFAULT)
    lm.add_argument("--train", type=Path, required=True)
    lm.add_argument("--extra-domains", type=Path, required=True)
    lm.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    lm.add_argument("--seeds", nargs="+", type=int, default=[42, 73])
    lm.add_argument("--large", action="store_true", help="Run the 12-layer, width-640 comparison")
    args = parser.parse_args(argv)
    if args.mode == "proxy":
        result = language_proxy(args.train, args.extra_domains, args.device, args.seeds,
                                large=args.large, base_name=args.base)
    else:
        result = coverage(args.inputs, base_name=args.base)
    suffix = "-large" if args.mode == "proxy" and args.large else ""
    common.write(DEST / f"x-{args.mode}{suffix}.json", result)


if __name__ == "__main__":
    main()

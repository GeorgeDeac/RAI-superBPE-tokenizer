"""Inspect, compare, encode or decode using a local tokenizer."""
import argparse
import json

from . import DEFAULT, available, display_name, load, load_path, raw_batch
from .runtime import _NORMALIZATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"The default is {display_name(DEFAULT)}.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", default=DEFAULT, choices=available(), metavar="ID",
                        help="Tokenizer ID from 'rai-superbpe list'")
    source.add_argument("--path", help="Directory produced by either trainer or an explicit tokenizer.json")
    parser.add_argument("--aligned", action="store_true", help="Use the saved SuperBPE permutation")
    parser.add_argument("--normalization", choices=_NORMALIZATIONS, default="romanian",
                        help="Use the saved Romanian normalizer (default) or preserve literal UTF-8 bytes")
    commands = parser.add_subparsers(dest="cmd", required=True)
    catalog = commands.add_parser("list", help="Show tokenizer names alongside their stable IDs")
    catalog.add_argument("--ids-only", action="store_true", help="Print one loadable ID per line")
    commands.add_parser("encode").add_argument("text")
    commands.add_parser("compare").add_argument("text")
    commands.add_parser("decode").add_argument("ids", type=int, nargs="+")
    export = commands.add_parser("export-hf", help="Write a standalone Transformers tokenizer folder")
    export.add_argument("output", help="New directory for AutoTokenizer.from_pretrained")
    export.add_argument("--fast", action="store_true", help="Include the fast alignment adapter")
    native = commands.add_parser("export-native-json", help="Experimental stock Transformers export (IDs can differ)")
    native.add_argument("output", help="New directory for AutoTokenizer.from_pretrained")
    native.add_argument("--allow-approximate", action="store_true", required=True,
                        help="Acknowledge this is a research approximation of the two trained stages")
    rust = commands.add_parser("export-rust", help="Export both stages for SuperBPE-enabled Tokenizers")
    rust.add_argument("output", help="New directory for AutoTokenizer.from_pretrained")
    args = parser.parse_args()
    if args.cmd == "export-rust":
        from .rust_native import export_rust

        if args.path:
            parser.error("Use a bundled SuperBPE model for this experiment")
        try:
            export_rust(args.output, name=args.model, aligned=args.aligned, normalization=args.normalization)
        except (OSError, ValueError, TypeError, ImportError) as exc:
            parser.error(str(exc))
        print(f"Saved {args.output}. Loading requires SuperBPE-enabled Tokenizers.")
        return
    if args.cmd == "export-native-json":
        from .native_json import export_native_json

        if args.path:
            parser.error("Use a bundled SuperBPE model for this experiment")
        try:
            export_native_json(args.output, name=args.model, aligned=args.aligned,
                               normalization=args.normalization, allow_approximate=args.allow_approximate)
        except (OSError, ValueError, TypeError, ImportError) as exc:
            parser.error(str(exc))
        print(f"Saved an approximate tokenizer in {args.output}. IDs can differ from the trained model.")
        return
    if args.cmd == "export-hf":
        from .export_hf import export_tokenizer

        try:
            export_tokenizer(args.output, name=args.model, source=args.path, aligned=args.aligned,
                             normalization=args.normalization, fast=args.fast)
        except (OSError, ValueError, ImportError) as exc:
            parser.error(str(exc))
        print(f"Saved a standalone SuperBPE tokenizer in {args.output}")
        return
    if args.cmd == "list":
        for key in available():
            print(key if args.ids_only else f"{display_name(key):50}  {key}")
        return
    loader = load_path if args.path else load
    tok = loader(args.path or args.model, aligned=args.aligned, normalization=args.normalization)
    if args.cmd == "decode":
        if any(i < 0 or i >= tok.get_vocab_size() for i in args.ids):
            parser.error("ID outside the vocabulary")
        print(tok.decode(args.ids, skip_special_tokens=False))
        return
    ids = raw_batch(tok, [args.text])[0]
    if args.cmd == "encode":
        print(json.dumps(ids))
        return
    results = {}
    for name in dict.fromkeys(["ro70-baseline", "quota-both", args.path or args.model]):
        current = tok if name == (args.path or args.model) else load(name, normalization=args.normalization)
        seq = raw_batch(current, [args.text])[0]
        label = f"Local fit ({name})" if name == args.path else display_name(name)
        results[name] = dict(label=label, count=len(seq), ids=seq, decoded=current.decode(seq, skip_special_tokens=False))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

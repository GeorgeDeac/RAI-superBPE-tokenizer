"""Inspect, compare, encode or decode using a local tokenizer."""
import argparse
import json

from . import DEFAULT, available, load, load_path, raw_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", default=DEFAULT, choices=available())
    source.add_argument("--path", help="Directory produced by either trainer or an explicit tokenizer.json")
    parser.add_argument("--aligned", action="store_true", help="Use the saved SuperBPE permutation")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("list")
    commands.add_parser("encode").add_argument("text")
    commands.add_parser("compare").add_argument("text")
    commands.add_parser("decode").add_argument("ids", type=int, nargs="+")
    args = parser.parse_args()
    if args.cmd == "list":
        print("\n".join(available()))
        return
    tok = load_path(args.path, aligned=args.aligned) if args.path else load(args.model, aligned=args.aligned)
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
        current = tok if name == (args.path or args.model) else load(name)
        seq = raw_batch(current, [args.text])[0]
        results[name] = dict(count=len(seq), ids=seq, decoded=current.decode(seq, skip_special_tokens=False))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

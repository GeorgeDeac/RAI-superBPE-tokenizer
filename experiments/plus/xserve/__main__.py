"""Run a native X engine locally, printing structured generation as JSON."""
import argparse
import json
from pathlib import Path

from .runner import open_engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("vllm", "sglang"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", action="append", required=True, help="Repeat for sequential requests")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--normalization", choices=("romanian", "literal"), default="romanian")
    parser.add_argument("--memory-fraction", type=float, default=.18)
    parser.add_argument("--stream", action="store_true", help="Print each position as it arrives")
    args = parser.parse_args(argv)
    if args.steps < 0 or not 0 < args.memory_fraction <= 1:
        parser.error("Use nonnegative steps and a memory fraction in (0, 1]")
    with open_engine(args.engine, args.checkpoint, memory_fraction=args.memory_fraction,
                     normalization=args.normalization) as session:
        for i, prompt in enumerate(args.prompt):
            generated = []
            for pos in session.generate(prompt, args.steps):
                generated.append(pos)
                if args.stream:
                    print(json.dumps(dict(request=i, position=pos, delta=session.tok.decode([pos])),
                                     ensure_ascii=False), flush=True)
            print(json.dumps(dict(request=i, positions=generated, text=session.tok.decode(generated)),
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

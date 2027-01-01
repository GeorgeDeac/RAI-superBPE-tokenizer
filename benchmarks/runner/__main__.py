"""Command-line entry point for experiments and study reproduction."""

import argparse
import os
import sys
from pathlib import Path

from benchmarks.common import ROOT, read

from . import catalog, engine, review, store
from .replay import replay


def parser():
    cli = argparse.ArgumentParser(prog="rai-bench", description=__doc__)
    cli.add_argument(
        "--home", type=Path, default=ROOT / "out/bench", help="Local registry and result directory"
    )
    cli.add_argument(
        "--input", action="append", default=[], metavar="KEY=PATH", help="Override a local input"
    )
    sub = cli.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register", help="Register a local tokenizer directory")
    register.add_argument("name")
    register.add_argument("--path", type=Path, required=True)
    register.add_argument("--description", default="")
    repair = register.add_mutually_exclusive_group()
    repair.add_argument(
        "--repair-boundaries", action="store_true", default=None,
        help="Enable UTF-8 boundary repair (default: inherit tokenizer_config.json, otherwise off)",
    )
    repair.add_argument(
        "--no-repair-boundaries", dest="repair_boundaries", action="store_false",
        help="Disable boundary repair even for a saved repaired tokenizer",
    )
    for action in ("status", "history", "report"):
        command = sub.add_parser(action, help=f"Show {action} for one fit or all experiments")
        command.add_argument("name", nargs="?")
        if action == "report":
            command.add_argument("--changed", action="store_true", help="Only list updated files")
        if action != "history":
            command.add_argument("--smoke", action="store_true")
    run = sub.add_parser("run", help="Measure the missing or stale suites of a checkpoint")
    run.add_argument("name")
    selection = run.add_mutually_exclusive_group()
    selection.add_argument("--preset", choices=engine.PRESETS)
    selection.add_argument("--suite", nargs="+", choices=[*engine.MODULES, "reports"])
    run.add_argument(
        "--device", choices=["cpu", "cuda"], help="Default to CUDA when available for quality and GPU"
    )
    run.add_argument("--force", action="store_true", help="Bypass the cache")
    run.add_argument("--dry-run", action="store_true")
    compare = sub.add_parser("compare", help="Compare matched metrics of two experiments")
    compare.add_argument("name")
    compare.add_argument(
        "other",
        nargs="?",
        default=store.DEFAULT_ALIAS,
        help=f"Local experiment or archived alias ({', '.join(store.ALIASES)}). Defaults to %(default)s",
    )
    compare.add_argument("--suite", nargs="+", choices=engine.MODULES)
    for verb in ("validate", "promote"):
        command = sub.add_parser(verb, help=f"{verb.title()} a measured candidate")
        command.add_argument("name")
        command.add_argument("--max-token-increase", type=float, default=0, metavar="PERCENT")
        command.add_argument("--max-fallback-increase", type=float, default=0, metavar="PP")
        command.add_argument("--release", action="store_true", help="Require every full suite")
    index = sub.add_parser("inventory", help="Print or refresh the study and test index")
    mode = index.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    original = sub.add_parser("replay", help="Reproduce published studies with their original rosters")
    original.add_argument("--mode", choices=["check", "render", "measure"], default="check")
    original.add_argument("--suite", nargs="+", choices=catalog.SUITES)
    original.add_argument("--dry-run", action="store_true")
    original.add_argument("--out", type=Path)
    original.add_argument("--from-job")
    return cli


def execute(args):
    from . import reports

    home = args.home.resolve()
    action = args.action
    if action == "inventory":
        path = ROOT / "docs/benchmark-index.md"
        text = catalog.markdown()
        if args.check:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError("Stale study index. Run rai-bench inventory --write")
        elif args.write:
            store.save(path, text)
        else:
            print(text, end="")
        return True
    if home == ROOT or any(
        home.is_relative_to(ROOT / d) for d in ("reports", "docs", "src", "data", "deployment")
    ):
        raise ValueError("Choose a local experiment directory outside published files")
    inputs = store.configure(home, args.input)
    if action == "replay":
        return replay(args, home, inputs)
    if action == "register":
        store.register(home, args.name, args.path, args.description, repair_boundaries=args.repair_boundaries)
        print(f"Registered {args.name}")
        return True
    name = args.name
    if action in ("status", "history", "report"):
        names = [name] if name else store.names(home)
        if not names:
            print(f"No local experiments. Try rai-bench run {store.DEFAULT_ALIAS} --preset smoke")
        ok = True
        for key in names:
            base = store.folder(home, key)
            if action == "history":
                store.resolve(home, key)
                for path in sorted((base / "history").glob("*.json")):
                    e = read(path)
                    print(
                        key,
                        e["time"],
                        e["checkpoint"][:12],
                        f"repair_boundaries={e.get('repair_boundaries', False)}",
                        "smoke" if e["smoke"] else "full",
                        e["suite"],
                        e["status"],
                        "cached" if e.get("cached") else e.get("reason", ""),
                    )
                continue
            if action == "report":
                with store.lock(base):
                    ok &= reports.report(home, key, inputs, args.smoke, args.changed)
                continue
            try:
                fit = store.resolve_fit(home, key)
                fingerprint, _, states = engine.inspect(home, key, inputs, args.smoke, fit=fit)
                print(key, fingerprint[:12], f"repair_boundaries={fit.repair_boundaries}", fit.description)
                for suite in engine.PRESETS["smoke"] if args.smoke else engine.MODULES:
                    print(f"  {suite:15} {states.get(suite, 'not run')}")
            except (OSError, TypeError, ValueError) as exc:
                print(f"{key}: {exc}")
                ok = False
        return ok
    if action == "compare":
        return review.compare(home, name, args.other, inputs, args.suite)
    with store.lock(store.folder(home, name)):
        if action == "run":
            suites = list(dict.fromkeys(args.suite or engine.PRESETS[args.preset or "quick"]))
            smoke = args.preset == "smoke"
            device = args.device
            if not device and {"quality", "gpu"}.intersection(suites):
                try:
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    pass
            ok = engine.run(
                home,
                name,
                inputs,
                [s for s in suites if s != "reports"],
                smoke=smoke,
                force=args.force,
                dry=args.dry_run,
                device=device or "cpu",
            )
            if args.dry_run:
                return ok
            ok &= reports.report(home, name, inputs, smoke, True)
            if ok and args.preset == "release":
                review.validate(home, name, inputs, required=engine.MODULES)
            return ok
        snapshot = review.validate(
            home,
            name,
            inputs,
            args.max_token_increase,
            args.max_fallback_increase,
            engine.MODULES if args.release else engine.STANDARD,
        )
        if action == "promote":
            with store.lock(home):
                reports.promote(ROOT, snapshot)
        return True


def main(argv=None):
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    try:
        return 0 if execute(parser().parse_args(argv)) else 1
    except (OSError, ImportError, TypeError, ValueError, KeyError) as exc:
        print(f"rai-bench: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

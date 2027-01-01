"""Run original study drivers with their own pinned rosters and output guards."""

import os
import subprocess
import sys
import time
from datetime import datetime

from benchmarks.common import ROOT, read

from . import catalog
from .store import save


def summary(out, jobs):
    """Keep the plan readable after an interrupted run, including earlier steps on resume."""
    lines = ["# Study replay", "", "| Job and command | Status | Seconds |", "|---|---|---:|"]
    for job, argv in jobs.items():
        path = out / "jobs" / (job + ".json")
        row = read(path) if path.is_file() else {}
        if row.get("command") == argv:
            lines.append(f"| [`{job}`]({path.name}) | {row['status']} | {row.get('seconds', '—')} |")
        else:
            lines.append(f"| `{job}` | pending | — |")
    save(out / "jobs/README.md", "\n".join(lines) + "\n")


def replay(args, home, inputs):
    out = args.out or home / "replays" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = out.resolve()
    plan = catalog.jobs(ROOT, inputs, out, args.mode)
    selected = args.suite or catalog.SUITES
    if args.suite:
        missing = [s for s in selected if not plan[s]]
        if missing:
            raise ValueError(f"No {args.mode} driver for {', '.join(missing)}. See rai-bench inventory.")
    jobs = {
        job: argv
        for suite, group in plan.items()
        if suite in selected
        for job, argv in group
        if not ("tests" in selected and job.endswith("-tests") and job != "check-tests")
    }
    full_plan = jobs
    if args.from_job:
        if not args.out or args.from_job not in jobs:
            raise ValueError("Supply the previous --out and a job ID in this plan")
        jobs = dict(list(jobs.items())[list(jobs).index(args.from_job) :])
    print(f"{len(jobs)} jobs in {out}", flush=True)
    for job, argv in jobs.items():
        cmd = [sys.executable, *argv]
        print(job, subprocess.list2cmdline(cmd), flush=True)
        if args.dry_run:
            continue
        record = out / "jobs" / (job + ".json")
        save(record, {"command": argv, "status": "started"})
        summary(out, full_plan)
        env = os.environ.copy()
        paths = [ROOT / "src", ROOT]
        harnesses = {"measure-flores-plus": "flores_harness", "measure-repair": "bakeoff"}
        if job.startswith("measure-g2-") or job in harnesses:
            harness = inputs[harnesses.get(job, "g2_harness")]
            if not harness.is_dir():
                save(record, {"command": argv, "status": "blocked"})
                summary(out, full_plan)
                raise FileNotFoundError(f"Missing pinned harness {harness}")
            paths.insert(0, harness)
        env["PYTHONPATH"] = os.pathsep.join([*map(str, paths), *filter(None, [env.get("PYTHONPATH")])])
        if job.startswith("measure-json-") or job in {"measure-hf-python", "measure-hf-export"}:
            env["RAI_SUPERBPE_AUTO_REGISTER"] = "0"
        start = time.monotonic()
        process = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
        save(
            record,
            {
                "command": argv,
                "status": "failed" if process.returncode else "complete",
                "exit_code": process.returncode,
                "seconds": round(time.monotonic() - start, 2),
            },
        )
        summary(out, full_plan)
        if process.returncode:
            raise ValueError(f'{job} failed. Resume this plan with --out "{out}" --from-job {job}')
    return True

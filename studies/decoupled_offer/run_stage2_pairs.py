"""Compare Stage 2 with Stage 1 replaying the same accepted requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


WORKER = Path(__file__).with_name("benchmark_stage2.py").resolve()


def _runs(pairs):
    """Keep diagnostics separate from the alternating timed pairs."""
    for phase in ("verify", "profile"):
        yield phase, None, 1, "stage2"
        yield phase, None, 2, "stage1"
    for pair in range(1, pairs + 1):
        stages = ("stage2", "stage1") if pair % 2 else ("stage1", "stage2")
        for order, stage in enumerate(stages, 1):
            yield "timing", pair, order, stage


def _run_worker(case, cpu, output, phase, stage, minutes):
    cmd = [sys.executable, "-B", str(WORKER), "--case", case, "--output", str(output)]
    if stage == "stage1":
        cmd.extend(["--replay", str(output.parent / "verify_stage2.json")])
    if phase != "timing":
        cmd.append("--" + phase)
    if minutes is not None:
        cmd.extend(["--minutes", str(minutes)])
    if cpu is not None:
        cmd = ["taskset", "-c", str(cpu), *cmd]
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    log = output.with_suffix(".log")
    with log.open("x") as stream:
        result = subprocess.run(cmd, cwd=WORKER.parents[2], env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Worker exited with code {result.returncode}, see {log}")
    with output.open() as stream:
        return json.load(stream)


def _write_timings(path, rows):
    # Profiling adds columns that may be absent from the timed runs.
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def run_case(args, case, cpu):
    folder = args.output / case
    rows = []
    reference = None
    name = "setup"
    total = 4 + 2 * args.pairs
    try:
        folder.mkdir()
        for phase, pair, order, stage in _runs(args.pairs):
            name = f"pair_{pair:03d}_{stage}" if pair else f"{phase}_{stage}"
            logging.info("%s cpu=%s [%d/%d] %s", case, cpu, len(rows) + 1, total, name)
            report = _run_worker(case, cpu, folder / f"{name}.json", phase, stage, args.minutes)
            if not rows:
                reference = report["dispatch"]
            elif report["dispatch"] != reference:
                raise ValueError(f"{name}.json dispatch differs from verify_stage2.json")
            rows.append(dict(cpu=cpu, phase=phase, pair=pair, order=order, **report["summary"]))
            _write_timings(folder / "timings.csv", rows)
            del report
    except Exception as exc:
        error = f"{name}: {type(exc).__name__}: {exc}"
        logging.error("%s failed after %d/%d runs: %s", case, len(rows), total, error)
        return dict(status="failed", cpu=cpu, runs=len(rows), error=error)
    logging.info("%s passed all %d runs", case, total)
    return dict(status="passed", cpu=cpu, runs=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, nargs="+", action="extend",
                        help="Comma- or space-separated case names")
    parser.add_argument("--cpus", help="Distinct comma-separated Linux CPU IDs. Omit for serial unpinned runs.")
    parser.add_argument("--pairs", type=int, default=3, help="Timed pairs after verification and profiling")
    parser.add_argument("--minutes", type=int, help="Demand window passed to every worker")
    parser.add_argument("--output", type=Path, required=True, help="Root for new per-case directories")
    args = parser.parse_args()
    cases = [case.strip() for group in args.cases for case in group.split(",")]
    if len(set(cases)) != len(cases) or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", c) for c in cases):
        parser.error("Use distinct case names without paths")
    if args.pairs < 0 or (args.minutes is not None and args.minutes <= 0):
        parser.error("--pairs must be nonnegative and --minutes positive")
    cpus = [None]
    if args.cpus is not None:
        if not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
            parser.error("--cpus requires Linux CPU affinity and taskset")
        try:
            cpus = [int(cpu) for cpu in args.cpus.split(",")]
        except ValueError:
            parser.error("--cpus expects comma-separated integers")
        if len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
            parser.error("--cpus must name distinct CPUs available to this process")

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(args.output / "progress.log"), logging.StreamHandler()])
    logging.info("Starting %d cases, %d timed pairs each, CPUs %s", len(cases), args.pairs, cpus)

    # One sequential queue per CPU prevents overlap when cases outnumber cores.
    def run_queue(index):
        return {case: run_case(args, case, cpus[index]) for case in cases[index::len(cpus)]}

    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        results = {case: result for queue in pool.map(run_queue, range(len(cpus))) for case, result in queue.items()}
    summary = args.output / "summary.json"
    if summary.exists():
        summary = args.output / f"summary-{os.getpid()}.json"
    with summary.open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")
    failed = [case for case in cases if results[case]["status"] == "failed"]
    logging.info("Finished %d/%d cases successfully. Failures: %s. Summary: %s",
                 len(cases) - len(failed), len(cases), failed, summary)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

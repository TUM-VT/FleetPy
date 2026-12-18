"""Run functional scenarios in isolated FleetPy workers, then audit persisted evidence."""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict, is_dataclass
from enum import Enum
from hashlib import sha256
from importlib import import_module
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

SUITES = ("flow", "offers", "freeze", "dispatch", "lifecycle")


def module(suite):
    return import_module("studies.decoupled_offer.validation." + suite)


def plain(value):
    """Preserve native precision but leave no references to live FleetPy objects."""
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, Enum):
        return plain(value.value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def save(path, data):
    payload = json.dumps(plain(data), allow_nan=False, ensure_ascii=False)
    with path.open("x") as stream:
        stream.write(payload + "\n")


def load(path):
    return json.loads(path.read_text())


def simulate(task):
    suite, name, directory = task
    directory.mkdir()
    with (directory / "simulation.log").open("x") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            trace = module(suite).simulate(name, directory)
            save(directory / "trace.json", trace)
        except Exception:
            traceback.print_exc()
            (directory / "error.txt").write_text(traceback.format_exc())
            return name, "error", os.getpid()
    return name, "recorded", os.getpid()


def analyze(task):
    suite, name, directory = task
    try:
        if (directory / "error.txt").exists():
            raise RuntimeError(f"Simulation failed. See {name}/error.txt")
        if suite == "order":
            result = module("flow").compare_orders(directory.parent)
        else:
            trace = load(directory / "trace.json")
            result = module(suite).analyze(name, trace)
            if suite == "flow" and "offer" in trace:
                module("flow").write_tables(directory, trace)
        result = plain(result)
        checks = result["checks"]
        if not checks or any(type(v) is not bool for v in checks.values()):
            raise ValueError(f"{name} must return named boolean checks")
        failures = [k for k, ok in checks.items() if not ok]
        status = "review" if failures or result["findings"] else "pass"
        result.update(status=status, failures=failures, pid=os.getpid())
    except Exception:
        result = dict(status="error", failures=[], findings=[traceback.format_exc()], checks={},
                      metrics={}, pid=os.getpid())
    save(directory / "audit.json", result)
    return name, result


def report(output, results):
    summary = Counter()
    with (output / "checks.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "status", "check", "passed"])
        for name, result in sorted(results.items()):
            summary[result["status"]] += 1
            for key, passed in result["checks"].items():
                summary["checks"] += 1
                summary["failed_checks"] += int(not passed)
                writer.writerow([name, result["status"], key, passed])
            if result["status"] != "pass":
                print(name, result["status"], result["failures"], *result["findings"], flush=True)
    save(output / "summary.json", dict(totals=summary, cases=results))
    print(dict(summary), flush=True)
    return 1 if summary["error"] else 2 if summary["review"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--cases", nargs="+", help="Run a subset of named cases")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker")
    os.environ.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MPLBACKEND="Agg")
    available = {}
    for suite in args.suites:
        for name in module(suite).CASES:
            if name in available or not re.fullmatch("[a-z0-9_]+", name):
                parser.error(f"Invalid or duplicate case: {name}")
            available[name] = suite
    names = args.cases or list(available)
    if not names or len(set(names)) != len(names) or not set(names) <= available.keys():
        parser.error("Select distinct existing cases")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = [(available[name], name, output / name) for name in names]
    study = Path(__file__).resolve().parent
    files = [study / name for name in ("run_validation.py", "run_stage1.py", "benchmark_stage2.py")]
    files.extend(sorted((study / "scenarios").glob("*.csv")))
    files.extend(sorted((study / "validation").rglob("*.py")))
    files.extend(sorted((study / "validation").rglob("*.csv")))
    save(output / "manifest.json", dict(host=platform.node(), python=sys.version, command=sys.argv,
         commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
         hashes={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files},
         cases=names, workers=args.workers, start_method="spawn"))
    ctx = mp.get_context("spawn")
    count = min(args.workers, len(jobs))
    with ctx.Pool(count, maxtasksperchild=1) as pool:
        simulations = list(pool.imap_unordered(simulate, jobs, chunksize=1))
    save(output / "simulation_workers.json", simulations)
    print("Simulation:", dict(Counter(item[1] for item in simulations)), flush=True)
    if "flow" in args.suites and any(set(group) <= set(names) for group in module("flow").COMPARISONS):
        (output / "order").mkdir()
        jobs.append(("order", "order", output / "order"))
    # Read only files in this second pool. No solver or request objects cross the process boundary.
    with ctx.Pool(count) as pool:
        results = dict(pool.imap_unordered(analyze, jobs, chunksize=1))
    return report(output, results)


if __name__ == "__main__":
    sys.exit(main())

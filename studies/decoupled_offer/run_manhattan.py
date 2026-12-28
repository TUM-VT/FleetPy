"""Run independent, single-solver Manhattan scenarios and audit their files in a second phase."""
import argparse
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback


STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))


def write(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, default=lambda v: v.item())
        stream.write("\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def redirect_log(path):
    """Cover native output from the optimizer as well as Python logging and progress bars."""
    sys.stdout.flush()
    sys.stderr.flush()
    with path.open("ab", buffering=0) as stream:
        for fd in (1, 2):
            os.dup2(stream.fileno(), fd)


def worker(case, folder, phase):
    redirect_log(folder / (phase + ".log"))
    started = time.time()
    pid = os.getpid()
    updated = 0

    def progress(done, processed, force=False):
        nonlocal updated
        now = time.time()
        if force or now - updated >= 2 or done == len(case["counts"]):
            write(folder / "progress.json", dict(done=done, processed=processed, updated=now))
            updated = now

    try:
        if phase == "simulation":
            from studies.decoupled_offer.manhattan.simulation import simulate
            simulate(case, folder, progress)
            status = "simulated"
        else:
            from studies.decoupled_offer.manhattan.analysis import analyze
            audit = analyze(case, folder)
            write(folder / "audit.json", audit)
            status = audit["status"]
        write(folder / (phase + ".json"), dict(pid=pid, started=started, ended=time.time(), status=status))
    except Exception as exc:
        traceback.print_exc()
        write(folder / "failure.json", dict(phase=phase, pid=pid, error=f"{type(exc).__name__}: {exc}",
                                            traceback=traceback.format_exc(), started=started, ended=time.time()))
        raise SystemExit(1)


def run_phase(ctx, cases, rows, output, phase, workers, refresh, target=worker):
    """Keep independent exit codes even if a native library aborts a process."""
    first = phase == "simulation"
    pending = iter(i for i, row in enumerate(rows) if row["status"] == ("pending" if first else "simulated"))
    active = {}
    last_display = 0
    try:
        while True:
            for i, process in list(active.items()):
                row = rows[i]
                folder = output / row["name"]
                path = folder / "progress.json"
                if first and path.is_file():
                    row.update(read(path))
                if process.is_alive():
                    continue
                process.join()
                active.pop(i)
                record = folder / (phase + ".json")
                if process.exitcode == 0 and record.is_file():
                    row["status"] = read(record)["status"]
                    if first:
                        row.update(done=row["total"], processed=row["requests"])
                else:
                    row["status"] = "error"
                    if not (folder / "failure.json").exists():
                        write(folder / "failure.json", dict(phase=phase, pid=process.pid, ended=time.time(),
                              error=f"Worker stopped with exit code {process.exitcode}. Inspect {phase}.log."))
                row["updated"] = time.time()
                process.close()
            while len(active) < workers:
                i = next(pending, None)
                if i is None:
                    break
                row, case = rows[i], cases[i]
                directory = output / case["name"]
                if first:
                    directory.mkdir()
                    row["started"] = time.time()
                proc = ctx.Process(target=target, args=(case, directory, phase))
                proc.start()
                active[i] = proc
                row.update(status="running" if first else "analyzing", updated=time.time(), pid=proc.pid)
            if time.monotonic() - last_display >= 3 or not active:
                refresh(phase)
                last_display = time.monotonic()
            if not active:
                break
            time.sleep(0.5)
    finally:
        for proc in active.values():
            if proc.is_alive():
                proc.terminate()
            proc.join()


def reuse_completed(previous, output, cases):
    """Carry over whole simulations only. Always run offline analysis in the new directory."""
    if read(previous / "inputs.json") != read(output / "inputs.json"):
        raise ValueError("The previous grid, input files or parameters differ")
    old, new = (read(folder / "manifest.json") for folder in (previous, output))
    for key in ("commit", "python", "solver"):
        if old[key] != new[key]:
            raise ValueError(f"Different {key} in previous run")
    for name, digest in new["sources"].items():
        if "/manhattan/" in name and old["sources"].get(name) != digest:
            raise ValueError(f"Changed Manhattan module: {name}")

    completed = {}
    required = ("standard/00_config.json", "standard/1_user-stats.csv", "standard/2-0_op-stats.csv",
                "batches.jsonl", "offers.csv", "initial.csv", "issues.jsonl", "simulation.log",
                "progress.json", "end.json", "simulation.json")
    optional = ("standard/00_simulation.log", "standard/2_vehicle_types.csv",
                "standard/3-0_op-dyn_atts.csv", "standard/final_state.csv")
    for case in cases:
        name = case["name"]
        src, dst = previous / name, output / name
        if not all((src / f).is_file() for f in required):
            continue
        record, end = read(src / "simulation.json"), read(src / "end.json")
        if (record.get("status") != "simulated" or end.get("failed") is not False
                or end.get("ticks") != len(case["counts"]) or end.get("requests") != case["requests"]
                or any(end.get("pending", {}).values())):
            continue
        dst.mkdir()
        (dst / "standard").mkdir()
        for f in required + optional:
            if (src / f).is_file():
                shutil.copy2(src / f, dst / f)
        completed[name] = record
    write(output / "reused.json", dict(previous=str(previous), cases=completed))
    return completed


def run_grid(output, cases, workers, display, label, completed=None):
    from studies.decoupled_offer.manhattan.analysis import summarize
    from studies.decoupled_offer.manhattan.dashboard import render

    ctx = mp.get_context("spawn")
    # Start expensive days early to avoid leaving one large scenario for the final wave.
    cases = sorted(cases, key=lambda c: c["requests"] * c["fleet"], reverse=True)
    rows = [dict(name=c["name"], status="pending", done=0, total=len(c["counts"]), processed=0,
                 requests=c["requests"], fleet=c["fleet"], started=None, updated=None) for c in cases]
    for row in rows:
        if completed and row["name"] in completed:
            row.update(status="simulated", done=row["total"], processed=row["requests"], reused=True)
    workers = min(workers, len(rows))
    started = time.time()

    def refresh(phase):
        now = time.time()
        write(output / "status.json", dict(phase=phase, started=started, updated=now, workers=workers, rows=rows))
        screen = render(rows, started, now, workers, phase, output)
        display(screen.replace("曼哈顿全天实验", label))

    for phase in ("simulation", "analysis"):
        run_phase(ctx, cases, rows, output, phase, workers, refresh)
    summary = summarize(output, cases, rows)
    refresh("finished")
    return summary["outcomes"]


def run(args, display):
    root, workers = args.output, args.workers
    display("曼哈顿实验   正在核对场景、需求、路网和求解器环境")
    from studies.decoupled_offer.manhattan.inputs import prepare
    import gurobipy

    source = STUDY / "manhattan"
    files = [Path(__file__).resolve(), STUDY / "launch_manhattan.sh", *sorted(source.glob("*.py"))]
    write(root / "manifest.json", dict(host=platform.node(), python=sys.version, command=sys.argv,
          solver=gurobipy.gurobi.version(), workers=workers, start_method="spawn",
          commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
          sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    cases = prepare(args.ml_root, root, args.smoke, args.stress, repo_timestep=args.repo_timestep)
    completed = reuse_completed(args.reuse_from, root, cases) if args.reuse_from else {}
    if args.check:
        display(f"预检完成   {len(cases)} 个场景   合计 {sum(c['requests'] for c in cases):,} 条场景请求")
        return 0
    if not (args.smoke or args.stress):
        # Exercise the actual solver and output contracts before dispatching full days.
        test = root / "smoke"
        test.mkdir()
        small = prepare(args.ml_root, test, True, repo_timestep=args.repo_timestep)
        outcome = run_grid(test, small, workers, display, "曼哈顿启动自检")
        if outcome.get("error") or outcome.get("review"):
            display("启动自检未通过，未开始全天仿真。详见 smoke/REPORT.md")
            return 1 if outcome.get("error") else 2
    label = "曼哈顿压力短测" if args.stress else "曼哈顿短测" if args.smoke else "曼哈顿全天实验"
    outcomes = run_grid(root, cases, workers, display, label, completed)
    return 1 if outcomes.get("error") else 2 if outcomes.get("review") else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--ml-root", type=Path, default=ROOT.parent / "dev_chenhao_ml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-from", type=Path, help="Copy only completed simulations from an identical grid")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate the full design without solving")
    mode.add_argument("--smoke", action="store_true", help="Run the first 15 minutes of the first comparison day")
    mode.add_argument("--stress", action="store_true", help="Use three small fleets for a separate 15-minute probe")
    parser.add_argument("--repo-timestep", type=int, help="Enable interruptible AlonsoMoraRepositioning every N seconds")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.reuse_from:
        args.reuse_from = args.reuse_from.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    terminal = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    redirect_log(args.output / "driver.log")

    def display(text):
        terminal.write(("\033[H\033[2J" if terminal.isatty() else "") + text + "\n")

    started = time.time()
    try:
        code = run(args, display)
    except (Exception, KeyboardInterrupt) as exc:
        traceback.print_exc()
        write(args.output / "failure.json", dict(error=f"{type(exc).__name__}: {exc}",
                                                  traceback=traceback.format_exc()))
        display("实验未完成，请查看本次目录的 failure.json 和 driver.log")
        code = 1
    write(args.output / "exit.json", dict(started=started, ended=time.time(), code=code,
                                          finished=datetime.now().astimezone().isoformat()))
    terminal.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())

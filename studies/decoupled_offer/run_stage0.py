"""Replay FleetPy's unmodified pooling example in a fresh directory.

Run with the FleetPy interpreter and a working Gurobi license:
    python studies/decoupled_offer/run_stage0.py --output-dir /tmp/pool-replay-1

The reference was recorded before implementing the new controller. This check
always uses the upstream example's controller and never rewrites the reference.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).with_name("stage0_reference.json")
# The recorded baseline covers one scenario. Keep its original relative paths
# so FleetPy resolves the same demand, network and vehicle type in the replay.
EXAMPLE = Path("studies/example_study")
RESULTS = EXAMPLE / "results/example_pool_sc_1"
CONSTANT = EXAMPLE / "scenarios/constant_config_pool.csv"
SCENARIO = EXAMPLE / "scenarios/example_pool.csv"
DEMAND = Path("data/demand/example_demand/matched/example_network/example_100.csv")
NETWORK = Path("data/networks/example_network/base")
INPUTS = (CONSTANT, SCENARIO, DEMAND, NETWORK / "nodes.csv", NETWORK / "edges.csv",
          NETWORK / "crs.info", Path("data/vehicles/default_vehtype.csv"))


def hashes(root, paths):
    """Key file hashes by relative path so independent replay directories compare directly."""
    return {path.as_posix(): hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}


def results(root):
    """Compare every trip and vehicle leg, excluding timings, logs and absolute paths."""
    directory = root / RESULTS
    with (directory / "1_user-stats.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (root / DEMAND).open(newline="") as stream:
        expected = sorted(row["request_id"] for row in csv.DictReader(stream))
    # Sorting preserves duplicate IDs and allows passenger records to arrive in
    # completion order. This check covers rejected requests as well as served ones.
    if sorted(row["request_id"] for row in rows) != expected:
        raise ValueError("Request IDs do not match the input demand")

    # Compute durations from completed trips. Count rejections independently
    # using the reason recorded by the original pooling controller.
    served = [row for row in rows if row["pickup_time"] and row["dropoff_time"]]
    rejected = [int(row["request_id"]) for row in rows if "rejection_reason" in row["offers"]]
    with (directory / "standard_eval.csv").open(newline="") as stream:
        evaluation = dict(csv.reader(stream))
    parameters = json.loads((directory / "00_config.json").read_text())["scenario_parameters"]
    return {
        "random_seed": parameters["random_seed"],
        "n_cpu_per_sim": parameters["n_cpu_per_sim"],
        "requests": len(rows),
        "served": len(served),
        "rejected": len(rejected),
        "rejected_ids": sorted(rejected),
        "mean_wait_s": fmean(float(r["pickup_time"]) - float(r["rq_time"]) for r in served),
        "mean_ride_s": fmean(float(r["dropoff_time"]) - float(r["pickup_time"]) for r in served),
        "vehicle_km": float(evaluation["total vkm"]),
        "output_sha256": hashes(directory, [
            Path("1_user-stats.csv"), Path("2-0_op-stats.csv"), Path("2_vehicle_types.csv"),
            Path("final_state.csv"), Path("standard_eval.csv"), Path("standard_mod-0.0_veh_eval.csv"),
        ]),
    }


def environment():
    """Record the replay settings and package versions for investigating differences."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("gurobipy", "numpy", "pandas", "scipy")},
        "pythonhashseed": 0,
        "n_parallel_sim": 1,
    }


def main():
    """Check the inputs, run the current checkout in isolation and compare it with the baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New, unused directory")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    reference = json.loads(REFERENCE.read_text())
    if hashes(ROOT, INPUTS) != reference["input_sha256"]:
        parser.error("The original pooling example inputs have changed. Check stage0_reference.json.")
    if output.exists():
        parser.error(f"Output directory already exists: {output}")

    # FleetPy derives the results path from src/misc/globals.py and clears it on
    # startup. Copy just the runtime and this fixture so the original stays intact.
    output.mkdir(parents=True)
    sources = [Path("run_scenarios.py")] + sorted(p.relative_to(ROOT) for p in (ROOT / "src").rglob("*.py"))
    for path in [*sources, *INPUTS]:
        (output / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, output / path)

    # Start a fresh interpreter so hash seeding and thread limits take effect
    # before imports. Clearing PYTHONPATH keeps the copied sources first.
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", MPLCONFIGDIR=str(output / ".mpl"))
    command = ("import sys\nfrom run_scenarios import run_scenarios\n"
               "run_scenarios(sys.argv[1], sys.argv[2], n_parallel_sim=1, n_cpu_per_sim=1, "
               "evaluate=1, log_level='warning')")
    with (output / "run.log").open("w") as log:
        run = subprocess.run([sys.executable, "-B", "-c", command, str(CONSTANT), str(SCENARIO)],
                             env=env, cwd=output, stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        raise SystemExit(f"FleetPy failed. See {output / 'run.log'}")
    # The source hash also captures local edits that the commit ID cannot show.
    # Only the result fields determine a match, including byte hashes of the CSVs.
    summary = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": hashlib.sha256(json.dumps(hashes(output, sources), sort_keys=True).encode()).hexdigest(),
        "environment": environment(),
        "input_sha256": hashes(output, INPUTS),
        "results": results(output),
        "reference_commit": reference["commit"],
    }
    summary["differences"] = [key for key, value in summary["results"].items()
                              if reference["results"].get(key) != value]
    report = output / "summary.json"
    report.write_text(json.dumps(summary, indent=2) + "\n")
    if summary["differences"]:
        raise SystemExit(f"Stage 0 mismatch: {summary['differences']}. See {report}")
    print(f"Stage 0 matches {reference['commit'][:7]}. See {report}")


if __name__ == "__main__":
    main()

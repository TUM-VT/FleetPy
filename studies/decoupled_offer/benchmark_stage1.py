"""Measure both verification settings on identical FleetPy runs, checking every decision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gc
import hashlib
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns
import tracemalloc
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.observer.fleet_state import validation as fleet_validation
from src.observer.fleet_state.FleetStateObserver import FleetStateObserver
from studies.decoupled_offer.run_stage1 import run

# Both modes observe the fleet once per batch. With verification enabled,
# preparation saves the pre-admission reference and verification checks it
# after registration, immediately before AM reads the live fleet.
PHASES = {
    "observe": FleetStateObserver,
    "prepare_consistency_check": fleet_validation,
    "verify_consistency": fleet_validation,
}


def dispatch_digest(report):
    """Include every service event, assignment, deadline and insertion, ignoring diagnostics."""
    summary = {k: v for k, v in report["summary"].items()
               if k != "verify_fleet_state_consistency" and not k.startswith("fleet_checks_")}
    dispatch = {k: v for k, v in report.items() if k != "fleet_checks"}
    dispatch["summary"] = summary
    if "fleet_checks" not in report:
        # Archived Stage 1 reference runs stored diagnostics in the batch rows.
        dispatch["batches"] = [
            {k: v for k, v in batch.items() if k not in ("fleet_digest", "am_input_digest", "fleet_check_status")}
            for batch in report["batches"]
        ]
    # Normalize native integer keys and tuple IDs to the representation in the saved reports.
    data = json.loads(json.dumps(dispatch, allow_nan=False))
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def measure(example, verify, trace_memory=False):
    """Measure non-overlapping observer phases. Trace allocations only on dedicated reruns."""
    samples = {name: [] for name in PHASES}

    def instrument(name):
        """Wrap the callable used by the controller and preserve its return value."""
        method = getattr(PHASES[name], name)

        def wrapped(*args, **kwargs):
            # Start tracing afresh for each call. The peak covers Python allocations
            # made during this phase, excluding objects already alive at entry.
            if trace_memory:
                tracemalloc.start()
                try:
                    value = method(*args, **kwargs)
                    samples[name].append(tracemalloc.get_traced_memory()[1])
                finally:
                    tracemalloc.stop()
            else:
                start = perf_counter_ns()
                value = method(*args, **kwargs)
                samples[name].append(perf_counter_ns() - start)
            return value
        return wrapped

    with ExitStack() as stack:
        for name, owner in PHASES.items():
            stack.enter_context(patch.object(owner, name, instrument(name)))
        gc.collect()
        # Wall time includes simulation setup, optimization, vehicle movement
        # and report construction. Digest comparison and file I/O follow the run.
        start = perf_counter_ns()
        report = run(example=example, verify_fleet_state_consistency=verify)
        elapsed_ms = (perf_counter_ns() - start) / 1e6

    # Enforce the expected call counts so a missing hook cannot look like a speedup.
    for name in PHASES:
        expected = report["summary"]["steps"] if name == "observe" or verify else 0
        if len(samples[name]) != expected:
            raise RuntimeError(f"Unexpected {name} call count {len(samples[name])}, expected {expected}")
    if trace_memory:
        return report, {name: max(values, default=0) for name, values in samples.items()}
    # Phase totals span all batches in a run. Their sum is part of elapsed_ms.
    times = {name + "_ms": sum(values) / 1e6 for name, values in samples.items()}
    return report, dict(times, observer_ms=sum(times.values()), elapsed_ms=elapsed_ms)


def measure_memory(example, verify, expected):
    """Each worker serves a single mode. Record its RSS before any allocation tracing."""
    import resource
    report = run(example=example, verify_fleet_state_consistency=verify)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if dispatch_digest(report) != expected:
        raise RuntimeError("Dispatch changed in RSS run")
    report, peaks = measure(example, verify, trace_memory=True)
    if dispatch_digest(report) != expected:
        raise RuntimeError("Dispatch changed in traced run")
    # macOS reports peak resident memory in bytes and Linux reports it in KiB.
    return dict(process_peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
                peak_python_bytes_per_call=peaks)


def benchmark(example, pairs, reference, output):
    """Compare paired runs of the same scenario with verification enabled and disabled.

    An optional Stage 1 report supplies the expected dispatch. Otherwise the first
    warm-up establishes it. Every subsequent run must reproduce that dispatch,
    including the separate memory measurements.
    """
    output.mkdir(parents=True, exist_ok=False)
    expected = dispatch_digest(json.loads(reference.read_text())) if reference else None
    samples = {"off": [], "on": []}
    # Warm up both paths. Reverse the order in every second measured pair.
    for i in range(pairs + 1):
        for mode in (("on", "off") if i % 2 == 0 else ("off", "on")):
            report, times = measure(example, mode == "on")
            digest = dispatch_digest(report)
            if expected is None:
                expected = digest
            if digest != expected:
                raise RuntimeError(f"Dispatch changed in pair {i}, mode {mode}: {digest} != {expected}")
            if i:
                samples[mode].append(times)
            else:
                # Keep a complete trace for each mode without including startup
                # effects from the warm-up pair in the timing statistics.
                (output / f"{mode}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    results = {}
    for mode, runs in samples.items():
        stats = {}
        for key in runs[0]:
            values = [sample[key] for sample in runs]
            stats[key] = dict(median=median(values), min=min(values), max=max(values))
        # Peak RSS accumulates over a process lifetime. Spawn a fresh worker
        # for each mode so it cannot inherit the other mode's memory peak.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            memory = pool.submit(measure_memory, example, mode == "on", expected).result()
        results[mode] = dict(timing=stats, memory=memory, samples=runs)

    def reduction(key):
        """Express time saved by disabling verification as a percentage of the enabled median."""
        return 100 * (1 - results["off"]["timing"][key]["median"] / results["on"]["timing"][key]["median"])

    comparison = dict(example=example, reference=reference.name if reference else None,
                      dispatch_sha256=expected, pairs=pairs, warmups_per_mode=1,
                      python=platform.python_version(), platform=platform.platform(), gurobipy=version("gurobipy"),
                      pythonhashseed=os.getenv("PYTHONHASHSEED"), modes=results,
                      reduction_percent={k: reduction(k) for k in ("elapsed_ms", "observer_ms")})
    (output / "benchmark.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    print(f"Identical dispatch. Median reductions with verification off: {comparison['reduction_percent']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Run the five-vehicle, 100-trip scenario")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--reference", type=Path, help="Also compare to an existing Stage 1 JSON report")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for traces and measurements")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    benchmark(args.example, args.pairs, args.reference, args.output_dir)

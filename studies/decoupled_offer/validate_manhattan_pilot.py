"""Audit one completed Manhattan pilot and compare the two observation modes."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

STUDY = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(STUDY.parents[1]))

from studies.decoupled_offer.collection.event_checks import check_event
from studies.decoupled_offer.collection.manifest import file_sha256
from studies.decoupled_offer.collection.recorder import verify_collection
from studies.decoupled_offer.collection.run_checks import RunChecks
from studies.decoupled_offer.collection.serialization import loads
from studies.decoupled_offer.manhattan import inputs


_NETWORK = None
_NATIVE = ("1_user-stats.csv", "2-0_op-stats.csv", "2_vehicle_types.csv", "final_state.csv")
_STAGES = ("quotes", "choices", "dispatch", "plans")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _network(case, manifest):
    """Check all base tables before mapping the read-only arrays into workers."""
    network = Path(case["network_dir"])
    meta = manifest["network"]
    base = network / "base"
    if (manifest["schema_version"] != 1 or meta["matrix_scaled"]
            or meta["router"] != "NetworkPartialPreprocessed" or meta["name"] != inputs.NETWORK
            or case["factor"] != inputs._network(network)["factor"] or case["factor"] != meta["travel_time_factor"]
            or manifest["scenario_parameters"] != case["params"]
            or any(file_sha256(base / name) != checksum for name, checksum in meta["files"].items())):
        raise ValueError("Different network, parameters or schema")
    return base


def _initialize(base, factor):
    global _NETWORK
    with (base / "edges.csv").open(encoding="utf-8-sig", newline="") as stream:
        edges = {(int(r["from_node"]), int(r["to_node"])): float(r["travel_time"]) for r in csv.DictReader(stream)}
    tt = np.load(base / "tt_matrix.npy", mmap_mode="r", allow_pickle=False)
    distance = np.load(base / "dis_matrix.npy", mmap_mode="r", allow_pickle=False)
    _NETWORK = tt, distance, factor, edges


def _check_line(line):
    """Return only the fields needed to reconcile successive snapshots."""
    event = loads(line)
    counts = check_event(event, *_NETWORK)
    fleet = event.pop("fleet_state")
    active = fleet["active_plan_requests"]
    event["active_ids"] = list(active)
    event["onboard_ids"] = [rid for rid, row in active.items() if row["pu_time"] is not None]
    event["locked_ids"] = [rid for rid, row in active.items() if row["locked"]]
    event["planned_vids"] = {rid: vid for vid, plan in fleet["vehicle_plans"].items() for rid in plan["pax_info"]}
    return event, counts, len(line)


def _events(path, base, factor, workers):
    """Keep up to two events per worker in flight and restore simulation order."""
    with gzip.open(path, "rb") as stream, ProcessPoolExecutor(
            max_workers=workers, initializer=_initialize, initargs=(base, factor)) as pool:
        pending = deque()
        for line in stream:
            pending.append(pool.submit(_check_line, line))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def audit(root, workers):
    """Reconcile the raw demand, check every snapshot and reconstruct actual service."""
    start = perf_counter()
    summary = verify_collection(root)
    case = _read(root / "case.json")
    base = _network(case, _read(root / "manifest.json"))
    if not 1 <= workers <= 30 or any(summary["pending"].values()):
        raise ValueError("Invalid worker count or unresolved assignments")
    checks = RunChecks(root, case)
    totals, examples = Counter(), {}
    last = case["params"]["end_time"] - case["params"]["time_step"]
    for event, counts, size in _events(root / "inputs/events.jsonl.gz", base, case["factor"], workers):
        checks.update(event)
        if counts["plans"] != case["fleet"]:
            raise ValueError(f"Missing fleet at {event['sim_time']}")
        totals.update(counts)
        totals["uncompressed_bytes"] += size
        if event["sim_time"] in (0, 1800, 3570, 3600, last):
            examples[str(event["sim_time"])] = counts
    service = checks.finish()
    if (totals["old_context"] != service.get("reoptimization_rows", 0)
            or totals["targets"] != service.get("targets", 0)
            or totals["plans"] != case["fleet"] * service["batches"]):
        raise ValueError("Input and service totals disagree")
    return dict(service=service, events=dict(totals), examples=examples, workers=workers,
                validation_s=perf_counter() - start, recording_s=summary["seconds"])


def _trace(root, case):
    metrics = _read(root / "metrics.json")
    with (root / "steps.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    params = case["params"]
    times = range(params["start_time"], params["end_time"], params["time_step"])
    if ([r["sim_time"] for r in rows] != list(times) or [r["enquiries"] for r in rows] != case["counts"]
            or _read(root / "standard/00_config.json")["scenario_parameters"] != params):
        raise ValueError(f"Incomplete or inconsistent trace at {root}")
    elapsed = [r["step_s"] for r in rows]
    metrics.update(step_mean_s=float(np.mean(elapsed)), step_p95_s=float(np.percentile(elapsed, 95)),
                   step_max_s=max(elapsed), batches=len(rows), bookings=sum(r["booked"] for r in rows))
    files = {str(p.relative_to(root)): p.stat().st_size for p in root.rglob("*")
             if p.is_file() and p.name not in ("case.json", "steps.jsonl", "metrics.json")}
    metrics["storage_bytes"] = sum(files.values())
    metrics["native_bytes"] = sum(v for k, v in files.items() if k.startswith("standard/"))
    metrics["collection_bytes"] = metrics["storage_bytes"] - metrics["native_bytes"]
    metrics["files"] = files
    return rows, metrics


def _users(root):
    with (root / "standard/1_user-stats.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for r in csv.DictReader(stream):
            rid = int(r["request_id"])
            if rid in rows:
                raise ValueError(f"Duplicate passenger {rid}")
            rows[rid] = tuple(r[k] for k in ("offers", "chosen_operator_id", "vehicle_id", "pickup_time", "dropoff_time"))
    return rows


def compare(left, right):
    """Quantify divergence even when two repetitions use the same observation mode."""
    a, b = _read(left / "case.json"), _read(right / "case.json")
    first, baseline = _trace(left, a)
    second, measured = _trace(right, b)
    modes = [case["params"].pop("observe_requests") for case in (a, b)]
    if a != b:
        raise ValueError("Pilot settings differ beyond observation mode")
    differences = {}
    for key in _STAGES:
        times = [x["sim_time"] for x, y in zip(first, second, strict=True) if x[key] != y[key]]
        differences[key] = dict(batches=len(times), first_s=times[0] if times else None)
    native = {}
    for name in _NATIVE:
        files = [root / "standard" / name for root in (left, right)]
        digests = [file_sha256(p) if p.is_file() else None for p in files]
        if None in digests and (name != "2-0_op-stats.csv" or baseline["bookings"] or measured["bookings"]):
            raise ValueError(f"Missing native result {name}")
        native[name] = digests[0] == digests[1]
    u, v = _users(left), _users(right)
    if u.keys() != v.keys() or len(u) != a["requests"]:
        raise ValueError("Different passenger populations")
    decisions = dict(offer=sum(u[r][0] != v[r][0] for r in u), choice=sum(u[r][1] != v[r][1] for r in u),
                     actual_service=sum(u[r][2:] != v[r][2:] for r in u))
    identical = all(native.values()) and not any(x["batches"] for x in differences.values())
    deltas = {key: measured[key] - baseline[key] for key in
              ("wall_s", "cpu_s", "net_s", "peak_rss_kib", "storage_bytes", "bookings")}
    return dict(left=baseline, right=measured, observe_requests=modes, identical=identical,
                differences=differences, native_equal=native, changed_requests=decisions, deltas=deltas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True, help="Reference worker directory")
    parser.add_argument("--right", type=Path, required=True, help="Collected worker directory")
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--compare-only", action="store_true", help="Compare repetitions without auditing again")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = dict(comparison=compare(args.left, args.right))
    if not args.compare_only:
        result["audit"] = audit(args.right, args.workers)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(output=str(args.output), identical=result["comparison"]["identical"])))
    if not result["comparison"]["identical"]:
        sys.exit(2)


if __name__ == "__main__":
    main()

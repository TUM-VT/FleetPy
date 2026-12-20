"""One isolated Manhattan search run, with reproducible offer-error metrics."""

from hashlib import sha256
import json
import math
from pathlib import Path
import resource
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from studies.decoupled_offer.collection.manifest import file_sha256
from studies.decoupled_offer.collection.recorder import verify_collection
from studies.decoupled_offer.collection.run_checks import _rows
from studies.decoupled_offer.collection.serialization import RUN_KEYS, iter_records
from studies.decoupled_offer.manhattan import inputs


def _case(job, raw):
    if sha256(raw).hexdigest() != job["case_sha256"]:
        raise ValueError("Prepared Manhattan case SHA-256 mismatch")
    case = json.loads(raw)
    params = case["params"]
    expected = dict(scenario_name=case["name"], demand_date=case["date"], sample_pct=case["sample"],
                    expected_requests=case["requests"], end_time=params["end_time"])
    for key in ("fleet", "wait", "detour", "fleet_at_10pct", "policy_id", "design_id", "rq_file", "rq_file_sha256"):
        expected[key] = case[key]
    if any(job[key] != value for key, value in expected.items()):
        raise ValueError("Search job differs from prepared case")
    end = job["end_time"]
    if (params["scenario_name"] != case["name"] or params["rq_file"] != case["rq_file"]
            or params["op_fleet_composition"] != {"default_vehtype": case["fleet"]}
            or params["op_max_wait_time"] != case["wait"] or params["op_max_detour_time_factor"] != case["detour"]
            or params["start_time"] != 0 or params["time_step"] != 30 or not 0 < end <= 86400 or end % 30
            or len(case["counts"]) != end // 30 or sum(case["counts"]) != job["expected_requests"]):
        raise ValueError("Inconsistent search parameters or demand counts")
    return case


def _check_sources(case):
    """Fail before simulation if any frozen source was replaced after preparation."""
    files = {Path(case["demand_dir"]) / case["rq_file"]: case["rq_file_sha256"],
             inputs.ROOT / "data/vehicles/default_vehtype.csv": case["vehicle_sha256"]}
    files.update({Path(case["network_dir"]) / "base" / k: v for k, v in case["network_files"].items()})
    for path, digest in files.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Changed Manhattan input: {path}")


def _errors(errors, enquiries):
    """Use all enquiries for yield, and only completed trips for error distributions."""
    result = {}
    for axis, (role, threshold) in enumerate((("wait", 60), ("ride", 120))):
        delta = errors[:, axis]  # actual minus initial offer, seconds
        absolute = np.abs(delta)
        hits = int(np.count_nonzero(absolute >= threshold))
        key = f"{role}_ge{threshold}"
        result[key + "_count"] = hits
        result[key + "_per_1000"] = 1000 * hits / enquiries if enquiries else None
        result[role + "_bias_s"] = float(delta.mean()) if len(delta) else None
        result[role + "_mae_s"] = float(absolute.mean()) if len(delta) else None
        result[role + "_abs_p95_s"] = float(np.percentile(absolute, 95)) if len(delta) else None
    return result


def _outcomes(root, case, summary):
    """Join the compact enquiry audit and both CSVs in batch order without holding fleet graphs."""
    offers = _rows(root / "outcomes/offers.csv")
    labels = _rows(root / "outcomes/labels.csv")
    batches = iter_records(root / "audit/enquiries.jsonl.gz")
    run = {k: summary[k] for k in RUN_KEYS}
    errors = np.empty((case["requests"], 2))
    completed = tail_pu = tail_do = rejected_batches = 0
    end = case["params"]["end_time"]
    for t, n, batch in zip(range(0, end, 30), case["counts"], batches, strict=True):
        key = dict(run, sim_time=t, snapshot_id=f"batch:0:{t}")
        if any(batch[k] != v for k, v in key.items()) or len(batch["new_request_ids"]) != n:
            raise ValueError(f"Wrong enquiry batch at {t}")
        before = completed
        prefix = {k: str(v) for k, v in key.items()}
        for rid in batch["new_request_ids"]:
            offer, label = next(offers, None), next(labels, None)
            if any(row is None or row["rid_struct"] != str(rid) or any(row[k] != v for k, v in prefix.items())
                   for row in (offer, label)):
                raise ValueError(f"Missing or mismatched offer or label for {rid}")
            # BasicRequest books every valid offer. Rejected enquiries have no service labels.
            booked = offer["valid_offer"] == "1"
            flag = str(int(booked))
            if (offer["valid_offer"] != flag or offer["admitted"] != flag or offer["choice"] != ("0" if booked else "")
                    or label["status"] != ("completed" if booked else "no_service")
                    or label["source_snapshot_id"] != (key["snapshot_id"] if booked else "")
                    or any(label[k] != flag for k in ("admitted", "completed", "wait_valid", "ride_valid"))):
                raise ValueError(f"Invalid booking or incomplete label pair for {rid}")
            if not booked:
                if (any(offer[k] or label[k] for k in ("wait_s", "ride_s"))
                        or any(label[k] for k in ("pickup_time", "dropoff_time", "vehicle_id"))
                        or label["tail_pickup"] != "0" or label["tail_dropoff"] != "0"):
                    raise ValueError(f"Unexpected service for {rid}")
                continue
            pu, do = float(label["pickup_time"]), float(label["dropoff_time"])
            if (not t <= pu <= do < math.inf or not 0 <= int(label["vehicle_id"]) < case["fleet"]
                    or label["tail_pickup"] != str(int(pu >= end)) or label["tail_dropoff"] != str(int(do >= end))):
                raise ValueError(f"Invalid service times or vehicle for {rid}")
            for axis, (field, duration) in enumerate((("wait_s", pu - t), ("ride_s", do - pu))):
                actual, quoted = float(label[field]), float(offer[field])
                if not 0 <= quoted < math.inf or not 0 <= actual < math.inf or abs(actual - duration) > 1e-6:
                    raise ValueError(f"Invalid {field} for {rid}")
                errors[completed, axis] = actual - quoted
            tail_pu += pu >= end
            tail_do += do >= end
            completed += 1
        rejected_batches += n > 0 and completed == before
    total = case["requests"]
    expected = dict(batches=len(case["counts"]), enquiries=total, targets=completed, admitted=completed,
                    completed=completed, empty_batches=case["counts"].count(0), all_rejected_batches=rejected_batches,
                    tail_pickups=tail_pu, tail_dropoffs=tail_do)
    counts = summary["counts"]
    if (any(counts[k] != v for k, v in expected.items()) or not 0 <= counts["insertions"] <= completed
            or counts["reoptimization_rows"] < 0 or next(offers, None) is not None or next(labels, None) is not None):
        raise ValueError("Outcome counts differ from summary")
    return dict(**counts, no_service=total - completed, service_rate=completed / total if total else None,
                **_errors(errors[:completed], total))


def _metrics(job, root):
    summary = verify_collection(root)
    case = _case(job, (root / "case.json").read_bytes())
    manifest = json.loads((root / "manifest.json").read_text())
    config = json.loads((root / "standard/00_config.json").read_text())
    if (summary["collection_id"] != job["collection_id"] or summary["scenario_name"] != case["name"]
            or summary["op_id"] != 0 or not summary["pending"] or any(summary["pending"].values())
            or manifest["scenario_parameters"] != case["params"] or config["scenario_parameters"] != case["params"]
            or manifest["fleet"]["size"] != case["fleet"] or manifest["travel_time_factor"] != case["factor"]
            or manifest["network"]["files"] != case["network_files"]
            or manifest["fleet"]["vehicle_types"]["default_vehtype"]["sha256"] != case["vehicle_sha256"]
            or manifest["demand"]["sha256"] != case["rq_file_sha256"]
            or manifest["demand"]["requests"] != case["requests"]):
        raise ValueError("Collection differs from prepared case or has outstanding service")
    required = []
    if case["requests"]:
        required.append("standard/1_user-stats.csv")
    if summary["counts"]["completed"]:
        required.append("standard/2-0_op-stats.csv")
    if any(name not in summary["files"] for name in required) or any(
            not data["bytes"] or (root / name).is_symlink() for name, data in summary["files"].items()):
        raise ValueError("Missing or invalid collection artifact")
    result = _outcomes(root, case, summary)
    result.update({k: v for k, v in job.items() if k != "case"})
    result.update(run_id=summary["run_id"], summary_sha256=file_sha256(root / "summary.json"),
                  recording_s=summary["seconds"]["total"], events_bytes=summary["files"]["inputs/events.jsonl.gz"]["bytes"],
                  storage_bytes=sum(path.stat().st_size for path in root.rglob("*") if path.is_file()))
    return result


def verify_result(job, output):
    """Recheck a copied result offline, without requiring the original case or input directories."""
    output = Path(output)
    result = json.loads((output / "metrics.json").read_text())
    expected = _metrics(job, output / "run")
    for key in ("wall_s", "cpu_s", "peak_rss_kib"):
        if not 0 < result[key] < math.inf:
            raise ValueError(f"Invalid worker resource measurement: {key}")
        expected[key] = result[key]
    if result != expected:
        raise ValueError("Saved metrics differ from verified collection")
    return result


def run(job, output, report):
    """Execute the production collector with the batch worker's progress callback."""
    from studies.decoupled_offer import run_collection as collection
    from worker import observe_steps

    wall, cpu = perf_counter(), process_time()
    root = output / "run"
    source = Path(job["case"])
    if not source.is_absolute():
        raise ValueError("Expected an absolute case path")
    raw = source.read_bytes()
    case = _case(job, raw)
    _check_sources(case)
    record = collection.record_simulation

    def measured(sim, *args, **kwargs):
        if sim.case != case:
            raise ValueError("Loaded case differs from prepared inputs")
        observe_steps(sim, report)
        return record(sim, *args, **kwargs)

    with patch.object(collection, "record_simulation", measured):
        collection.main(["--output", str(root), "--collection-id", job["collection_id"],
                         "--manhattan-case", str(source)])
    with (root / "case.json").open("xb") as stream:
        stream.write(raw)
    result = _metrics(job, root)
    result.update(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")

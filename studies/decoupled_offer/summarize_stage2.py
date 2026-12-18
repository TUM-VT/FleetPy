"""Recheck retained pair reports and summarize timing without pooling different scenarios."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from studies.decoupled_offer.benchmark_stage2 import compare_plans
from studies.decoupled_offer.run_stage2_pairs import _runs


def summarize(folder, status):
    """Match every run to the verified Stage 2 dispatch, including all timed Stage 2 replicates."""
    count = status["runs"]
    if status["status"] != "passed" or count < 6 or count % 2:
        raise ValueError(f"Need a complete case with at least one timing pair: {folder}")
    pairs = (count - 4) // 2
    reference = json.loads((folder / "verify_stage2.json").read_text())
    inputs = reference["dispatch"]["inputs"]
    n_vehicles = len(inputs["initial"])
    baseline = reference["summary"]
    metrics = {}
    timings = {1: [], 2: []}
    max_error = 0.
    for phase, pair, order, name in _runs(pairs):
        stage = int(name[-1])
        path = folder / (f"pair_{pair:03d}_{name}.json" if pair else f"{phase}_{name}.json")
        report = json.loads(path.read_text())
        s = report["summary"]
        if (s["case"] != folder.name or s["stage"] != stage or s["verify"] != (phase == "verify")
                or s["profile"] != (phase == "profile") or report["dispatch"] != reference["dispatch"]):
            raise RuntimeError(f"Unexpected run or changed dispatch: {path}")
        fields, peak = compare_plans(report["checks"]["plans"], reference["checks"]["plans"])
        max_error = max(max_error, peak)
        if phase == "verify":
            digests = report["checks"]["fleet_digests"]
            if len(digests) != s["batches"] or not all(digests):
                raise RuntimeError(f"Missing verified snapshot: {path}")
            if stage == 1:
                mismatches = sum(a != b for a, b in zip(digests, reference["checks"]["fleet_digests"], strict=True))
                plan_differences = fields
        elif phase == "profile":
            expected = s["arrivals"] if stage == 2 else 0
            if (s["preview_calls"] != expected or s["snapshot_calls"] != s["batches"]
                    or s["am_solve_calls"] != s["batches"] or s["insertion_calls"] != s["inserted"]):
                raise RuntimeError(f"Unexpected phase counts: {path}")
            metrics[stage] = s
        else:
            timings[stage].append(s)

    result = dict(group=folder.parent.name, case=folder.name, cpu=status["cpu"], vehicles=n_vehicles,
                  runs=count, pairs=pairs, fleet_digest_differences=mismatches,
                  plan_differences=plan_differences, max_plan_error_s=max_error)
    for field in ("batches", "arrivals", "served", "excluded", "am_new", "inserted", "legs", "distance_m"):
        result[field] = baseline[field]
    for field in ("simulation_s", "total_s", "peak_mib"):
        first, second = ([row[field] for row in timings[stage]] for stage in (1, 2))
        result["s1_" + field] = median(first)
        result["s2_" + field] = median(second)
        result["delta_" + field] = median(b - a for a, b in zip(first, second, strict=True))
        if field != "peak_mib":
            ratios = [100 * (b / a - 1) for a, b in zip(first, second, strict=True)]
            result[field + "_pct"] = median(ratios)
            result[field + "_pct_min"] = min(ratios)
            result[field + "_pct_max"] = max(ratios)
    result["delta_ms_per_arrival"] = 1000 * result["delta_simulation_s"] / baseline["arrivals"]
    for stage, profile in metrics.items():
        for field in ("snapshot_s", "am_s", "am_solve_s", "insertion_s", "insertion_search_s",
                      "insertion_work_copy_calls", "insertion_candidate_copy_calls"):
            result[f"s{stage}_" + field] = profile[field]
    for field in ("offer_s", "preview_s", "preview_search_s", "preview_work_copy_calls",
                  "preview_candidate_copy_calls", "preview_private_copy_calls", "preview_work_copy_s",
                  "preview_candidate_copy_s", "preview_private_copy_s"):
        result[field] = metrics[2][field]
    result["offer_ms_per_arrival"] = 1000 * result["offer_s"] / baseline["arrivals"]
    result["offer_pct"] = 100 * result["offer_s"] / metrics[2]["simulation_s"]
    result["copy_pct_of_offer"] = 100 * sum(result[f"preview_{kind}_copy_s"]
                                             for kind in ("work", "candidate", "private")) / result["offer_s"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", type=Path, help="Output roots from run_stage2_pairs.py")
    parser.add_argument("--output", type=Path, required=True, help="New CSV for all checked cases")
    args = parser.parse_args()
    rows = []
    for group in args.groups:
        for case, status in json.loads((group / "summary.json").read_text()).items():
            rows.append(summarize(group / case, status))
    if not rows:
        parser.error("No completed cases")
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Checked {len(rows)} cases and {sum(r['runs'] for r in rows)} runs. Wrote {args.output}")


if __name__ == "__main__":
    main()

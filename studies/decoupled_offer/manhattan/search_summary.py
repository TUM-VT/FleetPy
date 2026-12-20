"""Screen completed full-day Manhattan designs. This does not evaluate ML accuracy."""

import argparse
from ast import literal_eval
from collections import defaultdict
from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import mean

from studies.decoupled_offer.manhattan import search


KEYS = ("sample_pct", "policy_id", "design_id", "fleet_at_10pct", "fleet", "wait", "detour")
YIELDS = ("wait_ge60", "ride_ge120")


def _read_result(directory, job, design):
    """Check result identity and the completion marker without decompressing event graphs."""
    name = design["name"]
    expected = dict(scenario_name=name, demand_date=design["date"], sample_pct=design["sample"],
                    expected_requests=design["daily_requests"], end_time=search.DAY,
                    collection_id=f"manhattan_multiscale_{search.DAY}")
    expected.update({k: design[k] for k in (*KEYS[1:], "rq_file", "rq_file_sha256")})
    if any(job[k] != value for k, value in expected.items()):
        raise ValueError(f"Not the registered full-day job: {name}")
    result = json.loads((directory / "metrics.json").read_text())
    root = directory / "run"
    raw = (root / "summary.json").read_bytes()
    marker = json.loads(raw)
    if (any(result[k] != v for k, v in job.items() if k != "case")
            or sha256((root / "case.json").read_bytes()).hexdigest() != job["case_sha256"]
            or sha256(raw).hexdigest() != result["summary_sha256"] or marker["success"] is not True
            or (root / "failure.json").exists() or not marker["pending"] or any(marker["pending"].values())
            or any(marker[k] != result[k] for k in ("run_id", "collection_id", "scenario_name"))
            or any(result[k] != v for k, v in marker["counts"].items())):
        raise ValueError(f"Inconsistent result or incomplete collection: {name}")
    n, served = result["enquiries"], result["completed"]
    if (result["batches"] != search.DAY // 30 or n != design["daily_requests"]
            or not 0 <= served == result["targets"] == result["admitted"] <= n
            or result["no_service"] != n - served or result["service_rate"] != served / n
            or result["reoptimization_rows"] < 0):
        raise ValueError(f"Invalid coverage or batch counts: {name}")
    for key in YIELDS:
        hits = result[key + "_count"]
        if not 0 <= hits <= served or result[key + "_per_1000"] != 1000 * hits / n:
            raise ValueError(f"Invalid {key} yield: {name}")
    result["estimated_pairs_per_batch"] = result["fleet"] * (served + result["reoptimization_rows"]) / result["batches"]
    return result


def _load(run):
    grid = search._grid(search.GRID)
    uri = (run / "queue.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute("SELECT name, state, spec FROM jobs").fetchall()
    if (len(rows) != len(grid) or {r[0] for r in rows} != {d["name"] for d in grid}
            or any(state != "done" for _, state, _ in rows)):
        raise ValueError("The complete set of 729 finished Manhattan scenarios is required")
    specs = {name: literal_eval(spec) for name, _, spec in rows}
    return [_read_result(run / "results" / d["name"], specs[d["name"]], d) for d in grid]


def _rank(rows):
    """Compare within a date and tier, then weight all three dates equally."""
    references = {(r["sample_pct"], r["demand_date"]): r for r in rows
                  if (r["fleet_at_10pct"], r["wait"], r["detour"]) == (150, 720, 60)}
    designs = defaultdict(list)
    for row in rows:
        ref = references[row["sample_pct"], row["demand_date"]]
        row["reference_scenario"] = ref["scenario_name"]
        for key in ("service_rate", "wait_ge60_per_1000", "ride_ge120_per_1000"):
            row[key + "_ratio"] = row[key] / ref[key] if ref[key] else None
        ratios = [row[k + "_per_1000_ratio"] for k in YIELDS]
        row["balanced_ratio"] = min(ratios) if None not in ratios else None
        designs[row["design_id"]].append(row)

    tiers = defaultdict(list)
    for days in designs.values():
        item = {key: days[0][key] for key in KEYS}
        coverage = [d["service_rate_ratio"] for d in days]
        balanced = [d["balanced_ratio"] for d in days]
        for key in ("service_rate", "wait_ge60_per_1000", "ride_ge120_per_1000", "estimated_pairs_per_batch"):
            item[key + "_mean"] = mean(d[key] for d in days)
        item.update(coverage_ratio_min=min(coverage) if None not in coverage else None,
                    coverage_pass=all(v is not None and v >= 0.95 for v in coverage),
                    balanced_mean=mean(balanced) if None not in balanced else None,
                    balanced_worst=min(balanced) if None not in balanced else None,
                    rank_all=None, rank_eligible=None, candidate=None)
        tiers[item["sample_pct"]].append(item)

    for tier in tiers.values():
        # A zero reference yield disables ratio-based ranking for this entire tier.
        if any(row["balanced_mean"] is None for row in tier):
            continue
        tier.sort(key=lambda r: (-r["balanced_mean"], -r["balanced_worst"],
                                 r["estimated_pairs_per_batch_mean"], r["design_id"]))
        eligible = []
        for rank, row in enumerate(tier, 1):
            row["rank_all"] = rank
            if row["coverage_pass"]:
                eligible.append(row)
                row["rank_eligible"] = len(eligible)
        if eligible:
            eligible[0]["candidate"] = "balanced"
        if len(eligible) > 1:
            near = [r for r in eligible[1:] if r["balanced_mean"] >= 0.90 * eligible[0]["balanced_mean"]]
            if near:
                min(near, key=lambda r: r["estimated_pairs_per_batch_mean"])["candidate"] = "lower_graph_cost"
            else:
                eligible[1]["candidate"] = "runner_up"
    return [row for sample in sorted(tiers) for row in tiers[sample]]


def summarize(run, output):
    daily = _load(Path(run))
    ranking = _rank(daily)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("daily", daily), ("ranking", ranking)):
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summarize(args.run, args.output)


if __name__ == "__main__":
    main()

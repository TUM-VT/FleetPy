"""Audit 36 ON runs and compare adjacent service policies at fixed demand and fleet size."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from studies.decoupled_offer.manhattan import repo_passengers, repo_phase2 as phase, repo_summary

# Each contrast keeps the service day and fleet fixed.
RULES = phase.RULES
DATES = phase.search.DATES
CHANGES = ("service_pct", "utilization_pct", "occupied_route_pct", "completed",
           "wait_mean_s", "ride_mean_s", "wait_mae_s", "ride_mae_s",
           "wait_p95_s", "ride_p95_s", "total_km", "km_per_trip", "empty_pct",
           "repo_km", "wall_s", "insertions")
MEASURES = ("wait_s", "ride_s", "wait_mae_s", "ride_mae_s")
IDENTITY = ("time", "origin", "destination", "pax")


def policy(row):
    return f"{row['wait'] // 60}/{row['detour']}"


def passenger_frame(directory, row):
    """Match native requests and their first offers, retaining rejected rows."""
    records = ((rid, *identity, *(trip if trip is not None else (np.nan,) * 4))
               for rid, identity, trip in repo_passengers._passengers(directory))
    frame = pd.DataFrame.from_records(records, columns=["rid", *IDENTITY, "wait_s", "ride_s",
                                                      "wait_error", "ride_error"]).set_index("rid").sort_index()
    frame["served"] = frame["wait_s"].notna()
    for role in ("wait", "ride"):
        frame[role + "_mae_s"] = frame[role + "_error"].abs()
        if not (np.isclose(frame[role + "_mae_s"].mean(), row[role + "_mae_s"])
                and np.isclose(frame[role + "_s"].mean(), row[role + "_mean_s"])):
            raise ValueError(f"Native times disagree with labels in {directory}")
    if len(frame) != row["enquiries"] or frame.served.sum() != row["completed"]:
        raise ValueError(f"Native count mismatch for {directory}")
    return frame


def compare(key, left, right, frames, common):
    x, y = frames[left["design_id"]], frames[right["design_id"]]
    both = x.served & y.served
    result = dict(demand_date=key, base=left["design_id"], alternative=right["design_id"],
                  base_fleet=left["fleet"], fleet=right["fleet"], before=policy(left), after=policy(right),
                  matched=int(both.sum()), gained=int((~x.served & y.served).sum()),
                  lost=int((x.served & ~y.served).sum()), common_four=int(common.sum()))
    for k in CHANGES:
        result["delta_" + k] = right[k] - left[k]
    if result["delta_completed"] != result["gained"] - result["lost"]:
        raise ValueError("Non-reconciling comparison")
    for k in MEASURES:
        delta = y[k] - x[k]
        result["matched_" + k] = delta[both].mean()
        result["common_four_" + k] = delta[common].mean()
    return result


def compare_block(block):
    """A date and vehicle count define one block with four different policies."""
    rows, frames, hourly = [], {}, []
    initial = None
    ids = None
    for job, root in block:
        row = repo_summary.daily(job, root)
        row["phase"] = 2 if (row["wait"], row["detour"]) in phase.NEW else 1
        row["policy"] = policy(row)
        f = passenger_frame(root / job["scenario_name"] / "run", row)
        if not rows:
            initial, ids = row["initial_sha256"], f[list(IDENTITY)]
        if row["initial_sha256"] != initial or not ids.equals(f[list(IDENTITY)]):
            raise ValueError(f"Request or initial fleet mismatch in {job['scenario_name']}")
        frames[row["design_id"]] = f
        q = f.groupby(f.time // 3600).agg(requests=("served", "size"), completed=("served", "sum"),
                                          wait_s=("wait_s", "mean"), ride_s=("ride_s", "mean"),
                                          wait_mae_s=("wait_mae_s", "mean"), ride_mae_s=("ride_mae_s", "mean"))
        if set(q.index) != set(range(24)):
            raise ValueError("Unexpected hours of operation")
        q["service_pct"] = 100 * q.completed / q.requests
        q["design_id"], q["demand_date"] = row["design_id"], row["demand_date"]
        hourly.append(q.rename_axis("hour").reset_index())
        rows.append(row)
    if [(r["wait"], r["detour"]) for r in rows] != list(RULES):
        raise ValueError("Bad policy order or incomplete block")
    common = np.logical_and.reduce([f.served.values for f in frames.values()])
    pairs = [compare(x["demand_date"], x, y, frames, common) for x, y in combinations(rows, 2)]
    return rows, pairs, hourly


def analyze(first, second, output):
    if output.exists():
        raise FileExistsError(output)
    old = phase.references(first)
    new = phase.read_jobs(second / "prepared/jobs.jsonl")
    phase.check_cases(new, old)
    mapping = {(j["fleet"], j["demand_date"], j["wait"], j["detour"]): (j, folder)
               for items, folder in [(old, first / "mh168/results"), (new, second / "mh18/results")] for j in items}
    blocks = [[mapping[fleet, date, w, x] for w, x in RULES] for fleet in phase.FLEETS for date in DATES]
    with ProcessPoolExecutor(max_workers=3) as pool:
        verified = list(pool.map(compare_block, blocks))
    rows = [r for part, _, _ in verified for r in part]
    daily = pd.DataFrame(rows)
    pairs = pd.DataFrame([p for _, part, _ in verified for p in part])
    hourly = pd.concat([h for _, _, part in verified for h in part], ignore_index=True)
    if (len(rows) != 36 or daily.run_id.nunique() != 36 or not (daily.batches == 2880).all()
            or daily.enquiries.sum() != 1576248 or len(pairs) != 54 or len(hourly) != 864):
        raise ValueError("Incomplete two-phase panel")
    reference = pd.read_csv(first / "summary/daily.csv").set_index("scenario_name")
    for r in rows:
        if r["phase"] == 1 and reference.loc[r["scenario_name"], "summary_sha256"] != r["summary_sha256"]:
            raise ValueError("Changed first-phase reference")
    configs = pd.DataFrame(repo_summary.designs(rows))
    by_hour = hourly.groupby("design_id").agg(min_hour_pct=("service_pct", "min"),
                                              hours_below90=("service_pct", lambda s: int((s < 90).sum())))
    counts = daily.groupby("design_id").agg(steps_over_30s=("slow_steps", "sum"), insertions=("insertions", "sum"),
                                            max_step_s=("step_max_s", "max"), requests=("enquiries", "sum"))
    configs = configs.join(by_hour, on="design_id").join(counts, on="design_id")
    configs["pooled_service_pct"] = 100 * configs.total_completed / configs.requests
    configs["policy"] = configs.apply(policy, axis=1)
    contrasts = pairs.groupby(["base", "alternative"], sort=False)
    mean_cols = [c for c in pairs if c.startswith(("delta_", "matched_", "common_four_"))]
    average = contrasts[mean_cols].mean().join(contrasts[["matched", "gained", "lost", "common_four"]].sum())
    if not (contrasts.size() == 3).all() or len(configs) != 12:
        raise ValueError("Missing daily contrasts")
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "summary"
        target.mkdir()
        for name, table in (("daily", daily), ("designs", configs), ("hourly", hourly),
                            ("pairs", pairs), ("contrasts", average.reset_index())):
            table.to_csv(target / f"{name}.csv", index=False)
        target.rename(output)
    print("Verified 18 new and 18 existing runs across nine blocks, 12 designs and 54 daily contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    analyze(args.first, args.second, args.second / "summary")

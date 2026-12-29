"""Audit all three Manhattan collections and compare 10/60 with 10/80 on the same days."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from studies.decoupled_offer.manhattan import repo_phase2, repo_phase2_analysis as prior
from studies.decoupled_offer.manhattan import repo_phase3 as phase, repo_summary, search


def inputs(first, second, third):
    """Keep the original queue, including its profiling flags, for each run."""
    sources = {}
    groups = []
    for i, (path, queue, size) in enumerate(((first, "mh168", 168), (second, "mh18", 18), (third, "mh12", 12)), 1):
        jobs = repo_phase2.read_jobs(path / "prepared/jobs.jsonl")
        if len(jobs) != size:
            raise ValueError(f"Incomplete queue: {path}")
        groups.append(jobs)
        for job in jobs:
            name = job["scenario_name"]
            if name in sources:
                raise ValueError(f"Duplicated scenario: {name}")
            sources[name] = (job, path / queue / "results", i)
    repo_phase2.check_cases(groups[1], repo_phase2.references(first))
    phase.check_cases(groups[2], phase.subset(first, {d["name"] for d in phase.selected(80)}))
    rules = {x: [sources[d["name"]] for d in phase.selected(x, phase.ALL_FLEETS)] for x in (80, 60)}
    phase.check_cases(*([s[0] for s in rules[x]] for x in (60, 80)), fleets=phase.ALL_FLEETS)
    return sources, list(zip(rules[80], rules[60], strict=True))


def audit(source):
    job, root, number = source
    row = repo_summary.daily(job, root)
    summary = json.loads((root / job["scenario_name"] / "run/summary.json").read_text())
    row.update(phase=number, policy=prior.policy(row), files=len(summary["files"]),
               artifact_bytes=sum(f["bytes"] for f in summary["files"].values()))
    return row


def paired(left, right, x, y):
    """Compare native passenger records, including enquiries served by only one policy."""
    if (left["detour"], right["detour"]) != (80, 60) or any(
            left[k] != right[k] for k in ("sample_pct", "fleet", "demand_date", "initial_sha256", "rq_file_sha256")):
        raise ValueError("Mismatched policy pair")
    if not x[list(prior.IDENTITY)].equals(y[list(prior.IDENTITY)]):
        raise ValueError("Request identities differ")
    both = x.served & y.served
    p = dict(sample_pct=left["sample_pct"], fleet=left["fleet"], demand_date=left["demand_date"],
             base=left["design_id"], alternative=right["design_id"], enquiries=len(x), matched=int(both.sum()),
             gained=int((~x.served & y.served).sum()), lost=int((x.served & ~y.served).sum()))
    for k in prior.CHANGES:
        p["delta_" + k] = right[k] - left[k]
    if (p["matched"] + p["lost"] != left["completed"] or p["matched"] + p["gained"] != right["completed"]
            or p["matched"] == 0):
        raise ValueError("Inconsistent common completion count")
    for k in prior.MEASURES:
        p["matched_" + k] = (y.loc[both, k] - x.loc[both, k]).mean()
    return p


def compare(block):
    rows, frames, hourly = [], [], []
    for source, row in block:
        job, root, _ = source
        f = prior.passenger_frame(root / job["scenario_name"] / "run", row)
        hourly_row = f.groupby(f.time // 3600).agg(requests=("served", "size"), completed=("served", "sum"),
                                                  wait_s=("wait_s", "mean"), ride_s=("ride_s", "mean"),
                                                  wait_mae_s=("wait_mae_s", "mean"), ride_mae_s=("ride_mae_s", "mean"))
        if set(hourly_row.index) != set(range(24)):
            raise ValueError("Missing or unexpected request hour")
        hourly_row["service_pct"] = 100 * hourly_row.completed / hourly_row.requests
        for key in ("design_id", "demand_date", "sample_pct", "fleet", "policy"):
            hourly_row[key] = row[key]
        rows.append(row)
        frames.append(f)
        hourly.append(hourly_row.rename_axis("hour").reset_index())
    return paired(*rows, *frames), hourly


def summarize(rows, comparisons):
    daily = pd.DataFrame(rows)
    pairs = pd.DataFrame([p for p, _ in comparisons])
    hourly = pd.concat([h for _, group in comparisons for h in group], ignore_index=True)
    daily["in_panel"] = daily.design_id.isin(hourly.design_id) & (daily.arm == "ON")
    panel = daily[daily.in_panel]
    if (len(rows) != 198 or daily.run_id.nunique() != 198 or not (daily.batches == 2880).all()
            or (daily.arm == "ON").sum() != 192 or len(panel) != 42 or panel.enquiries.sum() != 2364368
            or len(pairs) != 21 or len(hourly) != 1008 or hourly.requests.sum() != panel.enquiries.sum()
            or hourly.completed.sum() != panel.completed.sum()):
        raise ValueError("Incomplete three-phase panel")
    configs = pd.DataFrame(repo_summary.designs(rows))
    by_hour = hourly.groupby("design_id").agg(min_hour_pct=("service_pct", "min"),
                                              hours_below90=("service_pct", lambda s: int((s < 90).sum())))
    counts = daily[daily.arm == "ON"].groupby("design_id").agg(
        phase=("phase", "first"), min_utilization_pct=("utilization_pct", "min"),
        steps_over_30s=("slow_steps", "sum"), max_step_s=("step_max_s", "max"), requests=("enquiries", "sum"),
        wait_over_600_pct=("wait_over_600_pct", "mean"), max_rss_kib=("peak_rss_kib", "max"))
    configs = configs.join(by_hour, on="design_id").join(counts, on="design_id")
    configs["pooled_service_pct"] = 100 * configs.total_completed / configs.requests
    configs["eligible"] = ((configs.service_pct >= 95) & (configs.min_service_pct >= 90)
                           & (configs.utilization_pct >= 65))
    groups = pairs.groupby(["sample_pct", "fleet", "base", "alternative"], sort=True)
    metrics = [k for k in pairs if k.startswith(("delta_", "matched_"))]
    means = groups[metrics].mean().join(groups[["enquiries", "matched", "gained", "lost"]].sum())
    if not (groups.size() == len(search.DATES)).all() or len(means) != 7 or len(configs) != 64:
        raise ValueError("Missing designs or paired days")
    return dict(daily=daily, designs=configs, panel=configs[configs.min_hour_pct.notna()],
                hourly=hourly, pairs=pairs, contrasts=means.reset_index())


def analyze(first, second, third):
    output = third / "summary"
    if output.exists():
        raise FileExistsError(output)
    sources, blocks = inputs(first, second, third)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(audit, sources.values()))
        by_name = {r["scenario_name"]: r for r in rows}
        for path in (first, second):
            old = pd.read_csv(path / "summary/daily.csv")
            for r in old.itertuples():
                current = by_name[r.scenario_name]
                if (r.summary_sha256 != current["summary_sha256"] or r.initial_sha256 != current["initial_sha256"]
                        or not np.allclose([r.service_pct, r.utilization_pct, r.km_per_trip],
                                           [current[k] for k in ("service_pct", "utilization_pct", "km_per_trip")])):
                    raise ValueError(f"Changed prior result: {r.scenario_name}")
        paired_blocks = [[(s, by_name[s[0]["scenario_name"]]) for s in block] for block in blocks]
        tables = summarize(rows, list(pool.map(compare, paired_blocks)))
    with TemporaryDirectory(dir=third) as tmp:
        target = Path(tmp) / "summary"
        target.mkdir()
        for name, table in tables.items():
            table.to_csv(target / f"{name}.csv", index=False)
        target.rename(output)
    print("Verified 198 full days, 64 ON designs, 21 matched pairs and 1,008 hourly observations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "third"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    analyze(args.first, args.second, args.third)

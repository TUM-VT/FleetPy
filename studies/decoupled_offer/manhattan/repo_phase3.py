"""Prepare the 12 cross-scale runs and verify the corresponding ON policy pairs."""
import argparse
import csv
import json
from pathlib import Path

from src.misc import globals as G
from studies.decoupled_offer.manhattan import repo_phase1, repo_phase2, search, search_adapter

FLEETS = {10: (175, 190), 50: (750, 800)}
ALL_FLEETS = {**FLEETS, 20: repo_phase2.FLEETS}


def selected(detour=60, fleets=FLEETS):
    return [dict(row, name=row["name"] + "_ON") for row in search._grid(search.GRID)
            if row["fleet"] in fleets.get(row["sample"], ()) and (row["wait"], row["detour"]) == (600, detour)]


def subset(folder, names):
    return [job for job in repo_phase2.read_jobs(folder / "prepared/jobs.jsonl") if job["scenario_name"] in names]


def check_cases(jobs, references, fleets=FLEETS):
    """Match each day, fleet and scale. Only the detour and its derived identifiers may change."""
    common = {}
    count = sum(map(len, fleets.values())) * len(search.DATES)
    for group, detour in ((jobs, 60), (references, 80)):
        expected = {d["name"]: d for d in selected(detour, fleets)}
        if len(group) != count or len(expected) != count or {j["scenario_name"] for j in group} != set(expected):
            raise ValueError(f"Expected {count} unique cases at {detour}% detour")
        for job in group:
            case = search_adapter._case(job, Path(job["case"]).read_bytes())
            grid = expected[job["scenario_name"]]
            if (job["arm"] != "ON" or job["end_time"] != search.DAY
                    or job["expected_requests"] != grid["daily_requests"]
                    or any(case[k] != v for k, v in grid.items())):
                raise ValueError(f"Unexpected grid entry: {job['scenario_name']}")
            p = case["params"]
            if (p[G.G_OP_REPO_M] != "AlonsoMoraRepositioning" or p[G.G_OP_REPO_LOCK] is not False
                    or p[G.G_OP_REPO_TS] != repo_phase1.INTERVAL or p[G.G_OP_REPO_TH_DEF] != [0, 2700]
                    or p["random_seed"] != 0 or p["n_cpu_per_sim"] != 1):
                raise ValueError("Unexpected treatment or environment")
            for key in ("scenario_name", "op_max_detour_time_factor"):
                p.pop(key)
            for key in ("name", "detour", "policy_id", "design_id"):
                case.pop(key)
            key = job["sample_pct"], job["fleet"], job["demand_date"]
            if common.setdefault(key, case) != case:
                raise ValueError(f"Different non-treatment inputs for {key}")


def prepare(first, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = search._prepare_designs(output / "inputs", selected(), end=search.DAY,
                                    data=search.inputs.ROOT / "data", repo_timestep=repo_phase1.INTERVAL)
    for job in jobs:
        # Keep the original OFF/ON profiling disabled for new policy runs.
        job.update(arm="ON", paired=False, collection_id="mh_repo_phase3_86400_ON")
    check_cases(jobs, subset(first, {d["name"] for d in selected(80)}))
    (output / "jobs.jsonl").write_bytes(b"".join(map(search._encode, jobs)))
    with (output / "plan.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k in jobs[0] if k != "case"],
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(jobs)
    print(json.dumps(dict(output=str(output), jobs=len(jobs), enquiries=sum(j["expected_requests"] for j in jobs),
                          batches=len(jobs) * search.DAY // 30)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.first, args.output)

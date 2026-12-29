"""Prepare the 18 ON-only service-constraint cases and check their phase-one matches."""
import argparse
import csv
import json
from pathlib import Path

from src.misc import globals as G
from studies.decoupled_offer.manhattan import repo_phase1, search, search_adapter

FLEETS = (320, 350, 380)
RULES = ((480, 40), (600, 40), (600, 60), (600, 80))
NEW = RULES[1:3]


def selected(new=True):
    """Use the same canonical grid and suffix as the first collection."""
    return [dict(row, name=row["name"] + "_ON") for row in search._grid(search.GRID)
            if row["sample"] == 20 and row["fleet"] in FLEETS and (row["wait"], row["detour"]) in RULES
            and ((row["wait"], row["detour"]) in NEW) == new]


def read_jobs(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def check_cases(jobs, references):
    """Reject changed network, fleet inputs, demand, seeds or simulation settings."""
    common = {}
    for group, new in ((jobs, True), (references, False)):
        expected = {d["name"]: d for d in selected(new)}
        if len(group) != 18 or len(expected) != 18 or {j["scenario_name"] for j in group} != set(expected):
            raise ValueError("Expected 18 unique cases per phase")
        for job in group:
            case = search_adapter._case(job, Path(job["case"]).read_bytes())
            if (job["arm"] != "ON" or job["end_time"] != search.DAY
                    or any(case[k] != v for k, v in expected[job["scenario_name"]].items())):
                raise ValueError(f"Unexpected phase or grid entry: {job['scenario_name']}")
            p = case.pop("params")
            if (p[G.G_OP_REPO_M] != "AlonsoMoraRepositioning" or p[G.G_OP_REPO_LOCK] is not False
                    or p[G.G_OP_REPO_TS] != repo_phase1.INTERVAL or p[G.G_OP_REPO_TH_DEF] != [0, 2700]
                    or p["random_seed"] != 0 or p["n_cpu_per_sim"] != 1):
                raise ValueError("Unexpected treatment or environment")
            for key in ("scenario_name", "op_max_wait_time", "op_max_detour_time_factor"):
                p.pop(key)
            for key in ("name", "wait", "detour", "policy_id", "design_id"):
                case.pop(key)
            key = job["fleet"], job["demand_date"]
            if common.setdefault(key, (p, case)) != (p, case):
                raise ValueError(f"Different non-treatment inputs for {key}")


def references(first):
    names = {r["name"] for r in selected(False)}
    return [j for j in read_jobs(first / "prepared/jobs.jsonl") if j["scenario_name"] in names]


def prepare(first, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = search._prepare_designs(output / "inputs", selected(), end=search.DAY,
                                    data=search.inputs.ROOT / "data", repo_timestep=repo_phase1.INTERVAL)
    for job in jobs:
        # The paired flag controls the original OFF/ON profiling, not the policy contrasts.
        job.update(arm="ON", paired=False, collection_id="mh_repo_phase2_86400_ON")
    check_cases(jobs, references(first))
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

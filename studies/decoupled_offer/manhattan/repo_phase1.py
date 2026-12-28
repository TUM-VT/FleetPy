"""Prepare only the 162 treatment cases and six paired controls for phase one."""
import argparse
import csv
import json
from pathlib import Path

from src.misc import globals as G
from studies.decoupled_offer.manhattan import search, search_adapter

RULES = ((480, 40), (600, 80))
INTERVAL = 900


def selected():
    """Compare scales on a common day and compare days with a fixed fleet."""
    for design in search._grid(search.GRID):
        if (design["wait"], design["detour"]) not in RULES:
            continue
        paired = (design["policy_id"] == "b160_w08_x40" and design["date"] == "2018-11-12"
                  or design["design_id"] == "s20_f0380_w10_x80")
        for arm in (("ON", "OFF") if paired else ("ON",)):
            yield dict(design, name=design["name"] + "_" + arm), arm, paired


def validate(jobs):
    expected = {d["name"]: (d, arm, paired) for d, arm, paired in selected()}
    if len(jobs) != 168 or len(expected) != 168 or set(expected) != {j["scenario_name"] for j in jobs}:
        raise ValueError("Phase one needs exactly the planned 168 unique names")
    pairs = {}
    for job in jobs:
        design, arm, paired = expected[job["scenario_name"]]
        if (job["arm"], job["paired"]) != (arm, paired):
            raise ValueError("Incorrect treatment or pairing")
        case = search_adapter._case(job, Path(job["case"]).read_bytes())
        if any(case[k] != v for k, v in design.items()):
            raise ValueError("Case differs from the original grid")
        p = case["params"].copy()
        repo = {k: p.pop(k) for k in (G.G_OP_REPO_M, G.G_OP_REPO_TS, G.G_OP_REPO_LOCK, G.G_OP_REPO_TH_DEF) if k in p}
        target = {G.G_OP_REPO_M: "AlonsoMoraRepositioning", G.G_OP_REPO_TS: INTERVAL,
                  G.G_OP_REPO_LOCK: False, G.G_OP_REPO_TH_DEF: [0, 2700]}
        if repo != (target if arm == "ON" else {}) or (arm == "ON" and repo[G.G_OP_REPO_LOCK] is not False):
            raise ValueError(f"Incorrect repositioning parameters: {repo}")
        if (p["random_seed"], p["time_step"], p["n_cpu_per_sim"]) != (0, 30, 1):
            raise ValueError("Expected fixed seed, step and single CPU")
        if paired:
            p.pop("scenario_name")
            key = design["name"].rsplit("_", 1)[0]
            common = {k: v for k, v in case.items() if k not in ("name", "params")}
            if pairs.setdefault(key, (p, common)) != (p, common):
                raise ValueError("Mismatched paired cases")
    if len(pairs) != 6:
        raise ValueError("Expected six pairs")


def prepare(output, end=search.DAY):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    selections = list(selected())
    paired = {d["name"]: flag for d, _, flag in selections}
    jobs = []
    for arm, interval in (("ON", INTERVAL), ("OFF", None)):
        designs = [d for d, tag, _ in selections if tag == arm]
        group = search._prepare_designs(output / arm, designs, end=end, data=search.inputs.ROOT / "data",
                                        repo_timestep=interval)
        for job in group:
            job.update(arm=arm, paired=paired[job["scenario_name"]],
                       collection_id=f"mh_repo_phase1_{end}_{arm}")
            jobs.append(job)
    # Alternate which arm is dispatched first. Start long unpaired cases early.
    names = sorted(j["scenario_name"][:-4] for j in jobs if j["arm"] == "OFF")

    def priority(job):
        if job["paired"]:
            idx = names.index(job["scenario_name"].rsplit("_", 1)[0])
            return (0, idx, (job["arm"] == "ON") ^ bool(idx % 2))
        return (1, -job["sample_pct"], -job["wait"], -job["fleet"], job["demand_date"])

    jobs.sort(key=priority)
    validate(jobs)
    (output / "jobs.jsonl").write_bytes(b"".join(map(search._encode, jobs)))
    with (output / "plan.csv").open("x", newline="") as stream:
        fields = [k for k in jobs[0] if k != "case"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(jobs)
    print(json.dumps(dict(jobs=len(jobs), enquiries=sum(j["expected_requests"] for j in jobs),
                          batches=len(jobs)*end//30, output=str(output))))
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)

"""Run one side of a paired Manhattan collection experiment on Linux."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

STUDY = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(STUDY.parents[1]))

from src.misc.config import ConstantConfig, ScenarioConfig
from studies.decoupled_offer.collection.recorder import record_simulation
from studies.decoupled_offer.collection.serialization import dumps
from studies.decoupled_offer.manhattan import inputs
from studies.decoupled_offer.manhattan.simulation import ManhattanSimulation


def make_case(data_root, end, *, repo_timestep=None):
    """Use the F_11 settings and a half-open arrival window."""
    network = (data_root / "networks" / inputs.NETWORK).resolve(strict=True)
    demand = (data_root / "demand" / inputs.DEMAND / "matched" / inputs.NETWORK).resolve(strict=True)
    stage, = ScenarioConfig(str(inputs.STAGE / "stage2.csv"))
    stage = ConstantConfig(str(inputs.STAGE / "constant_config_stage2.csv")) + stage
    design = dict(name="F_11", date="2018-11-11", sample=50, fleet=750, wait=720, detour=60)
    params = inputs._parameters(stage, design, end, repo_timestep=repo_timestep)
    net = inputs._network(network)
    rows = inputs._demand(demand / params["rq_file"], end, net["nodes"])
    return dict(design, params=params, network_dir=str(network), demand_dir=str(demand),
                factor=net["factor"], requests=rows["requests"], counts=rows["counts"])


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _plans(operator):
    """Read installed assignments, stop order, times and locks without invoking a planner."""
    for vid, plan in operator.veh_plans.items():
        stops = [(s.pos, s.boarding_dict, s.change_nr_pax, s.locked, s.locked_end, s.fixed_stop,
                  s._planned_arrival_time, s._planned_departure_time, s.earliest_pickup_time_dict,
                  s.latest_pickup_time_dict, s.latest_arrival_time_dict, s.max_trip_time_dict)
                 for s in plan.list_plan_stops]
        yield vid, plan.pax_info, stops


def fingerprint(sim):
    """Keep distinct comparison keys for each decision stage in both arms."""
    operator, = sim.operators
    batch = operator.last_batch
    if operator.last_fleet_check.status != "passed":
        raise RuntimeError(f"Unverified fleet at {batch.snapshot_id}")
    quotes = sim.broker.offer_module.get_offer_summaries(batch.snapshot_id)
    return dict(enquiries=len(quotes), booked=len(batch.admitted),
                quotes=_digest(dumps([(rid, vars(offer), vid) for rid, (offer, vid) in quotes.items()])),
                choices=_digest(dumps(list(sim.broker.last_decisions.items()))),
                dispatch=_digest(dumps(vars(batch))), plans=_digest(repr(list(_plans(operator)))))


class MeasuredSimulation(ManhattanSimulation):
    """Measure business steps separately from the identical comparison probe."""

    def step(self, sim_time):
        start = perf_counter()
        super().step(sim_time)
        decision_end = perf_counter()
        row = fingerprint(self)
        row.update(sim_time=sim_time, step_s=decision_end - start, wall_s=perf_counter() - self.started,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        self.trace.write(json.dumps(row, allow_nan=False) + "\n")
        self.probe_s += perf_counter() - decision_end


def run(case, root, collect):
    """Use a fresh worker for each arm so RSS high-water marks are independent."""
    root.mkdir(parents=True, exist_ok=False)
    case["params"]["observe_requests"] = collect
    (root / "case.json").write_text(json.dumps(case, indent=2))
    start, cpu = perf_counter(), process_time()
    sim = MeasuredSimulation(case, root)
    initialized = perf_counter()
    sim.started, sim.probe_s = start, 0.0
    with (root / "steps.jsonl").open("x", buffering=1) as sim.trace:
        if collect:
            record_simulation(sim, root, collection_id=root.parent.name)
        else:
            sim.run()
    wall = perf_counter() - start
    metrics = dict(wall_s=wall, cpu_s=process_time() - cpu, init_s=initialized - start, probe_s=sim.probe_s,
                   net_s=wall - sim.probe_s, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=STUDY.parents[1] / "data")
    parser.add_argument("--end", type=int, choices=(3600, 86400), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--repo-timestep", type=int, help="Enable interruptible AlonsoMoraRepositioning every N seconds")
    args = parser.parse_args()
    run(make_case(args.data, args.end, repo_timestep=args.repo_timestep), args.output.resolve(), args.collect)


if __name__ == "__main__":
    main()

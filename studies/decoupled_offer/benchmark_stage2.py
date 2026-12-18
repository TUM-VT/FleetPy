"""Measure one independent Stage 2 run or replay its ordered bookings through Stage 1."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from src.DecoupledOfferSimulation import DecoupledOfferSimulation
from src.FleetSimulationBase import FleetSimulationBase
from src.misc.config import ConstantConfig, ScenarioConfig
from src.misc.globals import (G_DIR_NETWORK, G_V_VID, G_VR_ALIGHTING_RID, G_VR_BOARDING_RID,
                              G_VR_LEG_DISTANCE, G_VR_LEG_START_TIME)
from src.observer.fleet_state.validation import validate_fleet_check
from studies.decoupled_offer.run_stage1 import BatchHarness, SCENARIOS


class FixedFleetSimulation(DecoupledOfferSimulation):
    """Reuse the controller fixture's fixed positions, full batteries and local demand path."""

    get_directory_dict = staticmethod(BatchHarness.get_directory_dict)
    load_initial_state = BatchHarness.load_initial_state

    def __init__(self, params, nodes):
        self.initial_nodes = nodes
        super().__init__(params)


class StandardFleetReplay(BatchHarness):
    """Repeat the standard node and SOC draws, including their effect on AM's RNG."""

    load_initial_state = FleetSimulationBase.load_initial_state


def make_simulation(case, minutes, replay, verify):
    params = ConstantConfig(str(SCENARIOS / "constant_config_stage2.csv"))
    params.update(ScenarioConfig(str(SCENARIOS / "stage2.csv"))[0])
    params.update(study_name="decoupled_offer", n_cpu_per_sim=1, skip_file_writing=1, evaluate=0,
                  verify_fleet_state_consistency=verify)
    nodes = None
    if case == "four":
        nodes = (0,)
        params.update(rq_file="requests.csv", op_fleet_composition={"single_user_vehtype": 1}, end_time=120)
    elif case != "example":
        match = re.fullmatch(r"mh([1-9]\d*)w([1-9]\d*)(?:s(5|10|20|50|75))?", case)
        if not match or not 1 <= minutes <= 960:
            raise ValueError(f"Unknown scenario or invalid duration: {case}, {minutes}")
        size, wait, sample = match.groups()
        nodes = tuple(random.Random(0).sample(range(4411), int(size)))
        params.update(network_type="NetworkPartialPreprocessed", network_name="Manhattan_2019_corrected",
                      demand_name="Manhattan_2018", rq_file=f"2018-11-12_sample_{sample or 20}_1.csv",
                      op_fleet_composition={"default_vehtype": len(nodes)}, op_max_wait_time=int(wait),
                      start_time=28800, end_time=28800 + 60 * minutes)
    if replay:
        params.update(sim_env="BatchOfferSimulation", broker_type=None, op_offer_module=None)
        sim = StandardFleetReplay(**params) if nodes is None else BatchHarness(vehicles=nodes, **params)
    else:
        sim = DecoupledOfferSimulation(params) if nodes is None else FixedFleetSimulation(params, nodes)
    if case.startswith("mh"):
        # One constant multiplier, no time-dependent updates. The router uses
        # the same multiplier for its preprocessed OD table and driven edges.
        path = Path(sim.dir_names[G_DIR_NETWORK]) / "2018-11-12_mean_tt_factor.csv"
        with path.open(newline="") as stream:
            row, = csv.DictReader(stream)
        factor = float(row["travel_time_factor"])
        router = sim.routing_engine
        if (float(row["simulation_time"]) != 0 or not 0 < factor < math.inf or router.travel_time_file_infos
                or router.get_number_network_nodes() != 4411 or sim.operators[0].routing_engine is not router):
            raise ValueError("Expected a single static Manhattan network and one daily multiplier")
        router._current_tt_factor = factor
    return sim


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, default=lambda v: v.item()).encode()).hexdigest()


def fleet(sim):
    return [[vid, v.veh_type, list(v.pos), float(v.soc)] for (_, vid), v in sorted(sim.sim_vehicles.items())]


def service_events(sim, requests, booked):
    """Check actual vehicle events independently of the dispatch decisions."""
    if (sim.demand.future_requests or sim.demand.undecided_rq or sim.demand.rq_db or sim.demand.waiting_rq
            or sim.operators[0].rq_dict or any(v.assigned_route for v in sim.sim_vehicles.values())):
        raise RuntimeError("Unfinished service after fleet drain")
    users = [[int(rid), rq.service_vid, rq.pu_time, rq.do_time] for rid, rq in sorted(requests.items())]
    for rid, vid, pu, do in users:
        if rid in booked:
            if vid is None or pu is None or do is None or do <= pu:
                raise RuntimeError(f"Incomplete passenger events for {rid}")
        elif any(value is not None for value in (vid, pu, do)):
            raise RuntimeError(f"Unbooked request served: {rid}")
    legs = sim.op_output[0]
    for action, index in ((G_VR_BOARDING_RID, 2), (G_VR_ALIGHTING_RID, 3)):
        actual = Counter((int(rid), row[G_V_VID], row[G_VR_LEG_START_TIME]) for row in legs
                         for rid in row[action].split(";") if rid)
        expected = Counter((u[0], u[1], u[index]) for u in users if u[0] in booked)
        if actual != expected:
            raise RuntimeError(f"Vehicle and passenger records disagree for {action}")
    return users


def record_batch(ctrl):
    """Keep assignment and stop order exact, and numeric planning fields at native precision."""
    batch = ctrl.last_batch
    stops = [[vid, [[list(stop.pos), stop.get_list_boarding_rids(), stop.get_list_alighting_rids()]
                    for stop in plan.list_plan_stops]] for vid, plan in ctrl.veh_plans.items() if plan.list_plan_stops]
    discrete = dict(snapshot=batch.snapshot_id, admitted=list(batch.admitted),
                    am=sorted(batch.am_assignments.items()), assigned=sorted(batch.assignments.items()),
                    insertions=[[i.rid, i.vid, i.retried_without_wait, list(i.pickup_order)] for i in batch.insertions],
                    stops_sha256=digest(stops))
    numeric = [[float(ctrl.rq_dict[rid].t_pu_latest), float(ctrl.rq_dict[rid].max_trip_time),
                *map(float, ctrl.veh_plans[vid].pax_info[rid])] for rid, vid in discrete["assigned"]]
    numeric.extend([[float(i.pickup_deadline)] for i in batch.insertions])
    return discrete, numeric


def compare_plans(left, right):
    """Compare corresponding rows after enforcing the exact assignment and insertion order."""
    differences = [abs(a - b) for x, y in zip(left, right, strict=True)
                   for u, v in zip(x, y, strict=True) for a, b in zip(u, v, strict=True) if a != b]
    largest = max(differences, default=0.0)
    if not math.isfinite(largest) or largest > 1e-8:
        raise RuntimeError(f"Planned time or constraint mismatch: {largest} s")
    return len(differences), largest


def run(case, minutes, reference=None, verify=False, profile=False):
    """Time simulation calls only. Exclude report construction, checks between steps and disk I/O."""
    replay = reference is not None
    start = perf_counter()
    sim = make_simulation(case, minutes, replay, verify)
    init_s = perf_counter() - start
    ctrl = sim.operators[0]
    groups = sim.demand.future_requests
    requests = {rid: rq for group in groups.values() for rid, rq in group.items()}
    times = range(sim.start_time, sim.end_time, sim.time_step)
    arrivals = [[int(rid) for rid in groups.get(t, {})] for t in times]
    if not requests or len(requests) != sum(map(len, arrivals)):
        raise RuntimeError("Missing or repeated arrivals")
    inputs = dict(case=case, times=list(times), initial=fleet(sim), arrivals=arrivals,
                  factor=getattr(sim.routing_engine, "_current_tt_factor", None),
                  trips_sha256=digest([(rid, rq.rq_time, rq.o_pos, rq.d_pos) for rid, rq in requests.items()]))
    if replay:
        if reference["summary"]["stage"] != 2 or inputs != reference["dispatch"]["inputs"]:
            raise ValueError("Replay requires the identical Stage 2 fleet, input trips and arrival order")
        schedule = [tuple(row["admitted"]) for row in reference["dispatch"]["batches"]]
        if len(schedule) != len(times):
            raise ValueError("Incomplete admission trace")
    stats = nullcontext()
    if profile:
        from studies.decoupled_offer.stage2_metrics import Stage2Metrics
        stats = Stage2Metrics(sim)

    batches, plans, snapshots, step_s, measured, booked = [], [], [], [], [], set()
    with stats as metrics:
        for index, t in enumerate(times):
            start = perf_counter()
            if replay:
                sim.step(t, admitted=schedule[index])
            else:
                sim.step(t)
            step_s.append(perf_counter() - start)
            if profile:
                measured.append(metrics.summary())
            batch = ctrl.last_batch
            validate_fleet_check(ctrl.last_fleet_check, verify, batch.snapshot_id)
            snapshots.append(ctrl.last_fleet_check.fleet_digest)
            if replay:
                expected = schedule[index]
            else:
                decisions = sim.broker.last_decisions
                if list(decisions) != arrivals[index] or any(value not in (0, None) for value in decisions.values()):
                    raise RuntimeError(f"Unexpected BasicRequest decisions at {t}")
                expected = tuple(rid for rid, choice in decisions.items() if choice == 0)
            if batch.admitted != expected or booked.intersection(expected):
                raise RuntimeError(f"Missing, reordered or duplicate registration at {t}")
            booked.update(expected)
            row, values = record_batch(ctrl)
            batches.append(row)
            plans.append(values)
            if (index + 1) % 10 == 0:
                print(f"{index+1}/{len(times)} batches, {len(booked)} booked, {sum(step_s):.3f}s", flush=True)
        start = perf_counter()
        sim.record_remaining_assignments()
        drain_s = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    users = service_events(sim, requests, booked)
    inserted = sum(len(row["insertions"]) for row in batches)
    dispatch = dict(inputs=inputs, batches=batches, service=users, final=fleet(sim), legs_sha256=digest(sim.op_output[0]))
    summary = dict(case=case, stage=1 if replay else 2, verify=verify, profile=profile, batches=len(times),
                   arrivals=len(requests), served=len(booked), excluded=len(requests) - len(booked),
                   am_new=len(booked)-inserted, inserted=inserted, legs=len(sim.op_output[0]),
                   distance_m=math.fsum(row[G_VR_LEG_DISTANCE] for row in sim.op_output[0]),
                   init_s=init_s, steps_s=sum(step_s), drain_s=drain_s, simulation_s=sum(step_s)+drain_s,
                   total_s=init_s+sum(step_s)+drain_s, peak_mib=peak / 2**20)
    if profile:
        summary.update(metrics.summary())
    checks = dict(plans=plans, fleet_digests=snapshots, step_s=step_s, cumulative=measured)
    return dict(summary=summary, dispatch=dispatch, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="four, example or mh800w300[s20] (fleet, wait, sample)")
    parser.add_argument("--minutes", type=int, default=10, help="Manhattan minutes from 08:00")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Stage 2 report supplying the ordered admissions")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    reference = None
    if args.replay:
        # Do not keep Stage 2's plan and event history in the Stage 1 worker.
        reference = json.loads(args.replay.read_text())
        del reference["checks"]
        dispatch = reference["dispatch"]
        reference["dispatch"] = dict(inputs=dispatch["inputs"],
                                     batches=[{"admitted": b["admitted"]} for b in dispatch["batches"]])
        del dispatch
    result = run(args.case, args.minutes, reference, args.verify, args.profile)
    # Normalize tuples and numpy scalars before comparing to the persisted reference.
    payload = json.dumps(result, allow_nan=False, default=lambda v: v.item())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(payload + "\n")
    if reference:
        reference = json.loads(args.replay.read_text())
        current = json.loads(payload)
        if current["dispatch"] != reference["dispatch"]:
            raise RuntimeError(f"Dispatch or service mismatch. Compare {args.output} with {args.replay}")
        print("Differing numeric fields, maximum absolute difference (s):",
              compare_plans(current["checks"]["plans"], reference["checks"]["plans"]))
    print(result["summary"])


if __name__ == "__main__":
    main()

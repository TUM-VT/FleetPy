"""Instrument production steps at the offer, admission, AM and insertion boundaries."""
from contextlib import ExitStack
import csv
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from unittest.mock import patch

from src.demand.TravelerModels import BasicRequest
from src.misc.globals import G_DIR_DEMAND, G_RQ_FILE
from studies.decoupled_offer.benchmark_stage2 import fleet, make_simulation
from .fixtures import DEMAND, make_sim
from .offers import watch_offers

ORDERS = tuple("order_" + "".join(p) for p in permutations("1234"))
CASES = ORDERS + ("mixed", "mixed_reverse", "shared", "example", "example_unverified", "example_control")
COMPARISONS = (ORDERS, ("mixed", "mixed_reverse"), ("example", "example_control"), ("example", "example_unverified"))


def _make(name, folder):
    if name.startswith("example"):
        return make_simulation("example", 10, False, name == "example")
    if name.startswith("mixed"):
        return make_sim(DEMAND / f"{name}.csv", nodes=(0, 0), end=420)
    if name == "shared":
        return make_sim(DEMAND / "shared.csv", vehicle_type="default_vehtype", end=660)
    source = folder / "arrivals.csv"
    with source.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rq_time", "start", "end", "request_id"])
        writer.writerows((0, 6 if rid == "4" else 0, 3, int(rid)) for rid in name.split("_")[1])
    return make_sim(source)


def _digest(data):
    return sha256(repr(data).encode()).hexdigest()


def _plans(ctrl):
    """Keep stop chronology joint across both directions, including each destination."""
    def stops(plan):
        for stop in plan.list_plan_stops:
            pu, do = stop.get_list_boarding_rids(), stop.get_list_alighting_rids()
            if pu or do:
                yield [stop.pos, list(pu), list(do)]

    def route(veh):
        for leg in veh.assigned_route:
            pu, do = ([rq.get_rid_struct() for rq in leg.rq_dict.get(key, [])] for key in (1, -1))
            if pu or do:
                yield [leg.destination_pos, pu, do]

    return dict(stops={vid: list(stops(p)) for vid, p in ctrl.veh_plans.items()},
                routes={v.vid: list(route(v)) for v in ctrl.sim_vehicles},
                assignments=dict(ctrl.rid_to_assigned_vid),
                times={rid: list(pair) for p in ctrl.veh_plans.values() for rid, pair in p.pax_info.items()},
                bounds={rid: [p.t_pu_latest, p.max_trip_time, p.t_do_latest] for rid, p in ctrl.rq_dict.items()})


def _capture(sim, trace, refuse):
    ctrl, = sim.operators
    observer, am = ctrl.fleet_state_observer, ctrl.RPBO_Module
    demand, broker = sim.demand, sim.broker
    snapshots = []
    batch = None

    def event(tag, *values):
        target = trace["outside"] if batch is None else batch["calls"]
        target.append([tag, *values])

    def checkpoint(stage, omit=(), state=None):
        if state is None:
            state = observer.extract(ctrl, batch["time"], omit)
        inputs = observer.extract_batch_inputs(ctrl, omit)
        batch["digests"][stage] = _digest((state, inputs))

    def step(original, t):
        nonlocal batch
        batch = dict(time=t, calls=[], digests={}, installed=[], searches=[], commits=[])
        trace["batches"].append(batch)
        result = original(t)
        batch.update(decisions=dict(broker.last_decisions), result=asdict(ctrl.last_batch),
                     verification=asdict(ctrl.last_fleet_check), broker_snapshot=broker.last_snapshot_id)
        trace["decisions"].update(broker.last_decisions)
        batch = None
        return result

    def observe(original, *args, **kwargs):
        state = original(*args, **kwargs)
        event("observe", state.snapshot_id)
        snapshots.append((state, batch))
        batch.update(snapshot=_digest(state), old=list(ctrl.rq_dict), state=asdict(state))
        checkpoint("frozen", state=state)
        return state

    def initial(original, requests, state, vehicle_ids, **kwargs):
        event("quote", list(requests))
        result = original(requests, state, vehicle_ids, **kwargs)
        checkpoint("quoted")
        event("published", list(result))
        return result

    def receive(original, rq, op, offer, t, *args, **kwargs):
        event("receive", rq.rid, t, str(op) + ":" + offer.to_output_str())
        return original(rq, op, offer, t, *args, **kwargs)

    def choose(original, rq, params, t):
        choice = -1 if rq.rid == refuse else original(rq, params, t)
        event("choice", rq.rid, t, choice)
        return choice

    def register(original, rq, t):
        if "decided" not in batch["digests"]:
            checkpoint("decided")
        event("register", rq.rid, t)
        return original(rq, t)

    def admission(original, t, arrivals, state):
        event("admit", t, state.snapshot_id)
        accepted = original(t, arrivals, state)
        if not accepted:
            checkpoint("decided")
        checkpoint("registered", accepted)
        event("admitted", list(accepted))
        return accepted

    def solver(original, *args, **kwargs):
        event("solve")
        accepted = [rid for rid, choice in broker.last_decisions.items() if choice == 0]
        checkpoint("solver", accepted)
        batch["am"] = dict(registered=list(ctrl.rq_dict), active=list(am.active_requests),
                           unassigned=list(am.unassigned_requests), new=list(am.new_requests),
                           compute=list(am.requests_to_compute), global_ids=list(am.rid_to_consider_for_global_optimisation),
                           waiting=list(demand.waiting_rq), undecided=list(demand.undecided_rq),
                           same_objects=all(am.active_requests.get(r) is p for r, p in ctrl.rq_dict.items()))
        return original(*args, **kwargs)

    def installed(original, required):
        assignments = original(required)
        event("installed")
        batch["installed"].append(_plans(ctrl))
        return assignments

    def search(original, t, trial):
        if ctrl._previewing:
            return original(t, trial)
        event("search", trial.rid)
        before = _plans(ctrl)
        limits = [trial.t_pu_latest, trial.max_trip_time, trial.t_do_latest]
        result = original(t, trial)
        batch["searches"].append(dict(rid=trial.rid, plans=before, trial=limits, found=result is not None))
        return result

    def commit(original, trial, vid, plan):
        rid = trial.get_rid_struct()
        event("commit", rid)
        result = original(trial, vid, plan)
        batch["commits"].append(dict(rid=rid, vid=vid, external=vid in am.external_assignments,
                                     rebuild=vid in am.rebuild_rtv, shared=am.active_requests[rid] is ctrl.rq_dict[rid]))
        return result

    def record(tag, count=0):
        def wrapper(original, *args, **kwargs):
            if tag in ("record_boarding", "record_alighting_start", "user_ends_alighting"):
                trace["events"].append([tag, *args[:4]])
            else:
                event(tag, *args[:count])
            return original(*args, **kwargs)
        return wrapper

    with ExitStack() as stack:
        trace["offer"] = stack.enter_context(watch_offers(sim))

        def wrap(obj, name, hook):
            old = getattr(obj, name)
            stack.enter_context(patch.object(obj, name, lambda *a, **kw: hook(old, *a, **kw)))

        wrap(sim, "step", step)
        wrap(observer, "observe", observe)
        wrap(broker, "admit_batch", admission)
        wrap(broker, "_initial_offers", initial)
        wrap(BasicRequest, "receive_offer", receive)
        wrap(BasicRequest, "choose_offer", choose)
        wrap(ctrl, "register_accepted_request", register)
        wrap(am, "compute_new_vehicle_assignments", solver)
        wrap(ctrl, "_check_assignments", installed)
        wrap(ctrl, "_find_insertion", search)
        wrap(ctrl, "_commit_insertion", commit)
        for obj, name, count in (
                (sim, "update_sim_state_fleets", 2), (sim.routing_engine, "update_network", 1),
                (demand, "get_new_travelers", 1), (ctrl, "time_trigger", 1),
                (ctrl, "close_insertion_preview", 2), (demand, "mark_waiting", 3),
                (demand, "finish_unbooked", 3), (BasicRequest, "cancels_booking", 0),
                (sim, "_rid_chooses_offer", 0), (sim, "_check_waiting_request_cancellations", 0),
                (ctrl, "user_confirms_booking", 0), (ctrl, "user_cancels_request", 0),
                (demand, "record_boarding", 4), (demand, "record_alighting_start", 4),
                (demand, "user_ends_alighting", 4)):
            wrap(obj, name, record(name, count))
        sim.run()
    for state, row in snapshots:
        row["snapshot_after_drain"] = _digest(state)


def simulate(name, folder: Path):
    sim = _make(name, folder)
    ctrl, = sim.operators
    demand = sim.demand
    with (Path(sim.dir_names[G_DIR_DEMAND]) / sim.scenario_parameters[G_RQ_FILE]).open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    inputs = [dict(rid=r.rid, time=r.rq_time, origin=r.o_pos[0], destination=r.d_pos[0], pax=r.nr_pax)
              for group in demand.future_requests.values() for r in group.values()]
    trace = dict(initial=fleet(sim), raw=raw, inputs=inputs, decisions={}, batches=[], outside=[], events=[],
                 verify=ctrl.verify_fleet_state_consistency,
                 ticks=list(range(sim.start_time, sim.end_time, sim.time_step)), step=sim.time_step,
                 capacity={v.vid: v.max_pax for v in ctrl.sim_vehicles})
    if name == "example_control":
        sim.run()
    else:
        _capture(sim, trace, 3 if name.startswith("mixed") else None)
    trace.update(users=demand.user_stat_buffer, legs=sim.op_output[0],
                 remaining=dict(upcoming=list(demand.future_requests), registered=list(ctrl.rq_dict),
                                undecided=list(demand.undecided_rq), waiting=list(demand.waiting_rq),
                                active=list(ctrl.RPBO_Module.active_requests), demand=list(demand.rq_db),
                                routes=[v.vid for v in ctrl.sim_vehicles if v.assigned_route or v.pax]))
    return trace


def analyze(name, trace):
    from .audit import audit_flow
    return audit_flow(name, trace)


def compare_orders(root):
    """Only compare offers by request ID. AM is free to resolve ties differently."""
    def read(name):
        return json.loads((root / name / "trace.json").read_text())

    def normalized(trace):
        return [trace["initial"], {r["rid"]: (r["reference"], r["result"], r["choice"])
                                    for r in trace["offer"]["requests"]}]

    checks, metrics = {}, {}
    if all((root / n).exists() for n in ORDERS):
        orders = {name: read(name) for name in ORDERS}
        first = normalized(orders[ORDERS[0]])
        checks["all_orders_observed"] = all("".join(str(r["rid"]) for r in t["offer"]["requests"]) == n[6:]
                                             for n, t in orders.items())
        checks["independent_offers"] = all(normalized(t) == first for t in orders.values())
        metrics.update(orders=len(orders), distinct_am_outcomes=len({
            tuple(sorted(t["batches"][0]["result"]["am_assignments"].items())) for t in orders.values()}))
    if all((root / n).exists() for n in ("mixed", "mixed_reverse")):
        a, b = read("mixed"), read("mixed_reverse")
        checks["mixed_order_invariance"] = (normalized(a) == normalized(b)
                                            and a["batches"][1]["snapshot"] == b["batches"][1]["snapshot"])
    if all((root / n).exists() for n in ("example", "example_control")):
        a, b = read("example"), read("example_control")
        for key in ("initial", "inputs", "users", "legs", "remaining"):
            checks["control_" + key] = a[key] == b[key]
    if all((root / n).exists() for n in ("example", "example_unverified")):
        a, b = read("example"), read("example_unverified")
        checks["verification_modes"] = a["verify"] and not b["verify"]
        checks["verification_offers"] = normalized(a) == normalized(b)
        checks["verification_dispatch"] = (
            len(a["batches"]) == len(b["batches"]) and
            all(x[k] == y[k] for x, y in zip(a["batches"], b["batches"])
                for k in ("am", "decisions", "result", "searches", "commits", "installed")))
        for key in ("events", "users", "legs"):
            checks["verification_" + key] = a[key] == b[key]
    return dict(checks=checks, metrics=metrics, findings=[])


def write_tables(folder, trace):
    """Export human-readable rows next to the full input evidence in each flow case."""
    users = {u["request_id"]: u for u in trace["users"]}
    raw_times = {r["request_id"]: r["rq_time"] for r in trace["raw"]}
    batches = {b["time"]: b for b in trace["batches"]}
    with (folder / "requests.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_time", "time", "rid", "candidates", "preview_vid", "quoted_wait", "quoted_ride", "quoted_fare",
                         "choice", "am_vid", "inserted", "batch_vid", "served_vid", "actual_wait", "actual_ride",
                         "charged_fare", "decision_time", "preview_unchanged"])
        for row in trace["offer"]["requests"]:
            rid = str(row["rid"])
            user = users[rid]
            batch = batches[row["time"]]["result"]
            offer = row["result"]["offer"]
            winner = row["winner"]
            pu, do = user["pickup_time"], user["dropoff_time"]
            writer.writerow([raw_times[rid], row["time"], rid, len(row["candidates"]), winner and winner["vid"],
                             offer["offered_waiting_time"], offer["offered_driving_time"], offer["fare"],
                             "no_service" if row["choice"] is None else row["choice"],
                             batch["am_assignments"].get(rid), row["rid"] in [i["rid"] for i in batch["insertions"]],
                             batch["assignments"].get(rid), user["vehicle_id"],
                             None if pu is None else pu - user["rq_time"], None if do is None else do - pu,
                             user["fare"], user["decision_time"], row["before"] == row["after"]])
    with (folder / "batches.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        stages = ("frozen", "quoted", "decided", "registered", "solver")
        writer.writerow(["time", "old", "arrivals", "accepted", "unassigned_at_am", "am", "insertions", "final",
                         "verification", *stages])
        for batch in batches.values():
            result = batch["result"]
            writer.writerow([batch["time"], batch["old"], list(map(int, batch["decisions"])), result["admitted"],
                             batch["am"]["unassigned"], json.dumps(result["am_assignments"]),
                             [i["rid"] for i in result["insertions"]], json.dumps(result["assignments"]),
                             batch["verification"]["status"], *(batch["digests"][stage] for stage in stages)])

"""Collect offer evidence during simulation and evaluate the saved values separately."""

from contextlib import contextmanager, ExitStack
from copy import copy, deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

from src.fleetctrl.planning.PlanRequest import PlanRequest
from src.fleetctrl.planning.VehiclePlan import PlanStop, VehiclePlan
from src.fleetctrl.pooling.immediate.insertion import insert_prq_in_selected_veh_list
from src.fleetctrl.pooling.objectives import return_pooling_objective_function
from src.misc.globals import G_OFFER_REJECTION_REASON, G_OP_VR_CTRL_F, REJECTION_REASON
from src.observer.fleet_state.FleetStateObserver import extract_vehicle_plan

from .fixtures import make_sim


CASES = ("offer_isolation", "offer_write_probe", "offer_faults", "offer_ties")


def _values(data):
    """Keep JSON keys and numeric scalars identical before and after persistence."""
    return json.loads(json.dumps(data, allow_nan=False, default=lambda v: v.item()))


def _limits(prq):
    # Service status changes on acceptance. These inputs must stay identical.
    return _values({k: getattr(prq, k) for k in (
        "rid", "sub_rid_struct", "rq_time", "o_pos", "d_pos", "nr_pax", "init_direct_tt", "init_direct_td",
        "t_pu_earliest", "t_pu_latest", "t_do_latest", "max_trip_time", "walking_time_start", "walking_time_end",
    )})


def _fingerprint(ctrl):
    """Include stop caches and registration indexes beyond the public observation."""
    observer = ctrl.fleet_state_observer
    fields = (observer.extract(ctrl, ctrl.sim_time), observer.extract_batch_inputs(ctrl),
              [[vars(stop) for stop in plan.list_plan_stops] for plan in ctrl.veh_plans.values()],
              ctrl.new_requests, ctrl.RPBO_Module.new_requests, list(ctrl.RPBO_Module.active_requests))
    return sha256(repr(fields).encode()).hexdigest()


def _bindings(ctrl):
    """Detect replacement with an equal plan, stop, passenger list or constraint map."""
    return [id(value) for plan in ctrl.veh_plans.values()
            for value in (plan, plan.list_plan_stops, plan.pax_info, *plan.pax_info.values(),
                          *plan.list_plan_stops, *(v for s in plan.list_plan_stops for v in vars(s).values()
                                                   if isinstance(v, dict)),
                          *(v for s in plan.list_plan_stops for v in s.boarding_dict.values()))]


@contextmanager
def _guard(ctrl, writes, *, block=True):
    """Protect the assigned objects by identity, allowing writes on private working copies."""
    live = {id(obj) for obj in [*ctrl.veh_plans.values(), *ctrl.rq_dict.values(), *ctrl.sim_vehicles]}
    live.update(id(stop) for plan in ctrl.veh_plans.values() for stop in plan.list_plan_stops)

    def protect(cls):
        assign = cls.__setattr__

        def guarded(obj, key, value):
            if id(obj) in live:
                writes.append(f"{type(obj).__name__}.{key}")
                if block:
                    raise AssertionError(f"Write to a live object during preview: {writes[-1]}")
            assign(obj, key, value)

        return patch.object(cls, "__setattr__", guarded)

    with ExitStack() as stack:
        for cls in (VehiclePlan, PlanStop, PlanRequest, type(ctrl.sim_vehicles[0])):
            stack.enter_context(protect(cls))
        yield


def _record_scores(score, rid, candidates):
    """Observe every feasible plan before either search discards non-winners."""
    def measured(t, vehicle, plan, requests, router):
        value = score(t, vehicle, plan, requests, router)
        if rid in plan.pax_info:
            baseline = plan.get_utility()
            state = extract_vehicle_plan(plan)
            # The native plan still carries the old route's cached utility.
            state.utility = None
            candidates.append(_values(dict(vid=vehicle.vid, baseline=baseline, score=value,
                                            delta=value - baseline, plan=asdict(state))))
        return value

    return measured


def _selection(candidate):
    if candidate is None:
        return None
    vid, plan, delta = candidate
    if isinstance(plan, VehiclePlan):
        plan = extract_vehicle_plan(plan)
        plan.utility = None
    return _values(dict(vid=vid, plan=asdict(plan), delta=delta))


def _reference(ctrl, rq, router, objective):
    """Use native simple_insert on deep copies with the operator's original service limits."""
    t = ctrl.sim_time
    router.update_network(t)
    ref = PlanRequest(rq, router, ctrl.min_wait_time, ctrl.max_wait_time, ctrl.max_dtf,
                      ctrl.max_cdt, ctrl.add_cdt, ctrl.min_dtw, ctrl.const_bt)
    rid = ref.get_rid_struct()
    vehicles = [copy(v) for v in ctrl.sim_vehicles]
    for vehicle in vehicles:
        vehicle.routing_engine = router
    candidates = []
    options = insert_prq_in_selected_veh_list(
        vehicles, deepcopy(ctrl.veh_plans), ref, _record_scores(objective, rid, candidates), router,
        {**deepcopy(ctrl.rq_dict), rid: ref}, t, ctrl.const_bt, ctrl.add_bt, force_feasible_assignment=True)
    selected = min(options, key=lambda x: (x[2], x[0]), default=None)
    return dict(request=_limits(ref), candidates=candidates, winner=_selection(selected),
                fare=ctrl._compute_fare(t, ref) if selected else None)


@contextmanager
def watch_offers(sim):
    """Wrap the real query, publication and solver entry without changing their arguments."""
    ctrl, = sim.operators
    module = sim.broker.offer_module
    am = ctrl.RPBO_Module
    live = ctrl.routing_engine
    router = type(live)(live.network_name_dir)
    if hasattr(live, "_current_tt_factor"):
        router._current_tt_factor = live._current_tt_factor
    objective = return_pooling_objective_function(sim.list_op_dicts[0][G_OP_VR_CTRL_F])
    evidence = dict(requests=[], batches=[], separate_router=router is not live and
                    getattr(router, "travel_time_infos", {}) is not getattr(live, "travel_time_infos", {}))
    preview = ctrl.preview_insertion
    publish = module.time_trigger
    solve = am.compute_new_vehicle_assignments
    current = {}

    def query(sim_time, snapshot_id, trial_prq):
        rid = trial_prq.get_rid_struct()
        before = _fingerprint(ctrl)
        bindings = _bindings(ctrl)
        row = dict(time=sim_time, snapshot_id=snapshot_id, rid=rid, trial=_limits(trial_prq),
                   before=before, writes=[], candidates=[], result=None, formal=None)
        row["reference"] = _reference(ctrl, sim.demand.undecided_rq[rid], router, objective)
        row["after_reference"] = _fingerprint(ctrl)
        score = _record_scores(ctrl._preview_score, rid, row["candidates"])
        with _guard(ctrl, row["writes"]), patch.object(ctrl, "_preview_score", score):
            candidate = preview(sim_time, snapshot_id, trial_prq)
        row.update(after=_fingerprint(ctrl), bindings_unchanged=bindings == _bindings(ctrl),
                   trial_after=_limits(trial_prq), winner=_selection(candidate))
        current[rid] = row
        evidence["requests"].append(row)
        return candidate

    def trigger(sim_time):
        current.clear()
        ids = list(module._trials)
        result = publish(sim_time)
        replies = module.collect_offers()
        evidence["batches"].append(dict(time=sim_time, trials=ids, published=[r.rid_struct for r in replies]))
        for reply in replies:
            row = current[reply.rid_struct]
            row["result"] = _values(asdict(reply))
            row["status"] = module.get_request_status(reply.rid_struct).status
        return result

    def solver(*args, **kwargs):
        # Inspect actual registrations after admission checks and before AM can relax or assign.
        batch = evidence["batches"][-1]
        batch["unassigned"] = list(am.unassigned_requests)
        batch["registered"] = list(ctrl.new_requests)
        for rid, row in current.items():
            row["choice"] = sim.broker.last_decisions[rid]
            if rid in ctrl.rq_dict:
                row["formal"] = _limits(ctrl.rq_dict[rid])
                row["shared"] = am.active_requests.get(rid) is ctrl.rq_dict[rid]
        return solve(*args, **kwargs)

    with patch.object(ctrl, "preview_insertion", query), patch.object(module, "time_trigger", trigger), \
            patch.object(am, "compute_new_vehicle_assignments", solver):
        yield evidence


def _best(candidates):
    """Use exact cost ties, then vehicle ID, then the first native enumeration for that vehicle."""
    best = min(candidates, key=lambda x: (x["delta"], x["vid"]), default=None)
    if best is not None:
        return {key: best[key] for key in ("vid", "plan", "delta")}


def _tied_vehicles(candidates):
    winner = _best(candidates)
    return [c["vid"] for c in candidates if c["delta"] == winner["delta"]]


def _quote_matches(row):
    result = row["result"]
    if not result or row.get("status") != "ready":
        return False
    offer, rid = result["offer"], row["rid"]
    if (result["rid_struct"] != rid or offer["traveler_id"] != rid or offer["operator_id"] != 0
            or result["snapshot_id"] != row["snapshot_id"] or result["fleet_state_time"] != row["time"]):
        return False
    expected = row["reference"]["winner"]
    values = (offer["offered_waiting_time"], offer["offered_driving_time"], offer["fare"])
    reason = offer["additional_offer_parameters"].get(G_OFFER_REJECTION_REASON)
    if expected is None:
        return (values == (None, None, None) and result["vehicle_plan"] is None
                and reason == REJECTION_REASON.NO_VEHICLE_AVAILABLE.display_name and row.get("choice") is None)
    pu, do = expected["plan"]["pax_info"][str(rid)]
    return (reason is None and result["vehicle_plan"] == expected["plan"]
            and result["additional_information"]["delta_cfv"] == expected["delta"]
            and values == (pu - row["reference"]["request"]["rq_time"], do - pu, row["reference"]["fare"])
            and row.get("choice") in (0, -1))


def check_offers(evidence):
    """Reconstruct winners, quotations and AM input expectations from the persisted trace."""
    rows = evidence["requests"]
    batches = evidence["batches"]
    by_time = {b["time"]: [] for b in batches}
    for row in rows:
        by_time[row["time"]].append(row)
    complete = bool(batches) and len(by_time) == len(batches)
    for batch in batches:
        group = by_time[batch["time"]]
        ids = [r["rid"] for r in group]
        accepted = [r["rid"] for r in group if r.get("choice") == 0]
        complete &= (batch["trials"] == ids == batch["published"] and len(set(ids)) == len(ids)
                     and batch.get("registered") == accepted
                     and sorted(batch.get("unassigned", [])) == sorted(accepted))
    # Idle and non-idle vehicles can be evaluated in different groups. Stable
    # grouping by vehicle leaves the enumeration within each vehicle intact.
    def grouped(candidates):
        return sorted(candidates, key=lambda c: c["vid"])

    return {
        "offer_complete_batches": complete,
        "offer_reference_isolated": evidence["separate_router"] and all(
            r["before"] == r["after_reference"] for r in rows),
        "offer_preview_read_only": all(r["before"] == r["after"] and r["bindings_unchanged"]
                                       and not r["writes"] for r in rows),
        "offer_trial_inputs": all(r["trial"] == r["trial_after"] == r["reference"]["request"] for r in rows),
        "offer_candidate_costs_and_plans": all(
            grouped(r["candidates"]) == grouped(r["reference"]["candidates"])
            and all(math.isfinite(c["delta"]) and c["score"] - c["baseline"] == c["delta"]
                    for c in r["candidates"]) for r in rows),
        "offer_ties_and_winners": all(
            sorted(_tied_vehicles(r["candidates"])) == sorted(_tied_vehicles(r["reference"]["candidates"]))
            and r["winner"] == _best(r["candidates"]) == r["reference"]["winner"]
            == _best(r["reference"]["candidates"]) for r in rows),
        "offer_plan_time_and_fare": all(_quote_matches(r) for r in rows),
        "offer_formal_request_at_am": all(
            (r["formal"] == r["trial"] and r.get("shared")) if r.get("choice") == 0 else r["formal"] is None
            for r in rows),
    }


def _occupied():
    # The first passenger is on board when the next two requests arrive.
    sim = make_sim([(0, 0, 3, 1), (60, 0, 3, 2), (60, 0, 3, 3)], op_max_wait_time=900)
    sim.step(0)
    return sim


def _damage(plan):
    """Change nested values for an existing rider, including the shared-list risk."""
    plan.pax_info[1].clear()
    for stop in plan.list_plan_stops:
        stop.max_trip_time_dict.clear()
        for riders in stop.boarding_dict.values():
            riders.clear()


def _isolation():
    sim = _occupied()
    ctrl = sim.operators[0]
    query = ctrl.preview_insertion
    samples = []

    def repeat(t, sid, trial):
        before = _fingerprint(ctrl)
        writes = []
        with _guard(ctrl, writes):
            candidate = query(t, sid, trial)
            original = _selection(candidate)
            _damage(candidate[1])
            again = query(t, sid, trial)
        samples.append(dict(before=before, after=_fingerprint(ctrl), writes=writes,
                            original=original, damaged=_selection(candidate), repeated=_selection(again)))
        return again

    with patch.object(ctrl, "preview_insertion", repeat):
        sim.step(60)
    module = sim.broker.offer_module
    first = module.collect_offers()
    original = [asdict(r) for r in first]
    before = _fingerprint(ctrl)
    _damage(first[0].vehicle_plan)
    first[0].offer.fare = -1
    first[0].additional_information.clear()
    return _values(dict(samples=samples, original=original, damaged=asdict(first[0]),
                        repeated=[asdict(r) for r in module.collect_offers()],
                        before=before, after=_fingerprint(ctrl)))


@contextmanager
def _nested_probe(plan, events):
    """Observe nested list changes across source lines without replacing the lists."""
    def contents():
        return repr((plan.pax_info, [s.boarding_dict for s in plan.list_plan_stops]))

    last = contents()

    def trace(frame, event, arg):
        nonlocal last
        if event == "call" and not frame.f_code.co_filename.endswith(
                ("offers.py", "VehiclePlan.py", "insertion.py", "BatchAssignmentWithInsertionFleetControl.py")):
            return None
        if event in ("line", "return", "exception"):
            now = contents()
            if now != last:
                events.append([frame.f_code.co_name, frame.f_lineno])
                last = now
        return trace

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        yield
    finally:
        sys.settrace(previous)


def _write_probe():
    sim = _occupied()
    ctrl = sim.operators[0]
    preview = ctrl.preview_insertion
    search = ctrl._find_insertion
    samples = []

    def transient(t, trial):
        # A deliberately faulty search writes and restores on separate lines.
        # Ordinary before/after fingerprints must agree despite these writes.
        plan = ctrl.veh_plans[0]
        saved = plan.utility
        plan.set_utility(123456.75)
        plan.set_utility(saved)
        plan.pax_info[1].append(-1)
        plan.pax_info[1].pop()
        return search(t, trial)

    def probe(t, sid, trial):
        injected = trial.rid == 2
        row = dict(injected=injected, before=_fingerprint(ctrl), writes=[], nested=[])
        with _guard(ctrl, row["writes"], block=False), _nested_probe(ctrl.veh_plans[0], row["nested"]), \
                patch.object(ctrl, "_find_insertion", transient if injected else search):
            result = preview(t, sid, trial)
        row["after"] = _fingerprint(ctrl)
        samples.append(row)
        return result

    with patch.object(ctrl, "preview_insertion", probe):
        sim.step(60)
    return dict(samples=samples, fleet_check=ctrl.last_fleet_check.status)


_FAULTS = {"routing": "Invalid route", "score": "Non-finite preview score", "candidate": "Invalid offer values"}


def _fault(name):
    """Fail only the second query so the first reply could leak if publication were partial."""
    sim = _occupied()
    ctrl = sim.operators[0]
    module = sim.broker.offer_module
    preview = ctrl.preview_insertion
    arrivals = list(sim.demand.future_requests[60].values())
    row = dict(name=name, queries=[], writes=[], error=None)

    def fail_second(t, sid, trial):
        row["queries"].append(trial.rid)
        if trial.rid != 3:
            return preview(t, sid, trial)
        row["before"] = _fingerprint(ctrl)
        with ExitStack() as stack:
            if name == "routing":
                stack.enter_context(patch.object(ctrl.routing_engine, "return_travel_costs_1to1",
                                                 lambda *args: (1, float("nan"), 1)))
            elif name == "score":
                stack.enter_context(patch.object(ctrl.sim_vehicles[0], "distance_cost", float("nan")))
            with _guard(ctrl, row["writes"]):
                result = preview(t, sid, trial)
            if name == "candidate":
                result[1].pax_info[trial.rid][1] = float("nan")
            return result

    with patch.object(ctrl, "preview_insertion", fail_second), \
            patch.object(ctrl.RPBO_Module, "compute_new_vehicle_assignments",
                         wraps=ctrl.RPBO_Module.compute_new_vehicle_assignments) as solve:
        try:
            sim.step(60)
        except ValueError as exc:
            row["error"] = str(exc)
    row.update(after=_fingerprint(ctrl), solves=solve.call_count,
               published=[r.rid_struct for r in module.collect_offers()],
               statuses=[asdict(module.get_request_status(r.rid)) for r in arrivals],
               delivered=[r.rid for r in arrivals if r.offer],
               registered=[r.rid for r in arrivals if r.rid in ctrl.rq_dict or r.rid in ctrl.RPBO_Module.active_requests],
               waiting=[r.rid for r in arrivals if r.rid in sim.demand.waiting_rq],
               closed=ctrl._preview_context is None and not ctrl._previewing and not ctrl._admitting
                      and module._preview is None and module._trials is None and ctrl.last_batch is None)
    return row


def _positive_cost_tie():
    class ReverseFleet(list):
        """Retain normal lookup by vid, but visit the larger ID first."""
        def __iter__(self):
            return reversed(self)

    sim = make_sim([(0, 0, 3, 1)], nodes=(0, 0))
    ctrl = sim.operators[0]
    ctrl.sim_vehicles = ReverseFleet(ctrl.sim_vehicles)
    # Make the incremental cost positive even with the assignment reward.
    for vehicle in ctrl.sim_vehicles:
        vehicle.distance_cost = 1000.0
    with watch_offers(sim) as evidence:
        sim.step(0)
    return evidence


def simulate(name, folder: Path):
    """Run one offer-only diagnostic. The caller persists the returned trace."""
    if name == "offer_isolation":
        return _isolation()
    if name == "offer_write_probe":
        return _write_probe()
    if name == "offer_faults":
        return dict(samples=[_fault(fault) for fault in _FAULTS])
    if name == "offer_ties":
        return _positive_cost_tie()
    raise ValueError(f"Unknown offer case {name}")


def analyze(name, trace):
    """Evaluate the trace alone. The negative control must detect both restored writes."""
    if name == "offer_isolation":
        samples = trace["samples"]
        metrics = dict(repeated_previews=len(samples), published=len(trace["original"]))
        checks = {
            "offer_mutated_preview_isolated": len(samples) == 2 and all(
                s["damaged"] != s["original"] == s["repeated"] and s["before"] == s["after"]
                and not s["writes"] for s in samples),
            "offer_mutated_publication_isolated": trace["damaged"] != trace["original"][0]
                and trace["original"] == trace["repeated"] and trace["before"] == trace["after"],
        }
    elif name == "offer_write_probe":
        fault, normal = trace["samples"]
        metrics = dict(injected_attribute_events=len(fault["writes"]), injected_list_events=len(fault["nested"]))
        checks = {
            "offer_detect_restored_writes": fault["injected"] and fault["before"] == fault["after"]
                and fault["writes"] == ["VehiclePlan.utility"] * 2 and len(fault["nested"]) == 2,
            "offer_native_search_no_writes": not normal["injected"] and not normal["writes"]
                and not normal["nested"] and normal["before"] == normal["after"],
            "offer_endpoint_check_passes_after_restore": trace["fleet_check"] == "passed",
        }
    elif name == "offer_faults":
        samples = trace["samples"]
        metrics = dict(injected_faults=len(samples), solver_calls=sum(r["solves"] for r in samples))
        checks = {"offer_fault_coverage": [r["name"] for r in samples] == list(_FAULTS)}
        for r in samples:
            checks["offer_abort_" + r["name"]] = (
                r["queries"] == [2, 3] and _FAULTS[r["name"]] in (r["error"] or "")
                and r.get("before") == r["after"] and r["closed"] and not r["writes"] and not r["solves"]
                and not r["published"] and not r["delivered"] and not r["registered"] and not r["waiting"]
                and len(r["statuses"]) == 2 and all(s["status"] == "failed" and s["error"] for s in r["statuses"]))
    elif name == "offer_ties":
        checks = check_offers(trace)
        row, = trace["requests"]
        ties = _tied_vehicles(row["candidates"])
        winner = row["winner"]
        metrics = dict(tied_vehicles=ties, winner=winner["vid"] if winner else None,
                       delta=winner["delta"] if winner else None)
        checks["offer_positive_tie_lower_vid"] = (
            ties == [1, 0] and winner is not None and winner["vid"] == 0 and winner["delta"] > 0
            and row["choice"] == 0)
    else:
        raise ValueError(f"Unknown offer case {name}")
    return dict(checks=checks, metrics=metrics, findings=[f"Failed offer check: {k}" for k, v in checks.items() if not v])

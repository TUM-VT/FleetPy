"""Exercise same-batch dispatch boundaries through the real broker and AM solver."""
from copy import copy, deepcopy
import json
import math
from pathlib import Path
from unittest.mock import patch

from src.fleetctrl.planning.PlanRequest import LARGE_INT
from src.misc.globals import VRL_STATES
from src.observer.fleet_state.FleetStateObserver import extract_vehicle_plan
from .fixtures import make_sim


CASES = ("dispatch_soc_1", "dispatch_soc_2", "dispatch_hard_wait", "dispatch_fractional_wait",
         "dispatch_fractional_ride", "dispatch_retry", "dispatch_capacity", "dispatch_locked",
         "dispatch_reassign", "dispatch_route_order", "dispatch_detour", "dispatch_personal_ride")


def _service(sim, requests, *, drain=True):
    if drain:
        sim.record_remaining_assignments()
    return [dict(rid=rid, vid=rq.service_vid, pu=rq.pu_time, do=rq.do_time) for rid, rq in requests.items()]


def _simultaneous(case):
    """Make every query compete for the same departure without reserving any seats."""
    count = 3 if case in ("soc_2", "retry", "capacity") else 2
    policy = {"waiting": 900 if case in ("hard_wait", "retry") else "unlimited"}
    if case in ("retry", "fractional_ride"):
        policy["detour"] = 80
    vehicle_type = "default_vehtype" if case == "capacity" else "single_user_vehtype"
    sim = make_sim([(0, 0, 3, rid) for rid in range(1, count + 1)], vehicle_type=vehicle_type,
                   end=60, op_constraint_relaxation=policy)
    requests = sim.demand.future_requests[0].copy()
    ctrl = sim.operators[0]
    vehicle = ctrl.sim_vehicles[0]
    am = ctrl.RPBO_Module
    setup = dict(count=count, policy=policy, seats=vehicle.max_pax)
    if case.startswith("soc_"):
        # Supply enough energy for k full services but less than k+1, counting
        # the empty return between consecutive trips. No feasibility mock.
        k = int(case[-1])
        a, b = requests[1].o_pos, requests[1].d_pos
        cost = ctrl.routing_engine.return_travel_costs_1to1
        outbound = vehicle.compute_soc_consumption(cost(a, b)[2])
        cycle = outbound + vehicle.compute_soc_consumption(cost(b, a)[2])
        vehicle.soc = outbound + (k - 0.5) * cycle
        setup.update(soc=vehicle.soc, required=[outbound + i * cycle for i in range(count)])
    elif case == "capacity":
        requests[1].nr_pax = vehicle.max_pax
        requests[3].nr_pax = vehicle.max_pax + 1
        setup["parties"] = [rq.nr_pax for rq in requests.values()]
    elif case in ("hard_wait", "fractional_wait", "fractional_ride"):
        # BasicRequest has no personal latest start or ride limit by default.
        # Use the same bound on both riders so either AM tie-break is valid.
        field = "max_trip_time" if case == "fractional_ride" else "latest_start_time"
        value = {"hard_wait": 301, "fractional_wait": 589.1, "fractional_ride": 289.45}[case]
        for rq in requests.values():
            setattr(rq, field, value)
        setup.update(field=field, bound=value)

    attempts, solves = [], []
    search = ctrl._find_insertion
    compute = am.compute_new_vehicle_assignments

    def solve(*args, **kwargs):
        solves.append(dict(waiting=sorted(sim.demand.waiting_rq), registered=sorted(ctrl.rq_dict),
                           unassigned=sorted(am.unassigned_requests)))
        return compute(*args, **kwargs)

    def find(t, trial):
        if ctrl._previewing:
            return search(t, trial)
        original = extract_vehicle_plan(ctrl.veh_plans[0])
        result = search(t, trial)
        attempts.append(dict(rid=trial.rid, latest=trial.t_pu_latest, max_ride=trial.max_trip_time,
                             found=result is not None, unchanged=original == extract_vehicle_plan(ctrl.veh_plans[0])))
        return result

    error = None
    with patch.object(ctrl, "_find_insertion", find), \
            patch.object(ctrl, "_commit_insertion", wraps=ctrl._commit_insertion) as commit, \
            patch.object(am, "compute_new_vehicle_assignments", solve):
        try:
            sim.step(0)
        except RuntimeError as exc:
            if not str(exc).startswith("No feasible insertion"):
                raise
            error = str(exc)
    batch = ctrl.last_batch
    limits = [dict(rid=rid, latest=prq.t_pu_latest, max_ride=prq.max_trip_time, latest_do=prq.t_do_latest)
              for rid, prq in ctrl.rq_dict.items()]
    result = dict(setup=setup, error=error, solves=solves, attempts=attempts,
                  commits=[c.args[0].rid for c in commit.call_args_list],
                  quotes=[rq.return_offer(0).offered_waiting_time for rq in requests.values()],
                  accepted=[rid for rid, choice in sim.broker.last_decisions.items() if choice == 0],
                  waiting=sorted(sim.demand.waiting_rq), assigned=sorted(ctrl.rid_to_assigned_vid),
                  plan=sorted(ctrl.veh_plans[0].pax_info), unassigned=sorted(am.unassigned_requests),
                  limits=limits, published=batch is not None, check_published=ctrl.last_fleet_check is not None,
                  levels=[] if batch is None else [x.search_level for x in batch.insertions],
                  retries=[] if batch is None else [x.retried_without_wait for x in batch.insertions])
    # Never resume a failed batch or label the outstanding bookings as rejected.
    result["service"] = _service(sim, requests, drain=error is None)
    return result


def _locked():
    """Probe the same onboard rider while boarding, driving and ending at a locked stop."""
    sim = make_sim([(60 * i, 0, 3, i + 1) for i in range(4)], nodes=(9,), end=240, op_max_wait_time=900)
    requests = {rid: rq for group in sim.demand.future_requests.values() for rid, rq in group.items()}
    for rid in (2, 3):
        requests[rid].latest_start_time = requests[rid].rq_time + 300
    ctrl = sim.operators[0]
    sim.step(0)
    states = []
    with patch.object(sim.broker, "admit_batch", wraps=sim.broker.admit_batch) as admit:
        for t in (60, 120, 180):
            if t == 180:
                # The last arrival would fit after the existing drop-off without this lock.
                ctrl.veh_plans[0].list_plan_stops[-1].locked_end = True
            sim.step(t)
            state = admit.call_args.args[2]
            stops = state.vehicle_plans[0].list_plan_stops
            states.append(dict(time=t, status=state.vehicles[0].status, locked=stops[0].locked,
                               locked_end=stops[-1].locked_end, vehicle=ctrl.last_batch.am_assignments.get(1),
                               am_lock=ctrl.RPBO_Module.r2v_locked.get(1), accepted=list(ctrl.last_batch.admitted),
                               declined=requests[1 + t // 60].return_offer(0).service_declined()))
    return dict(states=states, service=_service(sim, requests))


def _detour(personal):
    """Only a shared pickup can meet both riders' deadlines. The second drop needs a detour."""
    sim = make_sim([(0, 0, 1, 1), (0, 0, 2, 2)], vehicle_type="default_vehtype",
                   op_max_wait_time=5, op_constraint_relaxation={"detour": "unlimited"})
    requests = sim.demand.future_requests[0].copy()
    for rq in requests.values():
        rq.latest_start_time = 5
    if personal:
        requests[2].max_trip_time = 150
    ctrl = sim.operators[0]
    search = ctrl._find_insertion
    attempts = []

    def find(t, trial):
        if ctrl._previewing:
            return search(t, trial)
        formal = ctrl.rq_dict[trial.rid]
        result = search(t, trial)
        attempts.append(dict(rid=trial.rid, original=formal.max_trip_time, trial=trial.max_trip_time,
                             latest=trial.t_pu_latest, found=result is not None))
        return result

    error = None
    with patch.object(ctrl, "_find_insertion", find):
        try:
            sim.step(0)
        except RuntimeError as exc:
            if not str(exc).startswith("No feasible insertion"):
                raise
            error = str(exc)
    data = dict(attempts=attempts, error=error, published=ctrl.last_batch is not None,
                choices=list(sim.broker.last_decisions.values()),
                quotes=[rq.return_offer(0).offered_driving_time for rq in requests.values()],
                limits=[ctrl.rq_dict[i].max_trip_time for i in requests],
                times=deepcopy(ctrl.veh_plans[0].pax_info))
    if not error:
        data.update(levels=[(x.search_level, x.retried_without_wait) for x in ctrl.last_batch.insertions])
        sim.step(60)
        data.update(next_limit=ctrl.rq_dict[2].max_trip_time,
                    stop_limit=[s.max_trip_time_dict[2] for s in ctrl.veh_plans[0].list_plan_stops
                                if 2 in s.max_trip_time_dict])
    data["service"] = _service(sim, requests, drain=not error)
    return data


def _reassign():
    """A waiting insertion can move to a better car without changing its deadline."""
    trips = [(0, 5, 7, 1), (0, 0, 3, 2), (0, 0, 1, 3), (0, 9, 7, 4)]
    sim = make_sim(trips, nodes=(0, 3))
    ctrl = sim.operators[0]
    requests = sim.demand.future_requests[0].copy()
    sim.step(0)
    first = ctrl.last_batch
    inserted = next((x for x in first.insertions if x.rid == 2), None)
    first_eta = ctrl.rq_dict[2].expected_pickup_time if inserted else None
    sim.step(60)
    second = ctrl.last_batch
    vid = second.am_assignments.get(2)
    prq = ctrl.rq_dict.get(2)
    stops = ctrl.veh_plans[vid].list_plan_stops if vid is not None else []
    result = dict(accepted=list(first.admitted), first=first.assignments.get(2), second=vid,
                  first_eta=first_eta, deadline=inserted.pickup_deadline if inserted else None,
                  level=inserted.search_level if inserted else None,
                  next_limit=prq.t_pu_latest if prq else None, next_eta=prq.expected_pickup_time if prq else None,
                  stop_limits=[s.latest_pickup_time_dict.get(2) for s in stops if 2 in s.get_list_boarding_rids()],
                  shared=prq is not None and ctrl.RPBO_Module.active_requests.get(2) is prq,
                  reinserted=bool(second.insertions), new=list(second.admitted))
    result["service"] = _service(sim, requests)
    return result


def _route_order():
    """Corrupt only a temporary route. Never execute it or alter a live leg."""
    sim = make_sim([(0, 0, 3, 1), (0, 0, 3, 2)], end=60)
    requests = sim.demand.future_requests[0].copy()
    sim.step(0)
    ctrl = sim.operators[0]
    vehicle = ctrl.sim_vehicles[0]
    original = vehicle.assigned_route
    indices = [i for i, leg in enumerate(original) if any(leg.rq_dict.get(d) for d in (1, -1))]
    planned = [[s.pos[0], s.get_list_boarding_rids(), s.get_list_alighting_rids()]
               for s in ctrl.veh_plans[0].list_plan_stops]
    probes = {}
    for kind in ("clean", "same_direction", "cross_direction", "wrong_node"):
        route = original.copy()
        if kind in ("same_direction", "cross_direction"):
            i, j = indices[0 if kind == "same_direction" else 1], indices[2]
            route[i], route[j] = route[j], route[i]
        if kind == "wrong_node":
            i = indices[0]
            route[i] = copy(route[i])
            route[i].destination_pos = (9, None, None)
        events = [[route[i].destination_pos[0], *[[rq.rid for rq in route[i].rq_dict.get(d, [])]
                                                 for d in (1, -1)]] for i in indices]
        error = None
        with patch.object(vehicle, "assigned_route", route):
            try:
                ctrl._check_assignments(set(requests))
            except RuntimeError as exc:
                error = str(exc)
        probes[kind] = dict(events=events, error=error)
    return dict(planned=planned, probes=probes, service=_service(sim, requests))


def simulate(name, folder: Path):
    if name not in CASES:
        raise ValueError(name)
    case = name.removeprefix("dispatch_")
    special = {"locked": _locked, "reassign": _reassign, "route_order": _route_order,
               "detour": lambda: _detour(False), "personal_ride": lambda: _detour(True)}
    trace = special[case]() if case in special else _simultaneous(case)
    return json.loads(json.dumps(trace, allow_nan=False, default=lambda value: value.item()))


def _check_pressure(case, data, checks, findings, metrics):
    setup, attempts = data["setup"], data["attempts"]
    count = setup["count"]
    accepted = [1, 2] if case == "capacity" else list(range(1, count + 1))
    checks.update(independent_quotes=data["quotes"] == [0] * len(accepted) + [None] * (count - len(accepted)),
                  booked_before_dispatch=data["solves"] == [dict(waiting=accepted, registered=accepted,
                                                                 unassigned=accepted)],
                  decisions_retained=data["accepted"] == data["waiting"] == accepted,
                  searches_read_only=all(a["unchanged"] for a in attempts),
                  matching_assignments=data["assigned"] == data["plan"])
    metrics.update(commits=len(data["commits"]), attempts=len(attempts), retries=sum(data["retries"]))
    sequence = [(a["rid"], a["latest"], a["found"]) for a in attempts]
    if case in ("soc_1", "soc_2", "hard_wait"):
        k = count - 1
        if case.startswith("soc_"):
            checks["energy_budget"] = setup["required"][k - 1] <= setup["soc"] < setup["required"][k]
        else:
            checks["hard_limit_blocks_retry"] = [a["latest"] for a in attempts] == [300, setup["bound"]]
        limit = setup.get("bound", LARGE_INT)
        expected = []
        for rid in data["commits"] + data["unassigned"]:
            expected.extend([(rid, 300, False), (rid, limit, rid in data["commits"])])
        checks.update(failure_at_target=sequence == expected and len(sequence) == 2 * k,
                      no_premature_service=all(r["pu"] is None and r["do"] is None for r in data["service"]),
                      no_live_relaxation=[r["latest"] for r in data["limits"]
                                          if r["rid"] in data["unassigned"]] == [300],
                      no_partial_success=not data["published"] and not data["check_published"],
                      diagnostic=bool(data["error"] and "snapshot=batch:0:0" in data["error"] and
                                      attempts and f"insertion at 0 for {attempts[-1]['rid']}," in data["error"]),
                      retained_prefix=len(data["assigned"]) == k and len(data["commits"]) == k - 1
                                      and set(data["commits"]) <= set(data["assigned"]),
                      outstanding=bool(attempts) and data["unassigned"] == [attempts[-1]["rid"]]
                                  and sorted(data["assigned"] + data["unassigned"]) == accepted)
        return
    checks["complete_batch"] = not data["error"] and data["published"] and data["assigned"] == accepted
    committed = data["commits"]
    if case == "retry":
        checks["one_wait_retry"] = (data["levels"] == ["configured", "unlimited_wait"]
                                    and data["retries"] == [False, True] and len(committed) == len(set(committed)) == 2
                                    and sequence == [(committed[0], 300, False), (committed[0], 900, True),
                                                     (committed[1], 300, False), (committed[1], 900, False),
                                                     (committed[1], LARGE_INT, True)])
        rides = [a["max_ride"] for a in attempts]
        checks["ride_limit_unchanged_on_retry"] = (len(rides) == 5 and rides[0] == rides[2]
                                                   and rides[0] < rides[1] == rides[3] == rides[4])
    else:
        limit = setup["bound"] if case == "fractional_wait" else LARGE_INT
        checks["wait_retry"] = (data["levels"] == ["unlimited_wait"] and data["retries"] == [True]
                                and len(committed) == 1
                                and sequence == [(committed[0], 300, False), (committed[0], limit, True)])
    if case == "capacity":
        checks["party_sizes"] = setup["parties"] == [setup["seats"], 1, setup["seats"] + 1]
        trips = sorted((row["pu"], row["do"]) for row in data["service"] if row["pu"] is not None)
        checks["no_overlap"] = len(trips) == 2 and trips[0][1] <= trips[1][0]
    elif case.startswith("fractional_"):
        ride = case == "fractional_ride"
        bound = setup["bound"]
        rows = [r for r in data["service"] if r["do"] is not None]
        actual = [r["do"] - r["pu"] if ride else r["pu"] for r in rows]
        limits = [r["max_ride" if ride else "latest"] for r in data["limits"]]
        metrics.update(personal_bound=bound, committed=limits, realized=actual)
        checks.update(native_rounding=all((r["do"] <= math.ceil(r["pu"] + bound) if ride
                                          else r["pu"] <= math.ceil(bound)) for r in rows),
                      keep_personal_bound=all(x <= bound + 1e-6 for x in limits),
                      meet_personal_bound=all(x <= bound + 1e-6 for x in actual))
        if not checks["keep_personal_bound"] or not checks["meet_personal_bound"]:
            findings.append(f"Injected {setup['field']}={bound} s, committed {limits}, realized {actual}. "
                            "The passenger bound is compared before stop-time rounding.")


def analyze(name, trace: dict):
    case = name.removeprefix("dispatch_")
    checks, findings, metrics = {}, [], {}
    served = {row["rid"]: row for row in trace["service"] if row["do"] is not None}
    if case in ("detour", "personal_ride"):
        attempts = trace["attempts"]
        checks["both_booked"] = trace["choices"] == [0, 0]
        sequence = [(a["rid"], a["latest"], a["found"]) for a in attempts]
        metrics.update(attempts=attempts, committed=trace["limits"])
        if case == "personal_ride":
            expected = []
            checks["one_attempt"] = sequence == [(2, 5, False)]
            checks["hard_ride_preserved"] = (bool(trace["error"]) and not trace["published"] and
                                             bool(attempts) and attempts[0]["trial"] == trace["limits"][1] == 150)
        else:
            expected = [1, 2]
            ride = trace["limits"][1]
            checks["detour_used"] = (trace["published"] and trace["levels"] == [["configured", False]]
                                     and sequence == [(2, 5, False), (2, 5, True)]
                                     and attempts[0]["trial"] == attempts[0]["original"] < ride
                                     and ride < attempts[1]["trial"] == LARGE_INT)
            checks["only_required_extension"] = (2 in served and trace["times"]["2"] == [0, ride]
                                                 and math.isclose(ride, served[2]["do"] - served[2]["pu"])
                                                 and trace["next_limit"] == ride and trace["stop_limit"] == [ride])
            checks["other_limit_intact"] = math.isclose(trace["limits"][0], trace["quotes"][0] * 1.4)
    elif case == "locked":
        rows = trace["states"]
        checks.update(boarding_lock=rows[0]["status"] == VRL_STATES.BOARDING.value and rows[0]["locked"],
                      in_transit=all(r["status"] == VRL_STATES.ROUTE.value for r in rows[1:]),
                      locked_end=rows[-1]["locked_end"],
                      onboard_vehicle=all(r["vehicle"] == r["am_lock"] == 0 for r in rows),
                      no_new_assignment=all(r["declined"] and not r["accepted"] for r in rows))
        expected = [1]
    elif case == "reassign":
        deadline = trace["deadline"]
        checks.update(inserted_then_moved=deadline is not None and trace["second"] != trace["first"],
                      original_deadline=trace["level"] == "original" and trace["next_limit"] == deadline == 300
                                        and trace["stop_limits"] == [deadline] and trace["shared"],
                      improved_eta=trace["next_eta"] is not None and trace["first_eta"] is not None
                                   and trace["next_eta"] < trace["first_eta"] < 300,
                      no_rebooking=not trace["new"] and not trace["reinserted"],
                      actual_vehicle=2 in served and served[2]["vid"] == trace["second"] and deadline is not None
                                     and served[2]["pu"] <= deadline + 1e-6)
        expected = [1, 2, 3, 4]
    elif case == "route_order":
        probes = trace["probes"]
        checks["clean_route"] = probes["clean"]["events"] == trace["planned"] and not probes["clean"]["error"]
        for kind in ("same_direction", "cross_direction", "wrong_node"):
            probe = probes[kind]
            checks[f"injected_{kind}"] = probe["events"] != trace["planned"]
            checks[f"detected_{kind}"] = bool(probe["error"])
            if not probe["error"]:
                findings.append(f"_check_assignments accepted injected {kind} route corruption. "
                                "The original route was restored before service.")
        expected = [1, 2]
    else:
        _check_pressure(case, trace, checks, findings, metrics)
        expected = [] if trace["error"] else trace["accepted"]
    checks["realized_service"] = sorted(served) == expected and all(
        row["vid"] is not None and row["pu"] is not None and row["pu"] < row["do"] for row in served.values())
    metrics["served"] = len(served)
    return dict(checks=checks, findings=findings, metrics=metrics)

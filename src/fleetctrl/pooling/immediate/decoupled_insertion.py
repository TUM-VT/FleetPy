"""Independent insertion for pre-booking previews and same-batch recovery.

Only the winning plan leaves this module. The standard FleetPy generator
remains the reference for enumeration order, pruning and stop constraints.
"""
import math
from typing import Iterator

from src.fleetctrl.planning.PlanRequest import PlanRequest
from src.fleetctrl.planning.VehiclePlan import BoardingPlanStop, PlanStop, VehiclePlan
from src.fleetctrl.pooling.immediate.insertion import insert_prq_in_selected_veh_list
from src.misc.globals import G_PLANSTOP_STATES, VRL_STATES


def find_insertion(fleetctrl, simulation_time, trial, routing_engine, score, *, preview, use_optimized):
    """Compare all vehicles on the current plans and the same trial limits."""
    requests = fleetctrl.rq_dict.copy()
    requests[trial.get_rid_struct()] = trial
    use_direct = use_optimized and type(trial) is PlanRequest
    use_best_only = use_direct
    plans = fleetctrl.veh_plans
    cancel_repo = fleetctrl.repo is not None
    options, remaining = [], []

    # Recheck after each commit. An idle car can already have a new passenger.
    for vehicle in fleetctrl.sim_vehicles:
        plan = plans[vehicle.vid]
        if preview:
            if (type(plan) is not VehiclePlan or "copy" in vars(plan)
                    or any(type(stop).copy is not PlanStop.copy or "copy" in vars(stop)
                           for stop in plan.list_plan_stops)):
                raise TypeError("Insertion preview requires standard plan and stop copies")
            if plan.utility is not None and not math.isfinite(plan.utility):
                raise ValueError(f"Non-finite baseline utility for vehicle {vehicle.vid}")
        if use_direct and _can_insert_directly(vehicle, plan, fleetctrl.RPBO_Module):
            option = _idle_insertion(vehicle, plan.copy(), trial, simulation_time, routing_engine,
                                     requests, score, fleetctrl.const_bt)
            if option is not None:
                options.append(option)
        else:
            remaining.append(vehicle)
            # Special plans need FleetPy's original copy and lock semantics.
            if use_best_only and (
                    type(plan) is not VehiclePlan
                    or (plan.utility is not None and not math.isfinite(plan.utility))
                    or any(type(stop).copy is not PlanStop.copy or stop.is_infeasible_locked()
                           for stop in plan.list_plan_stops)):
                use_best_only = False

    if remaining and use_best_only:
        best = find_best_insertion(remaining, plans, trial, score, routing_engine, requests,
                                   simulation_time, fleetctrl.const_bt, fleetctrl.add_bt, cancel_repo=cancel_repo)
        if best is not None:
            options.append(best)
    elif remaining:
        private = {v.vid: _fallback_plan(plans[v.vid]) for v in remaining}
        if cancel_repo:
            for vehicle in remaining:
                _remove_reposition_targets(private[vehicle.vid], vehicle, simulation_time, routing_engine)
        options.extend(insert_prq_in_selected_veh_list(
            remaining, private, trial, score, routing_engine, requests, simulation_time,
            fleetctrl.const_bt, fleetctrl.add_bt, force_feasible_assignment=True))

    # Positive increments are valid. Use the same tie-break across both groups.
    return min((option for option in options if math.isfinite(option[2])),
               key=lambda item: (item[2], item[0]), default=None)


def _remove_reposition_targets(work, vehicle, sim_time, routing_engine):
    """Drop interruptible empty moves only on the private insertion plan.

    An unused vehicle continues repositioning. A selected vehicle starts its
    passenger trip from its current position, as in AM bundle construction.
    """
    stops = work.list_plan_stops
    count = len(stops)
    for i in range(count - 1, -1, -1):
        stop = stops[i]
        if (stop.get_state() == G_PLANSTOP_STATES.REPO_TARGET and stop.is_empty()
                and not stop.is_locked() and not stop.is_locked_end() and not stop.is_infeasible_locked()
                and not stop.is_fixed_stop() and not stop.get_change_nr_parcels()
                and stop.get_charging_task_id() is None):
            stops.pop(i)
    if len(stops) != count:
        # Never credit a passenger trip with the cost of the abandoned move.
        work.set_utility(None)
        work.update_tt_and_check_plan(vehicle, sim_time, routing_engine, keep_feasible=True)


def _fallback_plan(source):
    """Isolate the native utility cache and preserve temporary locks on input only."""
    private = source.copy()
    # PlanStop.copy resets infeasible locks. simple_insert checks the input
    # before enumerating, then copies normally when it yields a candidate.
    for stop, duplicate in zip(source.list_plan_stops, private.list_plan_stops):
        if stop.is_infeasible_locked():
            duplicate.set_infeasible_locked(True)
    return private


def _can_insert_directly(vehicle, plan, am):
    """Only a genuinely idle vehicle has exactly one pickup/drop-off ordering."""
    vid = vehicle.vid
    return (type(plan) is VehiclePlan and plan.vid == vid and vehicle.status == VRL_STATES.IDLE
            and not vehicle.pax and not vehicle.assigned_route and not plan.list_plan_stops and not plan.pax_info
            and am.current_assignments.get(vid) is None and not am.v2r_locked.get(vid))


def _idle_insertion(vehicle, plan, trial, simulation_time, routing_engine, requests, score, const_bt):
    """Check the sole two-stop candidate once on a private copy of the empty plan."""
    baseline = plan.get_utility()
    if baseline is None:
        baseline = score(simulation_time, vehicle, plan, requests, routing_engine)
        plan.set_utility(baseline)
    rid = trial.get_rid_struct()
    origin, earliest, latest = trial.get_o_stop_info()
    destination, _, max_ride = trial.get_d_stop_info()
    # Match the copied boarding stops returned by simple_insert. Each stop
    # owns its constraint dictionaries, including those filled at commit.
    plan.list_plan_stops = [
        PlanStop(origin, boarding_dict={1: [rid]}, change_nr_pax=trial.nr_pax, duration=const_bt,
                 earliest_pickup_time_dict={rid: earliest}, latest_pickup_time_dict={rid: latest},
                 max_trip_time_dict={}, latest_arrival_time_dict={}, planstop_state=G_PLANSTOP_STATES.BOARDING),
        PlanStop(destination, boarding_dict={-1: [rid]}, change_nr_pax=-trial.nr_pax, duration=const_bt,
                 earliest_pickup_time_dict={}, latest_pickup_time_dict={}, max_trip_time_dict={rid: max_ride},
                 latest_arrival_time_dict={}, planstop_state=G_PLANSTOP_STATES.BOARDING),
    ]
    if not plan.update_tt_and_check_plan(vehicle, simulation_time, routing_engine):
        return None
    return vehicle.vid, plan, score(simulation_time, vehicle, plan, requests, routing_engine) - baseline


def find_best_insertion(vehicles, plans, prq, score, routing_engine, rq_dict, sim_time, const_bt, add_bt,
                        *, cancel_repo=False):
    """Score each temporary candidate before resuming the generator."""
    best = None
    for vehicle in vehicles:
        work = plans[vehicle.vid].copy()
        if cancel_repo:
            _remove_reposition_targets(work, vehicle, sim_time, routing_engine)
        baseline = work.get_utility()
        if baseline is None:
            baseline = score(sim_time, vehicle, work, rq_dict, routing_engine)
            work.set_utility(baseline)
        for candidate in _iter_insertion_plans(routing_engine, sim_time, vehicle, work, prq, const_bt, add_bt):
            delta = score(sim_time, vehicle, candidate, rq_dict, routing_engine) - baseline
            # Keep the first same-vehicle minimum in native enumeration order.
            if math.isfinite(delta) and (best is None or (delta, vehicle.vid) < (best[2], best[0])):
                best = (vehicle.vid, candidate.copy(), delta)

    if best is not None:
        # PlanStop.copy shares the rider lists. Detach them once for the winner.
        for stop in best[1].list_plan_stops:
            stop.boarding_dict = {direction: list(rids) for direction, rids in stop.boarding_dict.items()}
    return best


def _merge_stop(stop, prq, pickup, const_bt, add_bt):
    """Add one action at an existing stop without sharing its constraints."""
    rid = prq.get_rid_struct()
    boarding = stop.get_list_boarding_rids()
    alighting = stop.get_list_alighting_rids()
    earliest, latest, max_trip, arrival = (limits.copy() for limits in stop.get_boarding_time_constraint_dicts())
    change = stop.get_change_nr_pax()
    if pickup:
        pos, earliest[rid], latest[rid] = prq.get_o_stop_info()
        actions = {-1: alighting, 1: boarding + [rid]}
        change += prq.nr_pax
    else:
        pos, _, max_trip[rid] = prq.get_d_stop_info()
        actions = {1: boarding, -1: alighting + [rid]}
        change -= prq.nr_pax
    duration, _ = stop.get_duration_and_earliest_departure()
    return BoardingPlanStop(
        pos, boarding_dict=actions, change_nr_pax=change, change_nr_parcels=stop.get_change_nr_parcels(),
        duration=const_bt if duration is None else duration + add_bt,
        earliest_pickup_time_dict=earliest, latest_pickup_time_dict=latest,
        max_trip_time_dict=max_trip, latest_arrival_time_dict=arrival,
        earliest_start_time=stop.direct_earliest_start_time, earliest_end_time=stop.direct_earliest_end_time,
        latest_start_time=stop.direct_latest_start_time, fixed_stop=stop.is_fixed_stop())


def _iter_insertion_plans(routing_engine, sim_time, vehicle, work, prq, const_bt, add_bt) -> Iterator[VehiclePlan]:
    """Borrow one private plan. A yielded plan is valid only until the next iteration."""
    if vehicle.status == VRL_STATES.OUT_OF_SERVICE:
        return
    stops = work.list_plan_stops
    rid = prq.get_rid_struct()
    origin, earliest, latest = prq.get_o_stop_info()
    pickups = []
    pickup_state = None
    skip_next = -1
    # Try pickup before each stop, merging a matching node where possible.
    # A successful merge suppresses the equivalent position immediately after it.
    for i in range(len(stops) + 1):
        old = stops[i] if i < len(stops) else None
        if old is not None and (old.is_locked() or old.is_infeasible_locked()):
            continue
        if old is not None and not old.is_locked_end() and origin == old.get_pos():
            stops[i] = _merge_stop(old, prq, True, const_bt, add_bt)
            if work.update_tt_and_check_plan(vehicle, sim_time, routing_engine):
                pickups.append((i, stops[i], old))
                skip_next = i + 1
            stops[i] = old
            continue
        if i == skip_next or (old is None and stops and stops[-1].is_locked_end()):
            continue
        pickup = BoardingPlanStop(origin, boarding_dict={1: [rid]}, change_nr_pax=prq.nr_pax,
                                  earliest_pickup_time_dict={rid: earliest}, latest_pickup_time_dict={rid: latest},
                                  duration=const_bt)
        stops.insert(i, pickup)
        # Reuse the final prefix only if this is the sole feasible pickup.
        if old is None and not pickups:
            pickup_state = {}
            feasible = work.update_tt_and_check_plan(vehicle, sim_time, routing_engine, end_state=pickup_state)
        else:
            feasible = work.update_tt_and_check_plan(vehicle, sim_time, routing_engine)
        stops.pop(i)
        if feasible:
            pickups.append((i, pickup, None))
        else:
            times = work.get_pax_info(rid)
            if times and times[0] > latest:
                break

    destination, last_arrival, max_ride = prq.get_d_stop_info()
    # Match simple_insert's skip index across successive pickup positions.
    skip_next = -1
    for i, pickup, replaced in pickups:
        if replaced is None:
            stops.insert(i, pickup)
        else:
            stops[i] = pickup
        prefix = pickup_state
        if prefix is None:
            prefix = work.return_intermediary_plan_state(vehicle, sim_time, routing_engine, i)

        for j in range(i + 1, len(stops)):
            old = stops[j]
            merge = destination == old.get_pos() and not old.is_locked_end()
            if merge:
                stops[j] = _merge_stop(old, prq, False, const_bt, add_bt)
            elif j == skip_next:
                continue
            else:
                stops.insert(j, BoardingPlanStop(destination, boarding_dict={-1: [rid]}, change_nr_pax=-prq.nr_pax,
                                                 max_trip_time_dict={rid: max_ride}, duration=const_bt))
            feasible = work.update_tt_and_check_plan(vehicle, sim_time, routing_engine, prefix)
            if feasible:
                if merge:
                    skip_next = j + 1
                yield work
            if merge:
                stops[j] = old
            else:
                stops.pop(j)
            if not feasible:
                times = work.get_pax_info(rid)
                if len(times) > 1 and times[1] > last_arrival:
                    break

        # The native generator tests the tail even when earlier positions were pruned.
        if skip_next != len(stops) and not stops[-1].is_locked_end():
            stops.append(BoardingPlanStop(destination, boarding_dict={-1: [rid]}, change_nr_pax=-prq.nr_pax,
                                          max_trip_time_dict={rid: max_ride}, duration=const_bt))
            if work.update_tt_and_check_plan(vehicle, sim_time, routing_engine, prefix):
                yield work
            stops.pop()
        if replaced is None:
            stops.pop(i)
        else:
            stops[i] = replaced

"""Audit one pre-choice Manhattan event without reading outcomes or running a router."""

from dataclasses import fields
import math

from src.misc.globals import G_PLANSTOP_STATES, G_PRQS_ACC_OFFER, G_PRQS_IN_VEH, G_PRQS_LOCKED, VRL_STATES
from src.observer.fleet_state.FleetState import (
    FleetState, PlanRequestState, PlanStopState, VehiclePlanState, VehicleRequestState,
    VehicleRouteLegState, VehicleState,
)
from src.observer.fleet_state.FleetStateObserver import batch_snapshot_id
from src.observer.request.RequestState import RequestState
from .serialization import BATCH_KEYS


_EVENT_KEYS = {*BATCH_KEYS, "network_version", "fleet_state", "prediction_request_ids",
               "prediction_requests", "reoptimization_request_ids", "reoptimization_requests"}
# Check the schema independently of the writer, including fields deliberately omitted.
_KEYS = {cls: {field.name for field in fields(cls)} for cls in (
    FleetState, PlanRequestState, PlanStopState, VehiclePlanState, VehicleRequestState,
    VehicleRouteLegState, VehicleState, RequestState,
)}
_KEYS[FleetState].remove("routing_state_reference")
_KEYS[VehicleRouteLegState].remove("route")
_KEYS[VehiclePlanState].remove("utility")
_KEYS[PlanRequestState] -= {"offer", "expected_pickup_time", "expected_dropoff_time"}
_SHARED = _KEYS[RequestState] - {"source_snapshot_id"}
_BOARDING = (VRL_STATES.BOARDING.value, VRL_STATES.BOARDING_WITH_CHARGING.value)
_EPS = 1e-6


def _schema(row, cls):
    if row.keys() != _KEYS[cls]:
        raise ValueError(f"Unexpected or missing {cls.__name__} fields {row.keys() ^ _KEYS[cls]}")


def _position(pos, size):
    start, end, progress = pos
    if type(start) is not int or not 0 <= start < size:
        raise ValueError(f"Invalid origin node in {pos}")
    if end is None and progress is None:
        return False
    if type(end) is not int or not 0 <= end < size or type(progress) not in (int, float) or not 0 <= progress <= 1:
        raise ValueError(f"Invalid edge position {pos}")
    return True


def _request(row, rid, tt, distance, factor):
    if (type(rid) is not int or rid != row["rid_struct"] or rid != row["rid"]
            or row["sub_rid_struct"] != rid or row["nr_pax"] <= 0
            or not row["rq_time"] <= row["t_pu_earliest"] <= row["t_pu_latest"]
            or row["max_trip_time"] < 0
            or abs(row["t_pu_latest"] + row["max_trip_time"] - row["t_do_latest"]) > _EPS):
        raise ValueError(f"Invalid request or constraint for {rid}")
    start, end = row["o_pos"], row["d_pos"]
    if start == end or _position(start, len(tt)) or _position(end, len(tt)):
        raise ValueError(f"Expected distinct OD nodes for {rid}")
    od = start[0], end[0]
    travel = float(tt[od]) * factor
    length = float(distance[od])
    if (not math.isfinite(travel) or not math.isfinite(length) or travel < 0 or length < 0
            or abs(row["init_direct_tt"] - travel) > _EPS or abs(row["init_direct_td"] - length) > _EPS):
        raise ValueError(f"Incorrect direct time or distance for {rid}")


def _passengers(rows, active):
    ids = []
    for row in rows:
        _schema(row, VehicleRequestState)
        rid = row["rid_struct"]
        if (rid not in active or row["is_parcel"] or row["nr_pax"] != active[rid]["nr_pax"]
                or row["pu_time"] != active[rid]["pu_time"]):
            raise ValueError(f"Incorrect passenger data for {rid}")
        ids.append(rid)
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate passengers in {ids}")
    return ids


def _activity(vehicle, stops, sim_time, counts):
    legs = vehicle["assigned_route"]
    remaining = vehicle["cl_remaining_time"]
    status = vehicle["status"]
    if status != (legs[0]["status"] if legs else VRL_STATES.IDLE.value):
        raise ValueError("Current status differs from the first route leg")
    if status not in _BOARDING:
        if remaining is not None and status in (VRL_STATES.IDLE.value, VRL_STATES.ROUTE.value,
                                               VRL_STATES.REPOSITION.value):
            raise ValueError("Idle or driving vehicle has remaining stationary time")
        return False
    # Boarding begins before this snapshot. Both the passengers arriving at
    # this stop and the passengers leaving it can still be in the raw list.
    first, leg = stops[0], legs[0]
    if (not leg["started"] or not leg["locked"] or not first["locked"] or first["pos"] != vehicle["pos"]
            or first["started_at"] != vehicle["cl_start_time"] or first["started_at"] > sim_time
            or abs(first["started_at"] - first["planned_arrival_time"]) > _EPS
            or first["planned_departure_time"] < sim_time - _EPS):
        raise ValueError("Inconsistent boarding activity")
    if remaining is not None:
        if remaining < 0 or abs(first["planned_departure_time"] - sim_time - remaining) > _EPS:
            raise ValueError("Inconsistent remaining boarding time")
        counts["remaining_time_values"] += 1
    counts["in_progress"] += 1
    return True


def _stop(stop, plan, active, entering, leaving):
    """Check stop constraints even if the assignment subsequently changes."""
    arrival = stop["planned_arrival_time"]
    departure = stop["planned_departure_time"]
    if arrival > departure or stop["change_nr_pax"] != (
            sum(active[r]["nr_pax"] for r in entering) - sum(active[r]["nr_pax"] for r in leaving)):
        raise ValueError("Invalid stop times or passenger change")
    for group, index, location in ((entering, 0, "o_pos"), (leaving, 1, "d_pos")):
        for rid in group:
            pu, do = plan["pax_info"][rid]
            at = (pu, do)[index]
            # Arrival can precede the start of service at an early stop.
            end = at + (stop["direct_duration"] or 0)
            if stop["direct_earliest_end_time"] is not None:
                end = max(end, stop["direct_earliest_end_time"])
            if (pu > do or at < arrival - _EPS or abs(end - departure) > _EPS
                    or active[rid][location] != stop["pos"]):
                raise ValueError(f"Plan times or location disagree for {rid}")
    for key, source, ids in (("earliest_pickup_time_dict", "t_pu_earliest", entering),
                             ("latest_pickup_time_dict", "t_pu_latest", entering),
                             ("max_trip_time_dict", "max_trip_time", leaving),
                             ("latest_arrival_time_dict", "t_do_latest", leaving)):
        limits = stop[key]
        # Drop-off deadlines are optional per rider. Insertions may share a
        # stop with AM riders whose maximum ride time is the only bound.
        valid_ids = limits.keys() <= set(ids) if key == "latest_arrival_time_dict" else limits.keys() == set(ids)
        if not valid_ids or any(value != active[rid][source] for rid, value in limits.items()):
            raise ValueError(f"Incorrect {key} for {ids}")


def _travel(vehicle, stops, sim_time, tt, factor, edges, counts):
    """Check the current position and every planned arrival on the static network."""
    start, end, progress = vehicle["pos"]
    if end is not None and (start, end) not in edges:
        raise ValueError(f"Unknown directed edge {start} -> {end}")
    previous = sim_time
    for i, stop in enumerate(stops):
        dest = stop["pos"][0]
        if stop["started_at"] is None:
            duration = 0.0
            if end is not None:
                # The occupied edge may be slower than the shortest path between its endpoints.
                duration = (1 - progress) * edges[start, end]
                start = end
                counts["edge_time_checks"] += 1
            else:
                counts["node_time_checks"] += 1
            if start != dest:
                duration += float(tt[start, dest])
            expected = previous + factor * duration
            if not math.isfinite(expected) or abs(expected - stop["planned_arrival_time"]) > _EPS:
                raise ValueError(f"Travel time mismatch at stop {i}, expected arrival {expected}, "
                                 f"found {stop['planned_arrival_time']}")
        start, end = dest, None
        previous = stop["planned_departure_time"]


def _repo_target(vehicle, stops, index, leg_index, sim_time, size):
    """Match the zero-duration marker to its approach and plan stop."""
    legs = vehicle["assigned_route"]
    leg = legs[leg_index]
    if index >= len(stops):
        raise ValueError("Missing plan stop for repositioning target")
    stop = stops[index]
    pos = leg["destination_pos"]
    arrival = stop["planned_arrival_time"]
    if not leg["locked"] and (vehicle["pax"] or len(stops) != 1 or len(legs) != leg_index + 1 or leg_index > 1):
        raise ValueError("An unlocked repositioning target requires an empty vehicle with a single task")
    if (_position(pos, size) or leg["duration"] != 0 or stop["direct_duration"] not in (None, 0)
            or leg["locked"] != stop["locked"] or leg["started"] != (leg_index == 0)
            or not math.isfinite(arrival) or arrival < sim_time - _EPS
            or not math.isfinite(stop["planned_departure_time"]) or abs(stop["planned_departure_time"] - arrival) > _EPS):
        raise ValueError(f"Invalid repositioning target at stop {index}")
    if leg_index == 0:
        # A drive ending exactly on the batch boundary starts the marker,
        # but the next vehicle update consumes it. Only locked stops get started_at.
        if (vehicle["pos"] != pos or vehicle["cl_remaining_time"] != 0
                or abs(vehicle["cl_start_time"] - sim_time) > _EPS or abs(arrival - sim_time) > _EPS
                or stop["started_at"] != (vehicle["cl_start_time"] if leg["locked"] else None)):
            raise ValueError("Inconsistent arrival at repositioning target")
    else:
        if stop["started_at"] is not None:
            raise ValueError("A future repositioning target has already started")
        previous = legs[leg_index - 1]
        if previous["status"] == VRL_STATES.REPOSITION.value:
            if previous["locked"] != leg["locked"]:
                raise ValueError("Inconsistent repositioning lock")
        elif previous["status"] not in _BOARDING or previous["destination_pos"] != pos:
            raise ValueError("Missing drive to repositioning target")


def _vehicle(vehicle, plan, active, sim_time, size, counts):
    _schema(vehicle, VehicleState)
    _schema(plan, VehiclePlanState)
    vid = vehicle["vid"]
    counts["edge_positions"] += _position(vehicle["pos"], size)
    stops = plan["list_plan_stops"]
    riders = plan["pax_info"]
    raw = set(_passengers(vehicle["pax"], active))
    if (plan["vid"] != vid or not raw <= riders.keys() or not riders.keys() <= active.keys()
            or raw != {rid for rid in riders if active[rid]["pu_time"] is not None}):
        raise ValueError("Passenger list differs from plan")
    for rid in raw:
        rq = active[rid]
        if (rq["service_vehicle"] != vid or rq["status"] != G_PRQS_IN_VEH or rq["pu_time"] > sim_time
                or rq["pu_time"] != riders[rid][0]):
            raise ValueError(f"Inconsistent onboard request {rid}")
    activity = _activity(vehicle, stops, sim_time, counts)
    visits = []
    legs = vehicle["assigned_route"]
    for i, leg in enumerate(legs):
        _schema(leg, VehicleRouteLegState)
        status = leg["status"]
        if status in (VRL_STATES.ROUTE.value, VRL_STATES.REPOSITION.value):
            if i + 1 == len(legs) or leg["destination_pos"] != legs[i + 1]["destination_pos"]:
                raise ValueError(f"Incorrect route destination at leg {i}")
            if (status == VRL_STATES.REPOSITION.value) != (legs[i + 1]["status"] == VRL_STATES.REPO_TARGET.value):
                raise ValueError(f"Incorrect repositioning approach at leg {i}")
        groups = leg["rq_dict"]
        if not groups.keys() <= {1, -1}:
            raise ValueError("Invalid route passenger direction")
        if groups.get(1) or groups.get(-1):
            if leg["status"] not in _BOARDING:
                raise ValueError("Passenger activity on a non-boarding leg")
            visits.append((leg["destination_pos"], _passengers(groups.get(1, []), active),
                           _passengers(groups.get(-1, []), active), False))
        elif status == VRL_STATES.REPO_TARGET.value:
            _repo_target(vehicle, stops, len(visits), i, sim_time, size)
            visits.append((leg["destination_pos"], [], [], True))
    if len(visits) != len(stops):
        raise ValueError("Route and plan stop counts differ")
    effective = raw - set(visits[0][2]) if activity else raw
    counts["onboard"] += len(raw)
    counts["effective_passengers"] += sum(active[rid]["nr_pax"] for rid in effective)
    # Start just before the first stop. Undo its already boarded riders and
    # apply both directions exactly once, including same-stop exchanges.
    before = raw - set(visits[0][1]) if activity else raw.copy()
    capacity = vehicle["max_pax"]
    load = sum(active[rid]["nr_pax"] for rid in before)
    if load > capacity or (activity and not set(visits[0][1]) <= raw):
        raise ValueError("Invalid initial occupancy")
    seen = set(before)
    previous = None
    for i, (stop, (pos, entering, leaving, repo)) in enumerate(zip(stops, visits)):
        _schema(stop, PlanStopState)
        arrows = stop["boarding_dict"]
        if (not arrows.keys() <= {1, -1} or stop["pos"] != pos
                or entering != arrows.get(1, []) or leaving != arrows.get(-1, [])
                or (stop["state"] == G_PLANSTOP_STATES.REPO_TARGET.value) != repo
                or (not repo and (stop["started_at"] is not None) != (activity and i == 0))
                or (previous is not None and stop["planned_arrival_time"] < previous - _EPS)):
            raise ValueError(f"Route and plan disagree at stop {i}")
        _stop(stop, plan, active, entering, leaving)
        previous = stop["planned_departure_time"]
        load += stop["change_nr_pax"]
        if not 0 <= load <= capacity or not before.issuperset(leaving) or not seen.isdisjoint(entering):
            raise ValueError(f"Invalid boarding order or capacity at stop {i}")
        before.difference_update(leaving)
        before.update(entering)
        seen.update(entering)
        if entering and leaving:
            counts["exchanges"] += 1
            counts["active_exchanges"] += int(activity and i == 0)
    if before or seen != riders.keys():
        raise ValueError("Missing pickup or drop-off")
    counts["stops"] += len(stops)


def check_event(event, tt, distance, factor, edges=None) -> dict[str, int]:
    """Validate a decoded Manhattan input and return additive counts.

    Supply unscaled matrices and, for vehicle arrival checks, a mapping from
    directed node pairs to unscaled edge times. Onboard counts refer to raw
    request IDs. Effective occupancy uses party sizes after current alightings.
    """
    t = event["sim_time"]
    fleet = event["fleet_state"]
    _schema(fleet, FleetState)
    if (event.keys() != _EVENT_KEYS or event["snapshot_id"] != batch_snapshot_id(event["op_id"], t)
            or any(event[key] != fleet[key] for key in ("sim_time", "snapshot_id", "op_id"))
            or factor <= 0 or not math.isfinite(factor)
            or factor != (1.0 if fleet["travel_time_factor"] is None else fleet["travel_time_factor"])):
        raise ValueError(f"Invalid event schema, clock or network factor at {t}")
    active = fleet["active_plan_requests"]
    vehicles = fleet["vehicles"]
    plans = fleet["vehicle_plans"]
    targets = event["prediction_requests"]
    old = event["reoptimization_requests"]
    counts = dict(plans=len(plans), stops=0, targets=len(targets), old_context=len(old), active_requests=len(active),
                  od_checks=len(targets), edge_positions=0, remaining_time_values=0, exchanges=0, active_exchanges=0,
                  onboard=0, effective_passengers=0, waiting=0, overdue_waiting=0, in_progress=0,
                  edge_time_checks=0, node_time_checks=0)
    for rid, row in active.items():
        _schema(row, PlanRequestState)
        _request(row, rid, tt, distance, factor)
        if row["rq_time"] >= t:
            raise ValueError(f"Premature active request {rid}")
        if row["pu_time"] is None:
            if row["status"] not in (G_PRQS_ACC_OFFER, G_PRQS_LOCKED) or row["service_vehicle"] is not None:
                raise ValueError(f"Invalid waiting request {rid}")
            counts["waiting"] += 1
            counts["overdue_waiting"] += int(row["t_pu_latest"] < t)
    for role, rows in (("prediction", targets), ("reoptimization", old)):
        ids = event[f"{role}_request_ids"]
        if len(set(ids)) != len(rows) or ids != [row["rid_struct"] for row in rows]:
            raise ValueError(f"Invalid {role} IDs at {t}")
        for rid, row in zip(ids, rows):
            _schema(row, RequestState)
            if row["source_snapshot_id"] != batch_snapshot_id(event["op_id"], row["rq_time"]):
                raise ValueError(f"Invalid prediction source for {rid}")
            if role == "prediction":
                if rid in active or row["rq_time"] != t:
                    raise ValueError(f"Invalid prediction target {rid}")
                _request(row, rid, tt, distance, factor)
            elif (rid not in active or active[rid]["pu_time"] is not None
                  or any(row[key] != active[rid][key] for key in _SHARED)):
                raise ValueError(f"Incorrect context or current limits for {rid}")

    assigned = set()
    if len(vehicles) != len(plans):
        raise ValueError(f"Fleet and plan counts differ at {t}")
    for vid, vehicle in enumerate(vehicles):
        try:
            if vehicle["vid"] != vid or vehicle["op_id"] != event["op_id"]:
                raise ValueError("Vehicle order or operator mismatch")
            plan = plans[vid]
            if not assigned.isdisjoint(plan["pax_info"]):
                raise ValueError("Multiple assignments")
            assigned.update(plan["pax_info"])
            _vehicle(vehicle, plan, active, t, len(tt), counts)
            if edges is not None:
                _travel(vehicle, plan["list_plan_stops"], t, tt, factor, edges, counts)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Time {t}, vehicle {vid}: {exc}") from exc
    if assigned != active.keys():
        raise ValueError(f"Missing plan assignments at {t}")
    return counts

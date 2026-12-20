"""Validate fleet snapshots and check what changes during request admission.

The optional consistency check compares the snapshot seen by the admission
callback with the fleet and optimizer inputs used by Alonso-Mora (AM). The
controller checks the registration of new requests separately.
"""
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
import math
from typing import TYPE_CHECKING, Literal, Optional

from src.observer.fleet_state.FleetState import FleetState, PlanRequestState, VehiclePlanState, VehicleState
from src.observer.validation import is_request_id, register_record, validate_data, validate_operator_id

if TYPE_CHECKING:
    from src.observer.fleet_state.FleetStateObserver import FleetStateObserver


@register_record
@dataclass(frozen=True)
class FleetStateCheck:
    """Record the two independently computed digests for a verified batch.

    A skipped check leaves both digests empty. Any mismatch aborts dispatch
    before the optimizer can use the changed inputs.
    """
    snapshot_id: str
    status: Literal["passed", "skipped"]
    fleet_digest: Optional[str] = None
    am_input_digest: Optional[str] = None


class FleetStateConsistencyError(RuntimeError):
    """Report the affected batch without retaining the live fleet."""

    def __init__(self, snapshot_id, message):
        self.snapshot_id = snapshot_id
        super().__init__(f"{snapshot_id} {message}")


def validate_fleet_time(controller, sim_time, snapshot_id):
    """Require the controller and routing clocks to match the snapshot time."""
    if controller.sim_time != sim_time or controller.routing_engine.sim_time != sim_time:
        raise FleetStateConsistencyError(snapshot_id, f"controller.sim_time={controller.sim_time}, "
                                          f"routing_engine.sim_time={controller.routing_engine.sim_time}")


def validate_request_identity(prq):
    """Check the planning key against the subrequest ID or its parent request ID."""
    if type(prq) is not PlanRequestState:
        raise TypeError("Requests must be PlanRequestState value records")
    if not is_request_id(prq.rid_struct) or not is_request_id(prq.rid) or (
        prq.sub_rid_struct is not None and not is_request_id(prq.sub_rid_struct)
    ):
        raise TypeError("Unsupported planning request identity")
    if prq.rid_struct != (prq.sub_rid_struct or prq.rid):
        raise ValueError("Planning request identifiers are inconsistent")


def validate_fleet_context(state, op_id):
    """Check the operator, vehicle-to-plan mapping and active request keys.

    Local extraction already converts nested values, so this check avoids a
    second traversal of every stop and route leg. Return the vehicle IDs for
    callers that also need to check a candidate plan against the snapshot.
    """
    validate_operator_id(op_id)
    if type(state) is not FleetState:
        raise TypeError("Fleet state must be a FleetState value record")
    if type(state.op_id) is not int or state.op_id != op_id:
        raise ValueError("Fleet state operator does not match the expected operator")
    if type(state.sim_time) not in (int, float):
        raise TypeError("Fleet state simulation time must be a number")
    if state.snapshot_id is not None and type(state.snapshot_id) is not str:
        raise TypeError("Fleet state snapshot ID must be a string or None")
    if state.routing_state_reference is not None and type(state.routing_state_reference) is not str:
        raise TypeError("Routing state reference must be a string or None")
    factor = state.travel_time_factor
    if factor is not None and (type(factor) not in (int, float) or not math.isfinite(factor) or factor <= 0):
        raise ValueError("Invalid routing travel time factor")
    if type(state.vehicles) is not list or type(state.vehicle_plans) is not dict:
        raise TypeError("Fleet vehicles and vehicle plans must be a list and a dictionary")
    vehicle_ids = set()
    for vehicle in state.vehicles:
        if type(vehicle) is not VehicleState or type(vehicle.vid) is not int:
            raise TypeError("Fleet vehicles must be VehicleState records with integer IDs")
        if type(vehicle.op_id) is not int or vehicle.op_id != op_id or vehicle.vid in vehicle_ids:
            raise ValueError("Fleet vehicle has a mismatched operator or duplicate ID")
        remaining = vehicle.cl_remaining_time
        if remaining is not None and (type(remaining) not in (int, float)
                                      or not math.isfinite(remaining) or remaining < 0):
            raise ValueError(f"Invalid remaining activity time for vehicle {vehicle.vid}")
        vehicle_ids.add(vehicle.vid)
    if state.vehicle_plans.keys() != vehicle_ids:
        raise ValueError("Fleet vehicle plans must cover exactly the supplied vehicles")
    for vid, plan in state.vehicle_plans.items():
        if type(vid) is not int or type(plan) is not VehiclePlanState or type(plan.vid) is not int or plan.vid != vid:
            raise ValueError("Fleet vehicle plan does not match its vehicle ID")
    if type(state.active_plan_requests) is not dict:
        raise TypeError("Active planning requests must be keyed by request ID")
    for rid, prq in state.active_plan_requests.items():
        validate_request_identity(prq)
        if not is_request_id(rid) or prq.rid_struct != rid:
            raise ValueError("Active planning request does not match its request ID")
    return vehicle_ids


def validate_fleet_state_data(state, op_id):
    """Reject live objects and cycles before copying an externally supplied state."""
    validate_data(state)
    validate_fleet_context(state, op_id)


@dataclass(frozen=True)
class _Reference:
    """Private, one-batch comparison values, unreachable from the callback."""
    state: FleetState
    inputs: dict
    digest: str


def _digest(state, inputs):
    """Fingerprint one read of the fleet and AM inputs for comparison within this run."""
    return sha256(repr((state, inputs)).encode()).hexdigest()


def _check(path, before, after):
    """Identify the first changed nested field, including changes in type or order."""
    if before is after:
        return
    if type(before) is type(after):
        if type(before) in (str, int, float, bool):
            if before != after:
                raise RuntimeError(f"{path} changed: {before!r} -> {after!r}")
            return
        if is_dataclass(before):
            if vars(before).keys() != vars(after).keys():
                raise RuntimeError(f"{path} changed fields: {vars(before).keys() ^ vars(after).keys()}")
            for field in fields(before):
                _check(f"{path}.{field.name}", getattr(before, field.name), getattr(after, field.name))
            return
        if isinstance(before, dict):
            if before.keys() != after.keys():
                raise RuntimeError(f"{path} changed IDs: {before.keys() ^ after.keys()}")
            for key, item in before.items():
                _check(f"{path}[{key!r}]", item, after[key])
            return
        if isinstance(before, (tuple, list)):
            _check(f"{path}.length", len(before), len(after))
            for index, item in enumerate(before):
                label = f"vid={item.vid}" if isinstance(item, VehicleState) else index
                _check(f"{path}[{label}]", item, after[index])
            return
        if before == after:
            return
    raise RuntimeError(f"{path} changed: {before!r} -> {after!r}")


def _check_am_requests(controller):
    """Require AM and FleetControl to share each live PlanRequest, including new ones.

    Equal copies could diverge when a later insertion updates a pickup
    deadline in place.
    """
    active = controller.RPBO_Module.active_requests
    _check("AM.active_requests", controller.rq_dict.keys(), active.keys())
    for rid, prq in controller.rq_dict.items():
        if active[rid] is not prq:
            raise RuntimeError(f"AM.active_requests[{rid!r}] does not share the controller's PlanRequest")


def prepare_consistency_check(observer: "FleetStateObserver", controller, state: FleetState) -> _Reference:
    """Save an independent reference before the callback can see the snapshot.

    The callback receives mutable records and the optimizer retains live
    maps. Copy both here so edits on either side cannot alter the reference.
    """
    try:
        _check_am_requests(controller)
        inputs = deepcopy(observer.extract_batch_inputs(controller))
        return _Reference(deepcopy(state), inputs, _digest(state, inputs))
    except (RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise FleetStateConsistencyError(state.snapshot_id, str(exc)) from exc


def verify_consistency(observer: "FleetStateObserver", controller, state: FleetState,
                       reference: _Reference, admitted_ids) -> FleetStateCheck:
    """Compare both callback and live state to the pre-admission reference.

    Check the public snapshot first, then read the live fleet and AM inputs
    again. Exclude admitted IDs only where registration can add entries.
    Existing plans, assignments and locks must still match in full.
    """
    original = reference.state
    try:
        _check("callback", original, state)
        _check_am_requests(controller)
        live = observer.extract(controller, original.sim_time, admitted_ids)
        _check("fleet", original, live)
        inputs = observer.extract_batch_inputs(controller, admitted_ids)
        _check("AM", reference.inputs, inputs)
        # Field comparisons locate the first mismatch. The digest also captures
        # changes in dictionary iteration order that key equality would miss.
        digest = _digest(live, inputs)
        _check("input digest", reference.digest, digest)
        return FleetStateCheck(original.snapshot_id, "passed", reference.digest, digest)
    except FleetStateConsistencyError:
        raise
    except (RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise FleetStateConsistencyError(original.snapshot_id, str(exc)) from exc


def validate_fleet_check(check: FleetStateCheck, enabled: bool, snapshot_id: str):
    """Reject missing or stale diagnostics and unverified digest pairs."""
    if not isinstance(check, FleetStateCheck) or check.snapshot_id != snapshot_id:
        raise FleetStateConsistencyError(snapshot_id, f"Missing or mismatched fleet check: {check!r}")
    digest = check.fleet_digest
    if enabled:
        valid = (check.status == "passed" and isinstance(digest, str)
                 and digest and digest == check.am_input_digest)
    else:
        valid = check.status == "skipped" and digest is None and check.am_input_digest is None
    if not valid:
        raise FleetStateConsistencyError(snapshot_id, f"Inconsistent fleet check: enabled={enabled}, {check!r}")

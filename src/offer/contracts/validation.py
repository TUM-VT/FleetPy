"""Validate that offer handovers contain only supported data values."""

from dataclasses import fields

from src.offer.contracts.FleetState import (
    FleetState, PlanRequestState, PlanStopState, TravellerOfferState,
    VehiclePlanState, VehicleRequestState, VehicleRouteLegState, VehicleState,
)
from src.offer.contracts.OfferResult import OfferBatchResult, OfferResult, RequestStatus


_RECORD_TYPES = (
    FleetState, PlanRequestState, PlanStopState, TravellerOfferState,
    VehiclePlanState, VehicleRequestState, VehicleRouteLegState, VehicleState,
    OfferBatchResult, OfferResult, RequestStatus,
)
_SCALAR_TYPES = (type(None), bool, int, float, str)


def is_request_id(value):
    """Return whether an identifier retains a supported native ID structure."""
    if type(value) in (int, str):
        return True
    return type(value) is tuple and all(is_request_id(item) for item in value)


def validate_data(value):
    """Reject foreign objects and cycles in an offer handover value tree.

    Accepted records, containers and scalars retain their original ID types.
    Dictionary keys must be supported request-ID-shaped values. This check does
    not validate the operational completeness of a fleet snapshot.
    """
    active = set()

    def visit(item, path):
        item_type = type(item)
        if item_type in _SCALAR_TYPES:
            return
        if item_type not in _RECORD_TYPES and item_type not in (list, tuple, dict):
            raise TypeError(f"Unsupported offer data at {path}: {item_type.__name__}")
        identity = id(item)
        if identity in active:
            raise ValueError(f"Cyclic offer data at {path}")
        active.add(identity)
        try:
            if item_type in _RECORD_TYPES:
                record_fields = fields(item)
                field_names = {record_field.name for record_field in record_fields}
                if set(vars(item)) != field_names:
                    raise TypeError(f"Unexpected or missing offer data fields at {path}")
                for record_field in record_fields:
                    visit(getattr(item, record_field.name), f"{path}.{record_field.name}")
            elif item_type is dict:
                for key, entry in item.items():
                    if not is_request_id(key):
                        raise TypeError(f"Unsupported offer data key at {path}: {type(key).__name__}")
                    visit(entry, f"{path}[{key!r}]")
            else:
                for index, entry in enumerate(item):
                    visit(entry, f"{path}[{index}]")
        finally:
            active.remove(identity)

    visit(value, "data")


def validate_operator_id(op_id):
    """Check the operator identity used by an offer module."""
    if type(op_id) is not int:
        raise TypeError("Operator ID must be an integer")


def validate_fleet_state_data(fleet_state, op_id):
    """Check the data boundary and metadata of a supplied fleet state.

    Individual implementations decide which vehicle and plan details are
    required; this common check does not require a particular state strategy.
    """
    if type(fleet_state) is not FleetState:
        raise TypeError("Fleet state must be a FleetState value record")
    validate_data(fleet_state)
    if type(fleet_state.op_id) is not int or fleet_state.op_id != op_id:
        raise ValueError("Fleet state operator does not match offer module operator")
    if type(fleet_state.sim_time) not in (int, float):
        raise TypeError("Fleet state simulation time must be a number")
    if fleet_state.snapshot_id is not None and type(fleet_state.snapshot_id) is not str:
        raise TypeError("Fleet state snapshot ID must be a string or None")


def validate_request_data(prqs):
    """Check planning request records without imposing a processing policy."""
    prqs = list(prqs)
    if any(type(prq) is not PlanRequestState for prq in prqs):
        raise TypeError("Requests must be PlanRequestState value records")
    validate_data(prqs)
    for prq in prqs:
        if not is_request_id(prq.rid_struct) or not is_request_id(prq.rid) or (
            prq.sub_rid_struct is not None and not is_request_id(prq.sub_rid_struct)
        ):
            raise TypeError("Unsupported planning request identity")
        if prq.rid_struct != (prq.sub_rid_struct or prq.rid):
            raise ValueError("Planning request identifiers are inconsistent")
    return prqs


def validate_request_ids(rid_structs):
    """Return query identifiers as a list, preserving order and ID types."""
    if isinstance(rid_structs, (str, bytes, bytearray)):
        raise TypeError("Request identifiers must be supplied as a sequence of IDs")
    rid_structs = list(rid_structs)
    if any(not is_request_id(rid) for rid in rid_structs):
        raise TypeError("Unsupported planning request identifier")
    return rid_structs


def validate_batch_data(fleet_state, prqs):
    """Validate handover value types and return the requests as a list.

    This check precedes copying so foreign objects cannot enter through nested
    fields. The caller must keep the inputs stable during validation and copy.
    """
    if type(fleet_state) is not FleetState:
        raise TypeError("Fleet state must be a FleetState value record")
    prqs = list(prqs)
    if any(type(prq) is not PlanRequestState for prq in prqs):
        raise TypeError("Requests must be PlanRequestState value records")
    validate_data(fleet_state)
    validate_data(prqs)
    return prqs


def validate_batch_context(fleet_state, prqs, op_id):
    """Check operator, vehicle and request identities within a copied batch."""
    if type(fleet_state.op_id) is not int:
        raise TypeError("Fleet state operator ID must be an integer")
    if type(fleet_state.sim_time) not in (int, float):
        raise TypeError("Fleet state simulation time must be a number")
    if fleet_state.snapshot_id is not None and type(fleet_state.snapshot_id) is not str:
        raise TypeError("Fleet state snapshot ID must be a string or None")
    if fleet_state.op_id != op_id:
        raise ValueError("Fleet state operator does not match offer module operator")
    if type(fleet_state.vehicles) is not list or type(fleet_state.vehicle_plans) is not dict:
        raise TypeError("Fleet vehicles and vehicle plans must be a list and a dictionary")
    vehicle_ids = set()
    for vehicle in fleet_state.vehicles:
        if type(vehicle) is not VehicleState or type(vehicle.vid) is not int:
            raise TypeError("Fleet vehicles must be VehicleState records with integer IDs")
        if type(vehicle.op_id) is not int or vehicle.op_id != op_id or vehicle.vid in vehicle_ids:
            raise ValueError("Fleet vehicle has a mismatched operator or duplicate ID")
        vehicle_ids.add(vehicle.vid)
    if set(fleet_state.vehicle_plans) != vehicle_ids:
        raise ValueError("Fleet vehicle plans must cover exactly the supplied vehicles")
    for vid, plan in fleet_state.vehicle_plans.items():
        if type(vid) is not int or type(plan) is not VehiclePlanState or plan.vid != vid:
            raise ValueError("Fleet vehicle plan does not match its vehicle ID")

    request_ids = [prq.rid_struct for prq in prqs]
    if any(not is_request_id(rid) for rid in request_ids):
        raise TypeError("Unsupported planning request identifier")
    for prq in prqs:
        if not is_request_id(prq.rid) or (
            prq.sub_rid_struct is not None and not is_request_id(prq.sub_rid_struct)
        ):
            raise TypeError("Unsupported planning request identity")
        if prq.rid_struct != (prq.sub_rid_struct or prq.rid):
            raise ValueError("Planning request identifiers are inconsistent")
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("Duplicate planning request identifiers in offer batch")
    return vehicle_ids, request_ids


def validate_offer_result(result, rid_struct, op_id, vehicle_ids=None, require_vehicle_plan=False):
    """Check one result; vehicle plans are optional unless a strategy requires one."""
    if type(result) is not OfferResult or type(result.offer) is not TravellerOfferState:
        raise TypeError("Offer calculation must return an OfferResult with TravellerOfferState")
    validate_data(result)
    if not is_request_id(result.rid_struct) or result.rid_struct != rid_struct:
        raise ValueError("Offer result does not match its planning request")
    if type(result.offer.operator_id) is not int or result.offer.operator_id != op_id:
        raise ValueError("Offer result operator does not match offer module operator")
    if result.offer.offered_waiting_time is not None and type(result.offer.offered_waiting_time) not in (int, float):
        raise TypeError("Offered waiting time must be a number or None")
    if result.snapshot_id is not None and type(result.snapshot_id) is not str:
        raise TypeError("Offer result snapshot ID must be a string or None")
    if result.fleet_state_time is not None and type(result.fleet_state_time) not in (int, float):
        raise TypeError("Offer result fleet state time must be a number or None")
    if result.offer_id is not None and type(result.offer_id) is not str:
        raise TypeError("Offer result ID must be a string or None")
    if result.vehicle_plan is not None and type(result.vehicle_plan) is not VehiclePlanState:
        raise TypeError("Candidate vehicle plan must be a VehiclePlanState value record")
    if result.vehicle_plan is not None and (
        type(result.vehicle_plan.vid) is not int
        or (vehicle_ids is not None and result.vehicle_plan.vid not in vehicle_ids)
    ):
        raise ValueError("Candidate vehicle plan does not belong to the fleet snapshot")
    if require_vehicle_plan and result.offer.offered_waiting_time is not None and result.vehicle_plan is None:
        raise ValueError("A successful offer requires a provisional vehicle plan")


def validate_request_status(request_status, rid_struct):
    """Check a request lifecycle status returned at the module boundary."""
    if type(request_status) is not RequestStatus:
        raise TypeError("Request status must be a RequestStatus value record")
    validate_data(request_status)
    if not is_request_id(request_status.rid_struct) or request_status.rid_struct != rid_struct:
        raise ValueError("Request status does not match its planning request")
    if request_status.status not in ("unknown", "pending", "ready", "failed", "cancelled"):
        raise ValueError("Unsupported request status")
    if request_status.error is not None and type(request_status.error) is not str:
        raise TypeError("Request status error must be a string or None")


def validate_final_vehicle_plans(final_vehicle_plans, vehicle_ids):
    """Check the changed provisional plans returned after a batch."""
    if type(final_vehicle_plans) is not dict:
        raise TypeError("Final vehicle plans must be a dictionary")
    for vid, plan in final_vehicle_plans.items():
        if type(vid) is not int or type(plan) is not VehiclePlanState:
            raise TypeError("Final vehicle plans must map integer IDs to VehiclePlanState records")
        if type(plan.vid) is not int or plan.vid != vid:
            raise ValueError("Final vehicle plan ID does not match its dictionary key")
        if vid not in vehicle_ids:
            raise ValueError("Final vehicle plan does not belong to the fleet snapshot")
    validate_data(final_vehicle_plans)

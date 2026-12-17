"""Check the records that enter and leave an offer calculation.

The public interface validates values before copying them. A strategy can
also require a candidate plan and check it against the fleet it used.
"""

from src.observer.fleet_state.FleetState import TravellerOfferState, VehiclePlanState
from src.observer.fleet_state.validation import validate_request_identity
from src.observer.offer.OfferResult import OfferResult, RequestStatus
from src.observer.validation import is_request_id, validate_data


def validate_request_data(prqs):
    """Validate the whole group before a strategy can process its first request.

    Materializing once preserves the supplied order and lets duplicate IDs
    fail before a later request can overwrite an earlier result.
    """
    prqs = list(prqs)
    validate_data(prqs)
    seen = set()
    for prq in prqs:
        validate_request_identity(prq)
        if prq.rid_struct in seen:
            raise ValueError("Duplicate planning request identifier")
        seen.add(prq.rid_struct)
    return prqs


def validate_offer_result(result, rid_struct, op_id, vehicle_ids=None, require_vehicle_plan=False):
    """Check a result against the request and operator that produced it.

    A strategy with the original snapshot can supply its vehicle IDs here.
    A rejection needs no candidate plan even if successful offers require one.
    """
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
    """Match the status to the queried ID and keep failure details serializable."""
    if type(request_status) is not RequestStatus:
        raise TypeError("Request status must be a RequestStatus value record")
    validate_data(request_status)
    if not is_request_id(request_status.rid_struct) or request_status.rid_struct != rid_struct:
        raise ValueError("Request status does not match its planning request")
    if request_status.status not in ("unknown", "pending", "ready", "failed", "cancelled"):
        raise ValueError("Unsupported request status")
    if request_status.error is not None and type(request_status.error) is not str:
        raise TypeError("Request status error must be a string or None")

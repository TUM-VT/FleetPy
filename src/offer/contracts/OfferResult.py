"""Data records returned by the offer module."""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from src.offer.contracts.FleetState import DataValue, RequestId, TravellerOfferState, VehiclePlanState


@dataclass
class OfferResult:
    """The offer and candidate plan produced for one planning request.

    ``offer.offered_waiting_time`` is None for a service rejection. A rejection
    reason, when available, is stored in the offer's additional parameters
    under ``rejection_reason``. The candidate plan is a provisional value
    record, not an assignment to a live vehicle. ``snapshot_id`` and
    ``fleet_state_time`` identify the input state used for the result when
    applicable; neither establishes freshness. ``offer_id`` is an optional
    result identifier, whose generation is defined by the implementation.
    """

    rid_struct: RequestId
    offer: TravellerOfferState
    vehicle_plan: Optional[VehiclePlanState] = None
    additional_information: Dict[str, DataValue] = field(default_factory=dict)
    snapshot_id: Optional[str] = None
    fleet_state_time: Optional[float] = None
    offer_id: Optional[str] = None


@dataclass
class RequestStatus:
    """Lifecycle status of a request, independent of a service rejection.

    ``ready`` includes both successful offers and service rejections. ``failed``
    represents a technical failure; ``error`` is optional data, not an exception
    object. Cancellation support is implementation-dependent.
    """

    rid_struct: RequestId
    status: Literal["unknown", "pending", "ready", "failed", "cancelled"]
    error: Optional[str] = None


@dataclass
class OfferBatchResult:
    """Results and changed provisional plans for one fleet-state snapshot.

    Results follow the input request order. Final plans assume that all
    successful offers remain provisionally included; they do not represent
    assignments or user decisions.
    """

    op_id: int
    sim_time: float
    snapshot_id: Optional[str]
    offer_results: List[OfferResult]
    final_vehicle_plans: Dict[int, VehiclePlanState]

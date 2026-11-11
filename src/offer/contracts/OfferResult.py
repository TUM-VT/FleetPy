"""Data records returned by the offer module."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.offer.contracts.FleetState import DataValue, RequestId, TravellerOfferState, VehiclePlanState


@dataclass
class OfferResult:
    """The offer and candidate plan produced for one planning request.

    ``offer.offered_waiting_time`` is None for a service rejection. A rejection
    reason, when available, is stored in the offer's additional parameters
    under ``rejection_reason``. The candidate plan is a provisional value
    record, not an assignment to a live vehicle.
    """

    rid_struct: RequestId
    offer: TravellerOfferState
    vehicle_plan: Optional[VehiclePlanState] = None
    additional_information: Dict[str, DataValue] = field(default_factory=dict)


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

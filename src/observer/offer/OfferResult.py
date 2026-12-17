"""Represent a published offer and the progress of a calculation.

Callers can query the status of a request before any result is available.
"""

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional

from src.observer.fleet_state.FleetState import DataValue, RequestId, TravellerOfferState, VehiclePlanState
from src.observer.validation import register_record


@register_record
@dataclass
class OfferResult:
    """The offer and candidate plan produced for one planning request.

    ``offer.offered_waiting_time`` is None for a service rejection. A rejection
    reason, when available, is stored in the offer's additional parameters
    under ``rejection_reason``. The candidate plan describes how the strategy
    estimated this request's service. Only FleetControl assigns a live plan,
    which may use another vehicle or different pickup and drop-off times.

    ``snapshot_id`` and ``fleet_state_time`` identify the source of a quote.
    Checking whether that state is still current is a separate operation.
    The implementation may assign an ``offer_id`` to identify the result.
    """

    rid_struct: RequestId
    offer: TravellerOfferState
    vehicle_plan: Optional[VehiclePlanState] = None
    additional_information: Dict[str, DataValue] = field(default_factory=dict)
    snapshot_id: Optional[str] = None
    fleet_state_time: Optional[float] = None
    offer_id: Optional[str] = None


@register_record
@dataclass
class RequestStatus:
    """Lifecycle status of a request, independent of a service rejection.

    ``ready`` includes both successful offers and service rejections. ``failed``
    represents a technical failure. Its optional ``error`` field stores text
    so an exception object cannot cross the observation boundary. Cancellation
    support is implementation-dependent.
    """

    rid_struct: RequestId
    status: Literal["unknown", "pending", "ready", "failed", "cancelled"]
    error: Optional[str] = None

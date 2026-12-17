"""Link dispatch decisions to the fleet snapshot taken before admission.

The controller records planned assignments here. Actual pickup and drop-off
times become available later as the simulation executes the routes.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.observer.fleet_state.FleetState import RequestId
from src.observer.validation import register_record


@register_record
@dataclass
class InsertionResult:
    """Describe one successful insertion into the current vehicle plan.

    The planned pickup becomes the request's absolute pickup deadline.
    The pickup order reflects this vehicle immediately after the insertion.
    The retry flag identifies a second search without the operator's wait
    limit. It stays false when the first search already used unlimited wait.
    """
    rid: RequestId
    vid: int
    pickup_deadline: float
    retried_without_wait: bool
    pickup_order: Tuple[RequestId, ...]


@register_record
@dataclass
class BatchResult:
    """Summarize one completed batch independently of live vehicle plans.

    ``admitted`` contains this batch's new requests. Both assignment maps
    include existing commitments. The controller copies ``am_assignments``
    before the first insertion and fills ``assignments`` once every admitted
    request has a vehicle. The insertion list preserves the order of commits.
    """
    snapshot_id: str
    admitted: Tuple[RequestId, ...]
    am_assignments: Dict[RequestId, int]
    insertions: List[InsertionResult]
    assignments: Dict[RequestId, int]

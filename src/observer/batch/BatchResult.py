"""Link dispatch decisions to the fleet snapshot taken before admission.

The controller records planned assignments here. Actual pickup and drop-off
times become available later as the simulation executes the routes.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.observer.fleet_state.FleetState import RequestId
from src.observer.validation import register_record


@register_record
@dataclass
class InsertionResult:
    """Describe one successful insertion into the current vehicle plan.

    The deadline is the later of the original deadline and planned pickup.
    The pickup order reflects this vehicle immediately after the insertion.
    The first feasible search level is original, configured or unlimited_wait.
    The retry flag is true when removing the operator wait limit widened the
    successful search. Older records may lack the search level.
    """
    rid: RequestId
    vid: int
    pickup_deadline: float
    retried_without_wait: bool
    pickup_order: Tuple[RequestId, ...]
    search_level: Optional[str] = None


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

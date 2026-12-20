"""Detached request inputs for a single pre-choice fleet snapshot."""

from dataclasses import dataclass
from typing import Optional, Tuple

from src.observer.fleet_state.FleetState import FleetState, PlanRequestState, RequestId
from src.observer.validation import register_record


@register_record
@dataclass(frozen=True)
class RequestState:
    """Original trial limits for a target, or current limits for a waiting trip.

    The first prediction identifies the source of the trip across batches.
    Offer prices, candidate plans and decisions never enter these records.
    """

    rid_struct: RequestId
    rid: RequestId
    sub_rid_struct: Optional[RequestId]
    source_snapshot_id: str
    rq_time: float
    o_pos: tuple
    d_pos: tuple
    nr_pax: int
    init_direct_tt: float
    init_direct_td: float
    t_pu_earliest: float
    t_pu_latest: float
    t_do_latest: float
    max_trip_time: float
    walking_time_start: float
    walking_time_end: float

    @classmethod
    def from_plan_request(cls, prq: PlanRequestState, source_snapshot_id: str):
        """Project the immutable fields of an already detached planning request."""
        return cls(prq.rid_struct, prq.rid, prq.sub_rid_struct, source_snapshot_id,
                   prq.rq_time, prq.o_pos, prq.d_pos, prq.nr_pax, prq.init_direct_tt, prq.init_direct_td,
                   prq.t_pu_earliest, prq.t_pu_latest, prq.t_do_latest, prq.max_trip_time,
                   prq.walking_time_start, prq.walking_time_end)


@register_record
@dataclass(frozen=True)
class RequestBatch:
    """Read-only view of one admission snapshot and its ordered request groups.

    Share the detached FleetState captured by the controller. Its nested
    containers must be treated as read-only. new_request_ids is for auditing
    only. Rejected inquiries have no request row.
    """

    fleet_state: FleetState
    new_request_ids: Tuple[RequestId, ...]
    prediction_requests: Tuple[RequestState, ...]
    reoptimization_requests: Tuple[RequestState, ...]

    @property
    def snapshot_id(self):
        return self.fleet_state.snapshot_id

    @property
    def prediction_request_ids(self):
        return tuple(rq.rid_struct for rq in self.prediction_requests)

    @property
    def reoptimization_request_ids(self):
        return tuple(rq.rid_struct for rq in self.reoptimization_requests)

"""Collect each new target once and retain its origin across subsequent batches."""

import math

from src.misc.globals import G_PRQS_ACC_OFFER, G_PRQS_LOCKED
from src.observer.ObserverBase import ObserverBase
from src.observer.fleet_state.FleetStateObserver import batch_snapshot_id
from src.observer.fleet_state.validation import validate_request_identity
from src.observer.request.RequestState import RequestBatch, RequestState
from src.observer.validation import validate_request_ids


class RequestObserver(ObserverBase):
    """One observer per operator and run, starting before the first admission.

    Only the ID-to-source index survives across calls. No live requests, AM
    maps, offers or previous fleet snapshots are held by this observer.
    """

    def __init__(self):
        self._sources = {}

    def waiting_requests(self, state, waiting_ids, eligible_ids):
        """Select old requests before trial creation, in fleet request order."""
        waiting = {rid for rid, prq in state.active_plan_requests.items() if prq.pu_time is None}
        if waiting != set(waiting_ids):
            raise ValueError(f"Demand and fleet waiting requests disagree at {state.snapshot_id}")
        rows = []
        for rid, prq in state.active_plan_requests.items():
            if rid not in waiting or rid not in eligible_ids:
                continue
            if prq.status not in (G_PRQS_ACC_OFFER, G_PRQS_LOCKED) or prq.service_vehicle is not None:
                raise ValueError(f"Invalid waiting request {rid} at {state.snapshot_id}")
            if rid not in self._sources:
                raise ValueError(f"Missing first prediction for waiting request {rid} at {state.snapshot_id}")
            rows.append(RequestState.from_plan_request(prq, self._sources[rid]))
        return tuple(rows)

    def observe(self, state, new_ids, trials, prediction_ids, waiting):
        """Record first occurrences only after the complete batch passes validation."""
        batch = super().observe(state, new_ids, trials, prediction_ids, waiting)
        for rid in batch.prediction_request_ids:
            self._sources[rid] = batch.snapshot_id
        return batch

    def extract(self, state, new_ids, trials, prediction_ids, waiting) -> RequestBatch:
        """Filter the pre-preview copies after the broker has checked every reply."""
        arrivals = tuple(validate_request_ids(new_ids))
        if any(rid in self._sources for rid in arrivals):
            raise ValueError(f"Previously predicted arrival at {state.snapshot_id}")
        if tuple(trials) != arrivals:
            raise ValueError(f"Trial request order or coverage differs at {state.snapshot_id}")
        targets = []
        for rid in validate_request_ids(prediction_ids):
            if rid not in trials:
                raise ValueError(f"Unknown prediction request {rid} at {state.snapshot_id}")
            prq = trials[rid]
            validate_request_identity(prq)
            if prq.rid_struct != rid:
                raise ValueError(f"Mismatched trial request {rid} at {state.snapshot_id}")
            targets.append(RequestState.from_plan_request(prq, state.snapshot_id))
        return RequestBatch(state, arrivals, tuple(targets), tuple(waiting))

    def validate(self, observation: RequestBatch):
        """Check membership, ordering, source links and prediction-time bounds."""
        state = observation.fleet_state
        snapshot_id = observation.snapshot_id
        if snapshot_id != batch_snapshot_id(state.op_id, state.sim_time):
            raise ValueError(f"Invalid request snapshot {snapshot_id}")
        arrivals = observation.new_request_ids
        new = set(arrivals)
        if len(new) != len(arrivals) or any(rid in state.active_plan_requests for rid in new):
            raise ValueError(f"Duplicate or already active arrival at {snapshot_id}")
        targets = observation.prediction_request_ids
        target_ids = set(targets)
        if targets != tuple(rid for rid in arrivals if rid in target_ids):
            raise ValueError(f"Prediction requests must follow arrival order at {snapshot_id}")
        old = observation.reoptimization_request_ids
        if len(set(old)) != len(old) or any(rid not in state.active_plan_requests for rid in old):
            raise ValueError(f"Invalid reoptimization requests at {snapshot_id}")
        for rows in (observation.prediction_requests, observation.reoptimization_requests):
            for row in rows:
                source = snapshot_id if row.rid_struct in target_ids else self._sources.get(row.rid_struct)
                if not source or row.source_snapshot_id != source:
                    raise ValueError(f"Invalid first prediction for {row.rid_struct} at {snapshot_id}")
                self._validate_attributes(row, state.sim_time)

    @staticmethod
    def _validate_attributes(row, sim_time):
        """Keep valid zero times and negative remaining pickup budgets."""
        values = (row.rq_time, row.init_direct_tt, row.init_direct_td, row.t_pu_earliest,
                  row.t_pu_latest, row.t_do_latest, row.max_trip_time, row.walking_time_start,
                  row.walking_time_end, row.nr_pax)
        if (not all(math.isfinite(v) for v in values) or row.rq_time > sim_time or row.nr_pax <= 0
                or row.init_direct_tt < 0 or row.init_direct_td < 0 or row.max_trip_time < 0):
            raise ValueError(f"Invalid request attributes for {row.rid_struct} at {sim_time}")

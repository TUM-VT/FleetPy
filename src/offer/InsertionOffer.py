"""Quote each arrival independently against the same pre-admission fleet."""

from collections.abc import Mapping
from copy import deepcopy
import math

from src.fleetctrl.planning.PlanRequest import LARGE_INT, PlanRequest
from src.fleetctrl.pooling.immediate.PreviewRouting import PreviewRouting
from src.misc.globals import (
    G_OFFER_REJECTION_REASON, G_OP_ADD_CDT, G_OP_CONST_BT, G_OP_DYN_P_M,
    G_OP_FARE_B, G_OP_FARE_D, G_OP_FARE_MIN, G_OP_FARE_T, G_OP_MAX_CDT,
    G_OP_MAX_DTF, G_OP_MAX_WT, G_OP_MIN_DTW, G_OP_MIN_WT, REJECTION_REASON,
)
from src.observer.fleet_state.FleetState import TravellerOfferState, VehiclePlanState
from src.observer.fleet_state.FleetStateObserver import batch_snapshot_id, extract_plan_request
from src.observer.offer.OfferResult import OfferResult, RequestStatus
from src.observer.offer.validation import validate_offer_result
from src.observer.validation import is_request_id
from src.offer.OfferBase import OfferBase


INPUT_PARAMETERS_InsertionOffer = {
    "doc": "Independent insertion estimates before batch assignment with static fares.",
    "inherit": "OfferBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [G_OP_MIN_WT, G_OP_MAX_WT, G_OP_MAX_DTF, G_OP_MAX_CDT, G_OP_ADD_CDT,
                                  G_OP_MIN_DTW, G_OP_CONST_BT, G_OP_FARE_B, G_OP_FARE_D, G_OP_FARE_T, G_OP_FARE_MIN],
    "mandatory_modules": [],
    "optional_modules": [],
}


class InsertionOffer(OfferBase):
    """Run synchronously inside one operator's admission callback.

    The caller supplies the arrivals and the batch's preview query. Only
    detached results and statuses remain available until the next batch.
    Passenger decisions and registration belong to the caller.
    """

    def __init__(self, op_id, operator_attributes, routing_engine):
        super().__init__(op_id)
        if operator_attributes.get(G_OP_DYN_P_M):
            raise ValueError("InsertionOffer requires static pricing")
        self._routing = PreviewRouting(routing_engine)
        # Match the original PlanRequest constructed on registration. An
        # operator's post-assignment relaxation policy has no role here.
        self._request_parameters = dict(
            min_wait_time=operator_attributes.get(G_OP_MIN_WT, 0),
            max_wait_time=operator_attributes.get(G_OP_MAX_WT, LARGE_INT),
            max_detour_time_factor=operator_attributes.get(G_OP_MAX_DTF),
            max_constant_detour_time=operator_attributes.get(G_OP_MAX_CDT),
            add_constant_detour_time=operator_attributes.get(G_OP_ADD_CDT),
            min_detour_time_window=operator_attributes.get(G_OP_MIN_DTW),
            boarding_time=operator_attributes.get(G_OP_CONST_BT, 0),
        )
        self.base_fare = operator_attributes.get(G_OP_FARE_B, 0)
        self.dist_fare = operator_attributes.get(G_OP_FARE_D, 0)
        self.time_fare = operator_attributes.get(G_OP_FARE_T, 0)
        self.min_fare = operator_attributes.get(G_OP_FARE_MIN, 0)
        self._sim_time = None
        self._snapshot_id = None
        self._trials = None
        self._preview = None
        self._statuses = {}
        self._results = {}

    def _receive_fleet_state(self, fleet_state):
        raise RuntimeError("InsertionOffer needs receive_local_batch with a live preview query")

    def _receive_requests(self, prqs, sim_time):
        raise RuntimeError("InsertionOffer needs receive_local_batch with a live preview query")

    def receive_local_batch(self, sim_time, snapshot_id, arrivals, preview):
        """Prepare private requests from Demand's ordered (ID, traveller) pairs."""
        if self._trials is not None:
            raise RuntimeError("Cannot replace an unfinished insertion batch")
        if type(sim_time) not in (int, float) or not math.isfinite(sim_time):
            raise ValueError("Invalid insertion batch time")
        if self._sim_time is not None and sim_time <= self._sim_time:
            raise RuntimeError(f"Duplicate or stale insertion batch at {sim_time}")
        if snapshot_id != batch_snapshot_id(self.op_id, sim_time):
            raise ValueError(f"Unexpected snapshot {snapshot_id} for operator {self.op_id} at {sim_time}")
        if not callable(preview):
            raise TypeError("InsertionOffer requires a preview query")

        requests = {}
        pairs = arrivals.items() if isinstance(arrivals, Mapping) else arrivals
        for rid, rq in pairs:
            if not is_request_id(rid) or rid != rq.get_rid_struct() or rid in requests:
                raise ValueError(f"Duplicate or mismatched arrival ID {rid}")
            requests[rid] = rq

        self._sim_time, self._snapshot_id = sim_time, snapshot_id
        self._results = {}
        self._statuses = {rid: RequestStatus(rid, "pending") for rid in requests}
        try:
            self._trials = {rid: PlanRequest(rq, self._routing, **self._request_parameters)
                            for rid, rq in requests.items()}
        except Exception as exc:
            self._fail_batch(exc)
            raise
        self._preview = preview

    def get_trial_request_states(self):
        """Detach original constraints before the first preview consumes the batch."""
        if self._trials is None or self._preview is None:
            raise RuntimeError("Trial requests are available only before insertion preview")
        return {rid: extract_plan_request(prq) for rid, prq in self._trials.items()}

    def time_trigger(self, sim_time):
        """Publish the complete batch atomically, including ordinary rejections."""
        if self._preview is None or sim_time != self._sim_time:
            raise RuntimeError(f"No pending insertion batch at {sim_time}")
        # Consume the query once, including for an empty batch or a failed search.
        preview, self._preview = self._preview, None
        try:
            results = {}
            for rid, trial in self._trials.items():
                candidate = preview(sim_time, self._snapshot_id, trial)
                result = self._make_offer(trial, candidate)
                validate_offer_result(result, rid, self.op_id, require_vehicle_plan=True)
                results[rid] = result
            self._results = results
            self._statuses = {rid: RequestStatus(rid, "ready") for rid in results}
        except Exception as exc:
            self._fail_batch(exc)
            raise
        finally:
            self._trials = None

    def _fail_batch(self, exc):
        """Keep a diagnostic without retaining an exception or partial results."""
        error = f"{type(exc).__name__}: {exc}"
        self._statuses = {rid: RequestStatus(rid, "failed", error) for rid in self._statuses}

    def _make_offer(self, trial, candidate):
        """Use pickup and drop-off times from the trial and the static direct fare."""
        rid = trial.get_rid_struct()
        plan = None
        info = {}
        if candidate is None:
            reason = REJECTION_REASON.NO_VEHICLE_AVAILABLE.display_name
            offer = TravellerOfferState(rid, self.op_id, None, None, None, {G_OFFER_REJECTION_REASON: reason})
        else:
            vid, plan, delta = candidate
            if (type(plan) is not VehiclePlanState or plan.vid != vid or not plan.feasible
                    or not plan.structural_feasible or not math.isfinite(delta)):
                raise ValueError(f"Invalid candidate for request {rid} on vehicle {vid}")
            visits = [(direction, stop.pos) for stop in plan.list_plan_stops
                      for direction, riders in stop.boarding_dict.items() for rider in riders if rider == rid]
            if visits != [(1, trial.o_pos), (-1, trial.d_pos)] or len(plan.pax_info.get(rid, ())) != 2:
                raise ValueError(f"Invalid pickup or drop-off for request {rid}")
            pickup, dropoff = plan.pax_info[rid]
            wait, ride = float(pickup - trial.rq_time), float(dropoff - pickup)
            fare = (self.base_fare + trial.init_direct_td * self.dist_fare
                    + trial.init_direct_tt * self.time_fare) * trial.nr_pax
            if not all(map(math.isfinite, (wait, ride, fare))) or wait < 0 or ride < 0:
                raise ValueError(f"Invalid offer values for request {rid}")
            offer = TravellerOfferState(rid, self.op_id, wait, ride, int(max(fare, self.min_fare)), {})
            info["delta_cfv"] = float(delta)
        return OfferResult(rid, offer, plan, info, self._snapshot_id, self._sim_time, f"{self._snapshot_id}:{rid!r}")

    def get_offer_summaries(self, snapshot_id):
        """Copy the published quotes and candidate vehicle IDs without copying plans."""
        if self._snapshot_id != snapshot_id or self._trials is not None or any(
                status.status != "ready" for status in self._statuses.values()):
            raise RuntimeError(f"No complete insertion offers for {snapshot_id}")
        return {rid: (deepcopy(result.offer), result.vehicle_plan.vid if result.vehicle_plan is not None else None)
                for rid, result in self._results.items()}

    def _collect_offers(self, rid_structs=None):
        ids = self._results if rid_structs is None else rid_structs
        return [self._results[rid] for rid in ids if rid in self._results]

    def _get_request_status(self, rid_struct):
        return self._statuses.get(rid_struct, RequestStatus(rid_struct, "unknown"))

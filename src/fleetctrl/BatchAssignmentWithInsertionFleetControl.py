"""Assign every admitted request in its first batch, even if pickup occurs later.

Follow _call_time_trigger_request_batch for the full sequence. Admission sees
one snapshot of the fleet (F_t) and registers only the new requests it accepts
(N_t). Alonso-Mora (AM) then optimises those requests alongside existing work.
Each new request left unassigned by AM is inserted into the latest live plans.
The resulting pickup deadline also constrains subsequent batches.
"""
from collections import Counter, deque
from copy import copy
import logging
import math
from threading import get_ident

import numpy as np

from src.fleetctrl.RidePoolingBatchOptimizationFleetControlBase import RidePoolingBatchOptimizationFleetControlBase
from src.fleetctrl.planning.PlanRequest import LARGE_INT, PlanRequest
from src.fleetctrl.planning.VehiclePlan import PlanStop, VehiclePlan
from src.fleetctrl.pooling.batch.AlonsoMora.misc import getRTVkeyFromVehPlan
from src.fleetctrl.pooling.immediate.PreviewRouting import PreviewRouting
from src.fleetctrl.pooling.immediate.insertion import find_best_insertion, insert_prq_in_selected_veh_list
from src.misc.config import decode_config_str
from src.misc.globals import (
    G_NR_OPERATORS, G_OP_CONSTRAINT_RELAXATION, G_OP_LOCK_VID, G_OP_LOCK_VID_TIME,
    G_OP_MAX_DTF, G_OP_MAX_WT, G_OP_MAX_WT_2, G_OP_OFF_TW, G_OP_VR_CTRL_F, G_PLANSTOP_STATES, G_PRQS_ACC_OFFER,
    G_RA_REOPT_TS, G_RA_RP_BATCH_OPT, G_SIM_START_TIME, G_SIM_TIME_STEP, G_SLAVE_CPU,
    G_VERIFY_FLEET_STATE_CONSISTENCY, VRL_STATES,
)
from src.observer.batch.BatchResult import BatchResult, InsertionResult
from src.observer.fleet_state import validation as fleet_validation
from src.observer.fleet_state.FleetStateObserver import FleetStateObserver, extract_vehicle_plan

LOG = logging.getLogger(__name__)

INPUT_PARAMETERS_BatchAssignmentWithInsertionFleetControl = {
    "doc": "Validate the AM assignment, then insert every remaining admitted request into the latest plans.",
    "inherit": "RidePoolingBatchOptimizationFleetControlBase",
    "input_parameters_mandatory": [G_OP_CONSTRAINT_RELAXATION],
    "input_parameters_optional": [G_VERIFY_FLEET_STATE_CONSISTENCY],
    "mandatory_modules": [],
    "optional_modules": [],
}


class BatchAssignmentWithInsertionFleetControl(RidePoolingBatchOptimizationFleetControlBase):
    """Single-operator immediate service with a synchronous pre-AM admission callback."""

    def __init__(self, op_id, operator_attributes, list_vehicles, routing_engine, zone_system,
                 scenario_parameters, dir_names, op_charge_depot_infra=None, list_pub_charging_infra=None):
        # Every admission must have a matching AM run at the same simulation time.
        step = operator_attributes[G_RA_REOPT_TS]
        if (step <= 0 or step != scenario_parameters[G_SIM_TIME_STEP]
                or scenario_parameters[G_SIM_START_TIME] % step):
            raise ValueError("Admission requires aligned simulation and optimisation steps")
        if (scenario_parameters[G_NR_OPERATORS] != 1 or scenario_parameters[G_SLAVE_CPU] != 1
                or operator_attributes.get(G_RA_RP_BATCH_OPT, "AlonsoMora") != "AlonsoMora"):
            raise ValueError("Same-batch insertion currently requires one operator and single-core AlonsoMora")
        if operator_attributes.get(G_OP_LOCK_VID) or any(operator_attributes.get(k) is not None
                for k in (G_OP_MAX_WT_2, G_OP_OFF_TW, G_OP_LOCK_VID_TIME)):
            raise ValueError("Disable second offers, offer windows and automatic vehicle locking")
        # The operator chooses the insertion policy. The scenario independently
        # controls how thoroughly we check the fleet state before solving.
        self.relaxation = self._parse_relaxation(operator_attributes)
        verify = scenario_parameters.get(G_VERIFY_FLEET_STATE_CONSISTENCY)
        if verify is not None and not isinstance(verify, (bool, np.bool_)):
            raise ValueError(f"{G_VERIFY_FLEET_STATE_CONSISTENCY} must be a boolean, got {verify!r}")
        self.verify_fleet_state_consistency = bool(verify)
        self.fleet_state_observer = FleetStateObserver()
        super().__init__(op_id, operator_attributes, list_vehicles, routing_engine, zone_system,
                         scenario_parameters, dir_names, op_charge_depot_infra, list_pub_charging_infra or [])
        # Keep the original search for objectives with different plan or routing semantics.
        self._use_idle_insertion = operator_attributes[G_OP_VR_CTRL_F]["func_key"] == "distance_and_user_times_with_walk"
        # Only the configured read-only objective may see borrowed vehicle and request data.
        self._preview_objective = self.vr_ctrl_f if self._use_idle_insertion else None
        self._admission_callback = None
        self._admitting = False
        self._preview_context = None
        self._previewing = False
        self._booking_thread = None
        self._last_trigger = None
        self._request_limits = {}
        self.last_batch = None
        self.last_fleet_check = None

    @staticmethod
    def _parse_relaxation(attributes):
        """CSV values arrive as dictionaries. YAML also permits the compact string form."""
        policy = attributes.get(G_OP_CONSTRAINT_RELAXATION)
        if isinstance(policy, str):
            policy = decode_config_str(policy)
        keys = {"waiting": G_OP_MAX_WT, "detour": G_OP_MAX_DTF}
        if not isinstance(policy, dict) or not policy or not policy.keys() <= keys.keys():
            raise ValueError(f"Invalid {G_OP_CONSTRAINT_RELAXATION}: {policy!r}")
        # A finite value replaces the original limit in the same units.
        # A missing key leaves that constraint unchanged at the configured level.
        for name, value in policy.items():
            if value == "unlimited":
                continue
            original = attributes.get(keys[name])
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or original is None or value < original):
                raise ValueError(f"Invalid or tighter {name} limit: {value!r} (original {original!r})")
        return dict(policy)

    def time_trigger(self, simulation_time, admit_new_requests=None):
        """Run the normal operator prelude and postlude exactly once.

        The callback receives the shared snapshot, registers admitted requests via
        the broker, and returns their IDs. An empty batch still optimises old work.
        """
        if self._admitting:
            raise RuntimeError("Nested time trigger during admission")
        if self._last_trigger is not None and simulation_time <= self._last_trigger:
            raise RuntimeError(f"Duplicate or out-of-order time trigger at {simulation_time}")
        self._last_trigger = simulation_time
        self._admission_callback = admit_new_requests
        self.last_batch = None
        self.last_fleet_check = None
        try:
            # The base trigger handles network updates and reservation releases
            # before our batch hook, then runs tasks such as repositioning afterwards.
            super().time_trigger(simulation_time)
        finally:
            # Discard the callback and temporary limits even if this batch fails.
            self._admission_callback = None
            self._request_limits.clear()

    def _check_preview_context(self, sim_time, snapshot_id):
        if self._preview_context != (sim_time, snapshot_id, get_ident()) or self._previewing or self.new_requests:
            raise RuntimeError(f"Insertion preview unavailable for {snapshot_id} at {sim_time}")
        fleet_validation.validate_fleet_time(self, sim_time, snapshot_id)

    def get_optimizable_request_ids(self):
        """Return a detached set of IDs eligible for global vehicle assignment.

        Use the base request for AM vehicle locks, including locks to vehicle
        zero. The incremental computation queue omits many eligible old trips.
        """
        am = self.RPBO_Module
        return frozenset(rid for rid in am.active_requests
                         if am.rid_to_consider_for_global_optimisation.get(rid) is not None
                         and am._get_associated_baserid(rid) not in am.r2v_locked)

    def preview_insertion(self, sim_time, snapshot_id, trial_prq):
        """Try one original request against the fleet before the first registration.

        Return (vehicle ID, detached plan, incremental cost) or None if no
        feasible insertion exists. No trial is registered, relaxed or committed.
        Only the synchronous admission callback can use this query.
        """
        self._check_preview_context(sim_time, snapshot_id)
        if type(trial_prq) is not PlanRequest:
            raise TypeError("Insertion preview requires a native PlanRequest")
        rid = trial_prq.get_rid_struct()
        if rid in self.rq_dict:
            raise RuntimeError(f"Cannot preview registered request {rid}")

        self._previewing = True
        try:
            if self._preview_objective is None or self.vr_ctrl_f is not self._preview_objective:
                raise ValueError("Insertion preview requires the original distance_and_user_times_with_walk objective")
            candidate = self._find_insertion(sim_time, trial_prq)
            if candidate is None:
                return None
            vid, plan, delta = candidate
            if (vid not in self.veh_plans or plan.vid != vid or not math.isfinite(delta)
                    or plan.pax_info.keys() != self.veh_plans[vid].pax_info.keys() | {rid}):
                raise RuntimeError(f"Invalid insertion preview for {rid} on vehicle {vid}")
            # Native copies can retain the baseline utility and share old
            # boarding lists. Only the detached winner leaves the controller.
            value = extract_vehicle_plan(plan)
            value.utility = None
            return vid, value, float(delta)
        except Exception:
            self._preview_context = None
            raise
        finally:
            self._previewing = False

    def close_insertion_preview(self, sim_time, snapshot_id):
        """End all searches before the broker delivers the first passenger offer."""
        self._check_preview_context(sim_time, snapshot_id)
        self._preview_context = None
        self._booking_thread = get_ident()

    def register_accepted_request(self, rq, sim_time):
        """Commit to service while leaving the new request unassigned for AM."""
        if self._booking_thread != get_ident():
            raise RuntimeError(f"Booking outside the admission callback at {sim_time}")
        self.user_request(rq, sim_time)
        # user_confirms_booking would also require an AM assignment immediately.
        # Only installing an AM or insertion plan should set_request_assigned.
        self.rq_dict[rq.get_rid_struct()].set_service_accepted()

    def user_request(self, rq, sim_time):
        """Register one immediate request while the admission callback is active."""
        rid = rq.get_rid_struct()
        if not self._admitting or self._previewing or sim_time != self.sim_time or rid in self.rq_dict:
            raise RuntimeError(f"Unexpected or duplicate admission of {rid} at {sim_time}")
        if self._booking_thread is not None:
            # Stage 1 may still supply pre-admitted IDs. Once the broker closes
            # preview, every registration needs the passenger's accepted quote.
            offer = rq.return_offer(self.op_id)
            if (self._booking_thread != get_ident() or rq.get_chosen_operator() != self.op_id
                    or offer is None or offer.service_declined()
                    or offer.traveler_id != rid or offer.operator_id != self.op_id):
                raise RuntimeError(f"Request {rid} has no accepted initial offer")
        self._preview_context = None
        super().user_request(rq, sim_time)
        prq = self.rq_dict.get(rid)
        if prq is None or prq.get_reservation_flag() or prq.get_current_offer() is not None:
            raise RuntimeError(f"Invalid immediate request {rid} passed admission at {sim_time}")
        # Per-request hard limits are independent of operator-defined service limits.
        self._request_limits[rid] = (rq.latest_start_time, rq.max_trip_time)

    def assign_vehicle_plan(self, *args, **kwargs):
        # All new requests must see the same fleet, regardless of admission order.
        if self._admitting:
            raise RuntimeError(f"Plan assignment during admission at {self.sim_time}")
        return super().assign_vehicle_plan(*args, **kwargs)

    def _call_time_trigger_request_batch(self, simulation_time):
        """Run admission, AM and sequential insertion before publishing the batch result."""
        if simulation_time % self.optimisation_time_step:
            return
        self.sim_time = simulation_time

        # 1. Capture F_t once for admission. Only verification needs an independent
        # reference against which to compare the callback's snapshot and live state.
        observer = self.fleet_state_observer
        state = observer.observe(self, simulation_time)
        snapshot_id = state.snapshot_id
        reference = None
        if self.verify_fleet_state_consistency:
            reference = fleet_validation.prepare_consistency_check(observer, self, state)

        # 2. Remember outstanding commitments separately from this batch's N_t.
        # The callback may register new requests, but must leave existing plans intact.
        old = set(self.rq_dict)
        self._admitting = True
        self._preview_context = (simulation_time, snapshot_id, get_ident())
        try:
            admitted = tuple(self._admission_callback(state)) if self._admission_callback else ()
            if self._booking_thread is not None:
                for rid in self.new_requests:
                    if self.rq_dict[rid].status != G_PRQS_ACC_OFFER:
                        raise RuntimeError(f"Missing service acceptance for {rid} at {simulation_time}")
        finally:
            self._preview_context = None
            self._booking_thread = None
            self._admitting = False

        # 3. Check membership in both request databases even when the full
        # fleet comparison is off. Only N_t may enter AM as unassigned work.
        new = set(admitted)
        am = self.RPBO_Module
        if (len(new) != len(admitted) or new & old or new != set(self.new_requests)
                or set(self.rq_dict) != old | new or set(am.active_requests) != old | new
                or set(am.new_requests) != new or not new <= am.requests_to_compute.keys()
                or set(am.unassigned_requests) != new or not new <= am.rid_to_consider_for_global_optimisation.keys()):
            raise RuntimeError(f"Admission mismatch at {simulation_time}: expected {admitted}, "
                               f"registered {list(self.new_requests)}, AM unassigned {list(am.unassigned_requests)}")
        if reference is not None:
            fleet_check = fleet_validation.verify_consistency(observer, self, state, reference, new)
            del reference
        else:
            if (state.snapshot_id != snapshot_id or state.op_id != self.op_id or state.sim_time != simulation_time
                    or self.sim_time != simulation_time or self.routing_engine.sim_time != simulation_time
                    or any(am.active_requests[rid] is not prq for rid, prq in self.rq_dict.items())):
                raise RuntimeError(f"Invalid admission context for {snapshot_id}")
            fleet_check = fleet_validation.FleetStateCheck(snapshot_id, "skipped")

        # 4. AM reads live vehicles, so no fleet update may intervene here.
        # Use the native AM solution once. Only the new requests it leaves
        # unassigned enter the insertion queue below.
        super()._call_time_trigger_request_batch(simulation_time)

        # 5. Preserve the AM result before insertion changes the assignments.
        # Process only unassigned new requests, oldest first with a stable ID tie-break.
        assigned = self._check_assignments(old)
        result = BatchResult(snapshot_id, admitted, assigned.copy(), [], {})
        queue = deque(sorted(new - assigned.keys(), key=lambda rid: (self.rq_dict[rid].rq_time, rid)))
        while queue:
            rid = queue[0]
            prq = self.rq_dict[rid]
            # Compare costs across the entire fleet within the first feasible level.
            for trial, level in self._insertion_trials(prq):
                candidate = self._find_insertion(simulation_time, trial)
                if candidate is not None:
                    break
            else:
                # An admitted request cannot be dropped or deferred to the next batch.
                raise RuntimeError(f"No feasible insertion at {simulation_time} for {rid}, "
                                   f"snapshot={result.snapshot_id}, queue={list(queue)}, "
                                   f"policy={self.relaxation}, plans={list(map(str, self.veh_plans.values()))}")
            vid, plan, _ = candidate
            # Commit and check before advancing the queue. The next search must
            # see this rider's stops and pickup deadline on the updated vehicle.
            self._commit_insertion(trial, vid, plan)
            assigned = self._check_assignments(assigned.keys() | {rid})
            pickups = tuple(r for stop in plan.list_plan_stops for r in stop.get_list_boarding_rids())
            result.insertions.append(InsertionResult(rid, vid, float(prq.t_pu_latest), level == "unlimited_wait",
                                                     pickups, search_level=level))
            queue.popleft()

        # 6. Publish only a complete assignment, including batches with no new demand.
        if assigned.keys() != old | new:
            raise RuntimeError(f"Unfinished batch at {simulation_time}: {assigned}")
        result.assignments = assigned
        self.last_batch, self.last_fleet_check = result, fleet_check

    def _insertion_trials(self, prq: PlanRequest):
        """Widen only the queue head's limits, skipping equivalent searches."""
        yield copy(prq), "original"

        configured = self._relax_request_constraints(prq)
        wider_wait = configured.t_pu_latest > prq.t_pu_latest
        unlimited = self.relaxation.get("waiting") == "unlimited"
        if wider_wait or configured.max_trip_time > prq.max_trip_time:
            yield configured, "unlimited_wait" if unlimited and wider_wait else "configured"

        # Keep the configured detour policy and any passenger-specific limits.
        if not unlimited and configured.t_pu_latest < LARGE_INT:
            fallback = self._relax_request_constraints(prq, unlimited_wait=True)
            if fallback.t_pu_latest > configured.t_pu_latest:
                LOG.warning("Retrying %s without the operator waiting limit at %s", prq.get_rid_struct(), self.sim_time)
                yield fallback, "unlimited_wait"

    def _relax_request_constraints(self, prq: PlanRequest, unlimited_wait=False) -> PlanRequest:
        """Modify only a trial request. Recompute the dependent drop-off bound too."""
        trial = copy(prq)
        latest, max_ride = self._request_limits[prq.get_rid_struct()]
        wait = "unlimited" if unlimited_wait else self.relaxation.get("waiting")
        if wait is not None:
            limit = LARGE_INT if wait == "unlimited" else prq.t_pu_earliest + wait
            trial.set_new_pickup_time_constraint(limit if latest is None else min(limit, latest))
        # With waiting:unlimited alone, the original ride-time limit still applies.
        detour = self.relaxation.get("detour")
        if detour is not None and max_ride is None:
            if detour == "unlimited":
                trial.set_new_max_trip_time(LARGE_INT)
            else:
                trial.compute_new_max_trip_time(self.routing_engine, self.const_bt, detour,
                                               self.add_cdt, self.min_dtw, self.max_cdt)
                if trial.max_trip_time < prq.max_trip_time:
                    raise ValueError("Detour policy would reduce the current maximum ride time")
        # The pickup setter alone does not refresh latest drop-off = latest pickup + max ride.
        trial.set_new_max_trip_time(trial.max_trip_time)
        return trial

    def _can_insert_directly(self, vehicle, plan):
        """Only a genuinely idle vehicle has exactly one pickup/drop-off ordering."""
        vid = vehicle.vid
        return (type(plan) is VehiclePlan and plan.vid == vid and vehicle.status == VRL_STATES.IDLE
                and not vehicle.pax and not vehicle.assigned_route and not plan.list_plan_stops and not plan.pax_info
                and self.RPBO_Module.current_assignments.get(vid) is None and not self.RPBO_Module.v2r_locked.get(vid))

    def _idle_insertion(self, vehicle, plan, trial, simulation_time, routing_engine, requests, score):
        """Check the sole two-stop candidate once on a private copy of the empty plan."""
        baseline = plan.get_utility()
        if baseline is None:
            baseline = score(simulation_time, vehicle, plan, requests, routing_engine)
            plan.set_utility(baseline)

        rid = trial.get_rid_struct()
        origin, earliest, latest = trial.get_o_stop_info()
        destination, _, max_ride = trial.get_d_stop_info()
        # Match the copied boarding stops returned by simple_insert. Each stop
        # owns its constraint dictionaries, including those filled at commit.
        plan.list_plan_stops = [
            PlanStop(origin, boarding_dict={1: [rid]}, change_nr_pax=trial.nr_pax, duration=self.const_bt,
                     earliest_pickup_time_dict={rid: earliest}, latest_pickup_time_dict={rid: latest},
                     max_trip_time_dict={}, latest_arrival_time_dict={}, planstop_state=G_PLANSTOP_STATES.BOARDING),
            PlanStop(destination, boarding_dict={-1: [rid]}, change_nr_pax=-trial.nr_pax, duration=self.const_bt,
                     earliest_pickup_time_dict={}, latest_pickup_time_dict={}, max_trip_time_dict={rid: max_ride},
                     latest_arrival_time_dict={}, planstop_state=G_PLANSTOP_STATES.BOARDING),
        ]
        # VehiclePlan checks both legs, including capacity, SOC and boarding time.
        if not plan.update_tt_and_check_plan(vehicle, simulation_time, routing_engine):
            return None
        return vehicle.vid, plan, score(simulation_time, vehicle, plan, requests, routing_engine) - baseline

    def _preview_score(self, sim_time, vehicle, plan, requests, routing):
        """Catch numerical errors before the search discards non-finite costs."""
        value = self._preview_objective(sim_time, vehicle, plan, requests, routing)
        baseline = plan.get_utility()
        if not math.isfinite(value) or (baseline is not None and not math.isfinite(value - baseline)):
            raise ValueError(f"Non-finite preview score for vehicle {vehicle.vid}")
        return value

    def _find_insertion(self, simulation_time, trial):
        """Search all vehicles, including pickup and direct service at the end of a plan."""
        # Use the caller's trial limits. Only post-AM insertion relaxes them.
        # The insertion routine may cache utilities on the plans it evaluates.
        requests = self.rq_dict.copy()
        requests[trial.get_rid_struct()] = trial
        use_direct = self._use_idle_insertion and type(trial) is PlanRequest
        routing = PreviewRouting(self.routing_engine) if self._previewing else self.routing_engine

        # Both search paths use VehiclePlan's time windows. A second check
        # against unrounded request times would discard native candidates.
        score = self._preview_score if self._previewing else self.vr_ctrl_f

        # Re-evaluate eligibility after every commit. A vehicle used by the
        # previous insertion must now compete with its updated sequence of stops.
        options, remaining = [], []
        use_best_only = use_direct
        for vehicle in self.sim_vehicles:
            plan = self.veh_plans[vehicle.vid]
            if self._previewing:
                if (type(plan) is not VehiclePlan or "copy" in vars(plan)
                        or any(type(stop).copy is not PlanStop.copy or "copy" in vars(stop)
                               for stop in plan.list_plan_stops)):
                    raise TypeError("Insertion preview requires standard plan and stop copies")
                if plan.utility is not None and not math.isfinite(plan.utility):
                    raise ValueError(f"Non-finite baseline utility for vehicle {vehicle.vid}")
            if use_direct and self._can_insert_directly(vehicle, plan):
                option = self._idle_insertion(vehicle, plan.copy(), trial, simulation_time, routing, requests, score)
                if option is not None:
                    options.append(option)
            else:
                remaining.append(vehicle)
                # The fast path assumes ordinary copy and cost semantics.
                # Use the original group search if any vehicle needs special handling.
                if use_best_only and (
                        type(plan) is not VehiclePlan
                        or (plan.utility is not None and not math.isfinite(plan.utility))
                        or any(type(stop).copy is not PlanStop.copy or stop.is_infeasible_locked()
                               for stop in plan.list_plan_stops)):
                    use_best_only = False
        if remaining and use_best_only:
            best = find_best_insertion(remaining, self.veh_plans, trial, score, routing, requests,
                                       simulation_time, self.const_bt, self.add_bt)
            if best is not None:
                options.append(best)
        elif remaining:
            # The helper caches utility on its input, so it needs a private
            # plan. Native PlanStop.copy() resets temporary infeasibility locks.
            # Restore them only on this input so simple_insert skips the same
            # pickup positions as it would on the live plan. Its candidates
            # and subsequent AM copies keep FleetPy's normal lock behaviour.
            plans = {}
            for vehicle in remaining:
                source = self.veh_plans[vehicle.vid]
                private = source.copy()
                for stop, duplicate in zip(source.list_plan_stops, private.list_plan_stops):
                    if stop.is_infeasible_locked():
                        duplicate.set_infeasible_locked(True)
                plans[vehicle.vid] = private
            options.extend(insert_prq_in_selected_veh_list(
                remaining, plans, trial, score, routing, requests, simulation_time,
                self.const_bt, self.add_bt, force_feasible_assignment=True))
        # Service is required even if it increases cost. Both groups compete
        # on incremental cost with the same deterministic vehicle-ID tie break.
        return min((option for option in options if math.isfinite(option[2])),
                   key=lambda item: (item[2], item[0]), default=None)

    def _commit_insertion(self, trial, vid, plan):
        """Install the final bounds in the request, both stops and the optimizer."""
        rid = trial.get_rid_struct()
        prq = self.rq_dict[rid]
        vehicle = self.sim_vehicles[vid]
        # Recompute the candidate on the current vehicle and account for
        # every existing rider before changing the live request.
        expected = self.veh_plans[vid].pax_info.keys() | {rid}
        if plan.vid != vid or not plan.update_tt_and_check_plan(vehicle, self.sim_time, self.routing_engine):
            raise RuntimeError(f"Infeasible insertion of {rid} in vehicle {vid} at {self.sim_time}")
        actual = self._plan_assignments({vid: plan}, expected)
        if actual.keys() != expected:
            raise RuntimeError(f"Unexpected passengers for vehicle {vid}: {actual.keys() ^ expected}")

        # A replacement search backend might have used a wider trial window.
        # Check only the new request here, using PlanStop's rounding before
        # replacing the temporary bounds with the final service limits.
        pu, do = plan.get_pax_info(rid)
        if not (math.floor(trial.t_pu_earliest) <= pu <= math.ceil(trial.t_pu_latest)
                and do <= math.ceil(pu + trial.max_trip_time) and do <= math.ceil(trial.t_do_latest)):
            raise RuntimeError(f"Insertion of {rid} exceeds its trial window at {self.sim_time}")

        max_trip = prq.max_trip_time
        if "detour" in self.relaxation:
            max_trip = max(max_trip, do - pu)
        # Keep the original pickup slack for later AM batches. A late
        # insertion extends the deadline only as far as its planned pickup.
        deadline = max(prq.t_pu_latest, pu)
        # Test the final bounds before updating the request shared with AM.
        final = copy(prq)
        final.set_new_pickup_time_constraint(deadline)
        final.set_new_max_trip_time(max_trip)
        for stop in plan.list_plan_stops:
            if rid in stop.get_list_boarding_rids():
                stop.update_rid_boarding_time_constraints(rid, new_latest_pickup_time=deadline)
            if rid in stop.get_list_alighting_rids():
                stop.update_rid_alighting_time_constraints(rid, max_trip, final.t_do_latest)
        plan.set_utility(None)
        if not plan.update_tt_and_check_plan(vehicle, self.sim_time, self.routing_engine):
            raise RuntimeError(f"Invalid insertion of {rid} in vehicle {vid} at {self.sim_time}")
        prq.set_new_pickup_time_constraint(deadline)
        prq.set_new_max_trip_time(max_trip)
        # Invalidate old RV/RTV and request-pair caches before external assignment.
        # Re-adding a 'new' request here would double-process an immediate boarding.
        am = self.RPBO_Module
        am.register_change_in_time_constraints(rid, prq, assigned_vid=None)
        am._delRRcons(rid)
        # AM has already solved this batch. Mark the new plan as external so
        # its vehicle's feasible trips are rebuilt in the next optimisation.
        self.assign_vehicle_plan(vehicle, plan, self.sim_time)
        if vid not in am.external_assignments or vid not in am.rebuild_rtv:
            raise RuntimeError(f"AM did not register the external plan for vehicle {vid}")

    def _set_new_assignments(self):
        """Check that the AM solution covers all commitments before writing any plan."""
        # A travel-time update can leave the assigned route structurally valid
        # even when a promised time is no longer reachable. Let FleetPy retain
        # that route and lock its affected stops during installation. Replaying
        # or filtering it here could strand an already committed passenger.
        proposed = {veh.vid: self.RPBO_Module.get_optimisation_solution(veh.vid)
                    for veh in self.sim_vehicles}
        self._plan_assignments(proposed, self.rid_to_assigned_vid.keys())
        super()._set_new_assignments()

    def _plan_assignments(self, plans, required):
        """Recover the request-to-vehicle map from stops and check all required riders."""
        assignments = {}
        for vid, plan in plans.items():
            if plan is None:
                continue
            if not plan.is_structural_feasible():
                raise RuntimeError(f"Route inconsistent with vehicle {vid} at {self.sim_time}")
            stops = plan.list_plan_stops
            if not plan.is_feasible():
                # FleetPy uses one flag for missed times, overload and low
                # charge. A retained late route must still fit the vehicle.
                # Read the evaluated stops without rerouting or changing AM.
                vehicle = self.sim_vehicles[vid]
                pax = vehicle.get_nr_pax_without_currently_boarding()
                parcels = vehicle.get_nr_parcels_without_currently_boarding()
                for stop in stops:
                    pax += stop.get_change_nr_pax()
                    parcels += stop.get_change_nr_parcels()
                    if pax > vehicle.max_pax or parcels > vehicle.max_parcels:
                        raise RuntimeError(f"Capacity exceeded on vehicle {vid} at {self.sim_time}")
                    arrival_soc, _ = stop.get_planned_arrival_and_departure_soc()
                    if arrival_soc is not None and arrival_soc < 0:
                        raise RuntimeError(f"Insufficient charge on vehicle {vid} at {self.sim_time}")
            # Every rider still needs one drop-off. Counting stops also catches
            # duplicate visits that a set of passenger IDs would hide.
            boarding = Counter(rid for ps in stops for rid in ps.get_list_boarding_rids())
            alighting = Counter(rid for ps in stops for rid in ps.get_list_alighting_rids())
            if alighting.keys() != plan.pax_info.keys() or not boarding.keys() <= alighting.keys():
                raise RuntimeError(f"Stop and passenger mismatch on vehicle {vid} at {self.sim_time}")
            for rid, count in alighting.items():
                prq = self.rq_dict[rid]
                # Check that both events exist in order. Even a delayed route
                # must have usable passenger times for assignment and reporting.
                times = plan.pax_info[rid]
                if len(times) != 2 or not all(map(math.isfinite, times)) or times[0] > times[1]:
                    raise RuntimeError(f"Invalid pickup/drop-off for {rid} on vehicle {vid}: {times}")
                if count != 1 or rid in assignments:
                    raise RuntimeError(f"Duplicate assignment of {rid} at {self.sim_time}")
                # Waiting riders can change vehicles. Onboard riders must keep
                # their vehicle, even while their locked boarding stop is in progress.
                if prq.pu_time is None:
                    if boarding[rid] != 1:
                        raise RuntimeError(f"Missing or duplicate pickup for {rid}")
                elif prq.service_vehicle != vid or (boarding[rid] and not (
                        boarding[rid] == 1 and stops[0].is_locked() and rid in stops[0].get_list_boarding_rids())):
                    raise RuntimeError(f"Invalid assignment for onboard passenger {rid}")
                assignments[rid] = vid
        missing = required - assignments.keys()
        if missing:
            raise RuntimeError(f"Lost commitments at {self.sim_time}: {missing}")
        return assignments

    def _check_assignments(self, required):
        """Cross-check installed plans against FleetControl, AM and the routes vehicles execute."""
        am = self.RPBO_Module
        # Inspect the entire fleet after every write. Only skip rebuilding stop
        # counts and route sequences when all sources agree the plan is empty.
        # Recompute this set each time so a change on another vehicle is visible.
        plans_to_check = {}
        for vid, plan in self.veh_plans.items():
            if (plan.vid == vid and len(plan.list_plan_stops) == 0 and len(plan.pax_info) == 0
                    and len(self.sim_vehicles[vid].assigned_route) == 0 and am.current_assignments.get(vid) is None):
                continue
            plans_to_check[vid] = plan

        # Keep the required IDs and both assignment maps global, even for an
        # entirely idle fleet. A missing rider must still fail validation.
        assignments = self._plan_assignments(plans_to_check, required)
        if assignments != self.rid_to_assigned_vid or assignments.keys() & am.unassigned_requests.keys():
            raise RuntimeError(f"Assignment maps disagree at {self.sim_time}: {assignments}")
        for vid, plan in plans_to_check.items():
            if am.current_assignments.get(vid) != getRTVkeyFromVehPlan(plan):
                raise RuntimeError(f"AM plan mismatch for vehicle {vid} at {self.sim_time}")
            # Route legs and plan stops have different shapes. Compare the ordered
            # pickup (+1) and drop-off (-1) sequences separately.
            route = self.sim_vehicles[vid].assigned_route
            for direction in (1, -1):
                planned = [rid for stop in plan.list_plan_stops for rid in stop.boarding_dict.get(direction, [])]
                actual = [rq.get_rid_struct() for leg in route for rq in leg.rq_dict.get(direction, [])]
                if planned != actual:
                    raise RuntimeError(f"Vehicle route mismatch for {vid} at {self.sim_time}: {planned} vs {actual}")
        return assignments

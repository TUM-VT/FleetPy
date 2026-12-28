"""Handle initial offers and passenger decisions before batch optimization."""

from collections.abc import Mapping
import math

from src.broker.BrokerBasic import BrokerBasic
from src.misc.globals import G_OBSERVE_REQUESTS, G_OFFER_REJECTION_REASON, REJECTION_REASON
from src.observer.fleet_state.FleetStateObserver import batch_snapshot_id
from src.observer.fleet_state.validation import validate_fleet_context
from src.observer.offer.validation import validate_offer_result
from src.observer.request.RequestObserver import RequestObserver
from src.observer.validation import is_request_id
from src.simulation.Offers import Rejection, TravellerOffer


INPUT_PARAMETERS_DecoupledOfferBroker = {
    "doc": "Collect initial offers, decide once and register only accepted passengers before AM.",
    "inherit": BrokerBasic,
    "input_parameters_mandatory": ["demand", "scenario_parameters", "offer_module"],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": [],
}

_REJECTION_REASONS = {reason.display_name: reason for reason in REJECTION_REASON}


class DecoupledOfferBroker(BrokerBasic):
    """Single-operator admission with one synchronous choice per valid quote.

    Network, vehicle and boarding events still use BrokerBasic. The only
    entry point for new arrivals is admit_batch inside the pre-AM callback.
    last_decisions records the operator ID for a booking, -1 for a passenger
    declining a quote, and None when the operator offered no service.
    """

    def __init__(self, n_amod_op, amod_operators, demand, scenario_parameters, offer_module):
        super().__init__(n_amod_op, amod_operators)
        if n_amod_op != 1 or len(amod_operators) != 1:
            raise ValueError("DecoupledOfferBroker requires a single operator")
        self.operator = amod_operators[0]
        if self.operator.op_id != 0 or offer_module.op_id != self.operator.op_id:
            raise ValueError("The controller and offer module must both serve operator 0")
        self.demand = demand
        self.scenario_parameters = scenario_parameters
        self.offer_module = offer_module
        self.last_snapshot_id = None
        self.last_decisions = {}
        self.request_observer = RequestObserver() if scenario_parameters.get(G_OBSERVE_REQUESTS) else None
        self.last_request_batch = None

    def admit_batch(self, sim_time, arrivals, state):
        """Return accepted IDs in arrival order for the controller's current solve."""
        self.last_request_batch = None
        op = self.operator
        vehicle_ids = validate_fleet_context(state, op.op_id)
        if state.sim_time != sim_time or state.snapshot_id != batch_snapshot_id(op.op_id, sim_time):
            raise ValueError(f"Unexpected admission snapshot {state.snapshot_id} at {sim_time}")

        # A missing or duplicate arrival must fail before any passenger sees an offer.
        requests = {}
        pairs = arrivals.items() if isinstance(arrivals, Mapping) else arrivals
        for rid, rq in pairs:
            if (not is_request_id(rid) or rid != rq.get_rid_struct() or rid in requests
                    or rid in state.active_plan_requests or rid in self.demand.waiting_rq
                    or self.demand.undecided_rq.get(rid) is not rq or self.demand.rq_db.get(rid) is not rq):
                raise ValueError(f"Unexpected or duplicate arrival {rid} at {sim_time}")
            requests[rid] = rq
        if requests.keys() != self.demand.undecided_rq.keys():
            raise RuntimeError(f"Incomplete arrival batch at {sim_time}")

        waiting = set(self.demand.waiting_rq)
        observer = self.request_observer
        if observer is None:
            offers = self._initial_offers(requests, state, vehicle_ids)
        else:
            arrivals = tuple(requests)
            old = observer.waiting_requests(state, waiting, op.get_optimizable_request_ids())
            trials = {}
            offers = self._initial_offers(requests, state, vehicle_ids, trial_states=trials)
        op.close_insertion_preview(sim_time, state.snapshot_id)
        if observer is not None:
            # Pass only membership, never a quote, candidate vehicle or passenger decision.
            targets = tuple(rid for rid in arrivals if not offers[rid].service_declined())
            self.last_request_batch = observer.observe(state, arrivals, trials, targets, old)

        # Finish every decision before registering even the first passenger.
        decisions = {}
        for rid, rq in requests.items():
            offer = offers[rid]
            rq.receive_offer(op.op_id, offer, sim_time)
            if offer.service_declined():
                decisions[rid] = None
                continue
            choice = rq.choose_offer(self.scenario_parameters, sim_time)
            if type(choice) is not int or choice not in (-1, op.op_id):
                raise RuntimeError(f"Unresolved or invalid passenger choice {choice!r} for {rid} at {sim_time}")
            decisions[rid] = choice

        accepted = []
        for rid, choice in decisions.items():
            if choice == op.op_id:
                rq = requests[rid]
                rq.fare = offers[rid].fare
                self.demand.mark_waiting(rid, op.op_id, sim_time)
                op.register_accepted_request(rq, sim_time)
                accepted.append(rid)
            else:
                if (choice is None and offers[rid].get(G_OFFER_REJECTION_REASON)
                        == REJECTION_REASON.NO_VEHICLE_AVAILABLE.display_name):
                    op.register_initial_rejection(rid, sim_time)
                self.demand.finish_unbooked(rid, sim_time, choice)

        if self.demand.undecided_rq or self.demand.waiting_rq.keys() != waiting.union(accepted):
            raise RuntimeError(f"Waiting requests disagree with bookings at {sim_time}")
        if self.request_observer is not None and op.verify_fleet_state_consistency:
            # Check the live optimizer after registration, before dispatch.
            # A passenger who declined a valid quote remains a prediction target.
            expected = set(accepted).union(self.last_request_batch.reoptimization_request_ids)
            eligible = op.get_optimizable_request_ids()
            if eligible != expected:
                raise RuntimeError(f"AM request eligibility changed at {state.snapshot_id}: {eligible ^ expected}")
        self.last_snapshot_id = state.snapshot_id
        self.last_decisions = decisions
        return tuple(accepted)

    def _initial_offers(self, requests, state, vehicle_ids, *, trial_states=None):
        """Optionally copy original limits, then validate every reply before delivery."""
        module = self.offer_module
        module.receive_local_batch(state.sim_time, state.snapshot_id, requests, self.operator.preview_insertion)
        if trial_states is not None:
            trial_states.update(module.get_trial_request_states())
        module.time_trigger(state.sim_time)
        for rid in requests:
            status = module.get_request_status(rid)
            if status.rid_struct != rid or status.status != "ready":
                raise RuntimeError(f"Initial offer for {rid} is {status.status}: {status.error}")

        offers = {}
        for result in module.collect_offers():
            rid = result.rid_struct
            if rid not in requests or rid in offers:
                raise ValueError(f"Unexpected or duplicate initial offer for {rid}")
            validate_offer_result(result, rid, self.operator.op_id, vehicle_ids, require_vehicle_plan=True)
            if (result.snapshot_id != state.snapshot_id or result.fleet_state_time != state.sim_time
                    or not is_request_id(result.offer.traveler_id) or result.offer.traveler_id != rid
                    or (result.vehicle_plan is not None and rid not in result.vehicle_plan.pax_info)):
                raise ValueError(f"Initial offer for {rid} does not match {state.snapshot_id}")
            offers[rid] = self._traveller_offer(result)
        if offers.keys() != requests.keys():
            raise RuntimeError(f"Missing initial offers for {requests.keys() - offers.keys()}")
        return offers

    @staticmethod
    def _traveller_offer(result):
        """Keep a passenger refusal distinct from an operator rejection."""
        offer = result.offer
        rid, op_id = result.rid_struct, offer.operator_id
        params = offer.additional_offer_parameters
        wait, ride, fare = offer.offered_waiting_time, offer.offered_driving_time, offer.fare
        if wait is None:
            reason = params.get(G_OFFER_REJECTION_REASON)
            if (ride is not None or fare is not None or result.vehicle_plan is not None
                    or reason is not None and reason not in _REJECTION_REASONS):
                raise ValueError(f"Invalid initial rejection for {rid}")
            return Rejection(rid, op_id, _REJECTION_REASONS.get(reason))
        if (G_OFFER_REJECTION_REASON in params
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in (wait, ride, fare))):
            raise ValueError(f"Invalid initial offer for {rid}")
        return TravellerOffer(rid, op_id, wait, ride, fare, params)

    # Prevent legacy step implementations from registering arrivals before
    # a choice, asking for a second offer or cancelling a committed booking.
    def _unsupported_booking_call(self, *args, **kwargs):
        raise RuntimeError("DecoupledOfferBroker handles bookings only through admit_batch")

    inform_request = _unsupported_booking_call
    collect_offers = _unsupported_booking_call
    inform_user_booking = _unsupported_booking_call
    inform_user_leaving_system = _unsupported_booking_call
    inform_waiting_request_cancellations = _unsupported_booking_call

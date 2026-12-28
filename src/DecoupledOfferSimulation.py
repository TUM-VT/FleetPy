"""Run independent initial offers and one batch assignment per simulation step."""

import numpy as np

from src.BatchOfferSimulation import BatchOfferSimulation
from src.misc.globals import (
    G_BROKER_TYPE, G_NW_DYNAMIC_F, G_OBSERVE_REQUESTS, G_OP_DYN_FS_M, G_OP_DYN_P_M, G_OP_MODULE, G_OP_OFFER_MODULE,
    G_OP_REPO_LOCK, G_OP_REPO_M, G_OP_REPO_SR_F, G_OP_REPO_TH_DEF, G_OP_REPO_TS, G_OP_VR_CTRL_F,
    G_PA_RQ_FILE, G_PT_OPERATOR_TYPE, G_RA_OP_NW_DYN_F, G_RA_OP_ZONE_SYSTEM, G_ZONE_SYSTEM_NAME,
    G_RA_REOPT_TS, G_RA_RES_MOD, G_RA_RP_BATCH_OPT, G_RQ_TYP1, G_SLAVE_CPU,
)
from src.misc.init_modules import load_broker_module, load_offer_module
from src.observer.fleet_state.FleetStateObserver import batch_snapshot_id
from src.observer.fleet_state.validation import validate_fleet_check


INPUT_PARAMETERS_DecoupledOfferSimulation = {
    "doc": "Quote before admission, then optimize and serve all bookings with one ride-pooling operator.",
    "inherit": "BatchOfferSimulation",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [G_BROKER_TYPE, G_OP_OFFER_MODULE, G_OBSERVE_REQUESTS],
    "mandatory_modules": [],
    "optional_modules": [],
}


class DecoupledOfferSimulation(BatchOfferSimulation):
    """Drive the simulation clock while the broker handles offers and booking."""

    def __init__(self, scenario_parameters):
        # Resolve defaults before building the operator attributes and saving
        # the run configuration. Other simulation environments keep their defaults.
        params = dict(scenario_parameters)
        if params.get(G_BROKER_TYPE) is None:
            params[G_BROKER_TYPE] = "DecoupledOfferBroker"
        if params.get(G_OP_OFFER_MODULE) is None:
            params[G_OP_OFFER_MODULE] = "InsertionOffer"
        params.setdefault(G_SLAVE_CPU, 1)
        # Study drivers may subscribe to completed steps without replacing the simulation loop.
        self.batch_callback = None
        super().__init__(params)

    def check_sim_env_spec_inputs(self, scenario_parameters):
        """Reject incompatible booking paths before the output directory is cleared."""
        if self.n_op != 1 or scenario_parameters[G_SLAVE_CPU] != 1:
            raise ValueError("DecoupledOfferSimulation requires one operator and single-core assignment")
        observe = scenario_parameters.get(G_OBSERVE_REQUESTS)
        if observe is not None and not isinstance(observe, (bool, np.bool_)):
            raise ValueError(f"{G_OBSERVE_REQUESTS} must be a boolean, got {observe!r}")
        attrs = self.list_op_dicts[0]
        if (self.time_step <= 0 or self.time_step != attrs.get(G_RA_REOPT_TS)
                or self.start_time % self.time_step or self.end_time % self.time_step
                or self.end_time <= self.start_time):
            raise ValueError("Simulation start, end and optimization must align with the simulation time step")
        if (attrs.get(G_OP_MODULE) != "BatchAssignmentWithInsertionFleetControl"
                or scenario_parameters[G_BROKER_TYPE] != "DecoupledOfferBroker"
                or attrs[G_OP_OFFER_MODULE] != "InsertionOffer"):
            raise ValueError("DecoupledOfferSimulation requires BatchAssignmentWithInsertionFleetControl, "
                             "DecoupledOfferBroker and InsertionOffer")
        objective = attrs.get(G_OP_VR_CTRL_F)
        if (attrs.get(G_RA_RP_BATCH_OPT, "AlonsoMora") != "AlonsoMora"
                or not isinstance(objective, dict) or objective.get("func_key") != "distance_and_user_times_with_walk"
                or objective.get("vot") is None):
            raise ValueError("Independent insertion requires AlonsoMora and distance_and_user_times_with_walk with vot")
        if (scenario_parameters.get(G_RQ_TYP1) != "BasicRequest" or scenario_parameters.get(G_PA_RQ_FILE)
                or scenario_parameters.get(G_PT_OPERATOR_TYPE)
                or attrs.get(G_RA_RES_MOD, "RollingHorizon") != "RollingHorizon"):
            raise ValueError("DecoupledOfferSimulation currently supports immediate BasicRequest trips only")
        if scenario_parameters.get(G_NW_DYNAMIC_F) or attrs.get(G_RA_OP_NW_DYN_F):
            raise ValueError("Independent insertion currently requires static travel times")
        for key in (G_OP_DYN_P_M, G_OP_DYN_FS_M):
            if attrs.get(key):
                raise ValueError(f"Disable {key} for static initial offers and batch assignment")

        if attrs.get(G_OP_REPO_M) is not None:
            if attrs[G_OP_REPO_M] != "AlonsoMoraRepositioning":
                raise ValueError("Decoupled offers only support AlonsoMoraRepositioning")
            interval = attrs.get(G_OP_REPO_TS)
            if type(interval) is not int or interval <= 0 or interval % self.time_step:
                raise ValueError(f"{G_OP_REPO_TS} must be a positive multiple of the simulation step")
            if attrs.get(G_OP_REPO_LOCK) is not False:
                raise ValueError(f"Interruptible repositioning requires explicit {G_OP_REPO_LOCK}=False")
            horizons = attrs.get(G_OP_REPO_TH_DEF)
            if (not isinstance(horizons, (list, tuple)) or len(horizons) != 2
                    or any(type(t) is not int for t in horizons) or not 0 <= horizons[0] < horizons[1]):
                raise ValueError(f"{G_OP_REPO_TH_DEF} must contain two increasing non-negative integer times")
            # A zone system would add an operating-area check only after the passenger booked.
            if scenario_parameters.get(G_ZONE_SYSTEM_NAME) or attrs.get(G_RA_OP_ZONE_SYSTEM) or attrs.get(G_OP_REPO_SR_F):
                raise ValueError("Decoupled repositioning uses rejection nodes without zones or sharing rates")

    def _load_broker_module(self):
        """Bind the strategy to the same operator and router used for assignment."""
        operator = self.operators[0]
        attrs = self.list_op_dicts[0]
        offer_class = load_offer_module(attrs[G_OP_OFFER_MODULE])
        strategy = offer_class(operator.op_id, attrs, operator.routing_engine)
        broker_class = load_broker_module(self.scenario_parameters[G_BROKER_TYPE])
        self.broker = broker_class(self.n_op, self.operators, self.demand, self.scenario_parameters, strategy)

    def step(self, sim_time):
        """Advance existing service, quote new arrivals and dispatch once, even on empty steps."""
        last_time = sim_time - self.time_step
        self.update_sim_state_fleets(last_time, sim_time)
        if self.routing_engine.update_network(sim_time):
            self.broker.inform_network_travel_time_update(sim_time)
        arrivals = self.demand.get_new_travelers(sim_time, since=last_time if last_time >= self.start_time else None)

        # The controller captures the fleet after its own pre-batch updates.
        # Only the broker delivers offers. A booking has no second decision.
        operator = self.operators[0]
        operator.time_trigger(sim_time, lambda state: self.broker.admit_batch(sim_time, arrivals, state))
        batch = operator.last_batch
        snapshot_id = batch_snapshot_id(operator.op_id, sim_time)
        if batch is None or batch.snapshot_id != snapshot_id or self.broker.last_snapshot_id != snapshot_id:
            raise RuntimeError(f"Missing or stale batch results for {snapshot_id}")
        # AM may also reassign old riders. Compare only this step's arrivals.
        assigned_new = batch.assignments.keys() & self.broker.last_decisions.keys()
        if assigned_new != set(batch.admitted):
            raise RuntimeError(f"Booking and assignment mismatch for {snapshot_id}")
        validate_fleet_check(operator.last_fleet_check, operator.verify_fleet_state_consistency, snapshot_id)

        for charging_operators in self.charging_operator_dict.values():
            for charging_operator in charging_operators.values():
                charging_operator.time_trigger(sim_time)
        self.record_stats()
        if self.batch_callback is not None:
            self.batch_callback(self, sim_time)

    def record_remaining_assignments(self):
        """Finish booked trips through normal vehicle events without another admission."""
        super().record_remaining_assignments()
        # FleetPy limits the duration of the final drain. Do not let its
        # remaining-user output turn unfinished bookings into normal records.
        pending = set(self.operators[0].rq_dict).union(self.demand.rq_db, self.demand.waiting_rq,
                                                      self.demand.undecided_rq)
        for arrivals in self.demand.future_requests.values():
            pending.update(arrivals)
        if pending:
            raise RuntimeError(f"Unfinished passenger requests after final vehicle updates: {pending}")

    def add_evaluate(self):
        """This environment uses FleetPy's standard evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Dict, Sequence

from src.offer.contracts.FleetState import FleetState, PlanRequestState, VehiclePlanState
from src.offer.contracts.OfferResult import OfferBatchResult, OfferResult
from src.offer.contracts.validation import (
    validate_batch_context, validate_batch_data, validate_data,
    validate_final_vehicle_plans, validate_offer_result, validate_operator_id,
)


INPUT_PARAMETERS_OfferBase = {
    "doc": "Base class for offer calculation modules",
    "inherit": None,
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class OfferBase(ABC):
    """Base class for independent offer calculation modules.

    The caller provides a fleet snapshot and handles the batch result. Subclasses
    must construct an isolated working state and implement the single-request
    calculation and provisional state updates. Provisional plans are not
    communicated to users or assigned to live vehicles by this class.
    """

    def __init__(self, op_id: int):
        """
        :param op_id: Operator for which offers are calculated.
        """
        validate_operator_id(op_id)
        self.op_id = op_id

    def compute_offers(self, fleet_state: FleetState, prqs: Sequence[PlanRequestState]) -> OfferBatchResult:
        """Calculate offers in input order using provisional assignments.

        :param fleet_state: Initial state for the operator and simulation time.
        :param prqs: Ordered operator-specific planning request value records.
        :return: Results for all requests and the final provisional plans.

        A successful offer must include a candidate plan, which is applied to
        the local working state before the next request. A rejection does not
        add a provisional assignment. Technical errors propagate and no batch
        result is returned. Inputs and outputs are checked for supported data
        values, then copied at the handover boundary. The caller must keep inputs
        stable while they are validated and copied. Subclasses must isolate the
        working state. Routing access and offer guarantees remain to be defined.
        """
        prqs = validate_batch_data(fleet_state, prqs)
        # A caller must provide a consistent cut while these copies are made.
        fleet_state = deepcopy(fleet_state)
        prqs = deepcopy(prqs)
        vehicle_ids, request_ids = validate_batch_context(fleet_state, prqs, self.op_id)
        sim_time = fleet_state.sim_time
        snapshot_id = fleet_state.snapshot_id

        if not prqs:
            return OfferBatchResult(self.op_id, sim_time, snapshot_id, [], {})

        working_state = self._create_working_state(fleet_state)
        offer_results = []
        for prq, rid_struct in zip(prqs, request_ids):
            result = self._compute_offer(prq, working_state)
            validate_offer_result(result, rid_struct, self.op_id, vehicle_ids)
            declined = result.offer.offered_waiting_time is None

            # Preserve the result at this step before later provisional updates.
            offer_results.append(deepcopy(result))
            if not declined:
                self._update_working_state(prq, result, working_state)

        final_vehicle_plans = self._get_final_vehicle_plans(working_state)
        validate_final_vehicle_plans(final_vehicle_plans, vehicle_ids)
        final_vehicle_plans = deepcopy(final_vehicle_plans)
        batch_result = OfferBatchResult(self.op_id, sim_time, snapshot_id, offer_results, final_vehicle_plans)
        validate_data(batch_result)
        return batch_result

    @abstractmethod
    def _create_working_state(self, fleet_state: FleetState) -> Any:
        """Create a working state isolated from the supplied fleet snapshot."""
        raise NotImplementedError

    @abstractmethod
    def _compute_offer(self, prq: PlanRequestState, working_state: Any) -> OfferResult:
        """Calculate one offer without adding a provisional assignment.

        Implementations may use local caches that do not change subsequent
        results, but must not add a provisional assignment or otherwise change
        the state seen by later requests. They must not change live FleetControl
        or simulation objects. The base class does not roll back hook mutations.
        """
        raise NotImplementedError

    @abstractmethod
    def _update_working_state(self, prq: PlanRequestState, result: OfferResult, working_state: Any) -> None:
        """Add a successful provisional result to the local working state."""
        raise NotImplementedError

    @abstractmethod
    def _get_final_vehicle_plans(self, working_state: Any) -> Dict[int, VehiclePlanState]:
        """Return changed provisional plans after all requests are processed."""
        raise NotImplementedError

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import List, Optional, Sequence

from src.offer.contracts.FleetState import FleetState, PlanRequestState, RequestId
from src.offer.contracts.OfferResult import OfferResult, RequestStatus
from src.offer.contracts.validation import (
    is_request_id, validate_data, validate_fleet_state_data, validate_offer_result,
    validate_operator_id, validate_request_data, validate_request_ids, validate_request_status,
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
    """Base interface for receiving requests and providing offer results.

    Implementations choose when to calculate and publish offers, how to select
    a fleet state, and whether their local working state changes between requests.
    The public methods validate and copy handover data; implementations must
    keep their internal working state isolated. The module neither communicates
    with users nor assigns plans to live vehicles.
    """

    def __init__(self, op_id: int):
        """
        :param op_id: Operator for which offers are calculated.
        """
        validate_operator_id(op_id)
        self.op_id = op_id

    def receive_fleet_state(self, fleet_state: FleetState) -> None:
        """Receive a fleet-state snapshot for this operator.

        Implementations define how a state is selected for each calculation.
        A state already used by an in-progress calculation must not be silently
        replaced by a later snapshot. Handover data must be independent of the
        caller's live and mutable state.

        :param fleet_state: Fleet state and its capture-time information.
        """
        validate_fleet_state_data(fleet_state, self.op_id)
        self._receive_fleet_state(deepcopy(fleet_state))

    def receive_requests(self, prqs: Sequence[PlanRequestState], sim_time: float) -> None:
        """Receive one or more planning requests in the supplied order.

        A single request can be submitted in a sequence of length one. The
        implementation may calculate synchronously or queue requests for later;
        receipt alone does not guarantee that a result is ready or published.

        :param prqs: Operator-specific planning request value records.
        :param sim_time: Simulation time when the requests are submitted.
        """
        if type(sim_time) not in (int, float):
            raise TypeError("Request simulation time must be a number")
        prqs = validate_request_data(prqs)
        self._receive_requests(deepcopy(prqs), sim_time)

    def time_trigger(self, sim_time: float) -> None:
        """Notify the module of a simulation-time event.

        An implementation may use this event to initiate or publish work. The
        default does nothing; a time event does not imply that asynchronous work
        has completed.

        :param sim_time: Current simulation time.
        """
        pass

    def collect_offers(
        self, rid_structs: Optional[Sequence[RequestId]] = None
    ) -> List[OfferResult]:
        """Return published results without consuming or clearing them.

        Repeated queries can read the same current results. When identifiers are
        supplied, only published results for those requests are returned; None
        requests all currently published results. An absent result is not a
        rejection. Each result must identify the fleet-state source actually
        used for its calculation when a fleet state was used. Implementations
        must return data records isolated from their mutable internal state.
        A single string or tuple request ID must be wrapped in a sequence, for
        example ``[rid_struct]``, rather than passed as the sequence itself.

        :param rid_structs: Optional planning request identifiers to query.
        :return: Published offer or rejection results, possibly an empty list.
        """
        if rid_structs is not None:
            rid_structs = validate_request_ids(rid_structs)
        results = list(self._collect_offers(deepcopy(rid_structs)))
        validate_data(results)
        for result in results:
            if type(result) is not OfferResult:
                raise TypeError("Published results must be OfferResult records")
            validate_offer_result(result, result.rid_struct, self.op_id)
            if rid_structs is not None and result.rid_struct not in rid_structs:
                raise ValueError("Published result was not requested")
        return deepcopy(results)

    def get_request_status(self, rid_struct: RequestId) -> RequestStatus:
        """Return the current status of one planning request.

        An implementation distinguishes an unknown or pending request from a
        published service rejection and from a technical calculation failure.
        Status queries must not consume results or expose live mutable objects.

        :param rid_struct: Planning request identifier.
        :return: Request status as an independent data record.
        """
        if not is_request_id(rid_struct):
            raise TypeError("Unsupported planning request identifier")
        status = self._get_request_status(deepcopy(rid_struct))
        validate_request_status(status, rid_struct)
        return deepcopy(status)

    @abstractmethod
    def _receive_fleet_state(self, fleet_state: FleetState) -> None:
        """Handle a validated copy of the fleet state."""
        raise NotImplementedError

    @abstractmethod
    def _receive_requests(self, prqs: Sequence[PlanRequestState], sim_time: float) -> None:
        """Handle validated copies of planning requests."""
        raise NotImplementedError

    @abstractmethod
    def _collect_offers(self, rid_structs: Optional[Sequence[RequestId]] = None) -> List[OfferResult]:
        """Return currently published results without consuming them."""
        raise NotImplementedError

    @abstractmethod
    def _get_request_status(self, rid_struct: RequestId) -> RequestStatus:
        """Return the current lifecycle status of a planning request."""
        raise NotImplementedError

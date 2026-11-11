"""Data records for handing an operator's fleet state to an offer module.

These records describe a proposed handover for immediate insertion. Constructing
them does not collect, validate, copy, or isolate FleetPy's live state. The
caller is responsible for creating independent nested values at a consistent
capture boundary. Restoration of FleetPy planning objects is not implemented.
The records use FleetPy's numeric enum values, rather than enum instances, for
vehicle, route-leg, and plan-stop status. Request IDs retain their integer,
string, or nested tuple structure; they must not be flattened to strings.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union


RequestId = Union[int, str, Tuple["RequestId", ...]]
DataValue = Union[
    None, bool, int, float, str, List["DataValue"], Tuple["DataValue", ...],
    Dict[RequestId, "DataValue"],
]


@dataclass
class VehicleRequestState:
    """Request information used by a vehicle or one of its route legs.

    ``rid_struct`` preserves the simulation-side request ID; it is not assumed
    to be identical to a planning request object or its complete sub-request ID.
    ``pu_time`` is the actual pickup time, when available.
    """

    rid_struct: RequestId
    nr_pax: int
    is_parcel: bool
    pu_time: Optional[float]


@dataclass
class VehicleRouteLegState:
    """Values from an assigned route leg, in the vehicle's route order.

    ``rq_dict`` maps 1 and -1 to boarding and alighting request records. The
    first leg and its requests are relevant to the current boarding state;
    the route order and destination can also affect selection heuristics.
    A live stationary-process object is not part of this record.
    """

    status: int
    destination_pos: tuple
    rq_dict: Dict[int, List[VehicleRequestState]]
    locked: bool
    started: bool
    duration: Optional[float]
    earliest_start_time: Optional[float]
    earliest_end_time: Optional[float]
    power: float
    route: Optional[List[int]]
    leg_id: Optional[RequestId]


@dataclass
class VehicleState:
    """Vehicle state at capture time, including onboard requests and route.

    ``pax`` is the simulation vehicle's onboard state, not the observer's
    post-boarding passenger count. ``assigned_route`` remains ordered.
    ``distance_cost`` follows FleetPy's per-meter convention.
    """

    op_id: int
    vid: int
    veh_type: str
    status: int
    pos: Optional[tuple]
    soc: Optional[float]
    max_pax: int
    max_parcels: int
    battery_size: float
    range: float
    soc_per_m: float
    distance_cost: float
    daily_fix_cost: float
    pax: List[VehicleRequestState]
    assigned_route: List[VehicleRouteLegState]
    cl_start_time: Optional[float]


@dataclass
class PlanStopState:
    """Planning stop values, keeping direct constraints and planned values separate.

    ``boarding_dict`` maps 1 and -1 to boarding and alighting request IDs.
    Request-specific constraint dictionaries preserve their original ID keys.
    Time constraints, duration and planned times are expressed in seconds.
    """

    pos: tuple
    state: int
    boarding_dict: Dict[int, List[RequestId]]
    change_nr_pax: int
    change_nr_parcels: int
    earliest_pickup_time_dict: Dict[RequestId, float]
    latest_pickup_time_dict: Dict[RequestId, float]
    max_trip_time_dict: Dict[RequestId, float]
    latest_arrival_time_dict: Dict[RequestId, float]
    direct_earliest_start_time: Optional[float]
    direct_latest_start_time: Optional[float]
    direct_duration: Optional[float]
    direct_earliest_end_time: Optional[float]
    locked: bool
    locked_end: bool
    fixed_stop: bool
    infeasible_locked: bool
    started_at: Optional[float]
    charging_power: float
    charging_task_id: Optional[RequestId]
    planned_arrival_time: Optional[float]
    planned_departure_time: Optional[float]
    planned_arrival_soc: Optional[float]
    planned_departure_soc: Optional[float]


@dataclass
class VehiclePlanState:
    """Values of a vehicle plan at capture time.

    ``pax_info`` maps each planning request ID to its recorded or planned
    pickup and, when available, drop-off times. ``utility`` and feasibility
    values are captured values; this record does not refresh or recompute them.
    """

    vid: int
    list_plan_stops: List[PlanStopState]
    pax_info: Dict[RequestId, List[float]]
    utility: Optional[float]
    feasible: Optional[bool]
    structural_feasible: bool


@dataclass
class TravellerOfferState:
    """User-facing offer values, for planning state and calculation results.

    ``additional_offer_parameters`` has the same meaning as on TravellerOffer;
    it may include a rejection reason string. Its nested values must be copied
    independently by the state producer.
    """

    traveler_id: RequestId
    operator_id: RequestId
    offered_waiting_time: Optional[float]
    offered_driving_time: Optional[float]
    fare: Optional[int]
    additional_offer_parameters: Dict[str, DataValue]


@dataclass
class PlanRequestState:
    """Effective values of a planning request at the handover boundary.

    The record can describe an existing request in a FleetState or a new
    request submitted for an offer. It is not a live PlanRequest. ``rid_struct``
    is the value returned by the source PlanRequest's ``get_rid_struct()``;
    ``rid`` and ``sub_rid_struct`` retain its original identity fields. Preserve
    effective constraints instead of silently recomputing them. Subclass-specific
    values and fields required by different objectives need further design.
    """

    rid: RequestId
    sub_rid_struct: Optional[RequestId]
    rid_struct: RequestId
    rq_time: float
    o_pos: tuple
    d_pos: tuple
    nr_pax: int
    t_pu_earliest: float
    t_pu_latest: float
    t_do_latest: float
    max_trip_time: float
    init_direct_tt: float
    init_direct_td: float
    status: int
    locked: bool
    reservation_flag: bool
    service_vehicle: Optional[int]
    pu_time: Optional[float]
    expected_pickup_time: Optional[float]
    expected_dropoff_time: Optional[float]
    walking_time_start: float
    walking_time_end: float
    offer: Optional[TravellerOfferState]


@dataclass
class FleetState:
    """Proposed operator fleet state for one simulation time step.

    ``vehicles`` contains the full operator fleet in simulation order;
    ``vehicle_plans`` is keyed by vid and ``active_plan_requests`` by the
    original planning request ID. New requests to quote are passed separately.
    A snapshot ID and routing state reference are optional correlation values;
    neither establishes consistency or freshness by itself. Nested records
    and containers remain mutable and are not copied by this constructor.
    """

    op_id: int
    sim_time: float
    vehicles: List[VehicleState]
    vehicle_plans: Dict[int, VehiclePlanState]
    active_plan_requests: Dict[RequestId, PlanRequestState]
    snapshot_id: Optional[str] = None
    routing_state_reference: Optional[str] = None

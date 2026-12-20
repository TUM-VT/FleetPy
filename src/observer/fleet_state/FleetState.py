"""Value records shared by fleet-state capture and independent offer calculations.

FleetStateObserver reads these values before new requests enter dispatch.
The dataclass constructors only store the supplied values. A producer must
detach nested containers and validate the snapshot at capture time. Restoring
live FleetPy planning objects from these records is outside their scope.

Vehicle, route-leg and plan-stop statuses use the numeric values of FleetPy
enums. Request IDs retain their integer, string or nested tuple structure so
the same keys can link a request to its vehicle, stops and candidate plan.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from src.observer.validation import register_record


RequestId = Union[int, str, Tuple["RequestId", ...]]
DataValue = Union[
    None, bool, int, float, str, List["DataValue"], Tuple["DataValue", ...],
    Dict[RequestId, "DataValue"],
]


@register_record
@dataclass
class VehicleRequestState:
    """Request information used by a vehicle or one of its route legs.

    ``rid_struct`` preserves the simulation-side request ID. A planning
    subrequest may have a more specific ID for the same passenger.
    ``pu_time`` is the actual pickup time, when available.
    """

    rid_struct: RequestId
    nr_pax: int
    is_parcel: bool
    pu_time: Optional[float]


@register_record
@dataclass
class VehicleRouteLegState:
    """Values from an assigned route leg, in the vehicle's route order.

    ``rq_dict`` maps 1 and -1 to boarding and alighting request records. The
    first leg identifies any boarding in progress. Route order and destination
    can also affect vehicle selection. The record omits the live stationary
    process associated with a stop.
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


@register_record
@dataclass
class VehicleState:
    """Vehicle state at capture time, including onboard requests and route.

    ``pax`` records the simulation vehicle's passenger list at this instant.
    During boarding, consult the first leg of the ordered ``assigned_route``
    before deriving occupancy after the stop. ``distance_cost`` follows
    FleetPy's per-meter convention. A stationary activity may have a
    remaining duration. This field is not an ETA for a moving vehicle.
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
    cl_remaining_time: Optional[float] = None


@register_record
@dataclass
class PlanStopState:
    """Planning stop values, keeping direct constraints and planned values separate.

    ``boarding_dict`` maps 1 and -1 to boarding and alighting request IDs.
    Request-specific constraint dictionaries preserve their original ID keys.
    Time constraints, duration and planned times are expressed in seconds.
    A stop's planned arrival may precede the earliest permitted pickup, so
    keep the arrival estimate and the pickup window as separate values.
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


@register_record
@dataclass
class VehiclePlanState:
    """Values of a vehicle plan at capture time.

    ``pax_info`` maps each planning request ID to its recorded or planned
    pickup and, when available, drop-off times. ``utility`` and feasibility
    values reflect the last plan evaluation. The same record type can describe
    a plan already assigned in FleetState or a trial plan in OfferResult.
    """

    vid: int
    list_plan_stops: List[PlanStopState]
    pax_info: Dict[RequestId, List[float]]
    utility: Optional[float]
    feasible: Optional[bool]
    structural_feasible: bool


@register_record
@dataclass
class TravellerOfferState:
    """User-facing offer values, for planning state and calculation results.

    ``additional_offer_parameters`` carries the same values as on TravellerOffer,
    including a rejection reason when available. The producer must copy its
    nested values independently.
    """

    traveler_id: RequestId
    operator_id: RequestId
    offered_waiting_time: Optional[float]
    offered_driving_time: Optional[float]
    fare: Optional[int]
    additional_offer_parameters: Dict[str, DataValue]


@register_record
@dataclass
class PlanRequestState:
    """Effective values of a planning request at the handover boundary.

    The record can describe an existing request in a FleetState or a new
    request submitted for an offer. ``rid_struct`` is the value returned by
    the source PlanRequest's ``get_rid_struct()``. The other identity fields
    ``rid`` and ``sub_rid_struct`` retain their original values. Copy effective
    limits from the live request because a previous insertion may have changed
    its pickup deadline or maximum ride duration. Subclass-specific fields and
    additional objectives may require further data.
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


@register_record
@dataclass
class FleetState:
    """Operator fleet state for one simulation time step.

    ``vehicles`` contains the full operator fleet in simulation order.
    ``vehicle_plans`` is keyed by vid and ``active_plan_requests`` by the
    original planning request ID. New requests to quote are passed separately.
    A snapshot ID and routing state reference let callers link related records.
    Verifying the fleet at solver entry requires a separate value comparison
    because the nested records and containers remain mutable.
    """

    op_id: int
    sim_time: float
    vehicles: List[VehicleState]
    vehicle_plans: Dict[int, VehiclePlanState]
    active_plan_requests: Dict[RequestId, PlanRequestState]
    snapshot_id: Optional[str] = None
    routing_state_reference: Optional[str] = None
    # Applied by the router in addition to the base network travel times.
    travel_time_factor: Optional[float] = None

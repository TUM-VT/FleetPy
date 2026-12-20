"""Extract independent fleet values without updating vehicles, plans or routes.

The public observation describes the fleet before admission. Optional
consistency checks also inspect private optimizer inputs immediately before
Alonso-Mora (AM) reads the live fleet.
"""

from dataclasses import fields
from enum import Enum

import numpy as np

from src.observer.ObserverBase import ObserverBase
from src.observer.fleet_state.FleetState import (
    FleetState, PlanRequestState, PlanStopState, TravellerOfferState,
    VehiclePlanState, VehicleRequestState, VehicleRouteLegState, VehicleState,
)
from src.observer.fleet_state.validation import validate_fleet_context, validate_fleet_time


def _value(value):
    """Detach nested containers while preserving native request IDs and route order.

    Convert enums and NumPy scalars to their Python values without rounding
    times or costs. Reject any other live object instead of retaining a link
    to the simulation in a record.
    """
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, Enum):
        return _value(value.value)
    if isinstance(value, np.generic):
        return _value(value.item())
    if isinstance(value, dict):
        return {_value(key): _value(item) for key, item in value.items()}
    if type(value) in (tuple, list):
        return type(value)(_value(item) for item in value)
    raise TypeError(f"Unsupported fleet state value {type(value).__name__}")


def _record(record_type, source, **converted):
    """Read the fields declared by the record without recalculating the source.

    Callers supply converted values for nested domain objects and for fields
    whose names differ between a live object and its public record.
    """
    return record_type(**converted, **{
        field.name: _value(getattr(source, field.name))
        for field in fields(record_type) if field.name not in converted
    })


def _passengers(requests):
    """Keep the simulation-side ID and actual pickup time for each passenger."""
    return [_record(VehicleRequestState, rq, rid_struct=_value(rq.get_rid_struct())) for rq in requests]


def _legs(legs):
    """Preserve leg order and associate boarding and alighting with each leg."""
    return [_record(VehicleRouteLegState, leg, leg_id=_value(leg.id),
                    rq_dict={direction: _passengers(rqs) for direction, rqs in leg.rq_dict.items()})
            for leg in legs]


def _vehicle(veh):
    """Capture the vehicle's current passengers alongside the remaining route."""
    return _record(VehicleState, veh, pax=_passengers(veh.pax), assigned_route=_legs(veh.assigned_route))


def extract_vehicle_plan(plan) -> VehiclePlanState:
    """Read cached times and battery levels directly from each stop.

    Recomputing a plan here could change the very values being compared at
    the next optimization boundary.
    """
    stops = [_record(PlanStopState, stop, **{
        name: _value(getattr(stop, "_" + name))
        for name in ("planned_arrival_time", "planned_departure_time", "planned_arrival_soc", "planned_departure_soc")
    }) for stop in plan.list_plan_stops]
    return _record(VehiclePlanState, plan, list_plan_stops=stops)


def extract_plan_request(prq) -> PlanRequestState:
    """Copy the effective planning limits and detach any offer already stored."""
    offer = None if prq.offer is None else _record(TravellerOfferState, prq.offer)
    return _record(PlanRequestState, prq, rid_struct=_value(prq.get_rid_struct()), offer=offer)


def _routing_reference(controller, factor):
    """Identify the fixed network and its clock. Routing query caches may grow."""
    network = controller.routing_engine
    tt_path = getattr(network, "_current_tt_path", None)
    return (f"{type(network).__name__} {network.network_name_dir} sim_time={network.sim_time} "
            f"factor={factor} tt_path={tt_path} new_travel_times_loaded={controller.new_travel_times_loaded}")


def batch_snapshot_id(op_id, sim_time):
    """Identify a pre-admission snapshot by operator and simulation step."""
    return f"batch:{op_id}:{sim_time}"


class FleetStateObserver(ObserverBase):
    """Expose the public snapshot and keep AM-specific checks separate."""

    def extract(self, controller, sim_time, admitted_ids=()) -> FleetState:
        """Read the fleet after vehicle and routing updates for this step.

        The first read precedes admission. During verification the controller
        has registered the new requests separately, so omit only those IDs
        to compare the same existing commitments at both times.
        """
        snapshot_id = batch_snapshot_id(controller.op_id, sim_time)
        validate_fleet_time(controller, sim_time, snapshot_id)
        network = controller.routing_engine
        factor = getattr(network, "_current_tt_factor", getattr(network, "tt_factor", None))
        return FleetState(
            op_id=controller.op_id, sim_time=sim_time, snapshot_id=snapshot_id,
            routing_state_reference=_routing_reference(controller, factor),
            travel_time_factor=_value(factor),
            vehicles=[_vehicle(veh) for veh in controller.sim_vehicles],
            vehicle_plans={vid: extract_vehicle_plan(plan) for vid, plan in controller.veh_plans.items()},
            active_plan_requests={rid: extract_plan_request(prq) for rid, prq in controller.rq_dict.items()
                                  if rid not in admitted_ids},
        )

    @staticmethod
    def extract_batch_inputs(controller, admitted_ids=()):
        """Read the additional inputs used to verify the solver's starting state.

        Several entries refer directly to live maps. The consistency checker
        deep-copies them before admission and compares them synchronously on
        the second read. Keep these values private to the check.
        """
        am = controller.RPBO_Module
        return {
            "rid_to_assigned_vid": controller.rid_to_assigned_vid,
            "current_assignments": am.current_assignments,
            # A prior insertion can require AM to rebuild a vehicle's candidates
            # even when its current assignment key appears unchanged.
            "external_assignments": {
                vid: (key, extract_vehicle_plan(plan) if plan is not None else None)
                for vid, (key, plan) in am.external_assignments.items()
            },
            "rebuild_rtv": am.rebuild_rtv,
            # Admission may extend the request indexes. Existing assignments
            # and locks must remain unchanged, so compare those maps in full.
            "requests_to_compute": {rid: v for rid, v in am.requests_to_compute.items() if rid not in admitted_ids},
            "r2v_locked": am.r2v_locked,
            "v2r_locked": am.v2r_locked,
            "unassigned_requests": {rid: v for rid, v in am.unassigned_requests.items() if rid not in admitted_ids},
            "rid_to_consider_for_global_optimisation": {
                rid: v for rid, v in am.rid_to_consider_for_global_optimisation.items() if rid not in admitted_ids
            },
            "vid_finished_VRLs": {vid: _legs(legs) for vid, legs in controller.vid_finished_VRLs.items()},
            "current_legs": {veh.vid: {name: getattr(veh, name) for name in (
                "cl_remaining_route", "cl_remaining_time", "cl_locked", "start_next_leg_first"
            )} for veh in controller.sim_vehicles},
        }

    def validate(self, observation: FleetState):
        """Check IDs and plan coverage after extraction has detached nested data."""
        validate_fleet_context(observation, observation.op_id)

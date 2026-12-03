from src.ml_gym.Observers import AbstractObserver
from src.fleetctrl.PoolingIRSOnly import PoolingInsertionHeuristicOnly
from src.fleetctrl.planning.PlanRequest import PlanRequest
from src.fleetctrl.planning.VehiclePlan import VehiclePlan
from src.simulation.Vehicles import SimulationVehicle
from src.fleetctrl.FleetControlBase import FleetControlBase
from src.routing.road.NetworkBase import NetworkBase
from collections import defaultdict


def _get_plan_distance(veh_obj: SimulationVehicle, veh_plan: VehiclePlan, network: NetworkBase, rid=None):
    """Returns total plan distance and, optionally, distance until pickup."""
    distance = 0.0
    pickup_distance = None
    last_pos = veh_obj.pos

    for stop in veh_plan.list_plan_stops:
        pos = stop.get_pos()
        if pos != last_pos:
            distance += network.return_travel_costs_1to1(last_pos, pos)[2]
            last_pos = pos

        if rid is not None and pickup_distance is None and rid in stop.get_list_boarding_rids():
            pickup_distance = distance

    return distance if rid is None else (distance, pickup_distance)


def _get_plan_user_times(veh_plan: VehiclePlan, fleet_controller: FleetControlBase):
    """Calculates total request-to-dropoff time for all passengers in the plan."""
    sum_user_times = 0.0
    for rid, boarding_info_list in veh_plan.pax_info.items():
        rq_time = fleet_controller.rq_dict[rid].rq_time
        drop_off_time = boarding_info_list[1]
        sum_user_times += drop_off_time - rq_time
    return sum_user_times


class ImmediateInsertionCandidatePlansObserver(AbstractObserver):
    """Observes insertion candidates, plan distances, user times, pickup delays, and optionally route zones."""

    def __init__(self, additional_plan_info: bool = False):
        super().__init__()
        self.additional_plan_info = additional_plan_info

    def observe(self, fleetpy_module, event, **kwargs):
        assert isinstance(fleetpy_module, PoolingInsertionHeuristicOnly), "Requires PoolingInsertionHeuristicOnly"
        self.extract_modules(fleetpy_module, event)

        sim_time = self.fleet_controller.sim_time
        candidate_plans: dict[int, dict[str, tuple[VehiclePlan, float, float]]] = kwargs["candidate_plans"]
        assert len(candidate_plans) <= 1, "Multiple request candidates observed at once, expected only one."
        prq: PlanRequest = kwargs["plan_req"]
        req_id = prq.get_rid_struct()

        original_plan_info = {}
        nominal_fare = self.fleet_controller.base_fare + self.fleet_controller.dist_fare * prq.init_direct_td
        observation = {"sim_time": sim_time, "rid": prq.rid, "req_origin": prq.o_pos, "req_dest": prq.d_pos,
                       "od_distance": prq.init_direct_td, "od_travel_time": prq.init_direct_tt,
                       "nominal_fare": nominal_fare}
        if self.zone_system is not None:
            observation["req_origin_zone"] = self.zone_system.get_zone_from_pos(prq.o_pos)
            observation["req_dest_zone"] = self.zone_system.get_zone_from_pos(prq.d_pos)
            if self.additional_plan_info:
                route = self.network.return_best_route_1to1(prq.o_pos, prq.d_pos)
                observation["req_route_zones"] = self.zone_system.get_zones_from_route(route or [])

        for rid, plans in candidate_plans.items():
            rq_plans = defaultdict(list)
            for vid, (veh_plan, delta_cfv, fare) in plans.items():
                pickup_info = veh_plan.get_pax_info(req_id)
                pickup_delay = pickup_info[0] - prq.rq_time if pickup_info else None

                rq_plans["vid"].append(vid)
                rq_plans["delta_cfv"].append(delta_cfv)
                rq_plans["pickup_delay"].append(pickup_delay)

                if self.additional_plan_info:
                    veh_obj = self.fleet_controller.sim_vehicles[vid]

                    if vid not in original_plan_info:
                        original_plan = self.fleet_controller.veh_plans[vid]
                        original_plan_info[vid] = (_get_plan_distance(veh_obj, original_plan, self.network),
                                                   _get_plan_user_times(original_plan, self.fleet_controller))

                    original_distance, original_user_times = original_plan_info[vid]
                    plan_distance, pickup_distance = _get_plan_distance(veh_obj, veh_plan, self.network, req_id)
                    plan_user_times = _get_plan_user_times(veh_plan, self.fleet_controller)

                    rq_plans["plan_distance_cost"].append(veh_obj.distance_cost * plan_distance)
                    rq_plans["plan_delta_distance_cost"].append(veh_obj.distance_cost * (plan_distance - original_distance))
                    rq_plans["plan_distance"].append(plan_distance)
                    rq_plans["delta_plan_distance"].append(plan_distance - original_distance)
                    rq_plans["plan_user_times"].append(plan_user_times)
                    rq_plans["delta_plan_user_times"].append(plan_user_times - original_user_times)
                    rq_plans["pickup_distance"].append(pickup_distance)
                    idx = next(i for i, s in enumerate(veh_plan.list_plan_stops) if rid in s.get_list_boarding_rids())
                    occupancy = veh_obj.get_nr_pax_without_currently_boarding()
                    rq_plans['remaining_capacity'].append(veh_obj.max_pax - occupancy - sum(s.get_change_nr_pax() for s in veh_plan.list_plan_stops[:idx + 1]))
            observation["plans"] = dict(rq_plans)

        return observation


class CurrentIdleVehicleObserver(AbstractObserver):
    """Observes current idle vehicle positions, optionally aggregated by zone."""

    def __init__(self, aggregate_by_zone: bool = False):
        super().__init__()
        self.aggregate_by_zone = aggregate_by_zone

    def observe(self, fleetpy_module, event, **kwargs):
        self.extract_modules(fleetpy_module, event)
        current_idle_positions = {}
        for vid, veh_plan in self.fleet_controller.veh_plans.items():
            veh_obj = self.fleet_controller.sim_vehicles[vid]
            if veh_plan.list_plan_stops or veh_obj.assigned_route or veh_obj.pax:
                continue
            current_idle_positions[vid] = veh_obj.pos
        observation = {"vehicle_to_current_idle_position": current_idle_positions}

        if self.aggregate_by_zone:
            zone_to_current_idle_vehicles = {}
            for vid, pos in current_idle_positions.items():
                zone = self.zone_system.get_zone_from_pos(pos)
                if zone is None or zone < 0:
                    continue
                zone_to_current_idle_vehicles.setdefault(zone, []).append(vid)
            observation["zone_to_current_idle_vehicles"] = zone_to_current_idle_vehicles

        return observation


class UserResponseObserver(AbstractObserver):
    """Observes user response to offers. """

    def __init__(self, additional_plan_info: bool = False):
        super().__init__()
        self.additional_plan_info = additional_plan_info

    def observe(self, fleetpy_module, event, **kwargs):
        from src.ml_gym.hooks_manager import Events

        assert event == Events.AFTER_USER_DECISION, "UserResponseObserver can only be used with the event AFTER_USER_DECISION"
        self.extract_modules(fleetpy_module, event)

        observation = {"user_decision": kwargs["user_decision"],
                       "rid": kwargs["rid"],
                       "sim_time": self.fleet_controller.sim_time
                       }
        return observation


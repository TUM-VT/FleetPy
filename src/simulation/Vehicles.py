# -------------------------------------------------------------------------------------------------------------------- #
# standard distribution imports
# -----------------------------
from __future__ import annotations
import logging
import pandas as pd
import typing as tp

# src imports
# -----------
from src.misc.globals import *
from src.simulation.Legs import VehicleRouteLeg
from src.simulation.StationaryProcess import ChargingProcess

if tp.TYPE_CHECKING:
    from src.demand.TravelerModels import RequestBase
    from src.routing.road.NetworkBase import NetworkBase
    from src.fleetctrl.FleetControlBase import FleetControlBase

LOG = logging.getLogger(__name__)

# Simulation Vehicle class
# ------------------------
# > guarantee consistent movements in simulation and output
class SimulationVehicle:
    def __init__(self, operator_id : int, vehicle_id : int, veh_attributes_dict : dict, 
                 routing_engine : NetworkBase, rq_db : tp.Dict[tp.Any, RequestBase], op_output : str,
                 record_route_flag : bool, replay_flag : bool):
        """
        Initialization of vehicle in the simulation environment.
        :param operator_id: id of fleet operator the vehicle belongs to
        :param vehicle_id: id of the vehicle within the operator's fleet
        :param vehicle_attributes_dict: dictionary that includes at least values for G_VTYPE_NAME, G_VTYPE_MAX_PAX, G_VTYPE_MAX_PARCELS (optional),
                G_VTYPE_FIX_COST, G_VTYPE_DIST_COST, G_VTYPE_BATTERY_SIZE, G_VTYPE_RANGE
        :param routing_engine: routing engine for queries
        :param rq_db: simulation request database (for conversion from plan requests)
        :param op_output: output for VRL records
        :param record_route_flag: generates path output if true
        :param replay_flag: generates extra output for replay visualization
        """
        self.op_id = operator_id
        self.vid = vehicle_id
        self.routing_engine = routing_engine
        self.rq_db = rq_db
        self.op_output = op_output
        self.record_route_flag = record_route_flag
        self.replay_flag = replay_flag
        ## vehicle attributes
        self.veh_type = veh_attributes_dict[G_VTYPE_NAME]
        self.max_pax = int(veh_attributes_dict[G_VTYPE_MAX_PAX])
        self.max_parcels = int(veh_attributes_dict.get(G_VTYPE_MAX_PARCELS, 0))
        self.daily_fix_cost = float(veh_attributes_dict[G_VTYPE_FIX_COST])
        self.distance_cost = float(veh_attributes_dict[G_VTYPE_DIST_COST])/1000.0
        self.battery_size = float(veh_attributes_dict[G_VTYPE_BATTERY_SIZE])
        self.range = float(veh_attributes_dict[G_VTYPE_RANGE])
        self.soc_per_m = 1/(self.range*1000)
        # current info
        self.status = VRL_STATES.IDLE
        self.pos = None
        self.soc = None
        self.pax: tp.List[RequestBase] = []  # rq_obj
        # assigned route = list of assigned vehicle legs
        self.assigned_route: tp.List[VehicleRouteLeg] = []
        # current leg (cl) info
        self.cl_start_time = None
        self.cl_start_pos = None
        self.cl_start_soc = None
        self.cl_toll_costs = 0
        self.cl_driven_distance = 0.0
        self.cl_driven_route = []  # list of passed node_indices
        self.cl_driven_route_times = []  # list of times at which nodes were passed; only filled for replay flag
        self.cl_remaining_route = []  # list of remaining nodes to next stop
        self.cl_remaining_time = None
        self.cl_locked = False
        # cumulative distance
        self.cumulative_distance = 0.0
        # TODO # check and think about consistent way for large time steps -> will vehicles wait until next update?
        self.start_next_leg_first = False   # flag, if True, a new assignment has been made, which has to be activated first in the next call of update_veh_state

    def __str__(self):
        return f"veh {self.vid} at pos {self.pos} with soc {self.soc} leg status {self.status} remaining time {self.cl_remaining_time} number remaining legs: {len(self.assigned_route)} ob : {[rq.get_rid_struct() for rq in self.pax]}"

    def reset_current_leg(self):
        # current info
        self.status = VRL_STATES.IDLE
        # add distance to cumulative distance
        self.cumulative_distance += self.cl_driven_distance

        # current leg (cl) info
        self.cl_start_time = None
        self.cl_start_pos = None
        self.cl_start_soc = None
        self.cl_toll_costs = 0
        self.cl_driven_distance = 0.0
        self.cl_driven_route = []  # list of passed node_indices
        self.cl_driven_route_times = []  # list of times at which nodes were passed; only filled for replay flag
        self.cl_remaining_route = []  # list of remaining nodes to next stop
        self.cl_remaining_time = None
        self.cl_locked = False

    def set_initial_state(self, fleetctrl:FleetControlBase, routing_engine:NetworkBase, state_dict:dict, start_time:int, veh_init_blocking:bool=True):
        """
        This method positions the vehicle at the beginning of a simulation. This method has to be called after
        the initialization of the operator FleetControl classes!

        :param fleetctrl: FleetControl of vehicle operator
        :param routing_engine: Routing Engine
        :param state_dict: see documentation/init_state.md for specification
        :param start_time: simulation start time
        :param veh_init_blocking: if this flag is set, the vehicles are blocked until final_time; otherwise,
                            only the position and soc are used at the start_time of the simulation
        :return:
        """
        self.status = VRL_STATES.IDLE
        self.pos = routing_engine.return_node_position(state_dict[G_V_INIT_NODE])
        self.soc = state_dict[G_V_INIT_SOC]
        if veh_init_blocking:
            final_time = state_dict[G_V_INIT_TIME]
            if final_time > start_time:
                init_blocked_duration = final_time-start_time
                self.status = VRL_STATES.BLOCKED_INIT
                fleetctrl.set_init_blocked(self, start_time, routing_engine, init_blocked_duration)
                self.assigned_route.append(VehicleRouteLeg(VRL_STATES.BLOCKED_INIT, (int(state_dict[G_V_INIT_NODE]), None, None), {},
                                                           duration=init_blocked_duration, locked=True))
                # self.start_next_leg(start_time)
                self.start_next_leg_first = True

    def return_final_state(self, sim_end_time:int)->tp.Dict[str, tp.Any]:
        """
        This method returns the required information to save the currently assigned route. For simplicity, the
        start node is used for vehicles that end up in the middle of a link and the soc at the end of the simulation
        run is used. Only the time is checked.
        :return: {}: key > value
        """
        final_state_dict = {G_V_OP_ID:self.op_id, G_V_VID:self.vid, G_V_INIT_SOC:self.soc}
        if self.assigned_route:
            final_state_dict[G_V_INIT_NODE] = self.assigned_route[-1].destination_pos[0]
            last_time = sim_end_time
            last_pos = self.pos
            for leg in self.assigned_route:
                leg_end_pos = leg.destination_pos
                if leg_end_pos != last_pos:
                    _, tt, _ = self.routing_engine.return_travel_costs_1to1(last_pos, leg_end_pos)
                    last_pos = leg_end_pos
                    last_time += tt
                elif leg.duration:
                    last_time += leg.duration
            end_time = last_time
        else:
            final_state_dict[G_V_INIT_NODE] = self.pos[0]
            end_time = sim_end_time
        # beware of not blocking a vehicle for a whole day!
        final_state_dict[G_V_INIT_TIME] = end_time % (24*3600)
        return final_state_dict

    def _start_next_leg_stationary_object(self, simulation_time:int)->tp.Tuple[tp.List[RequestBase], tp.List[RequestBase]]:
        """ Starts the next leg using the route leg with a stationary process """

        # TODO: Generalize the current method and incoporate directly into the start_next_leg method
        ca = self.assigned_route[0]
        remaining_time_to_start = ca.stationary_process.remaining_time_to_start(simulation_time)
        if remaining_time_to_start is not None and remaining_time_to_start > 0:
            # insert waiting leg
            waiting_vrl = VehicleRouteLeg(VRL_STATES.WAITING, self.pos, {}, duration=remaining_time_to_start)
            self.assigned_route = [waiting_vrl] + self.assigned_route
            LOG.debug("veh start next leg waiting at time {} remaining {} : {}".format(simulation_time,
                                                                                       remaining_time_to_start,
                                                                                       self))
            return self.start_next_leg(simulation_time)
        else:
            self.cl_remaining_route = []
            LOG.debug("start stationary process at {}: duration before : {}".format(simulation_time, self.cl_remaining_time))
            ca.stationary_process.start_task(simulation_time)
            self.cl_remaining_time = ca.stationary_process.remaining_duration_to_finish(simulation_time)
            LOG.debug("duration after: {}".format(self.cl_remaining_time))
            return [], []
    
    def start_next_leg(self, simulation_time:int)->tp.Tuple[tp.List[RequestBase], tp.List[RequestBase]]:
        """
        This function resets the current task attributes of a vehicle. Furthermore, it returns a list of currently
        boarding requests.
        :param simulation_time
        :return: list of currently boarding requests, list of starting to alight requests
        """
        if self.assigned_route:
            LOG.debug(f"start_next_leg {self.vid} : {self.assigned_route[0]}")
        else:
            LOG.debug(f"start_next_leg {self.vid} : no")
        if self.assigned_route and simulation_time >= self.assigned_route[0].earliest_start_time:
            LOG.debug(f"Vehicle {self.vid} starts new VRL {self.assigned_route[0].__dict__} at time {simulation_time}")
            self.cl_start_time = simulation_time
            self.cl_start_pos = self.pos
            self.cl_start_soc = self.soc
            self.cl_driven_distance = 0.0
            self.cl_driven_route = []
            ca = self.assigned_route[0]
            ca.started = True
            self.status = ca.status
            if self.pos != ca.destination_pos:
                if ca.route and self.pos[0] == ca.route[0]:
                    self.cl_remaining_route = ca.route
                else:
                    self.cl_remaining_route = self._compute_new_route(ca.destination_pos)
                try:
                    self.cl_remaining_route.remove(self.pos[0])
                except ValueError:
                    # TODO # check out after ISTTT
                    LOG.warning(f"First node in position {self.pos} not found in currently assigned route {ca.route}!")
                self.cl_driven_route.append(self.pos[0])
                self.cl_driven_route_times.append(simulation_time)
                self.cl_remaining_time = None
                list_boarding_pax = []
                list_start_alighting_pax = []
            elif ca.stationary_process is not None:
                list_boarding_pax = []
                list_start_alighting_pax = []
                self._start_next_leg_stationary_object(simulation_time)
            else:
                # VehicleChargeLeg: check whether duration should be changed (other SOC value or late arrival)
                if ca.status == VRL_STATES.CHARGING:
                    ca.set_duration_at_start(simulation_time, self)
                self.cl_remaining_route = []
                if ca.duration is not None:
                    self.cl_remaining_time = ca.duration
                    if ca.earliest_end_time > simulation_time + self.cl_remaining_time:
                        self.cl_remaining_time = ca.earliest_end_time - simulation_time
                    if ca.status in G_LOCK_DURATION_STATUS:
                        ca.locked = True
                else:
                    if not ca.locked:
                        # this will usually only happen for waiting tasks, which can be stopped at any time
                        self.cl_remaining_time = None
                    else:
                        # raise AssertionError(f"Current locked task of vehicle {self.vid}"
                        #                      f"(operator {self.op_id}) has no stop criterion!")
                        LOG.info(f"Current locked task of vehicle {self.vid} (operator {self.op_id}) has no stop"
                                 f" criterion!")
                list_boarding_pax = [rq.get_rid_struct() for rq in ca.rq_dict.get(1, [])]
                list_start_alighting_pax = [rq.get_rid_struct() for rq in ca.rq_dict.get(-1, [])]
                for rq_obj in ca.rq_dict.get(1, []):
                    self.pax.append(rq_obj)
                LOG.debug(f"boarding the vehicle: bd: {list_boarding_pax} db: {list_start_alighting_pax} pax {self.pax}")
            LOG.debug("veh start next leg boarding at time {} remaining {}: {}".format(simulation_time, self.cl_remaining_time, self))
            return list_boarding_pax, list_start_alighting_pax
        elif self.assigned_route and simulation_time < self.assigned_route[0].earliest_start_time:
            # insert waiting leg
            waiting_vrl = VehicleRouteLeg(VRL_STATES.WAITING, self.pos, {}, duration=self.assigned_route[0].earliest_start_time - simulation_time)
            self.assigned_route = [waiting_vrl] + self.assigned_route
            LOG.debug("veh start next leg waiting at time {} remaining {} : {}".format(simulation_time, self.cl_remaining_time, self))
            return self.start_next_leg(simulation_time)
        else:
            LOG.debug("veh start next leg at time {} remaining {}: {}".format(simulation_time, self.cl_remaining_time, self))
            return [], []

    def end_current_leg(self, simulation_time:int)->tp.Tuple[tp.List[int], VehicleRouteLeg]:
        """
        This method stops the current leg, creates the record dictionary, and shifts the list of legs in the
        assigned route. It returns a list of alighting passengers and the record dictionary.
        :param simulation_time
        :return: (list_alight, passed_VRL)
            [rid1, rid2] given by int value
            passed_VRL: VRL object
        """
        if self.assigned_route and not self.start_next_leg_first:
            ca = self.assigned_route[0]
            LOG.debug(f"Vehicle {self.vid} ends the VRL {ca} at time {simulation_time}")
            if ca.stationary_process is not None:
                ca.stationary_process.end_task(simulation_time)
            # record
            record_dict = {}
            record_dict[G_V_OP_ID] = self.op_id
            record_dict[G_V_VID] = self.vid
            record_dict[G_V_TYPE] = self.veh_type
            record_dict[G_VR_STATUS] = self.status.display_name
            record_dict[G_VR_LOCKED] = ca.locked
            record_dict[G_VR_LEG_START_TIME] = self.cl_start_time
            record_dict[G_VR_LEG_END_TIME] = simulation_time
            if self.cl_start_pos is None:
                LOG.warning(f"ending a leg that has not been started before! {self.vid} {self.status.display_name} {self.cl_start_time}")
                if len(ca.rq_dict.get(1, [])) != 0 or len(ca.rq_dict.get(-1, [])) != 0:
                    LOG.error(f"THERE SHOULD HAVE BEEN A BOARDING! {ca.rq_dict.get(1, [])} {ca.rq_dict.get(-1, [])}")
                    raise EnvironmentError(f"THERE SHOULD HAVE BEEN A BOARDING! {ca.rq_dict.get(1, [])} {ca.rq_dict.get(-1, [])}")
                self.reset_current_leg()
                self.assigned_route = self.assigned_route[1:]
                return ([], {})
            record_dict[G_VR_LEG_START_POS] = self.routing_engine.return_position_str(self.cl_start_pos)
            record_dict[G_VR_LEG_END_POS] = self.routing_engine.return_position_str(self.pos)
            record_dict[G_VR_LEG_DISTANCE] = self.cl_driven_distance
            record_dict[G_VR_LEG_START_SOC] = self.cl_start_soc
            record_dict[G_VR_LEG_END_SOC] = self.soc
            record_dict[G_VR_CHARGING_POWER] = ca.power
            if ca.stationary_process is not None and type(ca.stationary_process) == ChargingProcess:
                station_id = ca.stationary_process.station.id
                socket_id = ca.stationary_process.socket_id
                record_dict[G_VR_CHARGING_UNIT] = f"{station_id}-{socket_id}"
            else:
                record_dict[G_VR_CHARGING_UNIT] = ""
            record_dict[G_VR_TOLL] = self.cl_toll_costs
            record_dict[G_VR_OB_RID] = ";".join([str(rq.get_rid_struct()) for rq in self.pax])
            record_dict[G_VR_NR_PAX] = sum([rq.nr_pax for rq in self.pax])
            # remove and record alighting passengers
            list_boarding_pax = [rq.get_rid_struct() for rq in ca.rq_dict.get(1, [])]
            list_alighting_pax = [rq.get_rid_struct() for rq in ca.rq_dict.get(-1, [])]
            for rq_obj in ca.rq_dict.get(-1, []):
                try:
                    self.pax.remove(rq_obj)
                except:
                    LOG.warning(f"Could not remove passenger {rq_obj.get_rid_struct()} from vehicle {self.vid}"
                                f" at time {simulation_time}")
            record_dict[G_VR_BOARDING_RID] = ";".join([str(rid) for rid in list_boarding_pax])
            record_dict[G_VR_ALIGHTING_RID] = ";".join([str(rid) for rid in list_alighting_pax])
            if self.record_route_flag:
                record_dict[G_VR_NODE_LIST] = ";".join([str(x) for x in self.cl_driven_route])
            if self.replay_flag:
                route_length = len(self.cl_driven_route)
                route_replay_str = ";".join([f"{self.cl_driven_route[i]}:{self.cl_driven_route_times[i]}"\
                                             for i in range(route_length)])
                record_dict[G_VR_REPLAY_ROUTE] = route_replay_str
            # default status and shift to next leg
            self.reset_current_leg()
            self.assigned_route = self.assigned_route[1:]
            self.op_output.append(record_dict)
            return list_alighting_pax, ca
        elif self.start_next_leg_first:
            # this can happen when user_request makes assignment and batch optimization in same time step makes
            # different assignment
            LOG.debug(f"vid {self.vid}: another assignment in same step? end_leg not called")
            return ([], {})
        else:
            LOG.warning(f"Trying to stop a leg of vehicle {self.vid} at time {simulation_time} "
                        f"even though no route is assigned!")
            return ([], {})
        
    def assign_vehicle_plan(self, list_route_legs : tp.List[VehicleRouteLeg], sim_time:int, force_ignore_lock:bool = False):
        """This method enables the fleet control modules to assign a plan to the simulation vehicles. It ends the
        previously assigned leg and starts the new one if necessary.
        :param list_route_legs: list of legs to assign to vehicle
        :type list_route_legs: list of VehicleRouteLeg
        :param sim_time: current simulation time
        :type sim_time: int
        :param force_ignore_lock: this parameter allows overwriting locked VehicleRouteLegs, except a boarding process allready started
        :type force_ignore_lock: bool
        """
        # transform rq from PlanRequest to SimulationRequest (based on RequestBase)
        # LOG.info(f"Vehicle {self.vid} before new assignment: {[str(x) for x in self.assigned_route]} at time {sim_time}")
        for vrl in list_route_legs:
            boarding_list = [self.rq_db[prq.get_rid_struct()] for prq in vrl.rq_dict.get(1,[])]
            alighting_list = [self.rq_db[prq.get_rid_struct()] for prq in vrl.rq_dict.get(-1,[])]
            vrl.rq_dict = {1:boarding_list, -1:alighting_list}
        if logging.DEBUG  >= LOG.getEffectiveLevel():
            LOG.debug(f"Vehicle {self.vid} received new VRLs {[str(x) for x in list_route_legs]} at time {sim_time}")
            LOG.debug(f"  -> current assignment: {[str(x) for x in self.assigned_route]}")
            LOG.debug(f" -> force: {force_ignore_lock}")
        start_flag = True
        if self.assigned_route:
            if not list_route_legs or list_route_legs[0] != self.assigned_route[0]:
                if list_route_legs and self.status == VRL_STATES.WAITING and list_route_legs[0].earliest_start_time > sim_time: # dont write multiple waiting legs
                    LOG.debug(f"update waiting time for {self.vid} at {sim_time} from {self.cl_remaining_time} to {list_route_legs[0].earliest_start_time - sim_time}")
                    self.cl_remaining_time = list_route_legs[0].earliest_start_time - sim_time
                    list_route_legs = [self.assigned_route[0]] + list_route_legs
                    list_route_legs[0].duration = list_route_legs[1].earliest_start_time - self.cl_start_time
                    start_flag = False
                else:
                    if not self.assigned_route[0].locked:
                        self.end_current_leg(sim_time)
                    else:
                        if force_ignore_lock and not self.assigned_route[0].status == VRL_STATES.BOARDING:
                            self.end_current_leg(sim_time)
                        else:
                            LOG.error("vid : {}".format(self.vid))
                            LOG.error("currently assigned: {}".format([str(x) for x in self.assigned_route]))
                            LOG.error("new: {}".format([str(x) for x in list_route_legs]))
                            LOG.error("current additional infos: {}".format(self.assigned_route[0].additional_str_infos()))
                            LOG.error("new additional infos: {}".format(list_route_legs[0].additional_str_infos()))
                            raise AssertionError("assign_vehicle_plan(): Trying to assign new VRLs instead of a locked VRL.")
            else:
                start_flag = False

        self.assigned_route = list_route_legs
        if list_route_legs:
            if start_flag:
                self.start_next_leg_first = True

    def update_veh_state(self, current_time:float, next_time:float)->tp.Tuple[tp.Dict[tp.Any, tp.Tuple[float, tuple]], tp.Dict[tp.Any, tp.Tuple[float, tuple]], tp.List[VehicleRouteLeg], tp.Dict[tp.Any, tp.Tuple[float, tuple]]]:
        """This method updates the current state of a simulation vehicle. This includes moving, boarding etc.
        The method updates the vehicle position, soc. Additionally, it triggers the end and start of VehicleRouteLegs.
        It returns a list of boarding request, alighting requests.

        :param current_time: this time corresponds to the current state of the vehicle
        :type current_time: float
        :param next_time: the time until which the state should be updated
        :type next_time: float
        :return:(dict of boarding requests -> (time, position), dict of alighting request objects -> (time, position), list of passed VRL, dict_start_alighting)
        :rtype: list
        """
        if logging.DEBUG  >= LOG.getEffectiveLevel():
            LOG.debug(f"update veh state {current_time} -> {next_time} : {self}")
        dict_boarding_requests = {}
        dict_start_alighting = {}
        dict_alighting_requests = {}
        list_passed_VRL = []
        c_time = current_time
        remaining_step_time = next_time - current_time
        if self.start_next_leg_first:
            add_boarding_rids, start_alighting_rids = self.start_next_leg(c_time)
            for rid in add_boarding_rids:
                dict_boarding_requests[rid] = (c_time, self.pos)
            for rid in start_alighting_rids:
                dict_start_alighting[rid] = (c_time, self.pos)
            self.start_next_leg_first = False
        # LOG.debug(f"veh update state from {current_time} to {next_time}")
        while remaining_step_time > 0:
            # LOG.debug(f" veh moving c_time {c_time} remaining time step {remaining_step_time}")
            if self.status in G_DRIVING_STATUS:
                # 1) moving: update pos and soc (call move along route with record_node_times=replay_flag)
                # LOG.debug(f"Vehicle {self.vid} is driving between {c_time} and {next_time}")
                arrival_in_time_step = self._move(c_time, remaining_step_time, current_time)
                if arrival_in_time_step == -1:
                    #   a) move until next_time; do nothing
                    remaining_step_time = 0
                else:
                    #   b) move up to destination [compute required time]
                    #       end task, start next task; continue with remaining time
                    remaining_step_time -= (arrival_in_time_step - c_time)
                    c_time = arrival_in_time_step
                    # LOG.debug(f"arrival in time step {arrival_in_time_step}")
                    add_alighting_rq, passed_VRL = self.end_current_leg(c_time)
                    for rid in add_alighting_rq:
                        dict_alighting_requests[rid] = c_time
                    if isinstance(passed_VRL, list):
                        list_passed_VRL.extend(passed_VRL)
                    else:
                        list_passed_VRL.append(passed_VRL)
                    if self.assigned_route:
                        add_boarding_rids, start_alighting_rids = self.start_next_leg(c_time)
                        for rid in add_boarding_rids:
                            dict_boarding_requests[rid] = (c_time, self.pos)
                        for rid in start_alighting_rids:
                            dict_start_alighting[rid] = (c_time, self.pos)
            elif self.status != VRL_STATES.IDLE: #elif self.status != 0 and not self.status in G_IDLE_BUSY_STATUS:
                # 2) non-moving:
                # LOG.debug(f"Vehicle {self.vid} performs non-moving task between {c_time} and {next_time}")    
                if remaining_step_time < self.cl_remaining_time:
                    #   a) duration is ongoing: do nothing
                    self.cl_remaining_time -= remaining_step_time
                    if self.assigned_route[0].stationary_process is not None:
                        self.assigned_route[0].stationary_process.update_state(remaining_step_time)
                    remaining_step_time = 0
                else:
                    #   b) duration is passed; end task, start next task; continue with remaining time
                    c_time += self.cl_remaining_time
                    # LOG.debug(f"cl remaining time {self.cl_remaining_time}")
                    remaining_step_time -= self.cl_remaining_time
                    if self.assigned_route[0].stationary_process is not None:
                        self.assigned_route[0].stationary_process.update_state(self.cl_remaining_time)
                    add_alighting_rq, passed_VRL = self.end_current_leg(c_time)
                    for rid in add_alighting_rq:
                        dict_alighting_requests[rid] = c_time
                    list_passed_VRL.append(passed_VRL)
                    if self.assigned_route:
                        add_boarding_rids, start_alighting_rids = self.start_next_leg(c_time)
                        for rid in add_boarding_rids:
                            dict_boarding_requests[rid] = (c_time, self.pos)
                        for rid in start_alighting_rids:
                            dict_start_alighting[rid] = (c_time, self.pos)
            else:
                # 3) idle without VRL
                remaining_step_time = 0
        return dict_boarding_requests, dict_alighting_requests, list_passed_VRL, dict_start_alighting

    def update_route(self):
        if self.assigned_route:
            ca = self.assigned_route[0]
            if self.pos != ca.destination_pos:
                self.cl_remaining_route = self._compute_new_route(ca.destination_pos)
                try:
                    self.cl_remaining_route.remove(self.pos[0])
                except ValueError:
                    # TODO # check out after ISTTT
                    LOG.warning(f"First node in position {self.pos} not found in currently assigned route {ca.route}!")
                # LOG.info(f"veh {self.vid} update route {self.pos} -> {ca.destination_pos} : {self.cl_remaining_route}")

    def compute_soc_consumption(self, distance:float)->float:
        """This method returns the SOC change for driving a certain given distance.

        :param distance: driving distance in meters
        :type distance: float
        :return: delta SOC (positive value!)
        :rtype: float
        """
        return distance * self.soc_per_m

    def compute_soc_charging(self, power:float, duration:float)->float:
        """This method returns the SOC change for charging a certain amount of power for a given duration.

        :param power: power of charging process in kW(!)
        :type power: float
        :param duration: duration of charging process in seconds(!)
        :type duration: float
        :return: delta SOC
        :rtype: float
        """
        return power * duration / (self.battery_size * 3600)

    def get_charging_duration(self, power:float, init_soc:float, final_soc:float=1.0)->float:
        """This method computes the charging duration required to charge the vehicle from init_soc to final_soc.

        :param power: power of charging process in kW(!); result should be in seconds
        :type power: float
        :param init_soc: soc at beginning of charging process
        :type init_soc: float in [0,1]
        :param final_soc: soc at end of charging process
        :type final_soc: float in [0,1]
        :return: duration in seconds
        :rtype: float
        """
        return (final_soc - init_soc) * self.battery_size * 3600 / power

    def get_nr_pax_without_currently_boarding(self)->int:
        """ this method returns the current number of pax for the use of setting the inititial stats for 
        the update_tt_... function in fleetControlBase.py.
        In case the vehicle is currently boarding, this method doesnt count the number of currently boarding customers
        the reason is that boarding and deboarding of customers is recognized during different timesteps of the vcl
        :return: number of pax without currently boarding ones
        :rtype: int
        """
        if self.status == VRL_STATES.BOARDING:
            return sum([rq.nr_pax for rq in self.pax if not rq.is_parcel]) - sum([rq.nr_pax for rq in self.assigned_route[0].rq_dict.get(1, []) if not rq.is_parcel])
        else:
            return sum([rq.nr_pax for rq in self.pax if not rq.is_parcel if not rq.is_parcel])
        
    def get_nr_parcels_without_currently_boarding(self)->int:
        """ this method returns the current number of parcels for the use of setting the inititial stats for 
        the update_tt_... function in fleetControlBase.py.
        In case the vehicle is currently boarding, this method doesnt count the number of currently boarding parcels
        the reason is that boarding and deboarding of parcels is recognized during different timesteps of the vcl
        :return: number of parcels without currently boarding ones
        :rtype: int
        """
        if self.status == VRL_STATES.BOARDING:
            return sum([rq.nr_pax for rq in self.pax if rq.is_parcel]) - sum([rq.nr_pax for rq in self.assigned_route[0].rq_dict.get(1, []) if rq.is_parcel])
        else:
            return sum([rq.nr_pax for rq in self.pax if rq.is_parcel])

    def _move(self, c_time:float, remaining_step_time:float, update_start_time:float)->float:
        """ this function is used internally to move the vehicle when called in update_veh_state
            -> can be overwritten in case no movement is performed within the simulation framework but externally
        :param c_time: start_time of the moving process
        :param remaining_step_time: remaining time of the current update step
        :param update_start_time: time when update step started
        :return: arrival in time step (-1 if still moving at end of update step, time of arrival at end of route otherwise"""        
        (new_pos, driven_distance, arrival_in_time_step, passed_nodes, passed_node_times) = \
            self.routing_engine.move_along_route(self.cl_remaining_route, self.pos, remaining_step_time, target_position=self.assigned_route[0].destination_pos,
                                                    sim_vid_id=(self.op_id, self.vid),
                                                    new_sim_time=c_time,
                                                    record_node_times=self.replay_flag)
        if logging.DEBUG >= LOG.getEffectiveLevel():
            LOG.debug(f"veh {self.vid} move {self.pos} -> {new_pos} driven {driven_distance} m in {remaining_step_time} s to {arrival_in_time_step} passed nodes {passed_nodes}")
        last_node = self.pos[0]
        self.pos = new_pos
        self.cl_driven_distance += driven_distance
        self.soc -= self.compute_soc_consumption(driven_distance)
        if passed_nodes:
            self.cl_driven_route.extend(passed_nodes)
        for node in passed_nodes:
            self.cl_remaining_route.remove(node)
            tmp_toll_route = [last_node, node]
            # TODO #
            _, toll_costs, _ = \
                self.routing_engine.get_zones_external_route_costs(update_start_time,
                                                                    tmp_toll_route,
                                                                    park_origin=False, park_destination=False)
            self.cl_toll_costs += toll_costs
            last_node = node
        if passed_node_times:
            self.cl_driven_route_times.extend(passed_node_times)
        return arrival_in_time_step
    
    def _compute_new_route(self, target_pos:tuple)->tp.List[int]:
        """ this function is used internally when the route has to be updated
        this is usefull in case it has to be overwritten to trigger additional processes
        :param target_pos: destination position tuple
        :return: list of node ids (route from pos to target_pos)"""
        return self.routing_engine.return_best_route_1to1(self.pos, target_pos)

# ===================================================================================================== #

class ExternallyMovingSimulationVehicle(SimulationVehicle):
    """ this class can be used for simulations where vehicle movements are controlled externally i.e. when coupling with
    an microscopic traffic simulation.
    boarding processes are still handled in this class, but vehicles only move if their positions are actively updated
    and driving legs are only ended if reaching a destination is externally triggered """
    def __init__(self, operator_id, vehicle_id, veh_attributes_dict, routing_engine, rq_db, op_output, record_route_flag, replay_flag):
        super().__init__(operator_id, vehicle_id, veh_attributes_dict, routing_engine, rq_db, op_output, record_route_flag, replay_flag)
        self._route_update_needed = False # set true if new route available or vehicle doesnt move on planned route

    def update_vehicle_position(self, veh_pos, simulation_time):
        """ this method is used to update the vehicle position in the network
        ! veh_pos can also be None to register if vehicles dont move !
        :param veh_pos: network position tuple (start_node, end_node, rel_pos) or (current_node, None, None)
        :param simulation_time: current simulation time """
        #LOG.debug(f"update pos {self} -> {veh_pos}")
        if self.status in G_DRIVING_STATUS:
            if veh_pos is None:
                if logging.DEBUG >= LOG.getEffectiveLevel():
                    LOG.debug("non moving vehicle registered? {}".format(self))
                self._route_update_needed = True
            else:
                self.pos = veh_pos
                #print(f'self.os {self.pos}')
                if self.pos[0] in self.cl_remaining_route:
                    i = self.cl_remaining_route.index(self.pos[0])
                    dr = self.cl_remaining_route[:i+1]
                    dt = [simulation_time for _ in range(i+1)]
                    self.cl_driven_route.extend(dr)
                    self.cl_driven_route_times.extend(dt)
                    self.cl_remaining_route = self.cl_remaining_route[i+1:]
                if self.pos[1] is not None:
                    if len(self.cl_remaining_route) > 0 and self.cl_remaining_route[0] != self.pos[1]:
                        LOG.warning("vehicle no longer on route!")
                        LOG.warning(f"{self}")
                        LOG.warning(f"time {simulation_time} pos {self.pos} remaining route {self.cl_remaining_route} driven route {self.cl_driven_route}")
                        self.update_route()
                        self._route_update_needed = True
                    elif len(self.cl_remaining_route) == 0:
                        LOG.warning("no route planned anymore? {} {}".format(veh_pos, self))
        elif veh_pos is not None and not self.start_next_leg_first:
            LOG.warning(f"moving without having a driving task veh {self},{self.start_next_leg_first}")
            #raise EnvironmentError(f"moving without having a driving task? {self}")

    def start_next_leg(self, simulation_time):
        """
        This function resets the current task attributes of a vehicle. Furthermore, it returns a list of currently
        boarding requests.
        in case a new driving task is started, a flag is set to indicate a new route that needs to be communicated
        :param simulation_time
        :return: list of currently boarding requests, list of starting to alight requests
        """
        LOG.debug("start next leg {}".format(self.vid))
        r = super().start_next_leg(simulation_time)
        if self.status in G_DRIVING_STATUS:
            self._route_update_needed = True
        return r
    
    def _compute_new_route(self, target_pos):
        """ a new route has to be computed -> set also flag that this route will be sent to vehicle controller """
        self._route_update_needed = True
        if logging.DEBUG >= LOG.getEffectiveLevel():
            LOG.debug(" -> compute new route for {}".format(self))
        return super()._compute_new_route(target_pos)

    def _move(self, c_time, remaining_step_time, update_start_time):
        """ overwrite the function called in update_veh_state
        -> return -1 indicating that vehicle is still moving; (controlled externally
            and can only end if reached_destination is called)"""
        return -1

    def get_new_route(self):
        """ this function is used to return the current pos of the vehicle and the route that is needed to be driven in the SUMO simulation
        if something is return (i.e. a new driven vrl needs to be started) is indicated by the flag self.start_new_route_flag
        :return: None, if no route has to be started; node_index_list otherwise
        """
        if self._route_update_needed: 
            leglist = []
            for leg in self.assigned_route:
                leglist.append(leg)
            LOG.info(f"get_pos_and_route: {self.vid}, {self.status} |{[(leg.destination_pos,leg.status) for leg in self.assigned_route]} | {self.pos} | {self.cl_remaining_route} | {[pax.rid for pax in self.pax]} | {self._route_update_needed}")
        
        if self._route_update_needed:
            #LOG.debug(f"new route for vehicle {self}")
            
            if not self.assigned_route:
                LOG.warning(f"Veh {self.vid} needs Route update but has no route assigned! {self}")
                # Vehicle without assigned FP-Route found on Edge:
                if self.pos[1] is not None:
                    LOG.debug(f" -> {self.vid} -> {[self.pos[0], self.pos[1]]}")
                    self._route_update_needed = False
                    return [self.pos[0], self.pos[1]]
                
                # Vehicle without assigned FP-Route found on Node:
                else:
                    
                    LOG.info(f" -> {self.vid} -> {[self.pos[0]]}")
                    self._route_update_needed = False
                    return [self.pos[0]]
            else:
                # New Route already saved in current Leg:
                if len(self.cl_remaining_route) > 0: 
                    route = self.cl_remaining_route
                    route = [self.pos[0]] + route
                    LOG.info(f"veh {self.vid} at {self.pos}  gets new Route  -> {route}")
                    self._route_update_needed = False
                    return route
                
                # New Route not saved in current Leg --> will hapen in next FP step --> Vehicle gets no update this time step
                else: 
                    self._route_update_needed = True
                    if self.pos[1] != None:
                        route = [self.pos[0],self.pos[1]]
                        LOG.info(f"BEFORE: veh {self.vid} clears edge {self.pos} before it gets new Route  -> {route}")
                        route = None
                        LOG.info(f"NOW: veh {self.vid} on edge {self.pos} gets no Route but will get it in next timestep. Proceeds with current Route: {route}")
                        return route

                    else:
                        route = None
                        LOG.warning(f"Veh {self.vid} at {self.pos} is at node and stays there -> {route}")
                        return route                       
               
        else:
            #LOG.debug('_route_update_needed is False')
            return None

    def assign_vehicle_plan(self, list_route_legs, sim_time, force_ignore_lock = False):
        """This method enables the fleet control modules to assign a plan to the simulation vehicles. It ends the
        previously assigned leg and starts the new one if necessary.
        :param list_route_legs: list of legs to assign to vehicle
        :type list_route_legs: list of VehicleRouteLeg
        :param sim_time: current simulation time
        :type sim_time: int
        :param force_ignore_lock: this parameter allows overwriting locked VehicleRouteLegs, except a boarding process allready started
        :type force_ignore_lock: bool
        """
        # transform rq from PlanRequest to SimulationRequest (based on RequestBase)
        # LOG.info(f"Vehicle {self.vid} before new assignment: {[str(x) for x in self.assigned_route]} at time {sim_time}")
        for vrl in list_route_legs:
            boarding_list = [self.rq_db[prq.get_rid()] for prq in vrl.rq_dict.get(1,[])]
            alighting_list = [self.rq_db[prq.get_rid()] for prq in vrl.rq_dict.get(-1,[])]
            vrl.rq_dict = {1:boarding_list, -1:alighting_list}
        #LOG.debug(f"Vehicle {self.vid} received new VRLs {[str(x) for x in list_route_legs]} at time {sim_time}")
        #LOG.debug(f"  -> current assignment: {self.assigned_route}")
        start_flag = True
        if self.assigned_route:
            if not list_route_legs or list_route_legs[0] != self.assigned_route[0]:
                if not self.assigned_route[0].locked:
                    self.end_current_leg(sim_time)
                else:
                    if force_ignore_lock and not self.assigned_route[0].status == VRL_STATES.BOARDING:
                        self.end_current_leg(sim_time)
                    else:
                        LOG.error("vid : {}".format(self.vid))
                        LOG.error("currently assigned: {}".format([str(x) for x in self.assigned_route]))
                        LOG.error("new: {}".format([str(x) for x in list_route_legs]))
                        LOG.error("current additional infos: {}".format(self.assigned_route[0].additional_str_infos()))
                        LOG.error("new additional infos: {}".format(list_route_legs[0].additional_str_infos()))
                        raise AssertionError("assign_vehicle_plan(): Trying to assign new VRLs instead of a locked VRL.")
            else:
                if list_route_legs and list_route_legs[0] == self.assigned_route[0]:
                    list_route_legs[0].started = self.assigned_route[0].started
                start_flag = False

        self.assigned_route = list_route_legs
        if list_route_legs:
            if start_flag:
                self.start_next_leg_first = True
                if self.status in G_DRIVING_STATUS or self.status == VRL_STATES.IDLE:
                    if not self.assigned_route[0].status in G_DRIVING_STATUS:
                        LOG.warning("while currently driving a new route without start driving vrl assigned {} {}".format(self, list_route_legs))
                        if self.status == VRL_STATES.IDLE:
                            next_status = VRL_STATES.ROUTE
                        else:
                            next_status = self.status
                        driving_vrl = VehicleRouteLeg(next_status, self.assigned_route[0].destination_pos, {})
                        self.assigned_route = [driving_vrl] + self.assigned_route[:]
        else: # check if vehicle needs to be stopped in aimsun control
            if self.status in G_DRIVING_STATUS:
                self._route_update_needed = True

    def reached_destination(self, simulation_time):
        """ this function is called, when the corresponding SUMO vehicle reaches its destination
        :param simulation_time: time the vehicle reached destination
        """
        

        if self.pos[1] is not None: ## Vehicle on Edge
            LOG.debug(f'cl_driven_route {self.cl_driven_route}')
            if len(self.cl_driven_route) == 0:
                print(self, "reached destination with no current leg assigned. Error?")
            elif self.cl_driven_route[-1] != self.pos[1]:
                self.cl_driven_route.append(self.pos[1])
                self.cl_driven_route_times.append(simulation_time)
            self.pos = self.routing_engine.return_node_position(self.pos[1])
       
        ## Get Driven Distance for stats
        if len(self.cl_driven_route) > 1:
            try:
                _, driven_distance = self.routing_engine.return_route_infos(self.cl_driven_route, 0.0, 0.0)
            except KeyError:
                LOG.debug(f'reached_destination had a Keyerror')
                driven_distance = 0
                if len(self.cl_driven_route) > 2:
                    for i in range(2, len(self.cl_driven_route)):
                        try:
                            tt, dis = self.routing_engine.get_section_infos(self.cl_driven_route[i-1], self.cl_driven_route[i])
                        except:
                            dis = 0
                        driven_distance += dis
                        LOG.debug(f'driven_distance {driven_distance}')
        else:
            driven_distance = 0

        if len(self.assigned_route) == 0:
            LOG.debug("no assigned route but moved -> unassignment?")
            print(f" {self.vid} no assigned route but moved -> unassignment?")
        else:
            target_pos = self.assigned_route[0].destination_pos
            if self.pos != target_pos:
                LOG.debug("reached destination but not at target {}: pos {} target pos {}".format(self, self.pos, target_pos))
                r = self._compute_new_route(target_pos)
                if len(r) <= 2:
                    LOG.debug("only one edge missed: if this is a turn, everything is fine! route: {}".format(r))
                    self.pos = target_pos
                    self.cl_driven_route.append(target_pos[0])
                    if self.cl_driven_route_times:
                        self.cl_driven_route_times.append(self.cl_driven_route_times[-1])
                    else:
                        self.cl_driven_route_times.append(0)
                        print(f"cl_driven_route_times ERROR occurred: {self.cl_driven_route_times}: applying FIX with 0")
                        LOG.warning(f"cl_driven_route_times ERROR occurred: {self.cl_driven_route_times}: applying FIX with 0 for {self}")
                    self._route_update_needed = False
                elif self.routing_engine.return_route_infos(r, 0, 0)[0] < 0.1:
                    LOG.debug("more edges but very short edges -> assume reached destination!")
                    self.pos = target_pos
                    for x in r[1:]:
                        self.cl_driven_route.append(x)
                        self.cl_driven_route_times.append( simulation_time )
                    self._route_update_needed = False
                else:
                    self.cl_remaining_route = r
                    LOG.debug(f"vehicle reached_destination but not at Target") #No occurence
                    return
                
        self.cl_driven_distance += driven_distance
        self.end_current_leg(simulation_time)
        self.start_next_leg_first = True
       
        if self.status not in G_DRIVING_STATUS:
            LOG.warning("vehicle reached destination without performing routing VRL!")
            LOG.warning("unassignment might be the reason?")
            LOG.warning(f"sim time {simulation_time} route with time {self.cl_driven_route} {self.cl_driven_route_times} | veh {self} Route Update Needed? {self._route_update_needed}")

        
        
class ExternallyControlledVehicle(ExternallyMovingSimulationVehicle):
    """ this class can be used for simulations where vehicle movements and boardings are controlled externally i.e. when coupling with
    MATSim.
    boarding processes are only registered, vehicles only move if their positions are actively updated
    and driving legs are only ended if reaching a destination is externally triggered """
    
    def __init__(self, operator_id, vehicle_id, veh_attributes_dict, routing_engine, rq_db, op_output, record_route_flag, replay_flag):
        super().__init__(operator_id, vehicle_id, veh_attributes_dict, routing_engine, rq_db, op_output, record_route_flag, replay_flag)
        self._route_update_needed = False # set true if new route available or vehicle doesnt move on planned route
        self._new_assignment_available = False # set true if new assignment available that has to be communicated to the vehicle controller
        self._current_leg_id_counter = 0
        # rids that are currently boarding / alighting at this vehicle according to the last external state update
        # (i.e. part of the ongoing stop task in MATSim). they must never be sent again in a new assignment
        self._ext_current_pick_up = set()
        self._ext_current_drop_off = set()
        # rids that have (started to) board this vehicle externally and have not started alighting yet
        # -> a pickup of these rids must never be sent again (MATSim keeps the pickup assignment of performed stops)
        self._ext_boarded = set()

    def __str__(self):
        string = f"veh {self.vid} at pos {self.pos} with soc {self.soc} leg status {self.status} remaining time {self.cl_remaining_time} number remaining legs: {len(self.assigned_route)} ob : {[rq.get_rid_struct() for rq in self.pax]}"
        string += "\n"
        string += f"current route: {[str(x) for x in self.assigned_route]}"
        return string
        
    def update_state(self, sim_time, veh_pos, rids_picked_up, rids_dropped_off, status: VRL_STATES,
                             earliest_diverge_pos, earliest_diverge_time, finished_leg_ids, current_pick_up, current_drop_off):
        """
        :param sim_time: current simulation time
        :param veh_pos: current vehicle position (tuple)
        :param rids_picked_up: list requests that have been picked up since last update
        :param rids_dropped_off: list requests that have been dropped off since last update
        :param status: TODO
        :param earliest_diverge_pos: first position where route is allowed to change
        :param earliest_diverge_time: earliest time the route is allowed to change
        :param finished_leg_ids: leg ids finished since last update
        :param current_pick_up: list of requests that are currently being picked up
        :param current_drop_off: list of requests are currently being dropped off
        """
        
        def raise_error_msg():
            LOG.error(f" -> error in state update! {self} | {veh_pos} | {rids_picked_up} | {rids_dropped_off} | {status} | {finished_leg_ids} | current pu {current_pick_up} do {current_drop_off}")
            LOG.error(f"{[x for x in self.assigned_route]}")
            raise EnvironmentError(f"Error in incoming state: {veh_pos} |{rids_picked_up} | {rids_dropped_off} | {status} | {finished_leg_ids} \n <-> \n {self} \n {[x.id for x in self.assigned_route]}")
        
        #LOG.info(f"update state veh {self}")
        #LOG.info(f"new: veh pos {veh_pos} | picked up {rids_picked_up} | dropped off {rids_dropped_off} | status {status} | finished leg ids {finished_leg_ids} | current pick up {current_pick_up} | current drop off {current_drop_off}")
        self._ext_current_pick_up = set(current_pick_up)
        self._ext_current_drop_off = set(current_drop_off)
        self._ext_boarded.update(current_pick_up)
        self._ext_boarded.update(rids_picked_up)
        self._ext_boarded.difference_update(current_drop_off)
        self._ext_boarded.difference_update(rids_dropped_off)

        if self.start_next_leg_first:
            self.start_next_leg(sim_time)
            self.start_next_leg_first = False
            LOG.info(f" -> remove start_next_leg_first flag")
        
        done_VRLs = []
                    
        if status in G_DRIVING_STATUS:
            if self.status in G_DRIVING_STATUS:
                self.update_vehicle_position(veh_pos, sim_time)
            else:
                if self.status != VRL_STATES.IDLE:
                    done_VRL = self.end_current_leg(sim_time)[1]
                    if type(done_VRL) == dict and len(done_VRL) == 0:
                        pass
                    else:
                        done_VRLs.append(done_VRL)
                LOG.debug(f" -> start next leg because driving again")
                self.start_next_leg(sim_time)
                if self.status not in G_DRIVING_STATUS:
                    raise_error_msg()
        elif status == VRL_STATES.IDLE:
            LOG.debug(f" -> currently idle")
            if self.status != VRL_STATES.IDLE:
                done_VRL = self.end_current_leg(sim_time)[1]
                if type(done_VRL) == dict and len(done_VRL) == 0:
                    pass
                else:
                    done_VRLs.append(done_VRL)
                
                if len(self.assigned_route) > 0 and self.assigned_route[0].status == VRL_STATES.REPO_TARGET:
                    self.start_next_leg(sim_time)
                    done_VRL = self.end_current_leg(sim_time)[1]
                    if type(done_VRL) == dict and len(done_VRL) == 0:
                        pass
                    else:
                        done_VRLs.append(done_VRL)
                        
                if len(self.assigned_route) > 0:
                    raise_error_msg()
        else:
            LOG.debug(f" -> currently boarding")
            if self.status in G_DRIVING_STATUS:
                self.update_vehicle_position(veh_pos, sim_time)
                next_planned_pos = self.assigned_route[1].destination_pos
                if next_planned_pos != veh_pos:
                    LOG.warning(f"boarding/drop off but not at next planned pos? {self} | {veh_pos} | {next_planned_pos}")
                done_VRL = self.end_current_leg(sim_time)[1]
                if type(done_VRL) == dict and len(done_VRL) == 0:
                    pass
                else:
                    done_VRLs.append(done_VRL)
                    
                if len(self.assigned_route) > 0 and self.assigned_route[0].status == VRL_STATES.REPO_TARGET:
                    self.start_next_leg(sim_time)
                    done_VRL = self.end_current_leg(sim_time)[1]
                    if type(done_VRL) == dict and len(done_VRL) == 0:
                        pass
                    else:
                        done_VRLs.append(done_VRL)
                    
                if len(self.assigned_route) > 0:
                    LOG.debug(f" -> start next leg because not driving anymore")
                    if self.pos != self.assigned_route[0].destination_pos:
                        LOG.warning(f"boarding but not at planned pos? {veh_pos} <-> {self.assigned_route[0].destination_pos} | {self}")
                        self.pos = self.assigned_route[0].destination_pos
                    self.start_next_leg(sim_time)
                    if (len(current_pick_up) != 0 or len(current_drop_off) != 0):
                        LOG.debug(f"current boarding process! pu {current_pick_up} | do {current_drop_off}")
                        LOG.debug(f"current leg: {self.assigned_route[0]}")
                        if self.status != VRL_STATES.BOARDING:
                            raise_error_msg()
            elif self.status == VRL_STATES.BOARDING:
                scheduled_pick_up = [rq.get_rid() for rq in self.assigned_route[0].rq_dict.get(1, [])]
                scheduled_drop_off = [rq.get_rid() for rq in self.assigned_route[0].rq_dict.get(-1, [])]
                if set(sorted(scheduled_pick_up)) != set(sorted(current_pick_up)) or set(sorted(scheduled_drop_off)) != set(sorted(current_drop_off)):
                    problem_fixed = False
                    if len(self.assigned_route) > 1 and self.assigned_route[1].status == VRL_STATES.BOARDING:
                        next_scheduled_pick_up = [rq.get_rid() for rq in self.assigned_route[1].rq_dict.get(1, [])]
                        next_scheduled_drop_off = [rq.get_rid() for rq in self.assigned_route[1].rq_dict.get(-1, [])]
                        if (set(sorted(next_scheduled_pick_up)) == set(sorted(current_pick_up)) and set(sorted(next_scheduled_drop_off)) == set(sorted(current_drop_off))):
                            LOG.debug(f" -> two boardings at same location: next boarding has started")
                            done_VRL = self.end_current_leg(sim_time)[1]
                            if type(done_VRL) == dict and len(done_VRL) == 0:
                                pass
                            else:
                                done_VRLs.append(done_VRL)
                            self.start_next_leg(sim_time)
                            if self.status != VRL_STATES.BOARDING:
                                raise_error_msg()
                            problem_fixed = True
                    if not problem_fixed:
                        LOG.error(f"boarding/drop off but not matching planned requests? {self} | {veh_pos} | planned pu {scheduled_pick_up} do {scheduled_drop_off} | current pu {current_pick_up} do {current_drop_off}")
                        raise_error_msg()
            else:
                self.start_next_leg(sim_time)
                if self.status != VRL_STATES.BOARDING:
                    LOG.warning(f"still not boarding after starting next leg? {self}")
                    done_VRL = self.end_current_leg(sim_time)[1]
                    if type(done_VRL) == dict and len(done_VRL) == 0:
                        pass
                    else:
                        done_VRLs.append(done_VRL)
                    if self.pos != self.assigned_route[0].destination_pos:
                        LOG.warning(f"boarding but not at planned pos? (2) {veh_pos} <-> {self.assigned_route[0].destination_pos} | {self}")
                        self.pos = self.assigned_route[0].destination_pos
                    self.start_next_leg(sim_time)
                    if self.status != VRL_STATES.BOARDING:
                        raise_error_msg()
                
            if len(self.assigned_route) == 0 and (len(current_pick_up) != 0 or len(current_drop_off) != 0):
                LOG.error(f"current boarding process but not route assigned! pu {current_pick_up} | do {current_drop_off}")
                LOG.error(f"current leg: {self.assigned_route[0]}")
                LOG.error(f"{self}")
                raise_error_msg()
        
        if logging.DEBUG >= LOG.getEffectiveLevel():
            LOG.debug(f"new state: {self}")
                    
        return done_VRLs
                
    def _keep_ongoing_boarding_leg(self, list_route_legs):
        """ If the vehicle is currently performing a boarding/alighting leg (i.e. an ongoing stop task in MATSim) and the new
        plan does not start with exactly this leg (e.g. because a new request was added to the ongoing stop or the duration
        changed), the ongoing leg would be replaced by a new, not started leg. This new leg would then be sent to MATSim
        again, which re-assigns requests that are already part of the ongoing MATSim stop task
        ("Request ... is assigned for pickup to vehicle X but is already assigned to vehicle X").
        Here, the ongoing leg is kept as first leg and the requests it already serves are removed from the following legs.
        Remaining requests of the replaced stop are kept in a separate (subsequent) stop at the same position.
        :param list_route_legs: new list of VehicleRouteLegs
        :return: adapted list of VehicleRouteLegs
        """
        def rid_sets(leg):
            return ({rq.get_rid() for rq in leg.rq_dict.get(1, [])}, {rq.get_rid() for rq in leg.rq_dict.get(-1, [])})

        # ongoing stop leg (already part of the current external stop task)
        current_leg = None
        ongoing_pu, ongoing_do = set(), set()
        if self.assigned_route and not self.start_next_leg_first:
            leg0 = self.assigned_route[0]
            if leg0.started and leg0.status not in G_DRIVING_STATUS and self.status == leg0.status:
                ongoing_pu, ongoing_do = rid_sets(leg0)
                if len(ongoing_pu) > 0 or len(ongoing_do) > 0:
                    current_leg = leg0

        # pickups that must not be sent again: ongoing ones and those that already boarded externally
        blocked_pu = ongoing_pu | self._ext_boarded | self._ext_current_pick_up
        blocked_do = ongoing_do | self._ext_current_drop_off
        if len(blocked_pu) == 0 and len(blocked_do) == 0:
            return list_route_legs

        new_legs = []
        found_pu, found_do = set(), set()
        removed_pu, removed_do = set(), set()
        first_new_leg = list_route_legs[0] if len(list_route_legs) > 0 else None
        first_new_leg_sets = rid_sets(first_new_leg) if first_new_leg is not None else None
        for leg in list_route_legs:
            pu = leg.rq_dict.get(1, [])
            do = leg.rq_dict.get(-1, [])
            rem_pu = [rq for rq in pu if rq.get_rid() not in blocked_pu]
            rem_do = [rq for rq in do if rq.get_rid() not in blocked_do]
            if len(rem_pu) != len(pu) or len(rem_do) != len(do):
                filtered_pu = {rq.get_rid() for rq in pu} - {rq.get_rid() for rq in rem_pu}
                filtered_do = {rq.get_rid() for rq in do} - {rq.get_rid() for rq in rem_do}
                found_pu.update(filtered_pu & ongoing_pu)
                found_do.update(filtered_do & ongoing_do)
                removed_pu.update(filtered_pu - ongoing_pu)
                removed_do.update(filtered_do - ongoing_do)
                if len(rem_pu) == 0 and len(rem_do) == 0 and leg.stationary_process is None:
                    # leg completely covered by the ongoing leg / already performed
                    continue
                leg.rq_dict = {1: rem_pu, -1: rem_do}
            new_legs.append(leg)

        if current_leg is not None:
            if first_new_leg is None or first_new_leg.status != current_leg.status \
                    or first_new_leg_sets != (ongoing_pu, ongoing_do) \
                    or first_new_leg.destination_pos != current_leg.destination_pos:
                LOG.warning(f"vid {self.vid}: new assignment changes ongoing stop leg {current_leg} -> keep ongoing leg. "
                            f"new first leg: {first_new_leg}")
            if found_pu != ongoing_pu or found_do != ongoing_do:
                LOG.warning(f"vid {self.vid}: new assignment misses requests of ongoing stop: "
                            f"pu {ongoing_pu - found_pu} do {ongoing_do - found_do}")
            new_legs = [current_leg] + new_legs
        if len(removed_pu) > 0 or len(removed_do) > 0:
            LOG.warning(f"vid {self.vid}: new assignment contains pickups of already boarded requests {removed_pu} "
                        f"/ drop offs of currently alighting requests {removed_do} -> removed")
        return new_legs

    def assign_vehicle_plan(self, list_route_legs, sim_time, force_ignore_lock=False):
        list_route_legs = self._keep_ongoing_boarding_leg(list_route_legs)
        if self.assigned_route and len(list_route_legs) > 0:
            if list_route_legs[0] != self.assigned_route[0]:
                if list_route_legs[0].status not in G_DRIVING_STATUS and self.assigned_route[0].status in G_DRIVING_STATUS:
                    driving_vrl = VehicleRouteLeg(self.assigned_route[0].status, list_route_legs[0].destination_pos, {}) # this vrl will be removed shortly after when the boarding process is triggered outside fleetpy
                    list_route_legs = [driving_vrl] + list_route_legs[:]
                    LOG.warning(f"for vid {self.vid}: add driving vrl {driving_vrl} to new assignment {list_route_legs}")
        r = super().assign_vehicle_plan(list_route_legs, sim_time, force_ignore_lock=force_ignore_lock)
        self._new_assignment_available = True
        self.start_next_leg_first = False
        for leg in self.assigned_route:
            if leg.id is None:
                leg.set_id(self._current_leg_id_counter)
                self._current_leg_id_counter += 1
        return r
    
    def get_new_assignment(self, sim_time):
        if logging.DEBUG >= LOG.getEffectiveLevel():
            LOG.debug(f"get new assignment: {self}")
        if not self._new_assignment_available:
            return None
        else:
            assignment_list = []
            for i, leg in enumerate(self.assigned_route):
                if leg.status in G_DRIVING_STATUS:
                    continue
                if i == 0 and leg.status not in G_DRIVING_STATUS and leg.started: # skip currently ongoing stop tasks
                    LOG.debug(f"skip current ongoing stop leg : {leg}")
                    continue
                boarding_rids = [rq.get_rid() for rq in leg.rq_dict.get(1, [])]
                alighting_rids = [rq.get_rid() for rq in leg.rq_dict.get(-1, [])]
                # safety net: requests that are part of the ongoing external stop task or already boarded must not be assigned again
                blocked_pu = self._ext_current_pick_up | self._ext_boarded
                if any(rid in blocked_pu for rid in boarding_rids) or any(rid in self._ext_current_drop_off for rid in alighting_rids):
                    LOG.warning(f"vid {self.vid}: leg {leg} contains requests of the ongoing external stop or already boarded "
                                f"(pu {blocked_pu & set(boarding_rids)} do {self._ext_current_drop_off & set(alighting_rids)}) -> removed from assignment")
                    boarding_rids = [rid for rid in boarding_rids if rid not in blocked_pu]
                    alighting_rids = [rid for rid in alighting_rids if rid not in self._ext_current_drop_off]
                    if len(boarding_rids) == 0 and len(alighting_rids) == 0:
                        continue
                assignment_list.append({
                    "pos" : leg.destination_pos,
                    "duration" : leg.duration,
                    "earliest_start_time" : leg.earliest_start_time,
                    "boarding_rids" : boarding_rids,
                    "alighting_rids" : alighting_rids,
                    "id" : leg.id
                })
            self._new_assignment_available = False
            return assignment_list
        	

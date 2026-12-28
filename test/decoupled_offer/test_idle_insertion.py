"""Compare direct insertion into an idle vehicle with FleetPy's general search."""

from copy import copy
import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.fleetctrl.planning.PlanRequest import PlanRequest
from src.fleetctrl.planning.VehiclePlan import RoutingTargetPlanStop, VehiclePlan
from src.fleetctrl.pooling.immediate.decoupled_insertion import find_best_insertion
from src.fleetctrl.pooling.immediate.insertion import insert_prq_in_selected_veh_list
from src.misc.globals import VRL_STATES
from studies.decoupled_offer.run_stage1 import BatchHarness


class IdleInsertionTest(TestCase):
    """Keep the original candidate generator as a reference for the same live fleet."""

    def setUp(self):
        # Identical vehicles at node 9 have a nonzero approach to the pickup at node 0.
        sim = BatchHarness(vehicles=(9, 9))
        ctrl = self.ctrl = sim.controller
        self.request = sim.demand.future_requests[0][1]
        ctrl.rq_dict[1] = PlanRequest(self.request, ctrl.routing_engine,
                                      max_wait_time=300, max_detour_time_factor=40, boarding_time=ctrl.const_bt)
        self.trial = copy(ctrl.rq_dict[1])

    def _reference(self):
        ctrl = self.ctrl
        plans = {vid: plan.copy() for vid, plan in ctrl.veh_plans.items()}
        requests = {**ctrl.rq_dict, 1: self.trial}

        options = insert_prq_in_selected_veh_list(
            ctrl.sim_vehicles, plans, self.trial, ctrl.vr_ctrl_f, ctrl.routing_engine, requests, 0,
            ctrl.const_bt, ctrl.add_bt, force_feasible_assignment=True)
        return min((option for option in options if math.isfinite(option[2])),
                   key=lambda item: (item[2], item[0]), default=None)

    def _compare(self, expected_vid):
        ctrl = self.ctrl
        before = ctrl.fleet_state_observer.observe(ctrl, 0)
        expected = self._reference()
        actual = ctrl._find_insertion(0, self.trial)
        # Even a failed search must leave the live utility cache, routes and request limits intact.
        self.assertEqual(ctrl.fleet_state_observer.observe(ctrl, 0), before)
        if expected_vid is None:
            self.assertIsNone(expected)
            self.assertIsNone(actual)
            return
        self.assertEqual(expected[0], expected_vid)
        self.assertIsNotNone(actual)
        vid, plan, delta = actual
        self.assertEqual((vid, plan.vid, delta), (expected_vid, expected_vid, expected[2]))
        self.assertIsNot(plan, ctrl.veh_plans[vid])
        self.assertEqual(plan.pax_info, expected[1].pax_info)

        def stops(candidate):
            return [(s.get_pos(), s.boarding_dict, s.get_change_nr_pax(), s.get_boarding_time_constraint_dicts(),
                     s.get_duration_and_earliest_departure(), s.get_planned_arrival_and_departure_time(),
                     s.get_planned_arrival_and_departure_soc()) for s in candidate.list_plan_stops]

        self.assertEqual(stops(plan), stops(expected[1]))
        return plan

    def test_tie_break_and_cached_baseline_utility(self):
        # Both vehicles arrive early and must wait until the earliest pickup.
        self.trial.set_new_pickup_time_constraint(180, 120)
        self.assertEqual(self._compare(0).pax_info[1][0], 120)
        # The same candidate cost has a smaller increment on vehicle 1.
        self.ctrl.veh_plans[1].set_utility(7.5)
        self._compare(1)

    def test_finite_wait_and_native_stop_rounding(self):
        pickup, dropoff = self._compare(0).pax_info[1]
        self.trial.set_new_pickup_time_constraint(5)
        self._compare(None)
        # Match the general insertion search on either side of a whole second.
        self.trial.set_new_pickup_time_constraint((pickup + math.floor(pickup)) / 2)
        self._compare(0)
        self.trial.set_new_pickup_time_constraint(math.floor(pickup))
        self._compare(None)
        self.trial.set_new_pickup_time_constraint(pickup)
        self.trial.set_new_max_trip_time((dropoff + math.floor(dropoff)) / 2 - pickup)
        self._compare(0)
        self.trial.set_new_max_trip_time(math.floor(dropoff) - pickup)
        self._compare(None)

    def test_capacity_and_energy_on_both_legs(self):
        self.trial.nr_pax = 2
        self._compare(None)
        self.trial.nr_pax = 1
        first, second = self.ctrl.sim_vehicles
        first.soc = 0
        self._compare(1)
        # The second car can reach the pickup but cannot finish the passenger trip.
        _, _, approach = self.ctrl.routing_engine.return_travel_costs_1to1(second.pos, self.trial.o_pos)
        second.soc = second.compute_soc_consumption(approach + self.trial.init_direct_td / 2)
        self._compare(None)

    def test_locked_task_still_uses_general_insertion(self):
        free, busy = self.ctrl.sim_vehicles
        stop = RoutingTargetPlanStop(busy.pos, duration=60, locked=True)
        self.ctrl.veh_plans[busy.vid] = VehiclePlan(busy, 0, self.ctrl.routing_engine, [stop])
        target = "src.fleetctrl.pooling.immediate.decoupled_insertion.find_best_insertion"
        with patch(target, wraps=find_best_insertion) as search:
            self._compare(free.vid)
            self.assertEqual([v.vid for call in search.call_args_list for v in call.args[0]], [busy.vid])
            self.assertIs(search.call_args.args[4], self.ctrl.routing_engine)
        free.status = VRL_STATES.OUT_OF_SERVICE
        self.assertTrue(self._compare(busy.vid).list_plan_stops[0].is_locked())

    def test_equal_cost_across_paths_still_prefers_lower_vehicle_id(self):
        # A locked stop at the current position costs nothing, but requires
        # general insertion. Its candidate is visited after the idle car's.
        busy, free = self.ctrl.sim_vehicles
        stop = RoutingTargetPlanStop(busy.pos, duration=0, locked=True)
        self.ctrl.veh_plans[busy.vid] = VehiclePlan(busy, 0, self.ctrl.routing_engine, [stop])
        selected = self._compare(busy.vid)
        self.assertTrue(selected.list_plan_stops[0].is_locked())
        busy_cost = self.ctrl._find_insertion(0, self.trial)[2]
        busy.status = VRL_STATES.OUT_OF_SERVICE
        self.assertEqual(self._compare(free.vid).pax_info, selected.pax_info)
        self.assertEqual(self.ctrl._find_insertion(0, self.trial)[2], busy_cost)

    def test_on_edge_and_already_at_pickup(self):
        first, second = self.ctrl.sim_vehicles
        first.pos, second.pos = (9, 2965, 0.25), (9, 2965, 0.75)
        self._compare(second.vid)
        first.pos = self.trial.o_pos
        plan = self._compare(first.vid)
        self.assertEqual(plan.pax_info[1][0], 0)
        # A committed deadline must never leak to another two-stop candidate.
        plan.list_plan_stops[1].latest_arrival_time_dict[1] = 123
        self.assertEqual(self._compare(first.vid).list_plan_stops[1].latest_arrival_time_dict, {})

    def test_mixed_precision_approach_matches_general_search(self):
        # On this edge, 1.0 - progress can round differently for float32 and
        # float even when the two positions compare equal as dictionary keys.
        ctrl = self.ctrl
        self.trial = PlanRequest(self.request, ctrl.routing_engine, boarding_time=ctrl.const_bt,
                                 pickup_pos=(3101, None, None))
        p = np.nextafter(np.float32(0.25), np.float32(1))
        for values in ((p, float(p)), (float(p), p)):
            with self.subTest(first_type=type(values[0])):
                for vehicle, progress in zip(ctrl.sim_vehicles, values):
                    vehicle.pos = (120, 3101, progress)
                # NumPy versions differ in scalar promotion. Always use the
                # general insertion search as the reference for this platform.
                self._compare(self._reference()[0])

    def test_only_feasible_vehicle_at_mixed_precision_deadline(self):
        ctrl = self.ctrl
        engine = ctrl.routing_engine
        travel = engine.return_travel_costs_1to1
        self.trial.set_new_pickup_time_constraint(90)
        first, second = ctrl.sim_vehicles
        first.pos = (9, 2965, np.float32(0.25))
        second.pos = (9, 2965, 0.25)

        def at_deadline(origin, destination):
            if destination == self.trial.o_pos:
                # Straddle the native whole-second limit independently of
                # scalar promotion in the installed NumPy version.
                duration = 90.000004 if type(origin[2]) is np.float32 else 90.0
                return duration, duration, 100.0
            return travel(origin, destination)

        with patch.object(engine, "return_travel_costs_1to1", side_effect=at_deadline):
            self.assertEqual(self._compare(second.vid).pax_info[1][0], 90)

    def test_other_objective_keeps_the_general_search_and_original_router(self):
        sim = BatchHarness(vehicles=(9, 9), op_vr_control_func_dict={"func_key": "total_distance"})
        self.ctrl = sim.controller
        self.ctrl.rq_dict[1] = copy(self.trial)
        target = "src.fleetctrl.pooling.immediate.decoupled_insertion.insert_prq_in_selected_veh_list"
        with patch(target, wraps=insert_prq_in_selected_veh_list) as search:
            self._compare(0)
            self.assertEqual(search.call_args.args[0], self.ctrl.sim_vehicles)
            self.assertIs(search.call_args.args[4], self.ctrl.routing_engine)

    def test_idle_search_uses_the_current_routing_engine(self):
        ctrl = self.ctrl
        engine = ctrl.routing_engine
        travel = engine.return_travel_costs_1to1
        approach = ctrl.sim_vehicles[0].pos, self.trial.o_pos
        extra = 0

        def dynamic(origin, destination):
            cost, duration, distance = travel(origin, destination)
            return cost, duration + (extra if (origin, destination) == approach else 0), distance

        # A new search at the same clock time must see a changed travel time.
        with patch.object(engine, "return_travel_costs_1to1", side_effect=dynamic), \
                patch.object(ctrl, "vr_ctrl_f", wraps=ctrl.vr_ctrl_f) as score:
            first = ctrl._find_insertion(0, self.trial)[1]
            extra = 15
            second = ctrl._find_insertion(0, self.trial)[1]
            self.assertTrue(score.called)
            for call in score.call_args_list:
                self.assertIs(call.args[4], engine)
            self.assertAlmostEqual(second.pax_info[1][0] - first.pax_info[1][0], extra)

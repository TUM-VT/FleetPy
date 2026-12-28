"""Compare candidate selection on occupied plans with the original insertion generator."""

from copy import copy
from unittest import TestCase
from unittest.mock import patch

from src.fleetctrl.planning.PlanRequest import PlanRequest
from src.fleetctrl.planning.VehiclePlan import PlanStop
from src.fleetctrl.pooling.immediate.decoupled_insertion import _iter_insertion_plans
from src.fleetctrl.pooling.immediate.insertion import simple_insert
from src.observer.fleet_state.FleetStateObserver import extract_vehicle_plan
from studies.decoupled_offer.run_stage1 import BatchHarness


def _order(plan):
    # All four locations are distinct, so the sequence identifies the insertion positions.
    return tuple(stop.get_pos()[0] for stop in plan.list_plan_stops)


class InsertionSelectionTest(TestCase):
    def setUp(self):
        sim = BatchHarness(vehicles=(9, 9), op_fleet_composition={"default_vehtype": 2})
        ctrl = self.ctrl = sim.controller
        arrivals = sim.demand.future_requests[0]
        ctrl.rq_dict[1] = PlanRequest(arrivals[1], ctrl.routing_engine, boarding_time=ctrl.const_bt)
        self.trial = copy(ctrl.rq_dict[1])
        self.candidates = {}
        self.expected_scores = []
        for vehicle in ctrl.sim_vehicles:
            # One existing trip per vehicle, with room and time to serve the new rider
            # before, alongside or after that trip. No solver decisions enter the fixture.
            vid = vehicle.vid
            rid = vid + 2
            request = PlanRequest(arrivals[rid], ctrl.routing_engine, boarding_time=ctrl.const_bt,
                                  pickup_pos=(5, None, None), dropoff_pos=(7, None, None))
            ctrl.rq_dict[rid] = request
            plan = next(self._insertions(vehicle, request))
            plan.set_utility(None)
            ctrl.veh_plans[vid] = plan
            candidates = list(self._insertions(vehicle, self.trial))
            self.candidates[vid] = candidates
            self.assertEqual(len({_order(candidate) for candidate in candidates}), 6)
            self.expected_scores.append((vid, _order(plan)))
            self.expected_scores.extend((vid, _order(candidate)) for candidate in candidates)

    def _insertions(self, vehicle, request):
        ctrl = self.ctrl
        return simple_insert(ctrl.routing_engine, 0, vehicle, ctrl.veh_plans[vehicle.vid].copy(),
                             request, ctrl.const_bt, ctrl.add_bt)

    def _select(self, cost, expected_vid, expected_plan, expected_delta):
        ctrl = self.ctrl
        scores = []

        def score(t, vehicle, plan, requests, routing_engine):
            # Capture values immediately so later edits to a working plan cannot change the trace.
            order = _order(plan)
            scores.append((vehicle.vid, order))
            return cost(vehicle.vid, order)

        before = ctrl.fleet_state_observer.observe(ctrl, 0)
        with patch.object(ctrl, "vr_ctrl_f", score):
            vid, plan, delta = ctrl._find_insertion(0, self.trial)
        self.assertEqual(scores, self.expected_scores)
        self.assertEqual((vid, plan.vid, delta), (expected_vid, expected_vid, expected_delta))
        self.assertEqual(_order(plan), _order(expected_plan))
        self.assertEqual(plan.pax_info, expected_plan.pax_info)
        self.assertEqual([s.get_planned_arrival_and_departure_time() for s in plan.list_plan_stops],
                         [s.get_planned_arrival_and_departure_time() for s in expected_plan.list_plan_stops])
        self.assertEqual(ctrl.fleet_state_observer.observe(ctrl, 0), before)
        return plan

    def test_merged_stops_match_native_order_and_constraints(self):
        ctrl = self.ctrl
        vehicle = ctrl.sim_vehicles[0]
        before = ctrl.fleet_state_observer.observe(ctrl, 0)
        for origin, destination in ((5, 3), (0, 7), (5, 7), (7, 5)):
            with self.subTest(origin=origin, destination=destination):
                trial = copy(self.trial)
                trial.o_pos, trial.d_pos = (origin, None, None), (destination, None, None)
                base = ctrl.veh_plans[vehicle.vid]
                args = ctrl.routing_engine, 0, vehicle
                # A nonzero extra boarding duration exposes incorrect stop merges.
                expected = list(simple_insert(*args, base, trial, ctrl.const_bt, 7))
                candidates = [p.copy() for p in _iter_insertion_plans(*args, base.copy(), trial, ctrl.const_bt, 7)]
                self.assertTrue(expected)
                self.assertEqual([extract_vehicle_plan(p) for p in candidates],
                                 [extract_vehicle_plan(p) for p in expected])
        self.assertEqual(ctrl.fleet_state_observer.observe(ctrl, 0), before)

    def test_temporary_lock_is_respected_only_on_the_search_input(self):
        ctrl = self.ctrl
        for plan in ctrl.veh_plans.values():
            plan.list_plan_stops[0].set_infeasible_locked(True)
        before = ctrl.fleet_state_observer.observe(ctrl, 0)
        # Prefer the earliest pickup. The original first stop must still come first.
        def pickup_time(t, vehicle, plan, requests, routing):
            return plan.pax_info.get(1, [0])[0]

        with patch.object(ctrl, "vr_ctrl_f", pickup_time):
            _, candidate, _ = ctrl._find_insertion(0, self.trial)
        self.assertEqual(candidate.list_plan_stops[0].get_pos(), (5, None, None))
        self.assertFalse(any(stop.is_infeasible_locked() for stop in candidate.list_plan_stops))
        self.assertEqual(ctrl.fleet_state_observer.observe(ctrl, 0), before)

    def test_default_objective_matches_full_candidate_search(self):
        # Compare the real objective as well as the controlled tie cases below.
        ctrl = self.ctrl
        requests = {**ctrl.rq_dict, 1: self.trial}
        options = []
        for vehicle in ctrl.sim_vehicles:
            vid = vehicle.vid
            base = ctrl.vr_ctrl_f(0, vehicle, ctrl.veh_plans[vid], requests, ctrl.routing_engine)
            for candidate in self.candidates[vid]:
                cost = ctrl.vr_ctrl_f(0, vehicle, candidate, requests, ctrl.routing_engine)
                options.append((cost - base, vid, candidate))
        cost, vid, expected = min(options, key=lambda item: item[:2])
        selected, plan, delta = ctrl._find_insertion(0, self.trial)
        self.assertEqual((delta, selected, _order(plan)), (cost, vid, _order(expected)))
        self.assertEqual(plan.pax_info, expected.pax_info)

    def test_equal_cost_keeps_first_candidate_after_full_enumeration(self):
        # All insertions increase cost equally. The first candidate on vehicle 0 must survive
        # every subsequent edit to the working plan and the search on vehicle 1.
        winner = self._select(lambda vid, order: len(order), 0, self.candidates[0][0], 2)
        before = self.ctrl.fleet_state_observer.observe(self.ctrl, 0)
        winner.pax_info[2][0] = -1
        winner.list_plan_stops[-1].max_trip_time_dict[2] = -1
        for stop in winner.list_plan_stops:
            for riders in stop.boarding_dict.values():
                riders.clear()
        winner.list_plan_stops.clear()
        self.assertEqual(self.ctrl.fleet_state_observer.observe(self.ctrl, 0), before)

    def test_scoring_exception_does_not_mutate_installed_plans(self):
        ctrl = self.ctrl
        before = ctrl.fleet_state_observer.observe(ctrl, 0)
        with patch.object(ctrl, "vr_ctrl_f", side_effect=[0, 5, RuntimeError("interrupted")]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                ctrl._find_insertion(0, self.trial)
        self.assertEqual(ctrl.fleet_state_observer.observe(ctrl, 0), before)

    def test_custom_stop_copy_uses_the_original_search(self):
        class SpecialStop(PlanStop):
            def copy(self):
                return super().copy()

        ctrl = self.ctrl
        plan = ctrl.veh_plans[0]
        stop = plan.list_plan_stops[0]
        special = SpecialStop(stop.get_pos())
        special.__dict__.update(vars(stop))
        plan.list_plan_stops[0] = special
        target = "src.fleetctrl.pooling.immediate.decoupled_insertion.find_best_insertion"
        with patch(target, side_effect=AssertionError("Special copy requires the original search")):
            self.assertIsNotNone(ctrl._find_insertion(0, self.trial))

    def test_later_vehicle_wins_on_incremental_cost(self):
        # Vehicle 1 has a higher absolute cost but a smaller increase on its penultimate plan.
        target = self.candidates[1][-2]

        def cost(vid, order):
            if len(order) == 2:
                return (100, 125)[vid]
            if vid == 0:
                return 110
            return 128 if order == _order(target) else 145

        self._select(cost, 1, target, 3)

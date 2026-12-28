"""Check insertion while an unlocked Alonso-Mora repositioning trip is in progress."""

from unittest import TestCase
from unittest.mock import patch

from src.fleetctrl.planning.PlanRequest import PlanRequest
from src.fleetctrl.planning.VehiclePlan import PlanStop, RoutingTargetPlanStop, VehiclePlan
from src.fleetctrl.pooling.immediate import decoupled_insertion
from src.fleetctrl.pooling.immediate.insertion import insert_prq_in_selected_veh_list
from src.misc.globals import G_PLANSTOP_STATES, G_VR_LEG_DISTANCE, G_VR_LEG_END_TIME, G_VR_STATUS, VRL_STATES
from studies.decoupled_offer.run_stage1 import BatchHarness


def _fixture(wait=300):
    """Send vehicle 0 towards node 6 and introduce a trip from 10 to 32 at t=60."""
    sim = BatchHarness(op_repo_method="AlonsoMoraRepositioning", op_repo_timestep=60,
                       op_repo_horizons=[0, 300], op_repo_lock=False, op_max_wait_time=wait,
                       verify_fleet_state_consistency=True)
    ctrl = sim.controller
    first = sim.demand.future_requests[0]
    ctrl.repo.register_rejected_customer(PlanRequest(first[4], ctrl.routing_engine, boarding_time=ctrl.const_bt), 0)
    trip = first.pop(1)
    trip.rq_time = trip.earliest_start_time = 60
    trip.o_pos, trip.d_pos = (10, None, None), (32, None, None)
    sim.demand.future_requests[60] = {1: trip}
    sim.step(0, admitted=())
    return sim


class RepositionInsertionTest(TestCase):
    def test_preview_from_current_edge_keeps_unselected_move(self):
        sim = _fixture()
        ctrl = sim.controller
        vehicle = ctrl.sim_vehicles[0]
        trial = PlanRequest(sim.demand.future_requests[60][1], ctrl.routing_engine, max_wait_time=300,
                            max_detour_time_factor=ctrl.max_dtf, boarding_time=ctrl.const_bt)

        def inspect(state):
            self.assertEqual(vehicle.status, VRL_STATES.REPOSITION)
            self.assertIsNotNone(vehicle.pos[2])
            self.assertGreater(ctrl.veh_plans[0].utility, 0)
            # Native insertion on an empty plan gives the incremental cost from
            # this edge without credit for the remainder of the old drive.
            empty = VehiclePlan(vehicle, 60, ctrl.routing_engine, [])
            _, expected, delta = insert_prq_in_selected_veh_list(
                [vehicle], {0: empty}, trial, ctrl.vr_ctrl_f, ctrl.routing_engine, {1: trial},
                60, ctrl.const_bt, ctrl.add_bt, force_feasible_assignment=True)[0]
            for optimized in (True, False):
                with self.subTest(optimized=optimized), patch.object(ctrl, "_use_idle_insertion", optimized):
                    vid, candidate, cost = ctrl.preview_insertion(60, state.snapshot_id, trial)
                    self.assertEqual(vid, 0)
                    self.assertEqual([s.pos[0] for s in candidate.list_plan_stops], [10, 32])
                    self.assertEqual(candidate.pax_info, expected.pax_info)
                    self.assertAlmostEqual(cost, delta)
                    self.assertEqual(ctrl.fleet_state_observer.extract(ctrl, 60), state)
            with patch.object(ctrl, "repo", None):
                _, unchanged, _ = ctrl.preview_insertion(60, state.snapshot_id, trial)
                self.assertEqual([s.pos[0] for s in unchanged.list_plan_stops], [10, 6, 32])

        # An assigned but unstarted drive still reports IDLE at t=0.
        self.assertEqual(vehicle.status, VRL_STATES.IDLE)
        self.assertTrue(vehicle.assigned_route)
        with patch.object(decoupled_insertion, "_idle_insertion", side_effect=AssertionError("Active move")):
            self.assertIsNotNone(ctrl._find_insertion(0, trial))
            sim.step(60, admitted=(), before_am=inspect)
        self.assertEqual(vehicle.status, VRL_STATES.REPOSITION)
        self.assertEqual(ctrl.veh_plans[0].list_plan_stops[0].get_pos()[0], 6)
        for t in range(120, 361, 60):
            sim.step(t, admitted=())
        self.assertEqual(vehicle.pos, (6, None, None))
        self.assertFalse(vehicle.assigned_route)

    def test_recovery_interrupts_drive_and_serves_passenger(self):
        # Pre-admit a trip with too little time for AM to reach the pickup.
        sim = _fixture(wait=5)
        ctrl = sim.controller
        vehicle = ctrl.sim_vehicles[0]
        result = sim.step(60, admitted=(1,))
        self.assertFalse(result.am_assignments)
        self.assertEqual(result.assignments, {1: 0})
        self.assertTrue(result.insertions[0].retried_without_wait)
        leg = vehicle.op_output[0]
        self.assertEqual(leg[G_VR_STATUS], VRL_STATES.REPOSITION.display_name)
        self.assertEqual(leg[G_VR_LEG_END_TIME], 60)
        self.assertGreater(leg[G_VR_LEG_DISTANCE], 0)
        self.assertEqual([s.get_pos()[0] for s in ctrl.veh_plans[0].list_plan_stops], [10, 32])
        self.assertEqual([leg.status for leg in vehicle.assigned_route],
                         [VRL_STATES.ROUTE, VRL_STATES.BOARDING, VRL_STATES.ROUTE, VRL_STATES.BOARDING])
        pickup, dropoff = ctrl.veh_plans[0].get_pax_info(1)
        for t in range(120, 841, 60):
            sim.step(t, admitted=())
        self.assertAlmostEqual(sim.requests[1].pu_time, pickup)
        self.assertAlmostEqual(sim.requests[1].do_time, dropoff)
        self.assertEqual(vehicle.pos, (32, None, None))
        self.assertFalse(vehicle.assigned_route)

    def test_keep_protected_stops_on_both_search_paths(self):
        sim = _fixture()
        ctrl = sim.controller
        vehicle = ctrl.sim_vehicles[0]
        trial = PlanRequest(sim.requests[2], ctrl.routing_engine, max_wait_time=1800, boarding_time=ctrl.const_bt)
        vehicle.max_parcels = 1
        pos = (5, None, None)
        target = G_PLANSTOP_STATES.REPO_TARGET
        temporary = RoutingTargetPlanStop(pos)
        temporary.set_infeasible_locked(True)
        cases = {
            "locked": RoutingTargetPlanStop(pos, locked=True),
            "locked end": RoutingTargetPlanStop(pos, locked_end=True),
            "infeasible": temporary,
            "reservation": RoutingTargetPlanStop(pos, planstop_state=G_PLANSTOP_STATES.RESERVATION),
            "fixed": PlanStop(pos, planstop_state=target, fixed_stop=True),
            "parcel": PlanStop(pos, planstop_state=target, change_nr_parcels=1),
            "charging": PlanStop(pos, planstop_state=target, charging_task_id=(1, 2)),
        }
        for name, protected in cases.items():
            for optimized in (True, False):
                with self.subTest(stop=name, optimized=optimized):
                    removable = RoutingTargetPlanStop((6, None, None))
                    stops = [removable, protected] if protected.is_locked_end() else [protected, removable]
                    ctrl.veh_plans[0] = VehiclePlan(vehicle, 0, ctrl.routing_engine, stops)
                    with patch.object(ctrl, "_use_idle_insertion", optimized):
                        _, candidate, _ = ctrl._find_insertion(0, trial)
                    self.assertCountEqual([s.get_pos()[0] for s in candidate.list_plan_stops], [0, 3, 5])
                    self.assertEqual(len(ctrl.veh_plans[0].list_plan_stops), 2)
                    if protected.is_locked() or protected.is_infeasible_locked():
                        self.assertEqual(candidate.list_plan_stops[0].get_pos(), pos)
                    if protected.is_locked_end():
                        self.assertEqual(candidate.list_plan_stops[-1].get_pos(), pos)
        self.assertTrue(temporary.is_infeasible_locked())

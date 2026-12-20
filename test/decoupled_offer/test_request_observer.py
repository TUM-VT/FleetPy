"""Check the request input boundary and the fleet values shared with it."""

from dataclasses import FrozenInstanceError, replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.fleetctrl.planning.PlanRequest import PlanRequest
from src.misc.globals import G_PRQS_ACC_OFFER
from src.observer.fleet_state.FleetStateObserver import extract_plan_request
from src.observer.fleet_state.validation import validate_fleet_context
from src.observer.request.RequestObserver import RequestObserver
from src.observer.validation import validate_data
from studies.decoupled_offer.validation.fixtures import make_sim


class FleetObservationTest(TestCase):
    def test_in_progress_stop_preserves_both_sides_of_an_exchange(self):
        sim = make_sim([(0, 0, 3, 7), (60, 3, 0, 8)], end=420, observe_requests=True)
        sim.step(0)
        sim.step(60)
        moving = sim.broker.last_request_batch
        self.assertIsNone(moving.fleet_state.vehicles[0].cl_remaining_time)
        self.assertEqual(moving.fleet_state.active_plan_requests[7].pu_time, 0)
        self.assertEqual(moving.prediction_request_ids, (8,))
        self.assertEqual(moving.reoptimization_request_ids, ())
        for t in (120, 180, 240):
            sim.step(t)
            old, = sim.broker.last_request_batch.reoptimization_requests
            self.assertEqual((old.rid_struct, old.source_snapshot_id), (8, moving.snapshot_id))

        sim.step(300)
        batch = sim.broker.last_request_batch
        vehicle = batch.fleet_state.vehicles[0]
        leg = vehicle.assigned_route[0]
        stop = batch.fleet_state.vehicle_plans[0].list_plan_stops[0]
        self.assertTrue(leg.started and leg.locked and stop.locked)
        self.assertEqual(leg.destination_pos, stop.pos)
        self.assertEqual({direction: [p.rid_struct for p in pax] for direction, pax in leg.rq_dict.items()},
                         {1: [8], -1: [7]})
        self.assertEqual(stop.boarding_dict, {1: [8], -1: [7]})
        self.assertEqual(stop.change_nr_pax, 0)
        self.assertEqual([p.rid_struct for p in vehicle.pax], [7, 8])
        self.assertEqual(batch.reoptimization_request_ids, ())
        self.assertGreater(vehicle.cl_remaining_time, 0)
        self.assertAlmostEqual(vehicle.cl_remaining_time, stop.planned_departure_time - 300)
        sim.step(360)
        self.assertIsNone(sim.broker.last_request_batch.fleet_state.vehicles[0].cl_remaining_time)
        self.assertAlmostEqual(vehicle.cl_remaining_time, stop.planned_departure_time - 300)
        validate_data(batch)

    def test_router_factor_is_numeric_and_detached(self):
        sim = make_sim(observe_requests=True, verify=False)
        sim.routing_engine._current_tt_factor = np.float64(2.5152776437384685)
        sim.step(0)
        state = sim.broker.last_request_batch.fleet_state
        self.assertIs(type(state.travel_time_factor), float)
        sim.routing_engine._current_tt_factor = 1.0
        self.assertEqual(state.travel_time_factor, 2.5152776437384685)
        with self.assertRaisesRegex(ValueError, "factor"):
            validate_fleet_context(replace(state, travel_time_factor=float("nan")), 0)
        invalid = replace(state.vehicles[0], cl_remaining_time=-1)
        with self.assertRaisesRegex(ValueError, "remaining"):
            validate_fleet_context(replace(state, vehicles=[invalid]), 0)

    def test_observation_is_optional_and_independent_of_fleet_verification(self):
        with self.assertRaisesRegex(ValueError, "observe_requests"):
            make_sim(observe_requests="False")
        sim = make_sim(verify=True)
        with patch.object(sim.broker.offer_module, "get_trial_request_states", side_effect=AssertionError), \
                patch.object(sim.operators[0], "get_optimizable_request_ids", side_effect=AssertionError):
            sim.step(0)
        self.assertIsNone(sim.broker.last_request_batch)
        self.assertEqual(sim.operators[0].last_fleet_check.status, "passed")


class RequestObserverTest(TestCase):
    def setUp(self):
        sim = make_sim(verify=False)
        self.ctrl = sim.operators[0]
        sim.routing_engine.update_network(0)
        self.ctrl.sim_time = 0
        self.state = self.ctrl.fleet_state_observer.observe(self.ctrl, 0)
        self.observer = RequestObserver()
        self.trial = extract_plan_request(PlanRequest(sim.demand.future_requests[0][1], sim.routing_engine,
                                                      max_wait_time=300, max_detour_time_factor=40))

    def test_base_id_vehicle_zero_and_global_eligibility(self):
        am = self.ctrl.RPBO_Module
        sub = (("parent", 2), 3)
        am.active_requests.update(dict.fromkeys([sub, 1, "1", 2]))
        am.rid_to_consider_for_global_optimisation.update({sub: 1, 1: 1, "1": 1, 2: None, 3: 1})
        am.rid_to_mutually_exclusive_cluster_id[sub] = ("parent", 2)
        am.r2v_locked[("parent", 2)] = 0
        eligible = self.ctrl.get_optimizable_request_ids()
        self.assertEqual(eligible, {1, "1"})
        am.r2v_locked.clear()
        self.assertEqual(self.ctrl.get_optimizable_request_ids(), {1, "1", sub})
        self.assertNotIn(sub, eligible)

    def test_ordered_typed_ids_and_current_waiting_window(self):
        sub = (("parent", 2), 3)
        ids = (1, "1", sub)
        trials = {rid: replace(self.trial, rid=rid, sub_rid_struct=rid, rid_struct=rid) for rid in ids}
        trials[sub].rid = sub[0]
        first = self.observer.observe(self.state, ids, trials, ids, ())
        self.observer.validate(first)
        self.assertEqual(first.prediction_request_ids, ids)
        self.assertEqual(first.prediction_requests[-1].rid, sub[0])
        self.assertFalse(hasattr(first.prediction_requests[0], "offer"))
        with self.assertRaises(FrozenInstanceError):
            first.prediction_requests[0].t_pu_latest = 900
        old = {rid: replace(prq, status=G_PRQS_ACC_OFFER) for rid, prq in trials.items()}
        old[1].pu_time = 0
        old[sub].t_pu_latest = 500
        state = replace(self.state, sim_time=60, snapshot_id="batch:0:60", active_plan_requests=old)
        rows = self.observer.waiting_requests(state, {"1", sub}, {1, sub})
        current = self.observer.observe(state, (), {}, (), rows)
        self.assertEqual(current.reoptimization_request_ids, (sub,))
        self.assertEqual(rows[0].t_pu_latest, 500)
        self.assertEqual(rows[0].source_snapshot_id, first.snapshot_id)
        self.assertEqual(first.prediction_requests[-1].t_pu_latest, 300)
        validate_data(current)

    def test_invalid_batches_do_not_consume_first_prediction(self):
        trials = {1: self.trial, 2: replace(self.trial, rid_struct=2, rid=2, sub_rid_struct=2)}
        for targets in ((2, 1), (2, 2), (3,), (True,)):
            with self.subTest(targets=targets), self.assertRaises((ValueError, TypeError)):
                self.observer.observe(self.state, tuple(trials), trials, targets, ())
        with self.assertRaisesRegex(ValueError, "Trial request"):
            self.observer.observe(self.state, (1,), trials, (1,), ())
        with self.assertRaisesRegex(ValueError, "attributes"):
            self.observer.observe(self.state, (1,), {1: replace(self.trial, rq_time=5)}, (1,), ())
        self.observer.observe(self.state, tuple(trials), trials, (1,), ())
        with self.assertRaisesRegex(ValueError, "Previously predicted"):
            self.observer.observe(self.state, tuple(trials), trials, (1,), ())

    def test_waiting_disagreement_and_missing_source_are_detected(self):
        old = replace(self.trial, status=G_PRQS_ACC_OFFER)
        state = replace(self.state, sim_time=60, snapshot_id="batch:0:60", active_plan_requests={1: old})
        with self.assertRaisesRegex(ValueError, "Demand and fleet"):
            self.observer.waiting_requests(state, (), ())
        with self.assertRaisesRegex(ValueError, "Missing first prediction"):
            self.observer.waiting_requests(state, (1,), {1})
        self.assertEqual(self.observer.waiting_requests(state, (1,), set()), ())

    def test_post_registration_eligibility_mismatch_stops_before_solver(self):
        sim = make_sim(observe_requests=True, verify=True)
        ctrl = sim.operators[0]
        with patch.object(ctrl, "get_optimizable_request_ids", side_effect=[frozenset(), frozenset({1, 2})]), \
                patch.object(ctrl.RPBO_Module, "compute_new_vehicle_assignments") as solve, \
                self.assertRaisesRegex(RuntimeError, "AM request eligibility"):
            sim.step(0)
        solve.assert_not_called()

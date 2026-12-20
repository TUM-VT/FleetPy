"""Exercise request observation across real quotation, assignment and trip execution."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.demand.TravelerModels import BasicRequest
from src.misc.globals import G_RQ_DO
from src.observer.fleet_state.FleetStateObserver import extract_vehicle_plan
from studies.decoupled_offer.run_validation import plain
from studies.decoupled_offer.validation import flow
from studies.decoupled_offer.validation.fixtures import make_sim


class RequestObservationIntegrationTest(TestCase):
    def _run(self, enabled, verify):
        sim = make_sim(observe_requests=enabled, verify=verify)
        ctrl, broker = sim.operators[0], sim.broker
        am, fleet = ctrl.RPBO_Module, ctrl.fleet_state_observer
        decisions, observed = [], []
        with patch.object(fleet, "observe", wraps=fleet.observe) as freeze, \
                patch.object(broker, "admit_batch", wraps=broker.admit_batch) as admit, \
                patch.object(ctrl, "preview_insertion", wraps=ctrl.preview_insertion) as preview, \
                patch.object(am, "compute_new_vehicle_assignments", wraps=am.compute_new_vehicle_assignments) as solve, \
                patch.object(sim.routing_engine, "return_travel_costs_1to1",
                             wraps=sim.routing_engine.return_travel_costs_1to1) as route:
            for t in (0, 60):
                sim.step(t)
                batch = broker.last_request_batch
                if enabled:
                    self.assertIs(batch.fleet_state, admit.call_args.args[2])
                    self.assertEqual(batch.snapshot_id, ctrl.last_batch.snapshot_id)
                    observed.append(batch)
                else:
                    self.assertIsNone(batch)
                plans = {vid: extract_vehicle_plan(plan) for vid, plan in ctrl.veh_plans.items()}
                decisions.append((ctrl.last_batch, plans, broker.offer_module.collect_offers(),
                                  dict(broker.last_decisions)))
            sim.record_remaining_assignments()
            self.assertEqual((freeze.call_count, preview.call_count, solve.call_count), (2, 4, 2))

        self.assertEqual(sum(row[G_RQ_DO] is not None for row in sim.demand.user_stat_buffer), 3)
        if enabled:
            first, second = observed
            self.assertEqual(first.new_request_ids, (1, 2, 3, 4))
            self.assertEqual(first.prediction_request_ids, (1, 2, 3))
            self.assertEqual(first.reoptimization_request_ids, ())
            self.assertFalse(first.fleet_state.active_plan_requests)
            self.assertEqual(second.new_request_ids, ())
            self.assertEqual(second.prediction_request_ids, ())
            # The AM passenger has boarded. Both insertions are still waiting.
            first_dispatch = decisions[0][0]
            deadlines = {item.rid: item.pickup_deadline for item in first_dispatch.insertions}
            self.assertEqual(len(deadlines), 2)
            self.assertCountEqual(second.reoptimization_request_ids, deadlines)
            self.assertCountEqual([r.rid_struct for r in second.reoptimization_requests], deadlines)
            for request in first.prediction_requests:
                self.assertEqual(request.t_pu_latest, ctrl.max_wait_time)
            for request in second.reoptimization_requests:
                self.assertEqual(request.source_snapshot_id, first.snapshot_id)
                self.assertEqual(request.t_pu_latest, deadlines[request.rid_struct])
                self.assertGreater(request.t_pu_latest, ctrl.max_wait_time)
        return decisions, sim.demand.user_stat_buffer, route.call_count

    def test_collection_preserves_decisions_plans_service_and_routing(self):
        for verify in (False, True):
            with self.subTest(verify=verify):
                self.assertEqual(self._run(False, verify), self._run(True, verify))

    def test_existing_flow_audit_with_observation_enabled(self):
        # The production audit records publication, preview closure and delivery separately.
        with TemporaryDirectory() as folder, patch.object(flow, "make_sim", partial(make_sim, observe_requests=True)):
            trace = plain(flow.simulate("mixed", Path(folder)))
        audit = flow.analyze("mixed", trace)
        self.assertTrue(audit["checks"]["step_and_booking_sequence"], audit["findings"])
        self.assertTrue(all(audit["checks"].values()), audit["findings"])

    def test_prediction_order_and_membership_are_final_before_first_delivery(self):
        sim = make_sim(observe_requests=True)
        broker, ctrl = sim.broker, sim.operators[0]
        collect = broker.offer_module.collect_offers
        preview = ctrl.preview_insertion
        receive = BasicRequest.receive_offer
        delivered = []

        def change_trial_after_search(t, snapshot, trial):
            result = preview(t, snapshot, trial)
            # Later changes to a private trial cannot rewrite its original pickup window.
            trial.t_pu_latest += 1
            return result

        def check_delivery(rq, op_id, offer, t):
            if not delivered:
                self.assertFalse(ctrl.rq_dict)
                self.assertEqual(broker.last_request_batch.prediction_request_ids, (1, 2, 3))
            delivered.append(broker.last_request_batch)
            return receive(rq, op_id, offer, t)

        with patch.object(ctrl, "preview_insertion", change_trial_after_search), \
                patch.object(broker.offer_module, "collect_offers", side_effect=lambda: reversed(collect())), \
                patch.object(BasicRequest, "receive_offer", check_delivery), \
                patch.object(sim.demand.future_requests[0][2], "choose_offer", return_value=-1):
            sim.step(0)
        batch = broker.last_request_batch
        self.assertEqual(len(delivered), 4)
        self.assertTrue(all(item is batch for item in delivered))
        self.assertEqual(tuple(r.rid_struct for r in batch.prediction_requests), (1, 2, 3))
        self.assertTrue(all(r.t_pu_latest == ctrl.max_wait_time for r in batch.prediction_requests))
        self.assertEqual([r.offer.offered_waiting_time for r in collect()], [0, 0, 0, None])
        self.assertEqual(broker.last_decisions, {1: 0, 2: -1, 3: 0, 4: None})
        self.assertEqual(ctrl.last_batch.admitted, (1, 3))

    def test_rejection_only_and_empty_steps_each_publish_a_fleet(self):
        sim = make_sim([(0, 6, 3, 9)], observe_requests=True)
        for t, arrivals in ((0, (9,)), (60, ())):
            sim.step(t)
            batch = sim.broker.last_request_batch
            self.assertEqual(batch.fleet_state.sim_time, t)
            self.assertEqual(len(batch.fleet_state.vehicles), 1)
            self.assertEqual(batch.new_request_ids, arrivals)
            self.assertEqual(batch.prediction_requests, ())
            self.assertEqual(batch.reoptimization_requests, ())

    def test_incomplete_reply_cannot_publish_or_reuse_a_batch(self):
        sim = make_sim([(0, 6, 3, 9), (60, 0, 3, 10)], observe_requests=True)
        sim.step(0)
        self.assertIsNotNone(sim.broker.last_request_batch)
        with patch.object(sim.broker.offer_module, "collect_offers", return_value=[]), \
                patch.object(BasicRequest, "receive_offer", side_effect=AssertionError("premature delivery")), \
                self.assertRaisesRegex(RuntimeError, "Missing initial offers"):
            sim.step(60)
        self.assertIsNone(sim.broker.last_request_batch)

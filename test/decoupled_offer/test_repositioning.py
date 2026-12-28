"""Exercise rejection-driven repositioning through the production admission callback."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.demand.TravelerModels import BasicRequest
from src.misc.globals import G_PLANSTOP_STATES, VRL_STATES
from studies.decoupled_offer.collection.recorder import record_simulation, verify_collection
from studies.decoupled_offer.collection.serialization import iter_records
from studies.decoupled_offer.manhattan import inputs
from studies.decoupled_offer.validation.fixtures import make_sim


REPO = dict(op_repo_method="AlonsoMoraRepositioning", op_repo_timestep=60,
            op_repo_horizons=[0, 2700], op_repo_lock=False)


class RepositioningTest(TestCase):
    def test_require_interruptible_aligned_node_based_strategy(self):
        for bad in (dict(op_repo_lock=True), dict(op_repo_lock=None), dict(op_repo_timestep=None),
                    dict(op_repo_timestep=0), dict(op_repo_timestep=90), dict(op_repo_horizons=None),
                    dict(op_repo_horizons=[300, 0]), dict(op_repo_method="DensityRepositioning"),
                    dict(op_zone_system="example_zones")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                make_sim(**{**REPO, **bad})

    def test_manhattan_opt_in(self):
        design = dict(name="test", date="2018-11-17", sample=10, fleet=150, wait=480, detour=40)
        off = inputs._parameters({}, design, 3600)
        on = inputs._parameters({}, design, 3600, repo_timestep=900)
        self.assertEqual(on, {**off, **REPO, "op_repo_timestep": 900})
        self.assertNotIn("op_repo_method", off)
        with self.assertRaises(ValueError):
            inputs._parameters({}, design, 3600, repo_timestep=25)

    def test_duplicate_origins_wait_for_next_trigger_even_without_arrivals(self):
        params = dict(REPO, op_repo_timestep=120, observe_requests=False)
        sim = make_sim([(60, 6, 3, 1), (60, 6, 3, 2)], nodes=(0, 0), end=180, **params)
        op, = sim.operators
        with patch.object(op.repo, "register_rejected_customer", wraps=op.repo.register_rejected_customer) as notify:
            sim.step(0)
            sim.step(60)
            self.assertEqual(sim.broker.last_decisions, {1: None, 2: None})
            self.assertEqual(op.last_repositioning["rejected"], [1, 2])
            self.assertFalse(op.last_repositioning["triggered"])
            self.assertFalse(op.rq_dict)
            self.assertFalse(op.RPBO_Module.active_requests)
            self.assertEqual(op.repo._rejected_customer_origins_since_last_step, [6, 6])
            sim.step(120)
            self.assertEqual(notify.call_count, 2)
        self.assertEqual(op.last_repositioning["started"], {0: (6, None, None), 1: (6, None, None)})
        self.assertFalse(op.repo._rejected_customer_origins_since_last_step)
        for v in op.sim_vehicles:
            self.assertEqual([x.status for x in v.assigned_route], [VRL_STATES.REPOSITION, VRL_STATES.REPO_TARGET])
            self.assertFalse(any(x.locked for x in v.assigned_route))

    def test_passenger_refusal_preserves_active_target(self):
        sim = make_sim([(0, 6, 3, 1), (60, 10, 32, 2)], **REPO)
        op, = sim.operators
        sim.step(0)
        with patch.object(BasicRequest, "choose_offer", return_value=-1):
            sim.step(60)
        self.assertEqual(sim.broker.last_decisions, {2: -1})
        self.assertFalse(op.last_repositioning["rejected"])
        self.assertFalse(op.last_repositioning["interrupted"])
        self.assertEqual(op.last_repositioning["active"], {0: (6, None, None)})

    def test_am_interrupts_only_at_installation_and_keeps_raw_snapshot(self):
        sim = make_sim([(0, 6, 3, 1), (60, 10, 32, 2)], observe_requests=True, **REPO)
        op, = sim.operators
        sim.step(0)
        sim.step(60)
        state = sim.broker.last_request_batch.fleet_state
        self.assertEqual(state.vehicle_plans[0].list_plan_stops[0].state, G_PLANSTOP_STATES.REPO_TARGET.value)
        self.assertEqual(state.vehicles[0].status, VRL_STATES.REPOSITION.value)
        self.assertEqual(op.last_batch.am_assignments, {2: 0})
        self.assertEqual(op.last_repositioning["interrupted"], {0: (6, None, None)})
        self.assertFalse(op.last_repositioning["active"])
        self.assertEqual([stop.pos[0] for stop in op.veh_plans[0].list_plan_stops], [10, 32])
        self.assertEqual(op.sim_vehicles[0].assigned_route[0].status, VRL_STATES.ROUTE)

    def test_pickup_at_target_replaces_both_old_legs(self):
        sim = make_sim([(0, 6, 3, 1), (60, 6, 3, 2)], **REPO)
        op, = sim.operators
        sim.step(0)
        self.assertEqual(op.last_repositioning["started"], {0: (6, None, None)})
        sim.step(60)
        self.assertEqual(op.last_batch.assignments, {2: 0})
        self.assertEqual([s.get_pos()[0] for s in op.veh_plans[0].list_plan_stops], [6, 3])
        self.assertEqual([x.status for x in op.sim_vehicles[0].assigned_route],
                         [VRL_STATES.ROUTE, VRL_STATES.BOARDING, VRL_STATES.ROUTE, VRL_STATES.BOARDING])

    def test_zero_distance_does_not_create_a_move(self):
        sim = make_sim([(0, 0, 3, 1)], **REPO)
        op, = sim.operators
        with patch.object(op, "_find_insertion", return_value=None):
            sim.step(0)
        self.assertEqual(op.last_repositioning["rejected"], [1])
        self.assertFalse(op.last_repositioning["started"])
        self.assertFalse(op.repo._rejected_customer_origins_since_last_step)
        self.assertFalse(op.sim_vehicles[0].assigned_route)

    def test_no_idle_vehicle_and_recovery_do_not_add_rejections(self):
        sim = make_sim(**REPO)
        op, = sim.operators
        sim.step(0)
        self.assertEqual(op.last_repositioning["rejected"], [4])
        self.assertEqual(len(op.last_batch.insertions), 2)
        self.assertEqual(op.last_repositioning["available"], 0)
        self.assertFalse(op.last_repositioning["started"])
        self.assertFalse(op.repo._rejected_customer_origins_since_last_step)

    def test_aborted_dispatch_does_not_publish_partial_rejections(self):
        sim = make_sim([(0, 6, 3, 1)], **REPO)
        op, = sim.operators
        with patch.object(op, "_check_assignments", side_effect=RuntimeError("test abort")):
            with self.assertRaisesRegex(RuntimeError, "test abort"):
                sim.step(0)
        self.assertFalse(op.repo._rejected_customer_origins_since_last_step)
        self.assertFalse(op._unserved_trials)
        self.assertFalse(op._rejections)
        self.assertIsNone(op.last_repositioning)

    def test_collection_writes_separate_audit_and_verifies_it(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sim = make_sim(observe_requests=True, output=root / "standard", **REPO)
            record_simulation(sim, root, collection_id="example")
            audit = "audit/repositioning.jsonl.gz"
            self.assertIn(audit, verify_collection(root)["files"])
            first, second = iter_records(root / audit)
            self.assertEqual(first["rejected"], [4])
            self.assertFalse(second["rejected"])
            (root / audit).unlink()
            with self.assertRaises(ValueError):
                verify_collection(root)

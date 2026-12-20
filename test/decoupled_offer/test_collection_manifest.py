"""Check static run provenance on the small production simulation fixture."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.misc import globals as G
from studies.decoupled_offer.collection.manifest import build_manifest, file_sha256
from studies.decoupled_offer.validation.fixtures import make_sim


class CollectionManifestTest(TestCase):
    def test_static_inputs_are_detached_and_do_not_issue_route_queries(self):
        sim = make_sim(observe_requests=True, nodes=(0, 0), random_seed=17)
        sim.scenario_parameters[G.G_RANDOM_SEED] = np.int64(17)
        with patch.object(sim.routing_engine, "return_travel_costs_1to1", side_effect=AssertionError):
            data = build_manifest(sim, "demo", "run1")
        self.assertEqual(data, json.loads(json.dumps(data, allow_nan=False)))
        self.assertEqual((data["schema_version"], data["collection_id"], data["run_id"]), (1, "demo", "run1"))
        self.assertEqual((data["scenario_name"], data["op_id"]), (sim.scenario_name, 0))
        self.assertEqual((data["start_time"], data["end_time"], data["time_step"]), (0, 120, 60))
        self.assertEqual(data["travel_time_factor"], 1.0)
        self.assertEqual(data["fleet"]["size"], 2)
        self.assertEqual(data["fleet"]["vehicle_types"]["single_user_vehtype"]["max_pax"], 1)
        self.assertEqual(data["state_names"]["vehicle"]["0"], "idle")
        self.assertEqual(data["scenario_parameters"][G.G_RANDOM_SEED], 17)
        sim.scenario_parameters[G.G_OP_FLEET].clear()
        self.assertEqual(data["scenario_parameters"][G.G_OP_FLEET], {"single_user_vehtype": 2})
        source = Path(sim.dir_names[G.G_DIR_DEMAND]) / sim.scenario_parameters[G.G_RQ_FILE]
        self.assertEqual(data["demand"]["sha256"], sha256(source.read_bytes()).hexdigest())
        self.assertEqual(data["demand"]["requests"], 4)
        self.assertIsNone(sim.broker.last_request_batch)

    def test_distinct_vehicle_files_can_have_one_internal_type(self):
        sim = make_sim(nodes=(0, 0), op_fleet_composition={"veh_20": 1, "default_vehtype_hailing": 1})
        types = build_manifest(sim, "demo", "mixed")["fleet"]["vehicle_types"]
        for vid, (name, capacity) in enumerate((("veh_20", 20), ("default_vehtype_hailing", 1))):
            path = Path(sim.dir_names[G.G_DIR_VEH]) / f"{name}.csv"
            self.assertEqual(types[name], dict(sha256=file_sha256(path), max_pax=capacity, count=1,
                                               first_vid=vid, veh_type="default_vehtype"))

    def test_independent_operator_router_is_unsupported(self):
        sim = make_sim()
        with patch.object(sim.operators[0], "routing_engine", object()), self.assertRaisesRegex(ValueError, "shared"):
            build_manifest(sim, "demo", "run1")

    def test_network_identity_includes_the_effective_factor_but_excludes_run_id(self):
        sim = make_sim(network_type="NetworkPartialPreprocessed")
        router = sim.routing_engine
        first = build_manifest(sim, "demo", "run1")
        same = build_manifest(sim, "demo", "run2")
        self.assertEqual(first["network_version"], same["network_version"])
        router._current_tt_factor = np.float64(2.5)
        scaled = build_manifest(sim, "demo", "run3")
        self.assertNotEqual(first["network_version"], scaled["network_version"])
        self.assertEqual(scaled["travel_time_factor"], 2.5)
        self.assertFalse(scaled["network"]["matrix_scaled"])
        self.assertEqual(scaled["network"]["loaded_matrix_shape"], list(router.tt_table.shape))
        base = Path(router.network_name_dir) / "base"
        for name in ("crs.info", "nodes.csv", "edges.csv", "tt_matrix.npy", "dis_matrix.npy"):
            self.assertEqual(scaled["network"]["files"][name], file_sha256(base / name))
        for factor in (0, -1, float("nan"), float("inf")):
            router._current_tt_factor = factor
            with self.assertRaisesRegex(ValueError, "travel time factor"):
                build_manifest(sim, "demo", "invalid")

    def test_duplicate_check_matches_demand_window_and_od_filter(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trips.csv"
            rows = "rq_time,start,end,request_id\n0,0,3,7\n120,0,3,7\n60,3,3,7\n"
            path.write_text(rows)
            sim = make_sim(path, end=120)
            self.assertEqual(build_manifest(sim, "demo", "run1")["demand"]["requests"], 1)
            # Same-step duplicates are already overwritten in Demand's dictionaries.
            for t in (15, 60):
                path.write_text(rows + f"{t},0,3,7\n")
                with self.subTest(t=t), self.assertRaisesRegex(ValueError, "Duplicate request ID 7"):
                    build_manifest(make_sim(path, end=120), "demo", "duplicate")

    def test_missing_source_and_invalid_keys_are_not_silently_accepted(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            path.write_text("rq_time,start,end,request_id\n0,0,3,7\n")
            sim = make_sim(path)
        with self.assertRaises(FileNotFoundError):
            build_manifest(sim, "demo", "run1")
        for keys in (("", "run1"), ("demo", "  "), ("demo", None)):
            with self.assertRaises(ValueError):
                build_manifest(sim, *keys)

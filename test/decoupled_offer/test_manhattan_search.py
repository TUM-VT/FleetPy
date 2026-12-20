"""Check the study grid and collection interface without starting a solver."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.DecoupledOfferSimulation import DecoupledOfferSimulation
from src.misc import globals as G
from studies.decoupled_offer.manhattan import inputs, search
from studies.decoupled_offer.manhattan.simulation import ManhattanSimulation


class ManhattanSearchTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "prepared"
        self.network = self.root / "networks" / inputs.NETWORK
        self.demand = self.root / "demand" / inputs.DEMAND / "matched" / inputs.NETWORK
        (self.network / "base").mkdir(parents=True)
        self.demand.mkdir(parents=True)
        for name in ("crs.info", "nodes.csv", "edges.csv", "tt_matrix.npy", "dis_matrix.npy"):
            (self.network / "base" / name).write_text(name)
        network = patch.object(inputs, "_network", return_value=dict(nodes=4, factor=2.5,
                                                                    tables=("tt_matrix.npy", "dis_matrix.npy")))
        network.start()
        self.addCleanup(network.stop)
        self.grid = self.root / "grid.csv"
        with search.GRID.open() as stream:
            self.rows = list(csv.DictReader(stream))
        raw = b"request_id,rq_time,start,end\n1,0,1,2\n2,299,2,1\n3,300,1,2\n4,30,1,1\n"
        for name in {row["rq_file"] for row in self.rows}:
            (self.demand / name).write_bytes(raw)
        for row in self.rows:
            row.update(rq_file_sha256=sha256(raw).hexdigest(), expected_requests="3")
        self.save_grid(self.rows)

    def save_grid(self, rows):
        with self.grid.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=search.FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def prepare(self, **kwargs):
        return search.prepare(self.output, grid=self.grid, data=self.root, **kwargs)

    def test_full_design_and_cached_demand(self):
        grid = search._grid(search.GRID)
        self.assertEqual(sum(d["daily_requests"] for d in grid), 42558615)
        with patch.object(inputs, "_demand", wraps=inputs._demand) as check:
            jobs = self.prepare()
            self.assertEqual(check.call_count, 9)
        self.assertEqual(len({job["scenario_name"] for job in jobs}), 729)
        self.assertEqual(Counter(j["sample_pct"] for j in jobs), {10: 243, 20: 243, 50: 243})
        self.assertEqual(set(Counter(j["policy_id"] for j in jobs).values()), {9})
        self.assertEqual(set(Counter(j["design_id"] for j in jobs).values()), {3})
        priority = [(j["sample_pct"], j["wait"], j["detour"]) for j in jobs]
        self.assertEqual(priority, sorted(priority))
        self.assertEqual([json.loads(s) for s in (self.output / "jobs.jsonl").read_text().splitlines()], jobs)
        self.assertTrue(all(j["expected_requests"] == 3 and j["end_time"] == 86400 for j in jobs))

    def test_smoke_window_and_simulation_contract(self):
        jobs = self.prepare(end=300, limit=3)
        self.assertEqual([j["sample_pct"] for j in jobs], [10, 20, 50])
        self.assertEqual([j["fleet"] for j in jobs], [125, 250, 625])
        for job in jobs:
            path = Path(job["case"])
            self.assertTrue(path.is_absolute())
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), job["case_sha256"])
            case = json.loads(path.read_text())
            self.assertEqual(case["requests"], job["expected_requests"])
            self.assertEqual(case["counts"], [1] + [0] * 8 + [1])
            self.assertEqual(case["sample"], job["sample_pct"])
            params = case["params"]
            self.assertEqual(params["scenario_name"], job["scenario_name"])
            self.assertEqual(params["op_fleet_composition"], {"default_vehtype": job["fleet"]})
            self.assertEqual((params["op_max_wait_time"], params["op_max_detour_time_factor"]), (480, 40))
            self.assertEqual((params["time_step"], params["end_time"], params["random_seed"]), (30, 300, 0))
            self.assertTrue(params[G.G_OBSERVE_REQUESTS])
            self.assertFalse(params[G.G_SKIP_OUTPUT])
            self.assertFalse(params.get(G.G_OP_REPO_M))
            for key, value in inputs.AM.items():
                self.assertEqual(params[getattr(G, key)], value)
            with patch.object(DecoupledOfferSimulation, "__init__", return_value=None) as init:
                sim = ManhattanSimulation(case, self.root)
                init.assert_called_once_with(params)
            with patch.object(DecoupledOfferSimulation, "get_directory_dict", return_value={}):
                paths = sim.get_directory_dict(params, [])
                self.assertEqual(paths[G.G_DIR_DEMAND], str(self.demand))
                self.assertEqual(paths[G.G_DIR_NETWORK], str(self.network))
            sim.routing_engine = SimpleNamespace(travel_time_file_infos={})
            with patch.object(DecoupledOfferSimulation, "_load_demand_module"):
                sim._load_demand_module()
                self.assertEqual(sim.routing_engine._current_tt_factor, 2.5)

    def test_invalid_or_incomplete_rows_even_outside_smoke(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]], self.rows + [dict(self.rows[0], scenario_name="x")]):
            self.save_grid(rows)
            with self.assertRaises(ValueError):
                self.prepare(limit=3)
        for key in ("policy_id", "design_id", "op_fleet_composition", "rq_file", "rq_file_sha256", "expected_requests"):
            with self.subTest(key=key):
                self.save_grid(self.rows[:-1] + [dict(self.rows[-1], **{key: "10"})])
                with self.assertRaises(ValueError):
                    self.prepare(limit=3)
        self.assertFalse(self.output.exists())

    def test_duplicate_request_in_non_selected_day(self):
        path = self.demand / self.rows[-1]["rq_file"]
        with path.open("a") as stream:
            stream.write("1,700,1,2\n")
        with self.assertRaisesRegex(ValueError, "duplicate request"):
            self.prepare(end=300, limit=3)

    def test_reuse_checks_case_job_and_network(self):
        jobs = self.prepare(end=300, limit=3)
        self.assertEqual(self.prepare(end=300, limit=3), jobs)
        for path in (Path(jobs[0]["case"]), self.output / "jobs.jsonl", self.network / "base/tt_matrix.npy"):
            saved = path.read_bytes()
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "differs"):
                self.prepare(end=300, limit=3)
            self.assertEqual(path.read_bytes(), b"modified")
            path.write_bytes(saved)
        with self.assertRaisesRegex(ValueError, "case set"):
            self.prepare(end=300, limit=2)

    def test_invalid_window_or_limit(self):
        for options in (dict(end=0), dict(end=31), dict(end=86430), dict(limit=0), dict(limit=730)):
            with self.assertRaises(ValueError):
                self.prepare(**options)

"""Check the batch adapter on two steps of the tracked example network."""

import csv
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.misc.config import ConstantConfig, ScenarioConfig
from studies.decoupled_offer import run_collection
from studies.decoupled_offer.collection.manifest import file_sha256
from studies.decoupled_offer.manhattan import inputs, search_adapter as adapter
from studies.decoupled_offer.manhattan.simulation import ManhattanSimulation
from studies.decoupled_offer.run_stage1 import BatchHarness


def _fixture(folder):
    network = inputs.ROOT / "data/networks/example_network"
    names = ("crs.info", "nodes.csv", "edges.csv", "tt_matrix.npy", "dis_matrix.npy")
    tables = {name: file_sha256(network / "base" / name) for name in names}
    design = dict(name="fixture", date="2018-11-12", fleet=1, sample=10, wait=300, detour=40)
    row, = ScenarioConfig(str(inputs.STAGE / "stage2.csv"))
    stage = ConstantConfig(str(inputs.STAGE / "constant_config_stage2.csv")) + row
    params = inputs._parameters(stage, design, 60)
    params.update(observe_requests=True, show_progress_bar=False)
    demand = folder / params["rq_file"]
    demand.write_bytes((inputs.STAGE / "requests.csv").read_bytes())
    common = dict(fleet_at_10pct=1, policy_id="policy", design_id="design", rq_file=demand.name,
                  rq_file_sha256=file_sha256(demand))
    case = dict(**design, **common, params=params, requests=4, counts=[4, 0], factor=1.0,
                network_dir=str(network), network_files=tables, demand_dir=str(folder),
                vehicle_sha256=file_sha256(inputs.ROOT / "data/vehicles/default_vehtype.csv"))
    path = folder / "case.json"
    path.write_text(json.dumps(case))
    return dict(**common, scenario_name="fixture", collection_id="example", case=str(path),
                case_sha256=file_sha256(path), demand_date=design["date"], sample_pct=10,
                fleet=1, wait=300, detour=40, end_time=60, expected_requests=4)


class SearchAdapterTest(TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.job = _fixture(cls.folder)
        cls.output = cls.folder / "result"
        cls.output.mkdir()
        (cls.output / ".batch-owner").write_text("owner")
        cls.progress = []
        original = run_collection.record_simulation

        class ExampleSimulation(ManhattanSimulation):
            initial_nodes = (0,)
            load_initial_state = BatchHarness.load_initial_state

        def observe_steps(sim, report):
            report(0)
            step = sim.step

            def measured(t):
                result = step(t)
                report((t + sim.time_step) / sim.end_time)
                return result

            sim.step = measured

        with patch.dict("sys.modules", worker=SimpleNamespace(observe_steps=observe_steps)), \
                patch.object(inputs, "_network", return_value={"factor": 1.0}), \
                patch.object(run_collection, "ManhattanSimulation", ExampleSimulation):
            adapter.run(cls.job, cls.output, cls.progress.append)
        cls.restored = original is run_collection.record_simulation

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.result = copytree(self.output, Path(temp.name) / "copy")
        self.root = self.result / "run"

    def test_isolation_progress_and_offline_verification(self):
        self.assertTrue(self.restored)
        self.assertEqual(self.progress, [0, 0.5, 1])
        self.assertEqual((self.result / ".batch-owner").read_text(), "owner")
        job = dict(self.job, case="/unmounted/case.json")
        stats = adapter.verify_result(job, self.result)
        self.assertEqual((stats["batches"], stats["empty_batches"], stats["enquiries"]), (2, 1, 4))
        self.assertEqual(stats["completed"], stats["admitted"])
        self.assertGreater(stats["tail_dropoffs"], 0)
        self.assertEqual(stats["service_rate"], stats["completed"] / 4)
        self.assertEqual(stats["no_service"], 4 - stats["completed"])
        self.assertGreater(stats["storage_bytes"], stats["events_bytes"])

    def test_independent_inclusive_absolute_thresholds_and_denominator(self):
        errors = np.array([[-60., -120.], [60., 119.], [59., 1.]])
        stats = adapter._errors(errors, 5)
        self.assertEqual((stats["wait_ge60_count"], stats["ride_ge120_count"]), (2, 1))
        self.assertEqual((stats["wait_ge60_per_1000"], stats["ride_ge120_per_1000"]), (400, 200))
        self.assertEqual(stats["ride_bias_s"], 0)
        self.assertEqual(stats["ride_mae_s"], 80)
        empty = adapter._errors(errors[:0], 5)
        self.assertEqual(empty["wait_ge60_per_1000"], 0)
        self.assertIsNone(empty["ride_abs_p95_s"])

    def test_changed_inputs_stop_before_collection(self):
        case = json.loads(Path(self.job["case"]).read_text())
        with self.assertRaisesRegex(ValueError, "Changed Manhattan input"):
            adapter._check_sources(dict(case, vehicle_sha256="changed"))
        with patch.dict("sys.modules", worker=SimpleNamespace(observe_steps=None)), \
                patch.object(run_collection, "main") as main:
            for field in ("case_sha256", "scenario_name", "fleet", "sample_pct", "wait", "detour", "end_time"):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    adapter.run({**self.job, field: "changed"}, self.result, None)
            main.assert_not_called()

    def test_missing_label_or_inconsistent_duration_even_with_valid_files(self):
        case = json.loads((self.root / "case.json").read_text())
        summary = json.loads((self.root / "summary.json").read_text())
        path = self.root / "outcomes/labels.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for field in ("ride_valid", "wait_valid", "ride_s", "wait_s", "rid_struct", "source_snapshot_id"):
            altered = [dict(rows[0], **{field: "999999"}), *rows[1:]]
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(altered)
            with self.subTest(field=field), self.assertRaises(ValueError):
                adapter._outcomes(self.root, case, summary)

    def test_summary_cannot_hide_missing_batches_bookings_or_pending_service(self):
        path = self.root / "summary.json"
        original = json.loads(path.read_text())
        for group, key in (("pending", "waiting"), ("counts", "batches"), ("counts", "enquiries"),
                           ("counts", "admitted"), ("counts", "completed"), ("counts", "tail_dropoffs")):
            edited = {**original, group: {**original[group], key: 99}}
            path.write_text(json.dumps(edited))
            with self.subTest(key=key), self.assertRaises(ValueError):
                adapter._metrics(self.job, self.root)

    def test_changed_metrics_or_artifacts_fail_verification(self):
        path = self.result / "metrics.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), wait_ge60_count=99)))
        with self.assertRaisesRegex(ValueError, "Saved metrics"):
            adapter.verify_result(self.job, self.result)
        (self.root / "inputs/events.jsonl.gz").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "changed collection"):
            adapter.verify_result(self.job, self.result)

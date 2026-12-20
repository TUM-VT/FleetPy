"""Exercise paired measurement and reporting with the tracked example files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.misc.globals import G_DIR_DEMAND, G_DIR_NETWORK
from studies.decoupled_offer.run_manhattan_pilot import run
from studies.decoupled_offer.validate_manhattan_pilot import compare
from studies.decoupled_offer.validation.fixtures import make_sim


class ManhattanPilotTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.left = Path(folder.name) / "off"
        self.right = Path(folder.name) / "on"
        sim = make_sim(network_type="NetworkPartialPreprocessed")
        params = dict(sim.scenario_parameters, skip_file_writing=0)
        case = dict(params=params, network_dir=sim.dir_names[G_DIR_NETWORK], demand_dir=sim.dir_names[G_DIR_DEMAND],
                    factor=1.0, fleet=1, counts=[4, 0], requests=4)
        for directory, collect in ((self.left, False), (self.right, True)):
            run(case, directory, collect)

    def test_collection_adds_storage_and_preserves_steps(self):
        result = compare(self.left, self.right)
        self.assertTrue(result["identical"])
        self.assertEqual(result["observe_requests"], [False, True])
        self.assertEqual(result["left"]["collection_bytes"], 0)
        self.assertGreater(result["right"]["collection_bytes"], 0)
        self.assertEqual(result["right"]["batches"], 2)
        self.assertEqual(result["right"]["net_s"], result["right"]["wall_s"] - result["right"]["probe_s"])
        self.assertFalse(any(result["changed_requests"].values()))
        self.assertGreater(result["right"]["peak_rss_kib"], 0)

    def test_first_divergence_and_missing_batch(self):
        trace = self.right / "steps.jsonl"
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        rows[1]["dispatch"] = "changed"
        trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = compare(self.left, self.right)
        self.assertFalse(result["identical"])
        self.assertEqual(result["differences"]["dispatch"], dict(batches=1, first_s=60))
        self.assertEqual(result["differences"]["quotes"], dict(batches=0, first_s=None))
        trace.write_text(json.dumps(rows[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "trace"):
            compare(self.left, self.right)

    def test_different_configuration_cannot_pass_as_a_control(self):
        path = self.right / "case.json"
        case = json.loads(path.read_text())
        case["factor"] *= 2
        path.write_text(json.dumps(case))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            compare(self.left, self.right)

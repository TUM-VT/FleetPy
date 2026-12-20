"""Check the collection format and end-to-end production simulation boundary."""

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.demand.TravelerModels import BasicRequest
from studies.decoupled_offer.collection import recorder
from studies.decoupled_offer.collection.serialization import dumps, iter_events, iter_records, loads
from studies.decoupled_offer.run_collection import main
from studies.decoupled_offer.validation.fixtures import make_sim


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class SerializationTest(TestCase):
    def test_round_trip_nested_ids_order_and_precision(self):
        ids = [1, "1", ("a", (0, "0")), "ä", ()]
        expected = dict(ids=ids, assigned=dict(zip(ids, [1, 0, 3, 5, 6])),
                        position=(4, 5, 0.12345678901234568), passengers={1: ids, -1: []},
                        escaped={"$tuple": "value", "$map": [], "": None})
        restored = loads(dumps(expected))
        self.assertEqual(restored, expected)
        self.assertEqual(list(restored["assigned"]), ids)
        self.assertEqual(restored["position"][2].hex(), expected["position"][2].hex())

    def test_malformed_data_never_silently_overwrites_a_key(self):
        for text in ('{"x":0,"x":1}', '{"$map":[[1,2],[1,3]]}', '{"$map":[[true,0]]}',
                     '{"$tuple":1}', '{"$unknown":1}', "NaN", "-Infinity", "1e1000"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                loads(text)
        for value in (float("inf"), float("nan"), {False: 2}, object()):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                dumps(value)


class RecorderTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "run"

    def _sim(self, **kwargs):
        return make_sim(output=self.root / "standard", observe_requests=True, **kwargs)

    def _record(self, sim):
        return recorder.record_simulation(sim, self.root, collection_id="example", run_id="trial-1")

    def test_one_snapshot_per_batch_and_separate_business_results(self):
        sim = self._sim()
        ctrl, broker = sim.operators[0], sim.broker
        offer = broker.offer_module
        with patch.object(offer, "collect_offers", wraps=offer.collect_offers) as publish, \
                patch.object(ctrl, "preview_insertion", wraps=ctrl.preview_insertion) as preview, \
                patch.object(ctrl.fleet_state_observer, "observe", wraps=ctrl.fleet_state_observer.observe) as freeze, \
                patch.object(ctrl.RPBO_Module, "compute_new_vehicle_assignments",
                             wraps=ctrl.RPBO_Module.compute_new_vehicle_assignments) as solve:
            summary = self._record(sim)
        self.assertEqual((publish.call_count, preview.call_count, freeze.call_count, solve.call_count), (2, 4, 2, 2))
        self.assertEqual(recorder.verify_collection(self.root), summary)
        self.assertIsNone(sim.batch_callback)
        self.assertFalse(any(summary["pending"].values()))
        self.assertEqual(summary["counts"]["insertions"], 2)
        self.assertEqual(summary["counts"]["tail_dropoffs"], 3)
        first, second = iter_events(self.root)
        self.assertEqual(first["prediction_request_ids"], [1, 2, 3])
        self.assertEqual(first["fleet_state"]["active_plan_requests"], {})
        self.assertEqual(second["prediction_request_ids"], [])
        self.assertEqual(second["reoptimization_request_ids"], [2, 3])
        self.assertEqual(second["fleet_state"]["vehicles"][0]["pax"][0]["pu_time"], 0)
        self.assertEqual(set(second["fleet_state"]["vehicle_plans"][0]["pax_info"]), {1, 2, 3})
        self.assertEqual(first["prediction_requests"][1]["t_pu_latest"], 300)
        for row in second["reoptimization_requests"]:
            self.assertEqual(row["source_snapshot_id"], first["snapshot_id"])
            self.assertGreater(row["t_pu_latest"], 300)
        audit, empty = iter_records(self.root / "audit/enquiries.jsonl.gz")
        self.assertEqual(audit["new_request_ids"], [1, 2, 3, 4])
        self.assertEqual(empty["new_request_ids"], [])
        dispatch, _ = iter_records(self.root / "audit/dispatch.jsonl.gz")
        self.assertEqual(dispatch["admitted"], [1, 2, 3])
        self.assertEqual(dispatch["assignments"], {1: 0, 2: 0, 3: 0})
        self.assertEqual([x["rid"] for x in dispatch["insertions"]], [2, 3])
        offers = _csv(self.root / "outcomes/offers.csv")
        self.assertEqual([r["preview_vid"] for r in offers], ["0", "0", "0", ""])
        self.assertEqual(offers[-1]["rejection_reason"], "no_vehicle_available")
        labels = _csv(self.root / "outcomes/labels.csv")
        self.assertEqual(float(labels[0]["wait_s"]), 0)
        self.assertGreater(float(labels[1]["wait_s"]), float(offers[1]["wait_s"]))
        self.assertEqual(labels[-1]["status"], "no_service")
        self.assertEqual(labels[-1]["wait_s"], "")
        with self.assertRaisesRegex(RuntimeError, "No complete insertion"):
            offer.get_offer_summaries(first["snapshot_id"])

    def test_input_reader_rejects_wrong_keys_and_stale_sources_without_audit_files(self):
        self._record(self._sim())
        path = self.root / "inputs/events.jsonl.gz"
        (self.root / "audit").rename(self.root / "unused-audit")
        original = path.read_bytes()
        for step, field, key in ((0, "prediction_requests", "source_snapshot_id"),
                                 (1, "reoptimization_requests", "source_snapshot_id"),
                                 (1, None, "run_id"), (1, None, "network_version")):
            with self.subTest(step=step, field=field, key=key):
                path.write_bytes(original)
                events = list(iter_events(self.root))
                row = events[step][field][0] if field else events[step]
                row[key] = "unknown"
                with gzip.open(path, "wt", encoding="utf-8") as stream:
                    for event in events:
                        stream.write(dumps(event) + "\n")
                with self.assertRaisesRegex(ValueError, "Incorrect"):
                    list(iter_events(self.root))

    def test_choice_does_not_change_pre_choice_input(self):
        # The same input and quote can produce a different booking and label.
        sim = self._sim(end=60, verify=False)
        self._record(sim)
        original, = iter_events(self.root)
        self.root = self.root.with_name("decline")
        sim = self._sim(end=60, verify=False)
        with patch.object(sim.demand.future_requests[0][2], "choose_offer", return_value=-1):
            self._record(sim)
        self.assertEqual([original], list(iter_events(self.root)))
        declined = _csv(self.root / "outcomes/labels.csv")[1]
        self.assertEqual(declined["status"], "passenger_declined")
        self.assertEqual(declined["source_snapshot_id"], original["snapshot_id"])
        self.assertEqual((declined["wait_valid"], declined["ride_valid"]), ("0", "0"))
        with gzip.open(self.root / "inputs/events.jsonl.gz", "rt") as stream:
            text = stream.read()
        for key in ("offer", "new_request_ids", "admitted", "choice", "preview_vid", "fare", "assignments",
                    "rejection_reason", "offered_waiting_time", "insertions", "wait_s", "ride_s"):
            self.assertNotIn(f'"{key}":', text)
        for folder in ("outcomes", "audit", "standard"):
            (self.root / folder).rename(self.root / ("unused-" + folder))
        self.assertEqual([original], list(iter_events(self.root)))

    def test_all_rejections_and_empty_step_still_write_the_fleet(self):
        sim = self._sim()
        with patch.object(sim.operators[0], "preview_insertion", return_value=None), \
                patch.object(BasicRequest, "choose_offer", side_effect=AssertionError):
            summary = self._record(sim)
        self.assertEqual(summary["counts"]["all_rejected_batches"], 1)
        self.assertEqual(summary["counts"]["empty_batches"], 1)
        self.assertEqual(summary["counts"]["completed"], 0)
        for event in iter_events(self.root):
            self.assertFalse(event["prediction_request_ids"])
            self.assertEqual(len(event["fleet_state"]["vehicles"]), 1)
        self.assertEqual(len(_csv(self.root / "outcomes/labels.csv")), 4)

    def test_aborted_step_has_no_published_inputs_or_success_marker(self):
        sim = self._sim()
        with patch.object(sim.broker.offer_module, "collect_offers", return_value=[]), \
                self.assertRaisesRegex(RuntimeError, "Missing initial offers"):
            self._record(sim)
        self.assertIsNone(sim.batch_callback)
        self.assertFalse((self.root / "summary.json").exists())
        self.assertFalse((self.root / "inputs/events.jsonl.gz").exists())
        self.assertEqual(json.loads((self.root / "failure.json").read_text())["stage"], "simulation")
        with self.assertRaisesRegex(ValueError, "fresh observed"):
            self._record(sim)

    def test_existing_manifest_is_never_replaced(self):
        sim = self._sim()
        path = self.root / "manifest.json"
        path.write_text("keep")
        with self.assertRaises(FileExistsError):
            self._record(sim)
        self.assertEqual(path.read_text(), "keep")

    def test_manifest_and_hash_failures_are_reported_before_publication(self):
        for stage, method in (("manifest", "build_manifest"), ("finalization", "_files")):
            self.root = self.root.with_name(stage)
            sim = self._sim()
            with patch.object(recorder, method, side_effect=OSError("read failed")), self.assertRaises(OSError):
                self._record(sim)
            self.assertEqual(json.loads((self.root / "failure.json").read_text())["stage"], stage)
            self.assertFalse((self.root / "inputs/events.jsonl.gz").exists())
            self.assertFalse((self.root / "summary.json").exists())

    def test_cli_rejects_incorrect_manhattan_multiplier_before_writing(self):
        path = self.root.parent / "case.json"
        params = dict(network_name="Manhattan_2019_corrected", network_type="NetworkPartialPreprocessed")
        path.write_text(json.dumps(dict(params=params, network_dir="unused", factor=1.0)))
        with patch("studies.decoupled_offer.manhattan.inputs._network", return_value={"factor": 2.5}), \
                patch("sys.stderr"), self.assertRaises(SystemExit):
            main(["--output", str(self.root), "--collection-id", "trial", "--manhattan-case", str(path)])
        self.assertFalse(self.root.exists())

    def test_cli_with_no_demand_writes_every_step_and_refuses_to_overwrite(self):
        scenario = self.root.parent / "empty.csv"
        scenario.write_text("scenario_name,rq_file,op_fleet_composition,end_time,show_progress_bar\n"
                            "empty,example_100.csv,default_vehtype:2,120,True\n")
        args = ["--output", str(self.root), "--collection-id", "empty", "--scenario-config", str(scenario)]
        main(args)
        summary = recorder.verify_collection(self.root)
        self.assertEqual(summary["counts"]["empty_batches"], 2)
        self.assertEqual(summary["counts"]["enquiries"], 0)
        self.assertEqual(_csv(self.root / "outcomes/labels.csv"), [])
        self.assertEqual([row["sim_time"] for row in iter_events(self.root)], [0, 60])
        with self.assertRaises(FileExistsError):
            main(args)
        self.assertEqual(recorder.verify_collection(self.root), summary)

    def test_failed_labels_never_publish_the_run(self):
        sim = self._sim()
        with patch.object(recorder, "generate_labels", side_effect=ValueError("broken service")), \
                self.assertRaisesRegex(ValueError, "broken service"):
            self._record(sim)
        self.assertFalse((self.root / "summary.json").exists())
        self.assertFalse((self.root / "inputs/events.jsonl.gz").exists())
        self.assertTrue((self.root / "inputs/events.jsonl.gz.part").exists())
        self.assertEqual(json.loads((self.root / "failure.json").read_text())["stage"], "labels")

    def test_rejects_disabled_observation_and_detects_corruption(self):
        sim = make_sim(output=self.root / "standard")
        with self.assertRaisesRegex(ValueError, "fresh observed"):
            self._record(sim)
        self.assertFalse((self.root / "manifest.json").exists())
        self.root = self.root.with_name("enabled")
        self._record(self._sim())
        events = self.root / "inputs/events.jsonl.gz"
        with events.open("r+b") as stream:
            stream.truncate(events.stat().st_size - 10)
        with self.assertRaisesRegex(ValueError, "changed"):
            recorder.verify_collection(self.root)
        with self.assertRaises(EOFError):
            list(iter_events(self.root))

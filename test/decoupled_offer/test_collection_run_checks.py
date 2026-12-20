"""Exercise cross-file checks independently of artifact hashes."""

import csv
import gzip
import logging
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import TestCase

from studies.decoupled_offer.collection.recorder import record_simulation
from studies.decoupled_offer.collection.run_checks import RunChecks, _ServiceBounds
from studies.decoupled_offer.collection.serialization import dumps, iter_events, iter_records
from studies.decoupled_offer.validation.fixtures import SCENARIOS, make_sim


class ServiceBoundsTest(TestCase):
    def test_native_rounding_and_fractional_limits(self):
        bounds = _ServiceBounds()
        row = dict(t_pu_earliest=1.5, t_pu_latest=10.5, max_trip_time=2.5, t_do_latest=13.0)
        # Fractional earliest and latest times allow pickups at 1 and 11.
        bounds.check(dict(row, rid_struct=1), 1.0, 3.0)
        bounds.check(dict(row, rid_struct=2), 11.0, 13.0)
        # The ride limit uses ceil(pickup + maximum ride), not pickup + ceil(maximum ride).
        bounds.check(dict(row, rid_struct=3), 5.75, 9.0)
        bounds.check(dict(row, rid_struct=4), 5.75, 9.125)
        bounds.check(dict(row, rid_struct=5), 11.0, 13.25)
        bounds.check(dict(row, rid_struct=6), 11.125, 12.0)
        bounds.check(dict(row, rid_struct=7), 0.875, 3.0)
        bounds.check(dict(row, rid_struct=8), 3.0, 5.5000001)
        self.assertEqual(bounds.stats, dict(bounds_checked=8, continuous_overruns=7,
                                            native_overruns=4, native_max_excess_s=0.25,
                                            native_overrun_ids=[4, 5, 6, 7], continuous_only_overruns=3,
                                            continuous_only_max_excess_s=0.75, continuous_only_overrun_ids=[1, 2, 3]))

    def test_examples_are_bounded_but_count_and_worst_excess_cover_all_trips(self):
        bounds = _ServiceBounds()
        for rid in range(10):
            request = dict(rid_struct=rid, t_pu_earliest=0, t_pu_latest=10, max_trip_time=5, t_do_latest=15)
            bounds.check(request, 5, 11 + rid)
        self.assertEqual(bounds.stats["native_overruns"], 10)
        self.assertEqual(bounds.stats["native_max_excess_s"], 10)
        self.assertEqual(bounds.stats["native_overrun_ids"], list(range(5)))


class RunChecksTest(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name)
        sim = make_sim(output=cls.source / "standard", observe_requests=True)
        for handler in logging.root.handlers:
            if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).is_relative_to(cls.source):
                cls.addClassCleanup(handler.close)
                cls.addClassCleanup(logging.root.removeHandler, handler)
        record_simulation(sim, cls.source, collection_id="example", run_id="pilot")
        cls.case = dict(params=sim.scenario_parameters, demand_dir=SCENARIOS, factor=1.0, fleet=1, counts=[4, 0])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = copytree(self.source, Path(tmp.name) / "run")
        self.events = list(iter_events(self.root))
        for event in self.events:
            state = event.pop("fleet_state")
            active = state["active_plan_requests"]
            event.update(active_ids=list(active), locked_ids=[r for r in active if active[r]["locked"]],
                         onboard_ids=[r for r in active if active[r]["pu_time"] is not None],
                         planned_vids={r: v for v, plan in state["vehicle_plans"].items() for r in plan["pax_info"]})

    def _check(self):
        checks = RunChecks(self.root, self.case)
        for event in self.events:
            checks.update(event)
        return checks.finish()

    def test_orders_insertions_and_tail(self):
        stats = self._check()
        expected = dict(batches=2, enquiries=4, targets=3, completed=3, reoptimization_rows=2, zero_wait=1,
                        insertions=2, widened_deadlines=2, no_service=1, tail_pickups=2, tail_dropoffs=3,
                        inserted_beyond_wait=2, bounds_checked=3, native_overruns=0, continuous_only_overruns=0)
        self.assertEqual({k: stats[k] for k in expected}, expected)

    def test_incomplete_or_reordered_events(self):
        self.events.reverse()
        with self.assertRaisesRegex(ValueError, "event key"):
            self._check()
        self.events.pop(0)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self._check()

    def test_wrong_constraint_source_or_previous_vehicle(self):
        waiting = self.events[1]["reoptimization_requests"][0]
        for field in ("source_snapshot_id", "t_pu_latest"):
            original = waiting[field]
            waiting[field] = None
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "source or effective"):
                self._check()
            waiting[field] = original
        self.events[1]["planned_vids"][waiting["rid_struct"]] = 99
        with self.assertRaisesRegex(ValueError, "previous assignment"):
            self._check()

    def test_batch_counts_must_match_source_demand(self):
        self.case = dict(self.case, counts=[3, 1])
        with self.assertRaisesRegex(ValueError, "demand counts"):
            self._check()

    def _change_audit(self, name, change):
        path = self.root / f"audit/{name}.jsonl.gz"
        rows = list(iter_records(path))
        change(rows[0])
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(dumps(row) + "\n")

    def test_exchange_of_equal_time_requests_in_enquiry_audit(self):
        self._change_audit("enquiries", lambda row: row["new_request_ids"].reverse())
        with self.assertRaisesRegex(ValueError, "demand order"):
            self._check()

    def test_wrong_insertion_sequence(self):
        self._change_audit("dispatch", lambda row: row["insertions"].reverse())
        with self.assertRaisesRegex(ValueError, "booking, AM"):
            self._check()

    def test_insertion_must_retain_prior_pickups(self):
        def omit_prior(row):
            second = row["insertions"][1]
            second["pickup_order"] = (second["rid"],)

        self._change_audit("dispatch", omit_prior)
        with self.assertRaisesRegex(ValueError, "Invalid insertion"):
            self._check()

    def test_wrong_quotation_label_or_native_record(self):
        for name, key, message in (("outcomes/offers.csv", "wait_s", "initial offer"),
                                   ("outcomes/labels.csv", "wait_s", "service times"),
                                   ("standard/2-0_op-stats.csv", "occupancy", "Occupancy"),
                                   ("standard/1_user-stats.csv", "start", "passenger")):
            path = self.root / name
            original = path.read_bytes()
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            rows[0][key] = "12345"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                self._check()
            path.write_bytes(original)

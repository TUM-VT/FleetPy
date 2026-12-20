"""Exercise label alignment against the native passenger and vehicle CSV formats."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from studies.decoupled_offer.collection.labels import generate_labels
from studies.decoupled_offer.collection.serialization import dumps, loads


OFFERS = ("collection_id,run_id,scenario_name,op_id,snapshot_id,sim_time,rid_struct,valid_offer,"
          "rejection_reason,wait_s,ride_s,fare,preview_vid,choice,admitted")
USERS = ("request_id,rq_time,decision_time,chosen_operator_id,operator_id,vehicle_id,"
         "pickup_time,dropoff_time,start,end")
LEGS = "operator_id,vehicle_id,status,start_time,end_time,start_pos,end_pos,rq_boarding,rq_alighting"


def _write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


class CollectionLabelsTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "standard").mkdir()
        (self.root / "outcomes").mkdir()
        self.output = self.root / "outcomes" / "labels.csv"
        self.users_path = self.root / "standard" / "1_user-stats.csv"
        self.legs_path = self.root / "standard" / "2-0_op-stats.csv"
        manifest = dict(collection_id="C", run_id="R", scenario_name="case", op_id=0,
                        start_time=86280, end_time=86400, time_step=60)
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.sub = (("a", 9), 2)
        event = ["C", "R", "case", 0, "batch:0:86340", 86340]
        self.offers = [event + [dumps(rid), 1, "", 12, 48, 100, 8, 0, 1] for rid in (self.sub, 12, "13")]
        self.offers += [event + [dumps(14), 0, "no_vehicle_available", "", "", "", "", "", 0],
                        event + [dumps(15), 1, "", 0, 50, 100, 8, -1, 0]]
        self.users = [
            [12, 86320, 86340, "0.0", "0.0", "0.0", 86400, 86430.5, "B", "C"],
            [13, 86340, 86340, 0, 0, 0, 86400, 86430.5, "B", "C"],
            [14, 86340, 86340, "", "", "", "", "", "B", "C"],
            [15, 86340, 86340, "-1.0", "", "", "", "", "B", "C"],
            [str(self.sub), 86340, 86340, 0, 0, 0, 86340, 86400, "A", "B"],
        ]
        self.legs = [
            [0, 0, "boarding", 86340, 86350, "A", "A", str(self.sub), ""],
            [0, 0, "route", 86350, 86400, "A", "B", "", ""],
            [0, 0, "boarding", 86400, 86410, "B", "B", "12;13", str(self.sub)],
            [0, 0, "boarding", 86430.5, 86440, "C", "C", "", "12;13"],
        ]

    def _run(self):
        _write(self.output.with_name("offers.csv"), OFFERS, self.offers)
        if self.users:
            _write(self.users_path, USERS, self.users)
        if self.legs:
            _write(self.legs_path, LEGS, self.legs)
        return generate_labels(self.root)

    def test_native_order_exchange_zero_wait_and_tail(self):
        self.assertEqual(self._run(), dict(enquiries=5, targets=4, admitted=3, completed=3,
                                           tail_pickups=2, tail_dropoffs=3))
        with self.output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([loads(r["rid_struct"]) for r in rows], [self.sub, 12, "13", 14, 15])
        self.assertEqual([r["status"] for r in rows], ["completed"] * 3 + ["no_service", "passenger_declined"])
        self.assertEqual([r["source_snapshot_id"] for r in rows], ["batch:0:86340"] * 3 + ["", "batch:0:86340"])
        self.assertEqual([float(r["wait_s"]) for r in rows[:3]], [0, 60, 60])
        self.assertEqual([float(r["ride_s"]) for r in rows[:3]], [60, 30.5, 30.5])
        self.assertEqual([r["vehicle_id"] for r in rows], ["0", "0", "0", "", ""])
        for flag in ("wait_valid", "ride_valid", "completed"):
            self.assertEqual([r[flag] for r in rows], ["1", "1", "1", "0", "0"])
        for row in rows[3:]:
            self.assertEqual((row["wait_s"], row["ride_s"]), ("", ""))
        before = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            generate_labels(self.root)
        self.assertEqual(self.output.read_bytes(), before)

    def test_unserved_or_empty_run_without_native_events(self):
        self.offers, self.users, self.legs = self.offers[3:], self.users[2:4], []
        self.assertEqual(self._run()["enquiries"], 2)
        self.assertFalse(self.legs_path.exists())

    def test_no_enquiries_writes_only_header(self):
        self.offers, self.users, self.legs = [], [], []
        self.assertEqual(self._run()["enquiries"], 0)
        self.assertEqual(len(self.output.read_text().splitlines()), 1)

    def test_mismatches_are_not_published(self):
        for rows, index, col, bad in (
                (self.offers, 0, 1, "wrong_run"), (self.offers, 0, 4, "batch:0:86280"),
                (self.offers, 0, 5, 86341), (self.offers, 0, 6, dumps("12")),
                (self.offers, 0, 6, dumps(12)), (self.offers, 0, 6, dumps("a;b")),
                (self.offers, 3, 7, 1), (self.offers, 4, 14, 1),
                (self.users, 1, 0, 12), (self.users, 0, 2, 86320), (self.users, 3, 3, 0),
                (self.users, 2, 6, 0), (self.users, 0, 6, ""), (self.users, 0, 7, ""),
                (self.users, 0, 6, "nan"), (self.users, 0, 7, "inf"),
                (self.users, 0, 6, 86339), (self.users, 0, 7, 86399),
                (self.legs, 2, 7, "12;12;13"), (self.legs, 2, 7, "12;13;14"),
                (self.legs, 2, 7, "12;13;99"), (self.legs, 3, 8, "12"), (self.legs, 0, 1, 8),
                (self.legs, 2, 3, 86401), (self.legs, 2, 2, "route"), (self.legs, 0, 6, "B")):
            with self.subTest(row=rows[index], field=col, bad=bad):
                original = rows[index][col]
                rows[index][col] = bad
                with self.assertRaises(ValueError):
                    self._run()
                rows[index][col] = original
                self.assertEqual(list(self.output.parent.iterdir()), [self.output.with_name("offers.csv")])

    def test_missing_passenger_fails_even_without_booking(self):
        self.users.pop(2)
        with self.assertRaisesRegex(ValueError, "Missing passenger"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_concurrent_publication_does_not_replace_another_file(self):
        def publish_other_file(source, destination):
            self.output.write_text("first writer")
            raise FileExistsError(destination)

        with patch("studies.decoupled_offer.collection.labels.os.link", side_effect=publish_other_file), \
                self.assertRaises(FileExistsError):
            self._run()
        self.assertEqual(self.output.read_text(), "first writer")

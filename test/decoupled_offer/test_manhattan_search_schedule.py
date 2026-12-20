"""Exercise the overnight policy with a local clock and an in-memory queue."""
import ast
from datetime import datetime
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from studies.decoupled_offer.manhattan.search_schedule import DailySchedule, HOUR, ZONE, window


def local(value):
    return datetime.fromisoformat(value).replace(tzinfo=ZONE)


def attempt(idx, hours, progress=0.5):
    return SimpleNamespace(name=f"s{idx}", token=f"token{idx}", deadline=None,
                           info=lambda: {"elapsed": hours * HOUR, "progress": progress},
                           proc=SimpleNamespace(poll=lambda: None))


class DailyScheduleTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE jobs (id INTEGER, name TEXT, spec TEXT, state TEXT, seconds REAL, attempts INT)")
        for idx, pct in enumerate([10, 20, 50, 50, 50, 50], 1):
            job = dict(sample_pct=pct, wait=480, detour=40)
            self.db.execute("INSERT INTO jobs VALUES (?,?,?,'queued',NULL,0)", (idx, f"s{idx}", repr(job)))
        self.now = local("2026-12-20T22:59:59")
        self.control = dict(paused=False, immediate=False)
        self.hours = DailySchedule(self.db, Path(self.temp.name), ast.literal_eval, clock=lambda: self.now)

    def test_calendar_boundaries_dst_and_daily_recurrence(self):
        for date, following in [("2026-12-20", "2026-12-21"), ("2026-12-21", "2026-12-22"),
                                ("2027-03-27", "2027-03-28"), ("2027-10-30", "2027-10-31")]:
            night, pause, resume = window(local(date + "T22:59:59"))
            self.assertFalse(night)
            self.assertEqual(pause, local(date + "T23:00:00"))
            self.assertEqual(resume, local(following + "T07:30:00"))
            for clock in [pause, local(following + "T00:00:00"), local(following + "T07:29:59")]:
                self.assertTrue(window(clock)[0])
                self.assertEqual(window(clock)[2], resume)
            self.assertFalse(window(resume)[0])
        self.assertEqual(window(local("2027-03-27T23:00"))[2].isoformat(), "2027-03-28T07:30:00+02:00")
        self.assertEqual(window(local("2027-10-30T23:00"))[2].isoformat(), "2027-10-31T07:30:00+01:00")

    def test_no_new_work_and_no_replacements_at_night(self):
        active = {i: attempt(i, h) for i, h in enumerate([1, 5, 6, 8, 12, 14], 1)}
        self.now = local("2026-12-20T23:00")
        self.hours.update(active, self.control)
        self.assertEqual(self.hours.keep, {"token5", "token6"})
        self.assertTrue(self.hours.options(active[3], self.control)["immediate"])
        self.assertFalse(self.hours.options(active[5], self.control)["paused"])
        del active[6]
        self.now = local("2026-12-21T07:29:59")
        self.hours.update(active, self.control)
        self.assertTrue(self.hours.options(active[4], self.control)["paused"])
        self.assertIsNone(self.hours.pick())
        self.now = local("2026-12-21T07:30")
        self.hours.update(active, self.control)
        self.assertEqual(self.hours.pick(), (1, "s1"))

    def test_manual_hold_wins_and_no_deadline_reversal(self):
        active = {i: attempt(i, 9) for i in [3, 4]}
        active[4].deadline = 1
        self.now = local("2026-12-20T23:00")
        self.hours.update(active, self.control)
        self.assertEqual(self.hours.keep, {"token3"})
        hold = dict(paused=True, immediate=True)
        for t in ["2026-12-20T23:01", "2026-12-21T07:31"]:
            self.now = local(t)
            self.hours.update(active, hold)
            self.assertEqual(self.hours.options(active[3], hold), hold)
            self.assertFalse(self.hours.keep)

    def test_near_cutoff_skip_late_starts_and_backfill(self):
        self.db.execute("UPDATE jobs SET attempts=1, seconds=25000 WHERE id=3")
        self.assertIsNone(self.hours.pick())
        self.now = local("2026-12-20T22:30")
        self.assertEqual(self.hours.pick(), (1, "s1"))
        self.now = local("2026-12-21T07:32")
        self.assertEqual(self.hours.pick(), (3, "s3"))

    def test_reserve_morning_slots_for_oversized_retries(self):
        self.db.execute("UPDATE jobs SET attempts=1, seconds=55000 WHERE id>=3")
        self.now = local("2026-12-21T07:30")
        for idx in [3, 4, 1]:
            self.assertEqual(self.hours.pick()[0], idx)
            self.db.execute("UPDATE jobs SET state='active' WHERE id=?", (idx,))
        self.now = local("2026-12-21T19:00")
        self.assertEqual(self.hours.pick()[0], 2)
        self.db.execute("UPDATE jobs SET state='done' WHERE id<=4")
        self.assertIsNone(self.hours.pick())

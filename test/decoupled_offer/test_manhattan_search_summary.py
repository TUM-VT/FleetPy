"""Offline screening tests using a synthetic, completed queue and no simulator."""

from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from studies.decoupled_offer.manhattan import search, search_summary as summary


def _result(run, design):
    name = design["name"]
    directory = run / "results" / name
    root = directory / "run"
    root.mkdir(parents=True)
    (root / "case.json").write_bytes(name.encode())
    n = design["daily_requests"]
    job = dict(scenario_name=name, demand_date=design["date"], sample_pct=design["sample"],
               collection_id="manhattan_multiscale_86400", end_time=86400, expected_requests=n,
               case_sha256=sha256(name.encode()).hexdigest())
    job.update({k: design[k] for k in (*summary.KEYS[1:], "rq_file", "rq_file_sha256")})
    counts = dict(enquiries=n, completed=n, targets=n, admitted=n, batches=2880, reoptimization_rows=0)
    marker = dict(scenario_name=name, run_id=name, collection_id=job["collection_id"], success=True,
                  pending={"waiting": 0}, counts=counts)
    raw = json.dumps(marker).encode()
    (root / "summary.json").write_bytes(raw)
    metrics = dict(job, **counts, run_id=name, summary_sha256=sha256(raw).hexdigest(),
                   no_service=0, service_rate=1.0, wait_ge60_count=8, wait_ge60_per_1000=8000 / n,
                   ride_ge120_count=12, ride_ge120_per_1000=12000 / n)
    (directory / "metrics.json").write_text(json.dumps(metrics))
    return dict(job, case="/original/case.json")


class SearchSummaryTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.output = self.run / "summary"
        self.grid = search._grid(search.GRID)

    def test_complete_grid_and_integrity_guards(self):
        with closing(sqlite3.connect(self.run / "queue.sqlite")) as db:
            db.execute("CREATE TABLE jobs (name TEXT, state TEXT, spec TEXT)")
            db.executemany("INSERT INTO jobs VALUES (?, 'done', ?)",
                           ((d["name"], repr(_result(self.run, d))) for d in self.grid))
            db.commit()
            summary.main(["--run", str(self.run), "--output", str(self.output)])
            with (self.output / "daily.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 729)
            with (self.output / "ranking.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 243)
            self.assertEqual(sum(bool(row["candidate"]) for row in rows), 6)
            self.assertTrue(all(float(row["balanced_mean"]) == 1 for row in rows))
            with self.assertRaises(FileExistsError):
                summary.summarize(self.run, self.output)
            db.execute("UPDATE jobs SET state='queued' WHERE rowid=1")
            db.commit()
            with self.assertRaisesRegex(ValueError, "729"):
                summary.summarize(self.run, self.run / "unfinished")
            db.execute("DELETE FROM jobs WHERE rowid=1")
            db.commit()
            with self.assertRaisesRegex(ValueError, "729"):
                summary.summarize(self.run, self.run / "partial")

    def test_wrong_job_or_corrupted_metrics(self):
        d = self.grid[0]
        job = _result(self.run, d)
        path = self.run / "results" / d["name"]
        with self.assertRaisesRegex(ValueError, "full-day"):
            summary._read_result(path, dict(job, end_time=300), d)
        metrics = json.loads((path / "metrics.json").read_text())
        metrics["wait_ge60_per_1000"] = 0.0
        (path / "metrics.json").write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, "yield"):
            summary._read_result(path, job, d)
        (path / "run/summary.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            summary._read_result(path, job, d)

    def test_date_weights_coverage_and_cost(self):
        rows = []
        for fleet, rates, hits, cost in ((150, [1] * 3, [100] * 3, 5), (125, [1, 0.94, 1], [300] * 3, 1),
                                       (140, [1] * 3, [150, 200, 250], 4), (160, [0.95] * 3, [190] * 3, 2)):
            for day, rate, wait in zip(search.DATES, rates, hits):
                rows.append(dict(sample_pct=10, fleet_at_10pct=fleet, fleet=fleet, wait=720, detour=60,
                                 scenario_name=f"{fleet}-{day}", demand_date=day, design_id=fleet, policy_id=fleet,
                                 service_rate=rate, wait_ge60_per_1000=wait, ride_ge120_per_1000=100 if fleet == 150 else 300,
                                 estimated_pairs_per_batch=cost))
        items = {r["fleet"]: r for r in summary._rank(rows)}
        self.assertEqual(items[125]["rank_all"], 1)
        self.assertIsNone(items[125]["rank_eligible"])
        self.assertEqual(items[140]["candidate"], "balanced")
        self.assertEqual(items[140]["balanced_mean"], 2)
        self.assertEqual(items[140]["balanced_worst"], 1.5)
        self.assertEqual(items[160]["candidate"], "lower_graph_cost")
        rows[-1]["ride_ge120_per_1000"] = 0
        self.assertEqual(summary._rank(rows)[2]["candidate"], "runner_up")
        rows[0]["wait_ge60_per_1000"] = 0
        self.assertTrue(all(r["rank_all"] is None and r["candidate"] is None for r in summary._rank(rows)))

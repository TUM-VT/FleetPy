"""Validate cross-scale ON selections independently of search grid order."""
import unittest

from studies.decoupled_offer.manhattan import repo_phase3 as phase


class CrossScaleTest(unittest.TestCase):
    def test_new_and_existing(self):
        for fleets, count, requests in [(phase.FLEETS, 12, 788122), (phase.ALL_FLEETS, 21, 1182184)]:
            for detour in (60, 80):
                rows = phase.selected(detour, fleets)
                self.assertEqual(len({r["name"] for r in rows}), count)
                self.assertEqual(sum(r["daily_requests"] for r in rows), requests)
                self.assertTrue(all(r["wait"] == 600 and r["detour"] == detour
                                    and r["name"].endswith("_ON") for r in rows))
        self.assertEqual({(r["sample"], r["fleet"], r["date"]) for r in phase.selected()},
                         {(s, f, f"2018-11-{day}") for s, f in ((10, 175), (10, 190), (50, 750), (50, 800))
                          for day in (12, 15, 17)})

    def test_duplicate_jobs(self):
        with self.assertRaisesRegex(ValueError, "12 unique"):
            phase.check_cases([dict(scenario_name=phase.selected()[0]["name"])] * 12, [])

    def test_matched_effects(self):
        import pandas as pd
        from studies.decoupled_offer.manhattan import repo_phase3_analysis as analysis

        def row(detour):
            return dict(dict.fromkeys(analysis.prior.CHANGES, 0), sample_pct=10, fleet=175, wait=600,
                        detour=detour, completed=2, design_id=str(detour), demand_date="2018-11-12",
                        initial_sha256="same", rq_file_sha256="same")

        def passengers(values):
            f = pd.DataFrame({k: values for k in analysis.prior.MEASURES})
            for k in analysis.prior.IDENTITY:
                f[k] = [1, 2, 3]
            f["served"] = f.wait_s.notna()
            return f

        old, new = row(80), row(60)
        x, y = passengers([40., None, 10.]), passengers([25., 70., None])
        p = analysis.paired(old, new, x, y)
        self.assertEqual((p["matched"], p["gained"], p["lost"], p["matched_ride_s"]), (1, 1, 1, -15.))
        with self.assertRaisesRegex(ValueError, "policy pair"):
            analysis.paired(old, dict(new, initial_sha256="changed"), x, y)
        with self.assertRaisesRegex(ValueError, "identities"):
            analysis.paired(old, new, x, y.assign(time=[1, 2, 5]))

    def test_selected_index(self):
        import csv
        import json

        path = phase.search.GRID.with_name("manhattan_repo_final.csv")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = {d["name"]: d for d in phase.selected(60, {10: (190,), 20: (350,), 50: (750,)})}
        self.assertEqual(len(rows), 9)
        self.assertEqual({r["scenario_name"] for r in rows}, set(expected))
        for row in rows:
            design = expected[row["scenario_name"]]
            self.assertEqual(row["rq_file_sha256"], design["rq_file_sha256"])
            self.assertEqual(int(row["expected_requests"]), design["daily_requests"])
            self.assertEqual(int(row["fleet"]), design["fleet"])
            self.assertEqual(json.loads(row["op_fleet_composition"]), {"default_vehtype": design["fleet"]})
            self.assertEqual((row["op_max_wait_time"], row["op_max_detour_time_factor"]), ("600", "60"))
            self.assertEqual((row["op_repo_method"], row["op_repo_timestep"], row["op_repo_lock"]),
                             ("AlonsoMoraRepositioning", "900", "False"))

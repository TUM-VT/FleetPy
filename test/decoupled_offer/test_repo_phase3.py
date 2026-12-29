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

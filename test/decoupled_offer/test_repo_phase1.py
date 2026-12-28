"""Contract of the first Manhattan repositioning cohort and its internal comparisons."""
from collections import Counter
import unittest

from studies.decoupled_offer.manhattan import repo_phase1 as phase, repo_summary as summary


class RepoPhaseOneTest(unittest.TestCase):
    def test_exact_cohort(self):
        rows = list(phase.selected())
        self.assertEqual(len({d["name"] for d, _, _ in rows}), 168)
        self.assertEqual(Counter((a, paired) for _, a, paired in rows),
                         {("ON", False): 156, ("ON", True): 6, ("OFF", True): 6})
        self.assertEqual(sum(d["daily_requests"] for d, _, _ in rows), 9760021)
        self.assertEqual(Counter((d["sample"], d["wait"], d["detour"]) for d, arm, _ in rows if arm == "ON"),
                         {(s, w, x): 27 for s in (10, 20, 50) for w, x in [(480, 40), (600, 80)]})

    def test_pair_identity(self):
        rows = list(phase.selected())
        expected = {(12, s, s * 16, 480, 40) for s in (10, 20, 50)}
        expected.update((day, 20, 380, 600, 80) for day in (12, 15, 17))
        for arm in ("ON", "OFF"):
            actual = {(int(d["date"][-2:]), d["sample"], d["fleet"], d["wait"], d["detour"])
                      for d, a, paired in rows if arm == a and paired}
            self.assertEqual(actual, expected)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            phase.validate([dict(scenario_name="same")] * 168)

    def test_require_complete_dates(self):
        with self.assertRaises(ValueError):
            summary.designs([dict(arm="ON", design_id="d", demand_date="2018-11-12")])

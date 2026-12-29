"""The second phase must add exactly two intermediate policies to each existing block."""
from collections import Counter
import unittest

from studies.decoupled_offer.manhattan import repo_phase2 as phase


class PhaseTwoTest(unittest.TestCase):
    def test_blocks(self):
        new, old = phase.selected(), phase.selected(False)
        self.assertEqual(len({d["name"] for d in old + new}), 36)
        for group, rules in [(new, ((600, 40), (600, 60))), (old, ((480, 40), (600, 80)))]:
            self.assertEqual(Counter((d["fleet"], d["date"], d["wait"], d["detour"]) for d in group),
                             Counter((f, f"2018-11-{day}", w, x) for f in (320, 350, 380)
                                     for day in (12, 15, 17) for w, x in rules))
            self.assertTrue(all(d["sample"] == 20 and d["name"].endswith("_ON") for d in group))
            self.assertEqual(sum(r["daily_requests"] for r in group), 788124)

    def test_no_duplicates(self):
        with self.assertRaises(ValueError):
            phase.check_cases([dict(scenario_name=phase.selected()[0]["name"])] * 18, [])

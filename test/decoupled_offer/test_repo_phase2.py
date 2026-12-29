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

    def test_matched_and_four_policy_comparisons(self):
        import pandas as pd
        from studies.decoupled_offer.manhattan import repo_phase2_analysis as analysis

        def row(name, completed):
            return dict(dict.fromkeys(analysis.CHANGES, 0), fleet=320, wait=600, detour=40,
                        completed=completed, design_id=name)

        def data(values):
            frame = pd.DataFrame({k: values for k in analysis.MEASURES})
            frame["served"] = frame["wait_s"].notna()
            return frame

        frames = {"a": data([5., 30., None, 25.]), "b": data([7., 20., 80., None])}
        result = analysis.compare("2018-11-12", row("a", 3), row("b", 3), frames,
                                  pd.Series([True, False, False, False]))
        self.assertEqual((result["matched"], result["gained"], result["lost"]), (2, 1, 1))
        self.assertEqual(result["matched_wait_s"], -4.)
        self.assertEqual(result["common_four_wait_s"], 2.)

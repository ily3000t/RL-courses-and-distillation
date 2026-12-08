import unittest

from rl_courses.duration_probe import compare, decision, paired_difference


class DurationTest(unittest.TestCase):
    def test_net_and_rescue_union_count_each_anchor_once(self):
        def row(i, zero, one_h, one_f, four_h, four_f):
            outcome = lambda s: "success" if s else "missed_merge"
            return {"scene_id": str(i), "pilot": 42, "zero": outcome(zero),
                    "one": {"half": outcome(one_h), "full": outcome(one_f)},
                    "four": {"half": outcome(four_h), "full": outcome(four_f)}}

        rows = [row(0, False, True, False, True, True), row(1, False, False, True, False, False),
                row(2, True, True, True, False, False), row(3, True, False, False, True, True)]
        stats = {d: compare(rows, d) for d in ("half", "full", "either")}
        self.assertEqual(stats["either"]["original_failure"]["both"]["n"], 1)
        self.assertEqual(stats["full"]["original_failure"]["four_only"]["n"], 1)
        self.assertEqual(stats["full"]["original_failure"]["one_only"]["n"], 1)
        self.assertEqual(stats["full"]["original_success"]["one_only"]["n"], 1)
        self.assertEqual(stats["full"]["success_totals"], {"one": 2, "four": 2})
        self.assertEqual(paired_difference(rows, "full")["four_minus_one_pp"], 0.)
        self.assertFalse(decision(stats)["proceed"])
        with self.assertRaises(ValueError):
            paired_difference(rows + rows[:1], "full")

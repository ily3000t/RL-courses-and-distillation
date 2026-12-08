import unittest

from rl_courses.dose_probe import minimum, supervision


class DoseTest(unittest.TestCase):
    def test_retain_half_full_unrecoverable(self):
        for text, expected in [("sss", 0), ("sff", 0), ("fss", .5), ("fsf", .5), ("ffs", 1), ("fff", None)]:
            outcomes = dict(zip(("zero", "half", "full"), ["success" if c == "s" else "missed_merge" for c in text]))
            self.assertEqual(minimum(outcomes), expected)

    def test_matched_rows_and_dose_permutation(self):
        rows = [{"pilot": seed, "scene_id": str(i), "decision": 3, "observation": [i], "minimum": weight,
                 "pilot_action": [0., .7], "teacher_action": [1., -.5]}
                for seed in [42, 43] for i, weight in enumerate([0, .5, 1, None])]
        groups = supervision(rows)
        for arm, samples in groups.items():
            self.assertEqual(len(samples), 6)
            self.assertEqual([r[:2] for r in samples], [r[:2] for r in groups["minimum"]])
            self.assertTrue(all(r[2]["teacher_action"][1] == .7 for r in samples))
        for seed in (42, 43):
            def selected(arm):
                return [r[2]["teacher_action"][0] for r in groups[arm] if r[0] == seed]
            self.assertEqual(selected("minimum"), [0, .5, 1])
            self.assertCountEqual(selected("minimum"), selected("permuted"))
            self.assertNotEqual(selected("minimum"), selected("permuted"))

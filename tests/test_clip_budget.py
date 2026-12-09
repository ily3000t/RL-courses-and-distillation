import unittest
from collections import Counter

from rl_courses.clip_budget import allocate


class ClipBudgetTests(unittest.TestCase):
    def test_equal_rows_protected_actions_and_consecutive_rescue_prefixes(self):
        groups = {(42, False): [(42, f"a{i}") for i in range(6)], (43, True): [(43, "b")]}
        clips = {k: list(range(4)) for group in groups.values() for k in group}
        first = {k: (*k, 0) for k in clips}
        first[42, "protected"] = (42, "protected", 12)
        arms = allocate(groups, clips, first)
        self.assertEqual(arms, allocate(groups, clips, first))
        self.assertEqual(arms["first"], [first[k] for k in sorted(first)])
        self.assertEqual(len(arms["clip"]), len(set(arms["clip"])))
        self.assertEqual(Counter(p for p, _, _ in arms["clip"]), Counter(p for p, _, _ in arms["first"]))
        self.assertIn((42, "protected", 12), arms["clip"])
        self.assertIn((43, "b", 0), arms["clip"])
        donor_steps = {}
        for p, scene, offset in arms["clip"]:
            if (p, scene) in groups[42, False]:
                donor_steps.setdefault(scene, []).append(offset)
        self.assertEqual(sorted(sorted(v) for v in donor_steps.values()), [[0, 1], [0, 1, 2, 3]])

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rl_courses.environment import MergeEnv
from rl_courses.handoff_probe import DISTANCES, handoff, trace
from rl_courses.handoff_report import paired, validate_panel
from rl_courses.scenarios import Scene


class HandoffTest(unittest.TestCase):
    def test_missing_seed_and_changed_traffic_are_rejected(self):
        scenes = [{"scene_id": "hard", "seed": 100}]
        rows = [dict(seed=s, scene="hard", scene_seed=100, source="teacher", distance=50)
                for s in (42, 43)]
        def check(sample):
            validate_panel(sample, (42, 43), scenes, ["teacher"], [50])
        check(rows)
        for bad in (rows[1:], [rows[0], rows[0]], [rows[0], {**rows[1], "scene_seed": 101}]):
            with self.assertRaises(ValueError):
                check(bad)

    def test_own_suffix_and_clock_replay(self):
        scene = Scene("replay", "hard", 42, 1350)

        def policy(_):
            return np.array([0.5, 1.0], dtype=np.float32)

        with TemporaryDirectory() as folder, MergeEnv(Path(folder)) as env:
            points, actions, expected = trace(env, scene, policy)
            self.assertEqual(set(points), set(DISTANCES))
            for point in points.values():
                outcome, steps = handoff(env, scene, point, actions, policy, own=True)
                self.assertEqual((outcome, steps), (expected, len(actions)))
            point = points[50]
            altered = replace(point, state={**point.state, "time_s": -1})
            with self.assertRaisesRegex(ValueError, "diverged"):
                handoff(env, scene, altered, actions, policy, own=True)

    def test_unreached_pairs_retain_normal_outcome_in_denominator(self):
        data = [
            dict(seed=42, scene="a", reached=True, normal="missed_merge", outcome="success"),
            dict(seed=42, scene="b", reached=True, normal="success", outcome="collision"),
            dict(seed=43, scene="a", reached=True, normal="timeout", outcome="success"),
            dict(seed=43, scene="b", reached=False, normal="success"),
        ]
        result = paired(data)
        self.assertEqual(result["net_pp"], 25)
        self.assertEqual((result["reached"], result["rescues"], result["losses"]), (3, 2, 1))
        self.assertEqual(result["normal_success"], 2)
        self.assertEqual(result["collision_change"], 1)
        self.assertEqual(result["net_excluding_best_scene"], -1)

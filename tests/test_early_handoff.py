import unittest
from types import SimpleNamespace

from rl_courses.early_handoff import ANCHORS, SEEDS, SOURCES, early_anchors, report


class EarlyHandoffTest(unittest.TestCase):
    def test_actionable_anchor_requires_an_unmerged_vehicle_on_merge_lane(self):
        obs = [0, 0, 0.1, 0.2, 0]
        self.assertEqual(early_anchors(SimpleNamespace(ego_lane="ramp_0"), obs), ["upstream_50m"])
        obs[2] = -0.01
        self.assertEqual(early_anchors(SimpleNamespace(ego_lane=":junction"), obs), [])
        self.assertEqual(early_anchors(SimpleNamespace(ego_lane="merge_0"), obs), ["merge_lane"])
        obs[4] = 1
        self.assertFalse(early_anchors(SimpleNamespace(ego_lane="merge_0"), obs))

    def test_unreachable_primary_keeps_all_normal_outcomes(self):
        scenes = [{"scene_id":"a","seed":11}]
        cfg = {"scenes":scenes,"primary":"teacher/merge_lane"}
        rows = [dict(seed=s, scene="a",scene_seed=11,source=source,distance=a,
                     normal="success",reached=False) for s in SEEDS for a in ANCHORS for source in SOURCES]
        result = report(rows,cfg)
        self.assertEqual(result["groups"][cfg["primary"]]["all_outcomes"], {"success":5})
        self.assertFalse(result["proceed"])

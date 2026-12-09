import unittest

from rl_courses.correction_outcome_traces import ARMS, SEEDS, report


class TraceReportTest(unittest.TestCase):
    def test_requires_every_physical_pair_and_requested_trace(self):
        cfg = {"scenes":[{"scene_id":"x","seed":99}]}
        rows = [dict(seed=s,scene="x",scene_seed=99,arm=arm,before="success",after="success")
                for s in SEEDS for arm in ARMS[1:]]
        self.assertEqual(report(cfg,rows,[])[ARMS[1]]["transitions"], {"success->success":5})
        with self.assertRaisesRegex(ValueError,"development pairs"):
            report(cfg,rows[1:],[])
        rows[0]["after"] = "pre_merge_timeout"
        with self.assertRaisesRegex(ValueError,"case replay"):
            report(cfg,rows,[])

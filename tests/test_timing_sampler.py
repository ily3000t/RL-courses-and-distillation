import unittest

import numpy as np

from rl_courses.timing_sampler import LEVELS, TimingSampler, probabilities


class TimingSamplerTest(unittest.TestCase):
    def test_only_weaker_side_of_observed_neighbor_gets_priority(self):
        history = dict(zip(LEVELS, ([True] * 4, [False] * 4, [])))
        weights, _, active = probabilities(history)
        self.assertTrue(active)
        np.testing.assert_allclose(weights, [0.1, 0.8, 0.1])

    def test_flat_or_unobserved_evidence_is_uniform(self):
        for history in (dict.fromkeys(LEVELS, []), dict.fromkeys(LEVELS, [False, False])):
            weights, _, active = probabilities(history)
            self.assertFalse(active)
            np.testing.assert_allclose(weights, np.ones(3) / 3)

    def test_family_order_is_shared_and_artificial_cuts_are_ignored(self):
        families = [{"parent":{"scene_id":f"s{i}","seed":i,"difficulty":d,"demand_vph":demand},
                     "vehicles":["traffic-1","traffic-2"],"shifts":{"early":-1.25,"original":0,"late":1.25}}
                    for i,(d,demand) in enumerate((("medium",1100),("hard",2000)))]
        uniform = TimingSampler(families,81,False)
        paired = TimingSampler(families,81,True)
        for _ in range(20):
            uniform.pick()
            scene = paired.pick()
            self.assertEqual(uniform.selection["family"],paired.selection["family"])
            paired.observe(scene,"schedule_cut")
        self.assertTrue(all(not window for h in paired.history.values() for window in h.values()))

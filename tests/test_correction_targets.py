from collections import Counter
import unittest

from rl_courses.correction_targets import CorrectionClip, matched_full_pool_weights, sample_control_clips


class ControlClipTest(unittest.TestCase):
    def test_sampling_matches_stratum_counts_without_replacement(self):
        clips = [
            CorrectionClip(seed, str(index), [{}] * length, index < length)
            for seed in (42, 43) for length in (2, 4) for index in range(6)
        ]
        cohort = sample_control_clips(clips, 104733)
        strata = lambda rows: Counter((clip.pilot_seed, len(clip.steps)) for clip in rows)
        self.assertEqual(strata(cohort), strata(clip for clip in clips if clip.selected))
        self.assertEqual(cohort, sample_control_clips(clips, 104733))
        picks = {(clip.pilot_seed, clip.scene_id, len(clip.steps)) for clip in cohort}
        self.assertEqual(len(picks), len(cohort))

    def test_full_pool_keeps_every_row_and_matches_control_stratum_masses(self):
        clips = [
            CorrectionClip(42, "a", [{}] * 2, True),
            CorrectionClip(42, "b", [{}] * 2, False),
            CorrectionClip(43, "c", [{}] * 3, True),
            CorrectionClip(43, "d", [{}] * 3, False),
            CorrectionClip(43, "e", [{}] * 3, True),
        ]
        weights = matched_full_pool_weights(clips)
        self.assertEqual(len(weights), 13)
        self.assertTrue(all(weight > 0 for weight in weights))
        self.assertEqual(len(set(weights[:4])), 1)
        self.assertEqual(len(set(weights[4:])), 1)
        self.assertEqual(sum(weights[:4]) * 3, sum(weights[4:]))

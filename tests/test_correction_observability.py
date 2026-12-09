import unittest

from rl_courses.correction_observability import SEEDS, evaluate


def example():
    rows = []
    for scene in range(25):
        for pilot in SEEDS:
            promote = scene % 2 == 0
            rows.append({
                "scene": f"train-hard-{scene:03d}", "pilot": pilot,
                "observation": [float(promote)] + [0.0] * 10,
                "unchanged": "timeout" if promote else "success",
                "corrected": "success" if promote else "timeout",
            })
    return rows


class CorrectionObservabilityTest(unittest.TestCase):
    def test_observable_action_reversals_pass_grouped_gate(self):
        rows = example()
        result, _ = evaluate(rows)
        assigned = [scene for fold in result["folds"] for scene in fold["scenes"]]
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(set(assigned), {r["scene"] for r in rows})
        self.assertEqual(result["scene_held_out_success"], len(rows))
        self.assertTrue(result["train_distillation"])

    def test_changing_only_test_labels_cannot_change_their_predictions(self):
        rows = example()
        result, original = evaluate(rows)
        held = set(result["folds"][0]["scenes"])
        changed = [
            {**r, "unchanged": r["corrected"], "corrected": r["unchanged"]}
            if r["scene"] in held else r for r in rows
        ]
        _, modified = evaluate(changed)
        for a, b in zip(original, modified, strict=True):
            if a["scene"] in held:
                self.assertEqual(a["choose_teacher"], b["choose_teacher"])
                self.assertEqual(a["fold_control"], b["fold_control"])

    def test_uninformative_constant_outcomes_block_training(self):
        rows = [{**r, "unchanged": "success", "corrected": "success"} for r in example()]
        result, _ = evaluate(rows)
        self.assertEqual(result["oracle_over_best_fixed_pp"], 0)
        self.assertFalse(result["train_distillation"])

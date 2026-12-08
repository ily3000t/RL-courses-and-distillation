from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from rl_courses.catalog import make_catalog
from rl_courses.correction_targets import CorrectionClip
from rl_courses.distillation import train_offline
from rl_courses.paired_curriculum import PairedSampler
from rl_courses.paired_probe import observability, reversal
from rl_courses.paired_targets import control_clips, paired_loss, winner_targets
from rl_courses.records import ROOT, read_json
from rl_courses.scenarios import Scene, ShiftedScene, write_routes
from rl_courses.training import train


def fixture_pair(index=0):
    sides = []
    for i, name in enumerate(("hold", "brake")):
        branch = {a: {"outcome": "missed_merge", "action": v} for a, v in
                  (("hold", 0.), ("brake", -.45), ("teacher", -.6), ("student", .2))}
        branch[name]["outcome"] = "success"
        sides.append({"observation": [float(i)] * 11, "branches": branch})
    return {"parent": str(index), "sides": sides, "reversal": reversal(sides)}


class PairedDecisionsTest(unittest.TestCase):
    def test_only_one_departure_changes(self):
        base = Scene("base", "hard", 44, 2000)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "routes.xml"
            def vehicles(scene):
                write_routes(scene, path, 25, 80)
                return {v.attrib["id"]: dict(v.attrib) for v in ET.parse(path).findall("vehicle")}
            original = vehicles(base)
            for shift in (-1, 1):
                variant = ShiftedScene("side", "hard", 44, 2000, "traffic-10", shift)
                expected = {k: dict(v) for k, v in original.items()}
                target = expected["traffic-10"]
                target["depart"] = f"{float(target['depart']) + shift:.3f}"
                self.assertEqual(vehicles(variant), expected)
                with self.assertRaises(ValueError):
                    vehicles(replace(variant, vehicle_id="missing"))

    def test_reversal_requires_opposite_success_and_preserves_successful_pilot(self):
        rows = [fixture_pair(i) for i in range(3)]
        self.assertTrue(all(r["reversal"] for r in rows))
        self.assertEqual(observability(rows)["leave_one_parent_out_both_correct"], 1)
        rows[0]["sides"][0]["branches"]["student"]["outcome"] = "success"
        _, action, flips = winner_targets(rows)
        np.testing.assert_allclose(action[0], [.2, -.45])
        self.assertTrue(all(flips))
        rows[0]["sides"][1]["branches"]["hold"]["outcome"] = "success"
        self.assertFalse(reversal(rows[0]["sides"]))
        self.assertFalse(reversal([{}, {}]))

    def test_gap_priority_and_truncation(self):
        scenes = [Scene(s, "hard", i, 2000) for i, s in enumerate("abcd")]
        sampler = PairedSampler(scenes, [("a", "b"), ("c", "d")], 42,
                                {"warmup_steps": 0, "exploration": .2, "window_episodes": 4}, True)
        for s, outcome in zip(scenes, ("success", "timeout", "success", "success")):
            sampler.observe(s, {"outcome": outcome})
        before = sampler.score(scenes[0])
        sampler.observe(scenes[0], {"outcome": "schedule_cut"})
        self.assertGreater(before, sampler.score(scenes[2]))
        self.assertEqual(sampler.score(scenes[1]), before)

    def test_clip_controls_and_centered_errors(self):
        clips = [CorrectionClip(42, str(i), [{"teacher_action": [i / 4, 0], "student_action": [0, 0]}], True)
                 for i in range(3)]
        shuffled = control_clips(clips, "shuffle", 123)
        values = lambda group: [c.steps[0]["teacher_action"][0] for c in group]
        self.assertCountEqual(values(clips), values(shuffled))
        self.assertTrue(all(a != b for a, b in zip(values(clips), values(shuffled))))
        self.assertEqual(values(control_clips(clips, "offset", 123)), [.25] * 3)
        out = torch.tensor([[.2, .2], [.4, -.4]], requires_grad=True)
        target = torch.zeros_like(out)
        flips = torch.tensor([False, False])
        self.assertEqual(paired_loss(out, target, flips, True), paired_loss(out, target, flips, False))
        loss = paired_loss(out, target, ~flips, True)
        loss.backward()
        self.assertGreater(out.grad[1, 0], out.grad[0, 0])

    def test_positive_fixture_reaches_real_sac_and_offline_optimizers(self):
        # Synthetic reversal labels exercise paths even when the real train probe finds none.
        config = read_json(ROOT / "configs/smoke.json")
        catalog = make_catalog(**config["scenarios"])
        pair = catalog["train"][-2:]
        pairs = [[s.scene_id for s in pair]]
        config["merge_curriculum"]["warmup_steps"] = 0
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in ("pair-adaptive", "pair-static"):
                folder = root / method
                folder.mkdir()
                config["method"] = method
                train(config, catalog, 42, folder, decision_pairs=pairs)
                self.assertTrue((folder / "best.zip").exists())
            n = len(catalog["train"])
            path = root / "base.npz"
            obs = np.zeros((n, 11), dtype=np.float32)
            acts = np.zeros((n, 2), dtype=np.float32)
            np.savez(path, observations=obs, actions=acts, means=acts, log_stds=acts, scene_indices=np.arange(n))
            config["distillation"] = read_json(ROOT / "configs/distillation-smoke.json")
            config["correction"] = {"batch_size": 2}
            for method in ("winner-bc", "pair-contrast"):
                config["method"] = method
                folder = root / method
                folder.mkdir()
                train_offline(config, catalog, 42, folder, path, 1, validate=False,
                              pair_targets=winner_targets([fixture_pair()]))
                self.assertEqual(read_json(folder / "training_summary.json")["reversal_pairs"], 1)

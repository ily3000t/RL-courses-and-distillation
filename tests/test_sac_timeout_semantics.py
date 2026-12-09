"""Verify the value-target convention used by the archived small SAC training."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_courses.environment import MergeEnv
from rl_courses.scenarios import Scene
from rl_courses.training import TrainingEnv


class DeadlineSemanticsTest(unittest.TestCase):
    def test_deadline_penalty_and_schedule_cut_bootstrap_under_archived_settings(self):
        scene = Scene("deadline", "hard", 71, 2000)
        action = np.array([[-1.0, -1.0]], dtype=np.float32)
        for block, expected in ((10000, "timeout"), (10, "schedule_cut")):
            with self.subTest(outcome=expected), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                env = DummyVecEnv([lambda: TrainingEnv(MergeEnv(path), lambda _: scene, block, path)])
                try:
                    obs = env.reset()
                    for _ in range(160):
                        nxt, reward, done, infos = env.step(action)
                        if done[0]:
                            break
                        obs = nxt
                    self.assertTrue(done[0])
                    self.assertEqual(infos[0]["outcome"], expected)
                    self.assertTrue(infos[0]["TimeLimit.truncated"])
                    if expected == "timeout":
                        self.assertLess(reward[0], -10)
                    buf = ReplayBuffer(2, env.observation_space, env.action_space, device="cpu")
                    buf.add(obs, infos[0]["terminal_observation"][None], action, reward, done, infos)
                    self.assertEqual(buf.sample(1).dones.item(), 0)
                finally:
                    env.close()

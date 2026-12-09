from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from rl_courses.fork_snapshot import compare_archives, load_parent, save_parent
from rl_courses.handoff_fork import STAY, SWITCH, schedule
from rl_courses.handoff_fork_report import paired


class ForkTest(unittest.TestCase):
    def test_both_continuations_use_all_common_block_tickets(self):
        common = schedule()
        a, b = schedule(STAY), schedule(SWITCH)
        self.assertEqual(a[:len(common)],common)
        self.assertEqual(b[:len(common)],common)
        self.assertEqual([i for _,i in a[len(common):]], [i for _,i in b[len(common):]])
        self.assertTrue(all(level==STAY for level,_ in a[len(common):]))
        self.assertTrue(all(level==SWITCH for level,_ in b[len(common):]))

    def test_restored_optimizer_buffer_and_random_streams(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with gym.make("Pendulum-v1") as env:
                model=SAC("MlpPolicy",env,seed=913,device="cpu",learning_starts=5,batch_size=8,
                          buffer_size=80,policy_kwargs={"net_arch":[8,8]})
                model.learn(25)
                save_parent(model,folder)
                expected_entropy=model.log_ent_coef.detach().clone()
                def draws(action_space):
                    return random.random(),np.random.random(),torch.rand(3),action_space.sample()
                expected=draws(model.action_space)
                with gym.make("Pendulum-v1") as target:
                    child=load_parent(folder,target)
                    got=draws(child.action_space)
                    self.assertEqual(expected[:2],got[:2])
                    self.assertTrue(torch.equal(expected[2],got[2]))
                    np.testing.assert_array_equal(expected[3],got[3])
                    self.assertTrue(torch.equal(child.log_ent_coef.detach(),expected_entropy))
                    for name in ("observations","next_observations","actions","rewards","dones","timeouts"):
                        np.testing.assert_array_equal(getattr(model.replay_buffer,name),getattr(child.replay_buffer,name))
                    child.save(folder/"initial.zip")
                    self.assertTrue(all(compare_archives(folder/"model.zip",folder/"initial.zip").values()))
                    child.learn(8,reset_num_timesteps=False)
                    self.assertEqual(child._n_updates,model._n_updates+8)
                    self.assertFalse(torch.equal(child.log_ent_coef.detach(),expected_entropy))
            with (folder/"rng.json").open("a",encoding="utf-8") as out:
                out.write(" ")
            with gym.make("Pendulum-v1") as target, self.assertRaisesRegex(ValueError,"changed"):
                load_parent(folder,target)

    def test_paired_effect_sign_rescues_and_losses(self):
        left=np.array([["success","timeout","success"],["success","success","missed_merge"]])
        right=np.array([["timeout","success","success"],["missed_merge","timeout","missed_merge"]])
        rng=np.random.default_rng(1)
        result=paired(left,right,rng.integers(2,size=(10,2,1)),rng.integers(3,size=(10,1,3)))
        self.assertEqual(result["per_seed_net"],[0,2])
        self.assertEqual((result["rescues"],result["losses"]),(3,1))
        self.assertAlmostEqual(result["difference_pp"],100/3)

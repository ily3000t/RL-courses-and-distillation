"""Reconstruct natural training starts and assign matched blocks to two curricula."""
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np

from .early_handoff import early_anchors
from .environment import EnvConfig, MergeEnv
from .handoff_probe import load_policy
from .merge_curriculum import MergeCurriculumSampler
from .records import append_json

BLOCK = 500
PER_STAGE = 5000
BUDGET = 3 * PER_STAGE
ARMS = ("failure", "mixed", "reverse")
LEVELS = ("merge_lane", "upstream_50m", "normal")


def build_bank(folder, cfg, scenes, teacher):
    policy = load_policy(teacher)
    bank, cost = {}, Counter()
    with MergeEnv(folder, EnvConfig(**cfg)) as env:
        for scene in scenes:
            obs, _ = env.reset(seed=scene.seed, options={"scene":scene})
            initial = env.replay_state()["time_s"]
            cost.update(resets=1, warmup_seconds=initial)
            points, actions = {}, []
            while True:
                for anchor in early_anchors(env,obs):
                    if anchor not in points:
                        points[anchor] = dict(observation=obs.tolist(),state=env.replay_state())
                if "merge_lane" in points or obs[4]:
                    break
                a = policy(obs)
                actions.append(a.tolist())
                obs, _, end, timeout, _ = env.step(a)
                if end or timeout:
                    break
            cost.update(decisions=len(actions))
            if all(level in points for level in LEVELS[:2]):
                bank[scene.scene_id] = dict(actions=actions, points=points)
    if not bank:
        raise ValueError("Training bank contains no paired start positions.")
    return bank, dict(cost)


def block_schedule(arm, seed):
    if arm == "failure":
        return [("normal",i) for i in range(BUDGET//BLOCK)]
    blocks = [(level,i) for level in LEVELS[:2] for i in range(PER_STAGE//BLOCK)]
    if arm == "mixed":
        np.random.default_rng(np.random.SeedSequence([seed, 921])).shuffle(blocks)
    elif arm != "reverse":
        raise ValueError("Unknown curriculum.")
    return blocks + [("normal",i) for i in range(PER_STAGE//BLOCK)]


class CurriculumEnv(gym.Wrapper):
    def __init__(self, env, scenes, bank, arm, seed, merge_config, output, *,
                 schedule=None, draw_level=None):
        super().__init__(env)
        self.seed_id, self.arm, self.output = seed, arm, output
        self.scenes = {s.scene_id:s for s in scenes}
        self.bank = bank
        self.sampler = MergeCurriculumSampler(scenes,seed,**merge_config) if arm == "failure" else None
        self.schedule = block_schedule(arm,seed) if schedule is None else schedule
        self.draw_level = draw_level
        self.choices = {}
        for level in LEVELS:
            names = self.scenes if level == "normal" else bank
            self.choices[level] = [[s.scene_id for s in scenes if s.scene_id in names and s.difficulty == difficulty]
                                   for difficulty in sorted({self.scenes[n].difficulty for n in names})]
        self.decisions = 0
        self.prefix = 0
        self.resets = 0
        self.warmup_seconds = 0
        self.exposures = Counter()
        self.block_id = -1

    def reset(self, *, seed=None, options=None):
        if self.decisions >= len(self.schedule) * BLOCK:
            return np.zeros(self.observation_space.shape, dtype=np.float32), {}
        idx = self.decisions // BLOCK
        self.level, ticket = self.schedule[idx]
        if idx != self.block_id:
            self.block_id = idx
            self.rng = np.random.default_rng(np.random.SeedSequence([self.seed_id, LEVELS.index(self.draw_level or self.level), ticket, 1729]))
        if self.sampler is not None:
            self.scene = self.sampler.pick(self.decisions)
        else:
            choices = self.choices[self.level]
            group = choices[self.rng.integers(len(choices))]
            self.scene = self.scenes[group[self.rng.integers(len(group))]]
        obs, info = self.env.reset(seed=self.scene.seed, options={"scene":self.scene})
        self.resets += 1
        self.warmup_seconds += self.env.replay_state()["time_s"]
        if self.level != "normal":
            source = self.bank[self.scene.scene_id]
            point = source["points"][self.level]
            length = point["state"]["decision"]
            for a in source["actions"][:length]:
                obs, _, end, timeout, info = self.env.step(np.asarray(a,dtype=np.float32))
                if end or timeout:
                    raise ValueError("Terminal transition while restoring the training prefix.")
            if self.env.replay_state() != point["state"] or not np.array_equal(obs,point["observation"]):
                raise ValueError("Training prefix diverged.")
            self.prefix += length
        self.episode_start = self.decisions
        return obs, info

    def step(self, action):
        self.previous_work = self.decisions + self.prefix
        obs, reward, end, timeout, info = self.env.step(action)
        self.decisions += 1
        self.exposures[self.level] += 1
        if self.decisions % BLOCK == 0 and not (end or timeout):
            timeout = True
            info = {**info,"outcome":"schedule_cut"}
        if end or timeout:
            if self.sampler is not None:
                self.sampler.observe(self.scene, info)
            append_json(self.output/"episodes.jsonl",dict(level=self.level,scene=self.scene.scene_id,
                        block=self.block_id,student_steps=self.decisions-self.episode_start,outcome=info["outcome"]))
        return obs,reward,end,timeout,info

"""Prioritize verified arrival pairs where the current policy masters only one side."""
from collections import deque

import numpy as np

from .catalog import group_by_difficulty


class PairedSampler:
    block_order = None

    def __init__(self, scenes, pairs, seed, settings, adaptive):
        self.groups = group_by_difficulty(scenes)
        self.densities = sorted(self.groups)
        self.rng = np.random.default_rng(seed)
        self.settings = settings
        self.adaptive = adaptive
        self.partner = {}
        self.history = {}
        for left, right in pairs:
            for side, other in ((left, right), (right, left)):
                if side in self.partner:
                    raise ValueError("A variant cannot belong to two pairs.")
                self.partner[side] = other
                self.history[side] = deque(maxlen=settings["window_episodes"])

    def score(self, scene):
        key = scene.scene_id
        if key not in self.partner:
            return 0.0
        if not self.adaptive:
            return 1.0
        sides = [self.history[key], self.history[self.partner[key]]]
        # Unobserved sides are explored; paired observations then replace the initial priority.
        if not all(sides):
            return 1.0
        left, right = [(1 + sum(values)) / (2 + len(values)) for values in sides]
        return abs(left - right)

    def pick(self, step):
        density = self.rng.choice(self.densities)
        group = self.groups[density]
        priority = np.array([self.score(s) for s in group])
        uniform = np.full(len(group), 1 / len(group))
        probability = uniform
        if step >= self.settings["warmup_steps"] and priority.sum() > 0:
            explore = self.settings["exploration"]
            probability = explore * uniform + (1 - explore) * priority / priority.sum()
        index = self.rng.choice(len(group), p=probability)
        self.selection = {"priority": float(priority[index]), "probability_given_density": float(probability[index])}
        return group[index]

    def observe(self, scene, episode):
        if scene.scene_id in self.history and episode["outcome"] != "schedule_cut":
            self.history[scene.scene_id].append(episode["outcome"] == "success")

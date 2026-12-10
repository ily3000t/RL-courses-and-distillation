"""Pick the weaker attainable side of a verified adjacent timing contrast."""
from collections import defaultdict, deque

import numpy as np

from .timing_family import TIMINGS, variants

LEVELS = tuple(TIMINGS)
CONTRAST = {"window_episodes":8,"minimum_observed":1,"minimum_difference":0.15,
            "minimum_stronger_success":0.60,"exploration":0.30}


def probabilities(history):
    counts = np.array([len(history[level]) for level in LEVELS])
    scores = (np.array([sum(history[level]) for level in LEVELS])+1)/(counts+2)
    interest = np.zeros(len(LEVELS))
    for a,b in zip(range(len(LEVELS)-1),range(1,len(LEVELS))):
        weaker,stronger = (a,b) if scores[a]<scores[b] else (b,a)
        difference = scores[stronger]-scores[weaker]
        if (min(counts[a],counts[b])>=CONTRAST["minimum_observed"]
                and scores[stronger]>=CONTRAST["minimum_stronger_success"]
                and difference>=CONTRAST["minimum_difference"]):
            interest[weaker] += difference
    weights = np.full(len(LEVELS), 1/len(LEVELS))
    if interest.sum()>0:
        exploration = CONTRAST["exploration"]
        weights = exploration*weights+(1-exploration)*interest/interest.sum()
    return weights,scores,bool(interest.sum()>0)


class TimingSampler:
    def __init__(self,families,seed,adaptive):
        self.by_density = defaultdict(list)
        self.by_scene = {}
        self.by_family = {}
        self.history = {}
        self.adaptive = adaptive
        streams = np.random.SeedSequence([seed, 8213]).spawn(2)
        self.family_rng,self.level_rng = [np.random.default_rng(s) for s in streams]
        for family in families:
            parent = family["parent"]
            name = parent["scene_id"]
            self.by_density[parent["difficulty"]].append(name)
            choices = variants(family)
            self.by_family[name] = choices
            self.history[name] = {level:deque(maxlen=CONTRAST["window_episodes"]) for level in LEVELS}
            self.by_scene.update({scene.scene_id:(name,level) for level,scene in choices.items()})
        if not self.by_family:
            raise ValueError("Need physically calibrated scenario families.")
        self.densities = sorted(self.by_density)

    def pick(self):
        density = self.family_rng.choice(self.densities)
        name = self.family_rng.choice(self.by_density[density])
        weights,values,eligible = probabilities(self.history[name])
        if not self.adaptive:
            weights = np.full(len(LEVELS),1/len(LEVELS))
        level = self.level_rng.choice(LEVELS,p=weights)
        self.selection = {"family":str(name),"level":str(level),"probabilities":weights.tolist(),
                          "estimated_success":values.tolist(),"adjacent_contrast":eligible,
                          "adaptive_choice":eligible and self.adaptive}
        return self.by_family[name][level]

    def observe(self,scene,outcome):
        if outcome != "schedule_cut":
            name,level = self.by_scene[scene.scene_id]
            self.history[name][level].append(outcome=="success")

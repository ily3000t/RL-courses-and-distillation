"""Paired full-drive outcomes for a controlled change of handoff position."""
from collections import Counter

import numpy as np

from .evaluation import OUTCOMES, summarize
from .records import read_json
from .warm_start import file_hash

FULL = ("parent", "stay", "switch", "normal_failure")
LABELS = (*FULL, "stay_cost", "switch_cost")
CONTRASTS = (("switch","stay"), ("stay","parent"), ("switch","parent"),
             ("stay","normal_failure"), ("switch","normal_failure"), ("switch_cost","stay_cost"))


def paired(left, right, seed_draw, scene_draw):
    delta = (left=="success").astype(int) - (right=="success").astype(int)
    draws = delta[seed_draw,scene_draw].mean(axis=(1,2))
    return {"difference_pp":100*float(delta.mean()), "per_seed_net":delta.sum(axis=1).tolist(),
            "paired_95_pp":(100*np.quantile(draws,[.025,.975])).tolist(),
            "rescues":int((delta>0).sum()), "losses":int((delta<0).sum()),
            "transitions":dict(Counter(f"{b}->{a}" for a,b in zip(left.ravel(),right.ravel())))}


def aggregate(root,cfg):
    seeds = cfg["seeds"]
    data = {s:read_json(root/f"seed-{s}"/"evaluation.json") for s in seeds}
    result = {}
    for name,scenes in cfg["panels"].items():
        expected = [(s["scene_id"],s["seed"]) for s in scenes]
        groups, matrices = {}, {}
        for label in LABELS:
            batches = [data[s][label][name] for s in seeds]
            for rows in batches:
                if [(r["scene_id"],r["scene_seed"]) for r in rows] != expected or any(
                        r["outcome"] not in OUTCOMES for r in rows):
                    raise ValueError("Evaluation differs from frozen physical scenes or outcomes.")
            episodes = [r for rows in batches for r in rows]
            groups[label] = {**summarize(episodes), "outcomes":dict(Counter(r["outcome"] for r in episodes))}
            matrices[label] = np.array([[r["outcome"] for r in rows] for rows in batches])
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        i = rng.integers(len(seeds),size=(10000,len(seeds),1))
        j = rng.integers(len(scenes),size=(10000,1,len(scenes)))
        result[name] = {"groups":groups, "comparisons":{f"{a}_minus_{b}":paired(matrices[a],matrices[b],i,j)
                                                         for a,b in CONTRASTS}}
    primary = result["stress"]["comparisons"]["switch_minus_stay"]
    def supported(direction):
        lo,hi = primary["paired_95_pp"]
        return (direction*primary["difference_pp"] >= cfg["minimum_effect_pp"]
                and sum(direction*v>0 for v in primary["per_seed_net"])>=3
                and (lo>0 if direction==1 else hi<0))
    safety = result["stress"]["groups"]
    return {"panels":result, "switch_harms_success":supported(-1), "switch_helps_success":supported(1),
            "switch_minus_stay_collision_count":safety["switch"]["outcomes"].get("collision",0)-safety["stay"]["outcomes"].get("collision",0),
            "costs_and_integrity":{s:read_json(root/f"seed-{s}"/"training.json") for s in seeds},
            "evaluation_sha256":{s:file_hash(root/f"seed-{s}"/"evaluation.json") for s in seeds},
            "protocol_sha256":file_hash(root/"protocol.json")}

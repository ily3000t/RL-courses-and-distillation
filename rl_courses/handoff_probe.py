"""Evaluate frozen small SAC policies after exact replay of natural SUMO prefixes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from .environment import EnvConfig, MergeEnv
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash

SEEDS = tuple(range(42, 47))
DISTANCES = (150, 50)
SOURCES = ("self", "peer", "teacher")
GATE = {"minimum_net_pp": 3, "minimum_positive_seeds": 3, "minimum_rescued_scenes": 3,
        "net_outside_best_scene": "positive", "new_collisions": "no net increase",
        "scope": "natural training scenes; any prespecified cross-source and distance; exploratory"}


def describe(folder, seed, method, catalog):
    meta = read_json(folder / "manifest.json")
    if (meta["seed"] != seed or meta["config"]["method"] != method or read_json(folder/"scenes.json") != catalog
            or read_json(folder/"status.json")["state"] != "completed"
            or read_json(folder/"training_summary.json")["steps"] != 120000):
        raise ValueError(f"Unexpected training checkpoint: {folder}")
    ck = folder/"final.zip"
    return {"checkpoint": str(ck.resolve()), "sha256": file_hash(ck), "seed": seed,
            "training_sha": meta["git_sha"], "environment": meta["config"]["environment"],
            "net_arch": meta["config"]["sac"]["policy_kwargs"]["net_arch"]}


def freeze(archive):
    small = archive/"stage1-small-sac-curriculum-v1"/"merge-failure"
    large = archive/"stage1-merge-weighting-replication-v1"/"merge-reference-weighted"
    catalog = read_json(small/"seed-42"/"train-001"/"scenes.json")
    pupils = [describe(small/f"seed-{s}"/"train-001",s,"merge-failure",catalog) for s in SEEDS]
    teachers = [describe(large/f"seed-{s+5}"/"train",s+5,"merge-reference-weighted",catalog) for s in SEEDS]
    if any(p["net_arch"] != [64,64] for p in pupils) or any(
            p["environment"]!=pupils[0]["environment"] for p in pupils+teachers):
        raise ValueError("Pilot architecture or safety environment mismatch.")
    return {"students": pupils, "teachers": teachers, "peer_rule": "next student seed, cyclic",
            "scenes": [r for r in catalog["train"] if r["difficulty"]=="hard"],
            "environment": pupils[0]["environment"], "distances_m": DISTANCES, "sources": SOURCES,
            "gate": GATE, "open_proxy": "speed >=8 m/s; projected front and rear clearance at 1s >=12 m",
            "seed": list(SEEDS), "source_selection":"all final 120000-step checkpoints, no outcome filtering"}


@dataclass
class Point:
    observation: np.ndarray
    state: dict


def distance_anchors(env, observation):
    return [d for d in DISTANCES if not observation[4] and 0 <= observation[2] * 300 <= d]


def trace(env, scene, policy, find_anchors=distance_anchors):
    observation, _ = env.reset(seed=scene.seed,options={"scene":scene})
    points, actions = {}, []
    while True:
        for distance in find_anchors(env, observation):
            if distance not in points:
                points[distance] = Point(observation.copy(),env.replay_state())
        action = policy(observation)
        actions.append(action.copy())
        observation, _, end, timeout, info = env.step(action)
        if end or timeout:
            return points, actions, info


def open_proxy(obs):
    speed = 31*obs[0]
    front = not obs[7] or 150*obs[5]+31*obs[6]>=12
    rear = not obs[10] or 150*obs[8]-31*obs[9]>=12
    return bool(speed>=8 and front and rear)


def handoff(env, scene, point, actions, receiver, own):
    observation,_ = env.reset(seed=scene.seed,options={"scene":scene})
    length = point.state["decision"]
    for action in actions[:length]:
        observation,_,end,timeout,_ = env.step(action)
        if end or timeout:
            raise ValueError("Prefix ended before the handoff.")
    if env.replay_state()!=point.state or not np.array_equal(observation,point.observation):
        raise ValueError("SUMO state, clock or observation diverged at handoff.")
    step = length
    while True:
        action = receiver(observation)
        if own and (step>=len(actions) or not np.array_equal(action,actions[step])):
            raise ValueError("Self replay produced a different suffix action.")
        observation,_,end,timeout,info = env.step(action)
        step += 1
        if end or timeout:
            return info, step


def load_policy(spec):
    path = Path(spec["checkpoint"])
    if file_hash(path)!=spec["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    model = SAC.load(path,device="cpu")
    return lambda obs: model.predict(obs,deterministic=True)[0]


def evaluate_seed(args):
    root,index = args
    cfg = read_json(root/"protocol.json")["config"]
    seed = SEEDS[index]
    folder = new_output(root/f"seed-{seed}")
    torch.set_num_threads(1)
    receiver = load_policy(cfg["students"][index])
    donors = (receiver,load_policy(cfg["students"][(index+1)%len(SEEDS)]),load_policy(cfg["teachers"][index]))
    rows, pool, cost = [], [], Counter()
    with MergeEnv(folder,EnvConfig(**cfg["environment"])) as env:
        for scene in map(lambda s:Scene(**s),cfg["scenes"]):
            for source,donor in zip(SOURCES,donors,strict=True):
                points, actions, donor_info = trace(env,scene,donor)
                cost.update(source_decisions=len(actions), source_resets=1)
                if source=="self":
                    ordinary = donor_info["outcome"]
                pool.append({"seed":seed,"source":source,"scene":scene.scene_id,"scene_seed":scene.seed,
                             "donor_outcome":donor_info["outcome"],"prefix_actions":[a.tolist() for a in actions[:max(
                                 (p.state["decision"] for p in points.values()), default=0)]],
                             "points":{d:{"decision":p.state["decision"],"state":p.state,
                                           "observation":p.observation.tolist()} for d,p in points.items()}})
                for distance in DISTANCES:
                    row={"seed":seed,"scene":scene.scene_id,"scene_seed":scene.seed,"source":source,
                         "distance":distance,"normal":ordinary,"donor":donor_info["outcome"],"reached":distance in points}
                    if distance in points:
                        point = points[distance]
                        info,steps = handoff(env,scene,point,actions,receiver,source=="self")
                        prefix = point.state["decision"]
                        if source=="self" and (info!=donor_info or steps!=len(actions)):
                            raise ValueError("Self handoff changed its episode or deadline.")
                        row.update(outcome=info["outcome"],open_proxy=open_proxy(point.observation),
                                   remaining=env.config.max_decisions-prefix,decision=prefix)
                        cost.update(prefix_decisions=prefix, suffix_decisions=steps-prefix, branch_resets=1)
                    rows.append(row)
    write_json(folder/"pool.json",pool)
    write_json(folder/"episodes.json",rows)
    write_json(folder/"cost.json",dict(cost))
    print(f"Completed receiver seed {seed}",flush=True)
    return rows, cost


def run(args):
    cfg=freeze(args.archive.resolve())
    root=new_output(args.output)
    write_json(root/"protocol.json",manifest(cfg,list(SEEDS),"cpu",False))
    def execute():
        from .handoff_report import summarize
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            batches=list(executor.map(evaluate_seed,[(root,i) for i in range(len(SEEDS))]))
        rows=[r for batch,_ in batches for r in batch]
        cost=sum((c for _,c in batches),Counter())
        stats=summarize(rows,cfg["scenes"])
        stats.update(cost=dict(cost),protocol_sha256=file_hash(root/"protocol.json"),
                     pool_sha256={s:file_hash(root/f"seed-{s}"/"pool.json") for s in SEEDS},
                     episodes_sha256={s:file_hash(root/f"seed-{s}"/"episodes.json") for s in SEEDS})
        write_json(root/"report.json",stats)
    run_with_status(root,execute)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    run(parser.parse_args())

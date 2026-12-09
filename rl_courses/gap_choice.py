"""Replay two identity-tracked gap choices from their first divergent control state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from .environment import EGO, MERGE_START_X, EnvConfig, MergeEnv
from .paired_study import checked_file
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash


OPTIONS = ("pilot","current","next")
HORIZON = 16
GATE = {"minimum_oracle_pp":5, "minimum_oof_over_both_pp":2,
        "minimum_exclusive_scenes_per_gap":3, "minimum_net_positive_pilots":3,
        "minimum_intended_gap_fraction":0.5}
SEEDS = tuple(range(42,47))


def neighbors(state):
    traffic=state["vehicles"]
    x=traffic[EGO]["position"][0]
    ordered=sorted((v["position"][0]-x,name) for name,v in traffic.items() if name!=EGO)
    ahead=[name for dx,name in ordered if dx>=0]
    behind=[name for dx,name in reversed(ordered) if dx<0]
    if not behind or traffic[behind[0]]["position"][0]<x-150:
        return None
    return (ahead[0] if ahead else None, behind[0], behind[1] if len(behind)>1 else None)


def controls(env, ids, base):
    veh=env._connection.vehicle
    active=set(veh.getIDList())
    x=veh.getPosition(EGO)[0]
    speed=veh.getSpeed(EGO)
    def projected(name):
        if name not in active:
            return None
        return veh.getPosition(name)[0]+2.5*veh.getSpeed(name)
    front,rear,tail=map(projected,ids)
    if rear is None:
        return (base,base)
    def track(goal):
        accel=(goal-x-2.5*speed)*2/(2.5**2)
        return np.array([np.clip(accel/(3 if accel>=0 else 5),-1,1),base[1]],dtype=np.float32)
    # Aim between the same two vehicle identities through the whole intervention.
    current=rear+16 if front is None else (front+rear)/2
    following=rear-16 if tail is None else (rear+tail)/2
    return track(current),track(following)


def identity_at_merge(env,ids):
    veh=env._connection.vehicle
    live=set(veh.getIDList())
    if EGO not in live or ids[1] not in live:
        return "unknown"
    x=veh.getPosition(EGO)[0]
    front,rear,tail=ids
    if x>=veh.getPosition(rear)[0] and (front is None or front in live and x<=veh.getPosition(front)[0]):
        return "current"
    if x<veh.getPosition(rear)[0] and (tail is None or tail in live and x>=veh.getPosition(tail)[0]):
        return "next"
    return "other"


def replay(env,scene,policy):
    reset=lambda: env.reset(seed=scene.seed,options={"scene":scene})[0]
    obs=reset()
    prefix=[]
    ids=None
    active=False
    elapsed=0
    while True:
        base=policy(obs)
        if not active and obs[2]*300<=150:
            ids=neighbors(env.replay_state())
            active=True
        if ids and elapsed<HORIZON and not obs[4]:
            current,following=controls(env,ids,base)
            if abs(float(current[0]-following[0]))>0.05:
                break
            action=base
            elapsed+=1
        else:
            action=base
        prefix.append(action.tolist())
        obs,_,end,timeout,info=env.step(action)
        if end or timeout:
            return {"eligible":False,"outcomes":[info["outcome"]]*3,"decisions":len(prefix),
                    "unchanged_prefix":len(prefix),"gap_ids":ids}
    fork=env.replay_state()
    stored=obs.copy()
    outcomes,first,actual,decisions=[],[],[],len(prefix)
    for option in range(3):
        obs=reset()
        for action in prefix:
            obs,_,end,timeout,_=env.step(action)
            if end or timeout:
                raise ValueError("Replay ended before the fork.")
        if not np.array_equal(obs,stored) or env.replay_state()!=fork:
            raise ValueError("Fork traffic differs.")
        step=0
        merged_as=None
        while True:
            base=policy(obs)
            action=base
            if option and step+elapsed<HORIZON and not obs[4]:
                action=controls(env,ids,base)[option-1]
            if step==0:
                first.append(action.tolist())
            obs,_,end,timeout,info=env.step(action)
            if info["merged"] and merged_as is None:
                merged_as=identity_at_merge(env,ids)
            step+=1
            if end or timeout:
                break
        outcomes.append(info["outcome"])
        actual.append(merged_as)
        decisions+=len(prefix)+step
    if abs(first[1][0]-first[2][0])<=.05:
        raise ValueError("Candidates did not diverge at the recorded observation.")
    return {"eligible":True,"outcomes":outcomes,"observation":stored.tolist(),"actions":first,"gap_ids":ids,
            "actual_gap":actual,"decisions":decisions,"unchanged_prefix":len(prefix),
            "common_control_steps":elapsed,"fork_decision":fork["decision"]}


def pilot_job(args):
    root,seed=args
    protocol=read_json(root/"protocol.json")["config"]
    folder=root/f"pilot-{seed}"
    folder.mkdir(exist_ok=True)
    cfg=protocol["pilots"][str(seed)]
    actor=SAC.load(checked_file(Path(cfg["checkpoint"]),cfg["checkpoint_sha256"]),device="cpu")
    torch.set_num_threads(1)
    rows=[]
    with MergeEnv(folder,EnvConfig(**protocol["environment"])) as env:
        for s in protocol["scenes"]:
            row=replay(env,Scene(**s),lambda o:actor.predict(o,deterministic=True)[0])
            rows.append({**row,"pilot":seed,"scene":s["scene_id"],"seed":s["seed"]})
    write_json(folder/"episodes.json",rows)
    print(f"Completed gap branches for pilot {seed}",flush=True)
    return rows


def run(args):
    root=new_output(args.output)
    dose=read_json(args.dose/"protocol.json")["config"]
    pilots={}
    for source in dose["replays"]:
        m=read_json(checked_file(Path(source["directory"])/"manifest.json",source["manifest_sha256"]))["config"]
        pilots[m["student"]["seed"]]=m["student"]
    if set(pilots)!=set(SEEDS):
        raise ValueError("Expected five archived BC pilots.")
    cfg={"pilots":pilots,"environment":dose["training"]["environment"],
         "scenes":[s for s in dose["catalog"]["train"] if s["difficulty"]=="hard"],"choices":OPTIONS,
         "gate":GATE,"decision_window_m":150,"horizon":HORIZON,"divergence":0.05,
         "observability":"5 scene-disjoint folds, depth-2 decision trees per option; fixed and gap rule comparators",
         "fold_seed":104753,"source_protocol_sha256":file_hash(args.dose/"protocol.json")}
    write_json(root/"protocol.json",manifest(cfg,list(SEEDS),"cpu",False))
    def execute():
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows=[r for batch in pool.map(pilot_job,[(root,s) for s in SEEDS]) for r in batch]
        from .gap_choice_report import report
        write_json(root/"report.json",report(rows))
    run_with_status(root,execute)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dose",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    run(p.parse_args())

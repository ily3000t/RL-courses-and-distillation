"""Re-evaluate the paired policy snapshots with SUMO traffic instrumentation."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from stable_baselines3 import SAC

from .environment import EnvConfig, MergeEnv
from .evaluation import evaluate
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .waiting_diagnostics import WAIT_SPEED_MPS, _trace_summary
from .warm_start import file_hash

ARMS = ("stay","switch")


def trace(source, output, seed, cfg, ledger, archived):
    scenes = [Scene(**r) for r in cfg["panels"]["stress"]]
    common = {}
    torch.set_num_threads(1)
    with MergeEnv(output,EnvConfig(**cfg["online"]["environment"])) as env:
        for arm in ARMS:
            model = SAC.load(source/f"seed-{seed}"/arm/"final.zip",device="cpu")
            cases=[]
            for scene,expected in zip(scenes,archived[arm]["stress"],strict=True):
                ticks=[]
                env.trace_tick=ticks.append
                _,rows=evaluate(model,env,[scene])
                if rows!=[expected]:
                    raise ValueError("Traced policy diverged from its archived evaluation.")
                cases.append({**expected,**_trace_summary(ticks,env.config.sim_step),
                              "last_lane":ticks[-1]["lane"],"last_speed_mps":ticks[-1]["speed_mps"]})
            common[arm]=cases
    result={}
    for arm,cases in common.items():
        groups={}
        for label in ("success","missed_merge","timeout"):
            filtered=[r for r in cases if r["outcome"]==label]
            if not filtered:
                continue
            entry=[r["speed_at_merge_lane_entry_mps"] for r in filtered if r["speed_at_merge_lane_entry_mps"] is not None]
            groups[label]={"n":len(filtered),"lane_at_end":dict(Counter(r["last_lane"] for r in filtered)),
                           "entered_merge_lane":len(entry),
                           "median_merge_entry_speed_mps":median(entry) if entry else None,
                           "median_longest_low_speed_s":median(r["longest_low_speed_seconds_near_merge"] for r in filtered),
                           "median_low_speed_in_merge_lane_s":median(r["low_speed_seconds_in_merge_lane"] for r in filtered),
                           "requested":sum(r["requests"]>0 for r in filtered),
                           "blocked":sum(r["blocked_requests"]>0 for r in filtered),
                           "ever_open_gap_proxy":sum(r["gap_seconds"]>0 for r in filtered),
                           "ever_open_without_request":sum(r["open_gap_seconds_without_request"]>0 for r in filtered)}
        result[arm]=groups
    write_json(output/"episodes.json",common)
    write_json(output/"report.json",{"groups":result,"replay_decisions":sum(r["decisions"] for rows in common.values() for r in rows),
                                    "training_costs":{a:ledger[a]["combined"] for a in ARMS},
                                    "episode_sha256":file_hash(output/"episodes.json")})


def run(args):
    source=args.source.resolve()
    proto=source/"protocol.json"
    report=read_json(source/"report.json")
    if report["protocol_sha256"]!=file_hash(proto) or read_json(source/"status.json")["state"]!="completed":
        raise ValueError("Fork report or protocol changed.")
    folder=source/f"seed-{args.seed}"
    episode_path=folder/"evaluation.json"
    if report["evaluation_sha256"][str(args.seed)]!=file_hash(episode_path):
        raise ValueError("Archived paired rollout changed.")
    cfg=read_json(proto)["config"]
    costs=report["costs_and_integrity"][str(args.seed)]
    checkpoints={a:file_hash(folder/a/"final.zip") for a in ARMS}
    if any(checkpoints[a]!=costs[a]["final_sha256"] for a in ARMS):
        raise ValueError("Archived model changed.")
    out=new_output(args.output)
    meta={"source":str(source),"source_report_sha256":file_hash(source/"report.json"),"checkpoints":checkpoints,
          "scope":"post-hoc trace on one selected seed; no training or counterfactual intervention",
          "low_speed_threshold_mps":WAIT_SPEED_MPS}
    write_json(out/"protocol.json",manifest(meta,args.seed,"cpu",False))
    run_with_status(out,lambda:trace(source,out,args.seed,cfg,costs,read_json(episode_path)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())

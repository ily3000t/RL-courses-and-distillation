"""Branch a small SAC after 5k downstream updates and compare the next 5k decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from .catalog import make_stress_holdout
from .environment import EnvConfig, MergeEnv
from .evaluation import evaluate
from .fork_snapshot import compare_archives, load_parent, save_parent
from .handoff_fork_report import aggregate
from .handoff_training_env import BLOCK, PER_STAGE, CurriculumEnv
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash

STRESS_SEED = 202612093
SEEDS = list(range(42,47))
STAY, SWITCH = "merge_lane", "upstream_50m"


def freeze(source):
    protocol=source/"protocol.json"
    old=read_json(protocol)["config"]
    result=read_json(source/"report.json")
    if (read_json(source/"status.json")["state"]!="completed" or result["protocol_sha256"]!=file_hash(protocol)
            or old["seeds"]!=SEEDS or old["block_student_decisions"]!=BLOCK or old["stage_student_decisions"]!=PER_STAGE):
        raise ValueError("Expected the completed three-arm curriculum experiment.")
    reserved={s:old[s] for s in ("train","hard","dev","final")}
    stress=make_stress_holdout(reserved,STRESS_SEED,96)
    archives={}
    for seed in SEEDS:
        bank=source/"banks"/f"seed-{seed}"
        info=read_json(bank/"info.json")
        if file_hash(bank/"bank.json")!=info["sha256"]:
            raise ValueError("Archived start bank changed.")
        entry={"bank":{"path":str(bank/"bank.json"), "sha256":info["sha256"], "cost":info["cost"]}}
        for arm,step,key in (("reverse",5000,"parent"),("reverse",10000,"switch"),("failure",10000,"normal_failure")):
            folder=source/arm/f"seed-{seed}"
            point=read_json(folder/"training.json")["points"][f"student-{step}"]
            path=folder/point["file"]
            if point["student_updates_through_step"]!=step or file_hash(path)!=point["sha256"]:
                raise ValueError("Historical curriculum checkpoint differs.")
            entry[key]={"path":str(path),"sha256":point["sha256"]}
        archives[str(seed)]=entry
    return {"source":str(source),"source_protocol_sha256":file_hash(protocol),"source_report_sha256":file_hash(source/"report.json"),
            "online":old["online"],"train":old["train"],"archives":archives,"seeds":SEEDS,"stress_seed":STRESS_SEED,
            "panels":{"hard":old["hard"],"dev":old["dev"],"stress":[asdict(s) for s in stress]},
            "common_decisions":PER_STAGE,"additional_decisions":PER_STAGE,"additional_total_cost_boundary":PER_STAGE,
            "minimum_effect_pp":3,"bootstrap_seed":104731,
            "primary":"Switch upstream minus stay downstream on 96 fresh normal-start pressure scenes at 10k student steps.",
            "support":"Absolute effect >=3 pp, paired crossed exploratory interval excludes zero, same sign on >=3 seeds.",
            "secondary":"Compare both branches to frozen parent and archived normal-start failure training. Separate equal incremental cost.",
            "sampling":"Same training bank, block scene stream and optimizer RNG at fork. Different episode durations may consume different numbers of scenes.",
            "cost_scope":"Report common bank, parent learning, per-branch learning, SUMO prefixes, warmup and evaluation separately."}


def schedule(level=None):
    blocks=PER_STAGE//BLOCK
    first=[(STAY,i) for i in range(blocks)]
    return first if level is None else first+[(level,i) for i in range(blocks)]


def environment(folder,cfg,bank,seed,level=None):
    online=cfg["online"]
    env=CurriculumEnv(MergeEnv(folder,EnvConfig(**online["environment"])),
                      [Scene(**s) for s in cfg["train"]],bank,"reverse",seed,online["merge_curriculum"],folder,
                      schedule=schedule(level), draw_level=SWITCH if level else None)
    env.decisions=PER_STAGE if level else 0
    return env


def cost(env):
    steps=sum(env.exposures.values())
    return {"student":steps,"prefix":env.prefix,"combined":steps+env.prefix,"resets":env.resets,
            "warmup_seconds":env.warmup_seconds,"levels":dict(env.exposures)}


class IncrementalBudget(BaseCallback):
    def __init__(self,env,folder):
        super().__init__()
        self.sim=env
        self.folder=folder
        self.previous_cost=0
        self.point=None

    def _on_step(self):
        # previous_work is captured before step(), so eager autoreset cannot charge a future prefix.
        through=self.sim.previous_work-PER_STAGE+1
        if self.point is None and through>PER_STAGE:
            path=self.folder/"equal-cost.zip"
            self.model.save(path)
            self.point={"additional_student_steps":self.sim.decisions-PER_STAGE-1,
                        "additional_total_cost":self.previous_cost,"updates":self.model._n_updates,
                        "sha256":file_hash(path)}
        self.previous_cost=through
        return True


def rebuild(cfg,root,seed,bank,refs):
    folder=new_output(root/"parent")
    with environment(folder,cfg,bank,seed) as env:
        model=SAC("MlpPolicy",env,seed=seed,**cfg["online"]["sac"])
        model.learn(total_timesteps=PER_STAGE)
        parent=save_parent(model,folder)
        if parent["steps"]!=PER_STAGE or parent["buffer_rows"]!=PER_STAGE or env.exposures!={STAY:PER_STAGE}:
            raise ValueError("Incomplete shared downstream training stage.")
        data=cost(env)
        data["snapshot"]=parent
        data["matches_archived_state"]=compare_archives(folder/"model.zip",Path(refs["parent"]["path"]))
        return data


def advance(cfg,root,seed,arm,bank,refs):
    level={"stay":STAY,"switch":SWITCH}[arm]
    folder=new_output(root/arm)
    with environment(folder,cfg,bank,seed,level) as env:
        model=load_parent(root/"parent",env)
        start_updates=model._n_updates
        callback=IncrementalBudget(env,folder)
        model.learn(total_timesteps=PER_STAGE,reset_num_timesteps=False,callback=callback)
        if (model._n_updates-start_updates!=PER_STAGE or model.num_timesteps!=2*PER_STAGE or
                model.replay_buffer.size()!=2*PER_STAGE or env.exposures!={level:PER_STAGE} or callback.point is None):
            raise ValueError("Branch update, replay or exposure count differs from the design.")
        model.save(folder/"final.zip")
        data=cost(env)
        data.update(equal_cost=callback.point,additional_updates=model._n_updates-start_updates,
                    replay_rows=model.replay_buffer.size(),final_sha256=file_hash(folder/"final.zip"))
        if arm=="switch":
            data["matches_archived_state"]=compare_archives(folder/"final.zip",Path(refs["switch"]["path"]))
        return data


def run_seed(job):
    output,seed=job
    cfg=read_json(output/"protocol.json")["config"]
    refs=cfg["archives"][str(seed)]
    for record in refs.values():
        if file_hash(Path(record["path"]))!=record["sha256"]:
            raise ValueError("Frozen input changed before launch.")
    bank=read_json(Path(refs["bank"]["path"]))
    torch.set_num_threads(1)
    root=new_output(output/f"seed-{seed}")
    def execute():
        costs={"bank":refs["bank"]["cost"],"parent":rebuild(cfg,root,seed,bank,refs)}
        for arm in ("stay","switch"):
            costs[arm]=advance(cfg,root,seed,arm,bank,refs)
        write_json(root/"training.json",costs)
        print(f"Finished both continuations for seed {seed}",flush=True)
        models={"parent":root/"parent"/"model.zip","normal_failure":Path(refs["normal_failure"]["path"])}
        for arm in ("stay","switch"):
            models[arm]=root/arm/"final.zip"
            models[arm+"_cost"]=root/arm/"equal-cost.zip"
        records={}
        with MergeEnv(root,EnvConfig(**cfg["online"]["environment"])) as ev:
            for name,path in models.items():
                model=SAC.load(path,device="cpu")
                records[name]={}
                for split,scenes in cfg["panels"].items():
                    _,rows=evaluate(model,ev,[Scene(**s) for s in scenes])
                    records[name][split]=rows
        write_json(root/"evaluation.json",records)
        print(f"Finished normal-start evaluation for seed {seed}",flush=True)
    run_with_status(root,execute)


def run(args):
    cfg=freeze(args.source.resolve())
    root=new_output(args.output)
    write_json(root/"protocol.json",manifest(cfg,SEEDS,"cpu",False))
    def execute():
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(run_seed,[(root,s) for s in SEEDS]))
        write_json(root/"report.json",aggregate(root,cfg))
    run_with_status(root,execute)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=5)
    run(parser.parse_args())

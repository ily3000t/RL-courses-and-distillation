"""Compare failure sampling, mixed handoffs and downstream-to-upstream training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from .catalog import make_stress_holdout
from .early_handoff import SEEDS
from .environment import EnvConfig, MergeEnv
from .evaluation import evaluate, summarize
from .handoff_training_env import ARMS, BLOCK, BUDGET, PER_STAGE, CurriculumEnv, build_bank
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash

FINAL_SEED = 202612092


def design(archive, diagnostic):
    evidence = read_json(diagnostic/"report.json")
    probe_path = diagnostic/"protocol.json"
    if (read_json(diagnostic/"status.json")["state"] != "completed" or not evidence["proceed"]
            or evidence["protocol_sha256"] != file_hash(probe_path)):
        raise ValueError("The frozen development gate must pass.")
    probe = read_json(probe_path)["config"]
    warm = archive/"stage2-warm-start-budget-v1"/"protocol.json"
    if file_hash(warm) != probe["warm_protocol_sha256"]:
        raise ValueError("Online training configuration changed.")
    warm_cfg = read_json(warm)["config"]
    old_final = read_json(archive/"stage3-small-policy-compare-v1"/"protocol.json")["config"]["evaluation_catalog"]
    reserved = {**warm_cfg["catalog"], **warm_cfg["evaluation_catalogs"], "dev":probe["scenes"], "old_final":old_final}
    return dict(online=warm_cfg["online"], seeds=list(SEEDS), teachers=probe["teachers"],
                train=warm_cfg["catalog"]["train"], hard=[s for s in warm_cfg["catalog"]["test"] if s["difficulty"]=="hard"],
                dev=probe["scenes"], final=[asdict(s) for s in make_stress_holdout(reserved,FINAL_SEED,96)],
                diagnostic_sha256=file_hash(diagnostic/"report.json"), final_seed=FINAL_SEED,
                stage_student_decisions=PER_STAGE, block_student_decisions=BLOCK, student_budget=BUDGET,
                equal_cost_budget=BUDGET, arms=ARMS, teacher_cost="charge each handoff arm its full training bank plus all prefixes",
                checkpoint="fixed at 5000, 10000, 15000 student steps; conservative snapshot at first total cost crossing",
                target="normal-start independent stress at final and at equal total cost; report ordinary Hard separately",
                order_signal="reverse vs mixed >=3pp and positive in >=3 seeds, no net collision increase on independent final",
                efficiency_signal="reverse vs failure positive at equal total cost with positive lower exploratory interval",
                timeout="historical SAC truncation and deadline penalty retained in all three arms", bootstrap_seed=104731)


def prepare_bank(job):
    root,index = job
    cfg=read_json(root/"protocol.json")["config"]
    seed=SEEDS[index]
    folder=new_output(root/"banks"/f"seed-{seed}")
    torch.set_num_threads(1)
    scenes=[Scene(**s) for s in cfg["train"]]
    bank,cost=build_bank(folder,cfg["online"]["environment"],scenes,cfg["teachers"][index])
    if cost["decisions"] >= BUDGET:
        raise ValueError("Bank used the entire common cost budget.")
    write_json(folder/"bank.json",bank)
    write_json(folder/"info.json",dict(cost=cost,sha256=file_hash(folder/"bank.json"),
                                     eligible_by_difficulty=dict(Counter(s.difficulty for s in scenes if s.scene_id in bank))))
    return seed


class SaveBudgets(BaseCallback):
    def __init__(self, env, folder, bank_cost):
        super().__init__()
        self.env_counts, self.folder, self.bank_cost = env, folder, bank_cost
        self.points = {}

    def save(self,label,steps,work):
        name=f"{label}.zip"
        self.model.save(self.folder/name)
        self.points[label]=dict(file=name, student_updates_through_step=steps, charged_decisions=work,
                                optimizer_updates=self.model._n_updates, sha256=file_hash(self.folder/name))

    def milestone(self):
        sim=self.env_counts
        work=self.bank_cost+sim.prefix+sim.decisions
        if sim.decisions in (PER_STAGE,2*PER_STAGE,BUDGET):
            label=f"student-{sim.decisions}"
            if label not in self.points:
                self.save(label,sim.decisions,work)

    def _on_rollout_start(self):
        self.milestone()

    def _on_step(self):
        sim=self.env_counts
        work=self.bank_cost+sim.prefix+sim.decisions
        if "equal-cost" not in self.points and work>BUDGET:
            # SB3 has collected this transition but has not updated the policy on it.
            prior=self.bank_cost+sim.previous_work
            if prior>BUDGET:
                raise ValueError("Missed the equal-cost boundary.")
            self.save("equal-cost",sim.decisions-1,prior)
        return True

    def _on_training_end(self):
        self.milestone()
        if "equal-cost" not in self.points:
            work=self.bank_cost+self.env_counts.prefix+self.env_counts.decisions
            if work!=BUDGET:
                raise ValueError("Unreached equal-cost comparison.")
            self.save("equal-cost",self.env_counts.decisions,work)


def train_arm(job):
    root,seed,arm=job
    cfg=read_json(root/"protocol.json")["config"]
    online=cfg["online"]
    folder=new_output(root/arm/f"seed-{seed}")
    torch.set_num_threads(1)
    info={"cost":{"decisions":0,"warmup_seconds":0}}
    bank={}
    if arm!="failure":
        source=root/"banks"/f"seed-{seed}"
        info=read_json(source/"info.json")
        if info["sha256"]!=file_hash(source/"bank.json"):
            raise ValueError("Training bank changed.")
        bank=read_json(source/"bank.json")
    scenes=[Scene(**s) for s in cfg["train"]]
    env=CurriculumEnv(MergeEnv(folder,EnvConfig(**online["environment"])), scenes, bank, arm, seed, online["merge_curriculum"],folder)
    try:
        model=SAC("MlpPolicy", env, seed=seed, **online["sac"])
        callback=SaveBudgets(env,folder,info["cost"]["decisions"])
        model.learn(total_timesteps=BUDGET,callback=callback)
        write_json(folder/"training.json",dict(points=callback.points,prefix=env.prefix,student=env.decisions,
                   bank=info["cost"],exposures=dict(env.exposures),resets=env.resets,warmup_seconds=env.warmup_seconds,
                   total=env.decisions+env.prefix+info["cost"]["decisions"],schedule=env.schedule))
    finally:
        env.close()
    panels={s:[Scene(**r) for r in cfg[s]] for s in ("hard","dev","final")}
    with MergeEnv(folder,EnvConfig(**online["environment"])) as ev:
        records={}
        for label,spec in callback.points.items():
            if file_hash(folder/spec["file"])!=spec["sha256"]:
                raise ValueError("Checkpoint changed before evaluation.")
            model=SAC.load(folder/spec["file"],device="cpu")
            splits=("hard","dev","final") if label in ("student-15000","equal-cost") else ("dev",)
            records[label]={}
            for split in splits:
                _,rows=evaluate(model,ev,panels[split])
                records[label][split]=rows
        write_json(folder/"evaluation.json",records)
    print(f"Completed {arm} seed {seed}",flush=True)


def aggregate(root,cfg):
    reports={}
    cost={}
    for arm in ARMS:
        cost[arm]={}
        for seed in SEEDS:
            folder=root/arm/f"seed-{seed}"
            tr=read_json(folder/"training.json")
            cost[arm][seed]={k:v for k,v in tr.items() if k not in ("schedule","points")}
            cost[arm][seed]["equal_snapshot"]=tr["points"]["equal-cost"]
            for label,splits in read_json(folder/"evaluation.json").items():
                for split,rows in splits.items():
                    if [(r["scene_id"],r["scene_seed"]) for r in rows]!=[(r["scene_id"],r["seed"]) for r in cfg[split]]:
                        raise ValueError("Evaluation differs from frozen normal-start panel.")
                    reports.setdefault((label,split),{}).setdefault(arm,[]).append(rows)
    summaries={}
    for (label,split),arms in reports.items():
        totals={a:summarize([r for group in batches for r in group]) for a,batches in arms.items()}
        contrasts={}
        for a,b in (("reverse","mixed"),("reverse","failure"),("mixed","failure")):
            def mat(name):
                return np.array([[r["outcome"]=="success" for r in group] for group in arms[name]],dtype=int)
            delta=mat(a)-mat(b)
            rng=np.random.default_rng(cfg["bootstrap_seed"])
            i=rng.integers(len(SEEDS),size=(10000,len(SEEDS),1))
            j=rng.integers(delta.shape[1],size=(10000,1,delta.shape[1]))
            contrasts[f"{a}_minus_{b}"]=dict(pp=100*float(delta.mean()),per_seed_net=delta.sum(1).tolist(),
                         exploratory_95_pp=(100*np.quantile(delta[i,j].mean((1,2)),[.025,.975])).tolist())
        summaries[f"{label}/{split}"]=dict(metrics=totals,paired=contrasts)
    final=summaries["student-15000/final"]
    order=final["paired"]["reverse_minus_mixed"]
    efficiency=summaries["equal-cost/final"]["paired"]["reverse_minus_failure"]
    safe=final["metrics"]["reverse"]["collision_rate"]<=final["metrics"]["mixed"]["collision_rate"]
    return dict(summaries=summaries,cost=cost,order_signal=order["pp"]>=3 and sum(n>0 for n in order["per_seed_net"])>=3 and safe,
                efficiency_signal=efficiency["exploratory_95_pp"][0]>0,protocol_sha256=file_hash(root/"protocol.json"))


def run(args):
    cfg=design(args.archive,args.diagnostic)
    root=new_output(args.output)
    write_json(root/"protocol.json",manifest(cfg,list(SEEDS),"cpu",False))
    def execute():
        pending = []
        if args.reuse_banks is not None:
            previous = read_json(args.reuse_banks/"protocol.json")
            if previous["config"] != read_json(root/"protocol.json")["config"]:
                raise ValueError("Cannot reuse banks from a different study.")
        for i, seed in enumerate(SEEDS):
            parent = args.reuse_banks/"banks"/f"seed-{seed}" if args.reuse_banks else None
            if parent is None or not (parent/"info.json").exists():
                pending.append((root,i))
                continue
            info = read_json(parent/"info.json")
            if file_hash(parent/"bank.json") != info["sha256"]:
                raise ValueError("Cached bank digest differs.")
            folder = new_output(root/"banks"/f"seed-{seed}")
            shutil.copyfile(parent/"bank.json", folder/"bank.json")
            write_json(folder/"info.json",{**info,"cached_from":str(parent.resolve())})
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(prepare_bank,pending))
            list(executor.map(train_arm,[(root,s,a) for s in SEEDS for a in ARMS]))
        write_json(root/"report.json",aggregate(root,cfg))
    run_with_status(root,execute)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--diagnostic",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reuse-banks",type=Path)
    p.add_argument("--workers",type=int,default=5)
    run(p.parse_args())

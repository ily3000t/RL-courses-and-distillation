"""Train a small SAC with matched, calibrated merge timing scenarios."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from .catalog import make_stress_holdout
from .environment import EnvConfig, MergeEnv
from .evaluation import evaluate, summarize
from .merge_curriculum import MergeCurriculumSampler
from .records import append_json, manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .timing_family import RouteEdits, calibrated, make_family, scout, variants
from .timing_sampler import CONTRAST, TimingSampler
from .training import TrainingEnv
from .warm_start import file_hash

METHODS = ("failure", "uniform_timing", "paired_timing")
FAMILY_ORIGINAL = "family_original"
SEEDS = (72,73,74,75,76)
BANK_SEED = 202612111
STRESS_SEED = 202612112
BOOTSTRAP_SEED = 104731
BUDGET = 15000
BLOCK = 500
TARGETS = {"medium":12,"hard":12}


def design(archive, probe):
    protocol = probe/"protocol.json"
    report = probe/"report.json"
    evidence = read_json(report)
    if (read_json(probe/"status.json")["state"]!="completed" or not evidence["ready_for_training"]
            or evidence["protocol_sha256"]!=file_hash(protocol)):
        raise ValueError("A completed timing probe must pass the prespecified checks.")
    probe_cfg = read_json(protocol)["config"]
    src = archive/"stage2-warm-start-budget-v1"/"protocol.json"
    if file_hash(src)!=probe_cfg["source_protocol_sha256"]:
        raise ValueError("Online reference configuration changed.")
    old = read_json(src)["config"]
    online = old["online"]
    cfg = EnvConfig(**online["environment"])
    rng = np.random.default_rng(BANK_SEED)
    bank = []
    for density, number in TARGETS.items():
        available = [s for s in old["catalog"]["train"] if s["difficulty"]==density]
        eligible = (make_family(Scene(**available[i]),cfg) for i in rng.permutation(len(available)))
        first = [f for f in eligible if f is not None][:number]
        if len(first)<number:
            raise ValueError(f"Too few candidate training families in {density}.")
        bank.extend(first)
    previous_final = read_json(archive/"stage3-small-policy-compare-v1"/"protocol.json")["config"]["evaluation_catalog"]
    reserved = {**old["catalog"],**old["evaluation_catalogs"],"old_final":previous_final,
                "timing_dev":[family["parent"] for family in probe_cfg["families"]]}
    stress = make_stress_holdout(reserved,STRESS_SEED,96)
    hard = [row for row in old["catalog"]["test"] if row["difficulty"]=="hard"]
    return {"online":online, "seeds":list(SEEDS), "base_train":old["catalog"]["train"], "candidates":bank,
            "panels":{"hard":hard,"stress":[asdict(s) for s in stress]},
            "train_budget":BUDGET,"block_steps":BLOCK,"bank_seed":BANK_SEED,"stress_seed":STRESS_SEED,
            "contrast":CONTRAST,"candidate_cost":"All training-bank scout decisions charged in full to each timing run.",
            "methods":METHODS,"exposure":"Alternate normal fixed-length and timing-family blocks in both timing arms.",
            "comparison":"Boundary sampling versus uniform timing on the same bank, and failure sampling at matched total simulator decisions.",
            "probe_report_sha256":file_hash(report),"probe_cost":evidence["cost"],
            "probe_cost_scope":"Historical method development cost, separate from each training-bank and evaluation bill.",
            "checkpoint":"Fixed student steps at the common student budget, plus the failure arm at equal total decisions.",
            "primary":"paired_timing minus uniform_timing, unedited stress, matched total decisions",
            "advance":"At least 3 pp on independent stress, positive in at least 3/5 seeds, crossed 95% interval lower > 0 against uniform timing, no extra collisions."}


def calibrate(root,cfg):
    families = []
    trials = {}
    totals = Counter()
    folder = new_output(root/"bank")
    with MergeEnv(folder,EnvConfig(**cfg["online"]["environment"]),route_writer=RouteEdits(cfg["candidates"])) as env:
        for family in cfg["candidates"]:
            name = family["parent"]["scene_id"]
            rows = scout(env,family)
            trials[name] = rows
            totals.update(decisions=sum(r["decisions"] for r in rows.values()),resets=len(rows))
            if calibrated(rows):
                families.append(family)
    densities = Counter(f["parent"]["difficulty"] for f in families)
    write_json(folder/"calibration.json",trials)
    write_json(folder/"bank.json",{"families":families,"cost":dict(totals),"by_density":dict(densities),
                                   "calibration_sha256":file_hash(folder/"calibration.json")})
    if any(densities[d]<4 for d in TARGETS) or BUDGET-totals["decisions"]<11000:
        raise ValueError("Training bank does not provide the frozen coverage or budget.")
    return BUDGET-totals["decisions"]


class SavePoint(BaseCallback):
    def __init__(self,folder,steps):
        super().__init__()
        self.folder = folder
        self.steps = steps

    def _on_rollout_start(self):
        if self.num_timesteps == self.steps:
            self.model.save(self.folder/"matched-student.zip")

    def _on_step(self):
        return True


def train_job(job, *, attempt=None, final_only=False):
    root, method, seed, shared_steps, bank_digest = job
    if method not in (*METHODS, FAMILY_ORIGINAL):
        raise ValueError(f"Unknown timing training arm: {method}")
    cfg = read_json(root/"protocol.json")["config"]
    online = cfg["online"]
    bank_path = root/"bank"/"bank.json"
    if file_hash(bank_path)!=bank_digest:
        raise ValueError("Calibrated bank changed.")
    bank = read_json(bank_path)
    folder = new_output(attempt if attempt is not None else root/method/f"seed-{seed}")
    torch.set_num_threads(1)
    base = [Scene(**s) for s in cfg["base_train"]]
    normal = MergeCurriculumSampler(base,seed,**online["merge_curriculum"])
    edits = method != "failure"
    timing = TimingSampler(bank["families"],seed,method=="paired_timing") if edits else None
    steps = shared_steps if edits else BUDGET
    env_cfg = EnvConfig(**online["environment"])
    exposure = Counter()
    variant_ids = {s.scene_id for family in bank["families"] for s in variants(family).values()}

    def pick(step):
        return timing.pick() if edits and (step//BLOCK)%2 else normal.pick(step)

    def observe(scene,info,step):
        if scene.scene_id in variant_ids:
            timing.observe(scene,info["outcome"])
            exposure["adaptive_episodes"] += int(timing.selection["adaptive_choice"] and info["outcome"]!="schedule_cut")
            append_json(folder/"timing_selection.jsonl",{"step":step,**timing.selection,"outcome":info["outcome"]})
        else:
            normal.observe(scene,info)

    # The original-only control keeps the same timing draws, but all tags resolve to the original XML.
    writer = RouteEdits(() if method == FAMILY_ORIGINAL else bank["families"])
    env = TrainingEnv(MergeEnv(folder,env_cfg,route_writer=writer),pick,BLOCK,folder)
    env.observe_episode = observe
    try:
        model = SAC("MlpPolicy",env,seed=seed,**online["sac"])
        model.learn(total_timesteps=steps,callback=SavePoint(folder,shared_steps))
        if model.num_timesteps!=steps or env.decisions!=steps:
            raise ValueError("Unexpected training steps.")
        model.save(folder/"final.zip")
        log = folder/"training_episodes.jsonl"
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            kind = "timing" if row["scene_id"] in variant_ids else "normal"
            exposure[kind+"_completed_or_cut_steps"] += row["episode_steps"]
        if edits:
            edited_steps = steps//(2*BLOCK)*BLOCK + max(0,steps%(2*BLOCK)-BLOCK)
        else:
            edited_steps = 0
        exposure.update(timing_steps=edited_steps, normal_steps=steps-edited_steps)
        digests = {"final.zip":file_hash(folder/"final.zip")}
        if not edits:
            digests["matched-student.zip"] = file_hash(folder/"matched-student.zip")
        write_json(folder/"training.json",{"student_steps":steps,"calibration_steps":BUDGET-shared_steps if edits else 0,
                   "optimizer_updates":model._n_updates,"exposure":dict(exposure),"checkpoints":digests})
    finally:
        env.close()

    evaluate_job(folder, cfg, final_only=final_only)
    print(f"Finished {method} seed {seed}",flush=True)


def evaluate_job(folder, cfg, *, final_only=False):
    digests = read_json(folder/"training.json")["checkpoints"]
    labels = ("final.zip",) if final_only else tuple(digests)
    for label in labels:
        if file_hash(folder/label) != digests[label]:
            raise ValueError(f"Checkpoint changed before evaluation: {folder/label}")
    env_cfg = EnvConfig(**cfg["online"]["environment"])
    panels = {k:[Scene(**s) for s in values] for k,values in cfg["panels"].items()}
    results = {}
    with MergeEnv(folder,env_cfg) as evaluation:
        for label in labels:
            policy = SAC.load(folder/label,device="cpu")
            results[label] = {k:evaluate(policy,evaluation,scenes)[1] for k,scenes in panels.items()}
    write_json(folder/"evaluation.json",results)


def report(root,cfg,bank_digest):
    expected = {panel:[(r["scene_id"],r["seed"]) for r in rows] for panel,rows in cfg["panels"].items()}
    costs, hashes = {}, {}
    labels = (*METHODS,"failure_matched_student")
    outputs = {panel:{label:[] for label in labels} for panel in expected}
    for method in METHODS:
        costs[method],hashes[method] = {},{}
        for seed in SEEDS:
            folder = root/method/f"seed-{seed}"
            costs[method][seed] = read_json(folder/"training.json")
            path = folder/"evaluation.json"
            hashes[method][seed] = file_hash(path)
            for ckpt,panels in read_json(path).items():
                for name,rows in panels.items():
                    if [(r["scene_id"],r["scene_seed"]) for r in rows]!=expected[name]:
                        raise ValueError("Independent evaluation does not match the frozen catalog.")
                    label = method if ckpt=="final.zip" else "failure_matched_student"
                    outputs[name][label].append(rows)

    def rate(matrix,a,b,seed_draw,scene_draw):
        diff = matrix[a]-matrix[b]
        boots = diff[seed_draw,scene_draw].mean(axis=(1,2))
        return {"difference_pp":100*float(diff.mean()),"per_seed_net":diff.sum(1).tolist(),
                "exploratory_95_pp":(np.quantile(boots,[.025,.975])*100).tolist()}

    summaries = {}
    comparisons = (("paired_timing","uniform_timing"),("paired_timing","failure"),
                   ("uniform_timing","failure"),("paired_timing","failure_matched_student"))
    for panel,groups in outputs.items():
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        count = len(expected[panel])
        seed_draw = rng.integers(len(SEEDS),size=(10000,len(SEEDS),1))
        scene_draw = rng.integers(count,size=(10000,1,count))
        matrix = {k:np.array([[int(r["outcome"]=="success") for r in batch] for batch in batches])
                  for k,batches in groups.items()}
        summaries[panel] = {"groups":{k:summarize([r for batch in v for r in batch]) for k,v in groups.items()},
                            "paired":{f"{a}_minus_{b}":rate(matrix,a,b,seed_draw,scene_draw) for a,b in comparisons}}
    primary = summaries["stress"]["paired"]["paired_timing_minus_uniform_timing"]
    metrics = summaries["stress"]["groups"]
    advance = (primary["difference_pp"]>=3 and sum(n>0 for n in primary["per_seed_net"])>=3
               and primary["exploratory_95_pp"][0]>0
               and metrics["paired_timing"]["collision_rate"]<=metrics["uniform_timing"]["collision_rate"])
    return {"panels":summaries,"training":costs,"calibrated_bank_sha256":bank_digest,"evaluation_sha256":hashes,
            "advance":advance,"protocol_sha256":file_hash(root/"protocol.json")}


def run(args):
    cfg = design(args.archive.resolve(),args.probe.resolve())
    root = new_output(args.output)
    write_json(root/"protocol.json",manifest(cfg,list(SEEDS),"cpu",False))

    def execute():
        shared_steps = calibrate(root,cfg)
        bank_digest = file_hash(root/"bank"/"bank.json")
        jobs = [(root,method,seed,shared_steps,bank_digest) for seed in SEEDS for method in METHODS]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(train_job,jobs))
        write_json(root/"report.json",report(root,cfg,bank_digest))

    run_with_status(root,execute)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--probe",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    run(p.parse_args())

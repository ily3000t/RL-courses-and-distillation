"""Validate whether matched route edits move realized gaps and alter merge outcomes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from .environment import EnvConfig, MergeEnv
from .evaluation import OUTCOMES, evaluate
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import DEMAND, Scene
from .timing_family import PHYSICS, TIMINGS, RouteEdits, calibrated, make_family, scout, variants
from .waiting_diagnostics import _trace_summary
from .warm_start import file_hash

SEEDS = (42,43,44,45,46)
REFERENCE_SEED = 47
DEV_SEED = 202612110
TARGETS = {"medium":12,"hard":12}
GATE = {"minimum_calibrated":12, "minimum_per_density":4, "minimum_discordant_families":4,
        "minimum_discordant_student_seeds":3, "maximum_extra_collisions":0}


def new_families(existing, config):
    taken = {scene["seed"] for split in existing for scene in split}
    rng = np.random.default_rng(DEV_SEED)
    families, examined = [], Counter()
    for density, count in TARGETS.items():
        found = []
        for i in range(256):
            seed = int(rng.integers(2**31))
            if seed in taken:
                continue
            taken.add(seed)
            scene = Scene(f"timing-dev-{density}-{i:03d}",density,seed,DEMAND[density])
            examined[density] += 1
            family = make_family(scene,config)
            if family is not None:
                found.append(family)
            if len(found)==count:
                break
        if len(found)!=count:
            raise ValueError(f"Too few route pairs at density {density}.")
        families.extend(found)
    return families,dict(examined)


def freeze(archive):
    source = archive/"stage2-warm-start-budget-v1"
    protocol = source/"protocol.json"
    cfg = read_json(protocol)["config"]
    env = cfg["online"]["environment"]
    if (cfg["student_seeds"] != list(SEEDS) or cfg["online"]["sac"]["policy_kwargs"]["net_arch"] != [64,64]):
        raise ValueError("Unexpected archived small-SAC protocol.")
    specs = {}
    protocol_sha = file_hash(protocol)
    for seed in SEEDS:
        folder = source/"scratch"/f"seed-{seed}"/"train"/"attempt-001"
        meta = read_json(folder/"manifest.json")
        point, = [r for r in read_json(folder/"checkpoints.json") if r["step"] == 15000]
        path = folder / point["checkpoint"]
        if (read_json(folder/"status.json")["state"] != "completed" or meta["protocol_sha256"]!=protocol_sha
                or meta["seed"]!=seed or meta["arm"]!="scratch" or file_hash(path)!=point["sha256"]):
            raise ValueError("Changed 15,000-step receiver archive.")
        specs[f"small-{seed}"] = {"path":str(path),"sha256":point["sha256"],"step":15000}
    folder = archive/"stage1-merge-weighting-replication-v1"/"merge-reference-weighted"/f"seed-{REFERENCE_SEED}"/"train"
    meta = read_json(folder/"manifest.json")
    if (read_json(folder/"status.json")["state"]!="completed" or meta["seed"]!=REFERENCE_SEED
            or meta["config"]["method"]!="merge-reference-weighted" or meta["config"]["environment"]!=env
            or read_json(folder/"training_summary.json")["steps"]!=120000):
        raise ValueError("Unexpected reference policy.")
    path = folder/"final.zip"
    specs["reference"]={"path":str(path),"sha256":file_hash(path),"step":120000}
    closing = read_json(archive/"stage3-small-policy-compare-v1"/"protocol.json")["config"]["evaluation_catalog"]
    existing = [*cfg["catalog"].values(),*cfg["evaluation_catalogs"].values(),closing]
    families, examined = new_families(existing,EnvConfig(**env))
    return {"archive":str(archive),"source_protocol_sha256":protocol_sha,"environment":env,"policies":specs,
            "families":families,"examined":examined,"development_seed":DEV_SEED,"calibration":PHYSICS,"gate":GATE,
            "gate_scope":"Reference must succeed somewhere in a calibrated family with contrasting student outcomes.",
            "elapsed_clock":"passage at fixed x coordinate, compared with half-second resolution while ego stays on ramp",
            "online_training_decisions":0}


def simulate(job):
    root, label = job
    cfg = read_json(root/"protocol.json")["config"]
    folder = new_output(root/label)
    torch.set_num_threads(1)
    data = {}
    with MergeEnv(folder, EnvConfig(**cfg["environment"]), route_writer=RouteEdits(cfg["families"])) as env:
        if label=="scout":
            for family in cfg["families"]:
                data[family["parent"]["scene_id"]] = scout(env,family)
        else:
            spec = cfg["policies"][label]
            path = Path(spec["path"])
            if file_hash(path)!=spec["sha256"]:
                raise ValueError("Archived policy changed.")
            model = SAC.load(path,device="cpu")
            if model.num_timesteps != spec["step"]:
                raise ValueError("Different training budget.")
            for family in cfg["families"]:
                rows = {}
                for level,scene in variants(family).items():
                    ticks = []
                    env.trace_tick = ticks.append
                    _, episodes = evaluate(model,env,[scene])
                    episode, = episodes
                    rows[level] = {**episode, **_trace_summary(ticks,env.config.sim_step)}
                data[family["parent"]["scene_id"]] = rows
    write_json(folder/"episodes.json",data)
    print(f"Completed {label}",flush=True)


def diagnostic(cfg, panels):
    identities = {f["parent"]["scene_id"]:f for f in cfg["families"]}
    if any(set(rows)!=set(identities) or any(set(r)!=set(TIMINGS) for r in rows.values()) for rows in panels.values()):
        raise ValueError("Incomplete paired scene variant panel.")
    physical = {k for k,r in panels["scout"].items() if calibrated(r)}
    density = Counter(identities[k]["parent"]["difficulty"] for k in physical)
    policies = cfg["policies"]
    reference = panels["reference"]
    realizable = {k for k in physical if any(r["outcome"]=="success" for r in reference[k].values())}
    students = [k for k in policies if k!="reference"]
    checks = {}
    splits = {}
    all_discordant = set()
    for student in students:
        values = panels[student]
        found = {k for k in realizable if len({r["outcome"]=="success" for r in values[k].values()})>1}
        all_discordant.update(found)
        splits[student] = sorted(found)
    collisions = {}
    for label in policies:
        outcomes = Counter((t,r["outcome"]) for family in panels[label].values() for t,r in family.items())
        collisions[label] = {t:outcomes[t,"collision"] for t in TIMINGS}
    checks["physical_span"] = len(physical)>=GATE["minimum_calibrated"]
    checks["both_densities"] = all(density[d]>=GATE["minimum_per_density"] for d in TARGETS)
    checks["outcome_contrasts"] = len(all_discordant)>=GATE["minimum_discordant_families"]
    checks["seed_support"] = sum(bool(rows) for rows in splits.values())>=GATE["minimum_discordant_student_seeds"]
    checks["collision_guard"] = all(max(c["early"],c["late"])-c["original"]<=GATE["maximum_extra_collisions"]
                                    for c in collisions.values())
    return {"calibrated":sorted(physical),"calibrated_by_density":dict(density),
            "solved_by_reference":sorted(realizable),"discordant_scenes":sorted(all_discordant),
            "discordant_by_student":splits,"collisions":collisions,"checks":checks,"ready_for_training":all(checks.values()),
            "cost":{label:sum(r["decisions"] for variants in rows.values() for r in variants.values())
                    for label,rows in panels.items()},
            "outcomes":{label:{t:{o:sum(v[t]["outcome"]==o for v in panels[label].values()) for o in OUTCOMES}
                               for t in TIMINGS} for label in policies}}


def run(args):
    cfg = freeze(args.archive.resolve())
    root = new_output(args.output)
    write_json(root/"protocol.json", manifest(cfg, [DEV_SEED,*SEEDS,REFERENCE_SEED], "cpu", False))

    def execute():
        labels = ["scout",*cfg["policies"]]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(simulate,[(root,label) for label in labels]))
        panels = {label:read_json(root/label/"episodes.json") for label in labels}
        result = diagnostic(cfg,panels)
        write_json(root/"report.json",{**result,"protocol_sha256":file_hash(root/"protocol.json"),
                                      "episodes_sha256":{label:file_hash(root/label/"episodes.json") for label in labels}})

    run_with_status(root,execute)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=5)
    run(parser.parse_args())

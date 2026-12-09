"""Evaluate archived early small SACs at the first merge-capable decision."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .catalog import make_stress_holdout
from .environment import EnvConfig, MergeEnv
from .handoff_probe import GATE, SEEDS, describe, handoff, load_policy, trace
from .handoff_report import paired, validate_panel
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash

ANCHORS = ("upstream_50m", "merge_lane")
SOURCES = ("self", "teacher")
DEV_SEED = 202612091
N_SCENES = 48


def early_anchors(env, obs):
    if obs[4]:
        return ()
    anchors = []
    if 0 <= obs[2] * 300 <= 50:
        anchors.append("upstream_50m")
    if env.ego_lane == "merge_0":
        anchors.append("merge_lane")
    return anchors


def freeze(archive):
    warm = archive / "stage2-warm-start-budget-v1"
    protocol = warm / "protocol.json"
    design = read_json(protocol)["config"]
    digest = file_hash(protocol)
    online = design["online"]
    if (design["student_seeds"] != list(SEEDS) or design["scene_sampling"] != "uniform"
            or online["sac"]["policy_kwargs"]["net_arch"] != [64, 64]):
        raise ValueError("Unexpected early training design.")
    models, teachers = [], []
    for seed in SEEDS:
        folder = warm / "scratch" / f"seed-{seed}" / "train" / "attempt-001"
        meta = read_json(folder / "manifest.json")
        if (meta["protocol_sha256"] != digest or meta["seed"] != seed or meta["arm"] != "scratch"
                or read_json(folder / "status.json")["state"] != "completed"
                or read_json(folder / "training_summary.json")["actor_parameters"] != 5058):
            raise ValueError(f"Unexpected receiver in {folder}.")
        checkpoint, = [r for r in read_json(folder / "checkpoints.json") if r["step"] == 15000]
        path = folder / checkpoint["checkpoint"]
        if file_hash(path) != checkpoint["sha256"]:
            raise ValueError(f"Early checkpoint changed: {path}")
        models.append(dict(seed=seed, checkpoint=str(path), sha256=checkpoint["sha256"], step=15000))
        teacher = archive / "stage1-merge-weighting-replication-v1" / "merge-reference-weighted"
        spec = describe(teacher / f"seed-{seed+5}" / "train", seed+5, "merge-reference-weighted", design["catalog"])
        if spec["environment"] != online["environment"]:
            raise ValueError("Teacher environment differs.")
        teachers.append(spec)
    reserved = dict(design["catalog"], **design["evaluation_catalogs"])
    closing = read_json(archive / "stage3-small-policy-compare-v1" / "protocol.json")["config"]
    reserved["previous_final"] = closing["evaluation_catalog"]
    scenes = make_stress_holdout(reserved, DEV_SEED, N_SCENES)
    return dict(students=models, teachers=teachers, seeds=list(SEEDS), anchors=ANCHORS, sources=SOURCES,
                scenes=[asdict(s) for s in scenes], catalog_seed=DEV_SEED, environment=online["environment"],
                warm_protocol_sha256=digest, primary="teacher/merge_lane", gate=GATE,
                nonreach="keep normal outcome in overall contrast; report donor and receiver reach separately",
                new_training_decisions=0)


def evaluate_seed(job):
    root, index = job
    cfg = read_json(root / "protocol.json")["config"]
    seed = SEEDS[index]
    torch.set_num_threads(1)
    folder = new_output(root / f"seed-{seed}")
    pupil = load_policy(cfg["students"][index])
    teacher = load_policy(cfg["teachers"][index])
    rows, cost = [], Counter()
    with MergeEnv(folder, EnvConfig(**cfg["environment"])) as env:
        for spec in cfg["scenes"]:
            scene = Scene(**spec)
            for source, policy in (("self", pupil), ("teacher", teacher)):
                points, actions, donor = trace(env, scene, policy, early_anchors)
                cost.update(source_decisions=len(actions), source_resets=1)
                if source == "self":
                    normal = donor
                for anchor in ANCHORS:
                    row = dict(seed=seed, scene=scene.scene_id, scene_seed=scene.seed, source=source,
                               distance=anchor, normal=normal["outcome"], donor=donor["outcome"],
                               reached=anchor in points, normal_merged=normal["merged"])
                    if anchor in points:
                        point = points[anchor]
                        end, steps = handoff(env, scene, point, actions, pupil, source == "self")
                        if source == "self" and (normal != end or steps != len(actions)):
                            raise ValueError("Self replay changed the continuation.")
                        prefix = point.state["decision"]
                        ego = point.state["vehicles"]["ego"]
                        row.update(outcome=end["outcome"], merged=end["merged"], decision=prefix,
                                   lane=ego["lane"], speed=ego["speed"], seconds=point.state["time_s"])
                        cost.update(replay_resets=1, prefix_decisions=prefix, suffix_decisions=steps-prefix)
                    rows.append(row)
    write_json(folder / "episodes.json", rows)
    write_json(folder / "cost.json", dict(cost))
    print(f"Completed early SAC {seed}", flush=True)
    return rows, cost


def report(rows, cfg):
    validate_panel(rows, SEEDS, cfg["scenes"], SOURCES, ANCHORS)
    summary = {}
    for source in SOURCES:
        for anchor in ANCHORS:
            group = sorted((r for r in rows if r["source"] == source and r["distance"] == anchor),
                           key=lambda r: (r["seed"], r["scene_seed"]))
            result = paired(group)
            y = [r.get("outcome", r["normal"]) for r in group]
            result["all_outcomes"] = dict(Counter(y))
            result["normal_outcomes"] = dict(Counter(r["normal"] for r in group))
            delta = np.array([int(v == "success") - int(r["normal"] == "success")
                              for r, v in zip(group, y, strict=True)]).reshape(len(SEEDS), -1)
            rng = np.random.default_rng(104731)
            i = rng.integers(len(SEEDS), size=(10000, len(SEEDS), 1))
            j = rng.integers(delta.shape[1], size=(10000, 1, delta.shape[1]))
            result["paired_exploratory_95_pp"] = (100*np.quantile(delta[i,j].mean((1,2)), [.025,.975])).tolist()
            summary[f"{source}/{anchor}"] = result
    primary = summary[cfg["primary"]]
    checks = dict(net=primary["net_pp"] >= GATE["minimum_net_pp"],
                  seeds=sum(i > 0 for i in primary["per_seed_net"].values()) >= GATE["minimum_positive_seeds"],
                  scenes=primary["rescued_scenes"] >= GATE["minimum_rescued_scenes"],
                  replication=primary["net_excluding_best_scene"] > 0, safety=primary["collision_change"] <= 0)
    return dict(groups=summary, checks=checks, proceed=all(checks.values()))


def run(archive, output, workers):
    cfg = freeze(archive.resolve())
    root = new_output(output)
    write_json(root / "protocol.json", manifest(cfg, list(SEEDS), "cpu", False))
    def execute():
        with ProcessPoolExecutor(max_workers=workers) as executor:
            batches = list(executor.map(evaluate_seed, [(root, i) for i in range(len(SEEDS))]))
        results = report([r for batch, _ in batches for r in batch], cfg)
        results.update(cost=dict(sum((c for _, c in batches), Counter())),
                       protocol_sha256=file_hash(root / "protocol.json"),
                       episodes_sha256={s:file_hash(root / f"seed-{s}" / "episodes.json") for s in SEEDS})
        write_json(root / "report.json", results)
    run_with_status(root, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.archive, args.output, args.workers)

"""Reproduce the frozen small-policy comparison from an archived runs directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from stable_baselines3 import SAC

from .environment import EnvConfig, MergeEnv
from .evaluation import evaluate, is_pre_merge_failure, is_pre_merge_timeout, summarize
from .records import ROOT, manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash

BOOTSTRAP_SEED = 104731
BOOTSTRAP_REPLICATES = 10000
PRIMARY = ("random-average", "merge-failure")


def archived_checkpoint(archive, recorded_root, recorded_path):
    relative = PureWindowsPath(recorded_path).relative_to(PureWindowsPath(recorded_root) / "runs")
    if ".." in relative.parts:
        raise ValueError("Checkpoint must be inside the frozen runs directory.")
    return archive.joinpath(*relative.parts)


def get_rows(job):
    src, archive, suite, saved, digest, root, mode = job
    design = saved["config"]
    arm, seed = src["arm"], src["seed"]
    checkpoint = archived_checkpoint(archive, saved["cwd"], src["checkpoint"])
    if file_hash(checkpoint) != src["checkpoint_sha256"] or file_hash(checkpoint.parent / "manifest.json") != src["training_manifest_sha256"]:
        raise ValueError(f"Archived model changed: {checkpoint}")
    episode_file = suite / arm / f"seed-{seed}" / "stress-001" / "episodes.json"
    scenes = [Scene(**s) for s in design["evaluation_catalog"]]
    if mode == "archive":
        folder = episode_file.parent
        meta = read_json(folder / "manifest.json")
        if (read_json(folder / "status.json")["state"] != "completed" or meta["source"] != src
                or meta["protocol_sha256"] != digest or meta["evaluation_catalog"] != design["evaluation_catalog"]):
            raise ValueError(f"Archived evaluation changed: {folder}")
        rows = read_json(episode_file)
        size = read_json(folder / "summary.json")["deployed_actor_parameters"]
    else:
        torch.set_num_threads(1)
        output = new_output(root / arm / f"seed-{seed}")
        model = SAC.load(checkpoint, device="cpu")
        if model.num_timesteps != src["timesteps_inside_checkpoint"]:
            raise ValueError("Checkpoint step differs.")
        size = sum(p.numel() for layer in (model.actor.latent_pi,model.actor.mu) for p in layer.parameters())
        with MergeEnv(output, EnvConfig(**design["environment"])) as env:
            _, rows = evaluate(model,env,scenes)
        write_json(output / "episodes.json",rows)
        episode_file = output / "episodes.json"
    if [(r["scene_id"], r["scene_seed"]) for r in rows] != [(s.scene_id, s.seed) for s in scenes]:
        raise ValueError("Incomplete or different evaluation panel.")
    return arm, seed, rows, size, file_hash(episode_file)


def report(design, episodes, actor_sizes):
    seeds = design["student_seeds"]
    random_arms = design["random_arms"]
    teacher = episodes["teacher"]
    teacher_rows = next(iter(teacher.values()))
    metrics = {arm: summarize([row for rows in records.values() for row in rows])
               for arm, records in episodes.items()}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples_seed = rng.integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds), 1))
    n = len(design["evaluation_catalog"])
    samples_scene = rng.integers(n, size=(BOOTSTRAP_REPLICATES, 1, n))
    compared = (PRIMARY, ("merge-failure", "uniform"), ("random-average", "bc"),
                ("random-average", "teacher"), ("merge-failure", "teacher"),
                *((arm, "merge-failure") for arm in random_arms))
    rules = {
        "success_rate": lambda row: row["outcome"] == "success",
        "pre_merge_timeout_rate": is_pre_merge_timeout,
        "pre_merge_failure_rate": is_pre_merge_failure,
        "missed_merge_rate": lambda row: row["outcome"] == "missed_merge",
        "collision_rate": lambda row: row["outcome"] == "collision",
    }
    paired = {f"{candidate}_minus_{anchor}": {} for candidate, anchor in compared}
    average = {}
    retention = {}
    for metric, condition in rules.items():
        matrices = {arm: np.array([[condition(e) for e in by_seed[seed]] for seed in seeds], dtype=float)
                    for arm, by_seed in episodes.items() if arm != "teacher"}
        matrices["teacher"] = np.broadcast_to(np.array(list(map(condition, teacher_rows))), (len(seeds), n))
        matrices["random-average"] = np.mean([matrices[arm] for arm in random_arms], axis=0)
        average[metric] = float(matrices["random-average"].mean())
        for candidate, anchor in compared:
            difference = matrices[candidate] - matrices[anchor]
            draws = difference[samples_seed, samples_scene].mean(axis=(1, 2))
            paired[f"{candidate}_minus_{anchor}"][metric] = {
                "difference_pp": float(difference.mean() * 100),
                "exploratory_95_interval_pp": (np.quantile(draws, [0.025, 0.975]) * 100).tolist(),
                "per_seed_difference_pp": (difference.mean(axis=1) * 100).tolist(),
            }
        if metric == "success_rate":
            base = metrics["teacher"]["success_rate"]
            retention = {arm: float(matrices[arm].mean()) / base if base else None
                         for arm in ("random-average", "merge-failure", "bc", "uniform")}
    return {
        "stress_seed": design["stress_seed"], "scenes": n, "student_seeds": seeds,
        "primary_comparison": list(PRIMARY), "metrics": metrics, "random_average_metrics": average,
        "actor_parameters": actor_sizes, "teacher_success_retention": retention, "paired": paired,
        "new_training": {"online_decisions": 0, "offline_updates": 0},
        "evaluation_decisions": sum(row["decisions"] for by_seed in episodes.values()
                                    for rows in by_seed.values() for row in rows),
        "archived_preparation_costs": design["preparation_costs"],
    }


def agrees(expected, measured):
    if isinstance(expected, dict) and isinstance(measured, dict):
        return expected.keys() == measured.keys() and all(agrees(expected[k], measured[k]) for k in expected)
    if isinstance(expected, list) and isinstance(measured, list):
        return len(expected) == len(measured) and all(agrees(a, b) for a, b in zip(expected, measured))
    if isinstance(expected, float):
        return bool(np.isclose(expected, measured, rtol=0, atol=1e-10))
    return expected == measured


def run(args):
    archive = args.archive.resolve()
    frozen = read_json(ROOT / "configs/policy_comparison.json")
    suite = archive / frozen["suite"]
    protocol = suite / "protocol.json"
    digest = file_hash(protocol)
    if digest != frozen["protocol_sha256"]:
        raise ValueError("Different historical comparison protocol.")
    saved = read_json(protocol)
    design = saved["config"]
    root = new_output(args.output)
    write_json(root / "protocol.json",manifest({**frozen,"archive":str(archive),"mode":args.mode,
                                              "workers":args.workers},design["student_seeds"],"cpu",False))
    def execute():
        episodes, sizes, hashes = {}, {}, {}
        jobs = [(src,archive,suite,saved,digest,root,args.mode) for src in design["checkpoint_sources"]]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for arm,seed,rows,size,sha in executor.map(get_rows,jobs):
                if seed in episodes.setdefault(arm,{}) or sizes.setdefault(arm,size) != size:
                    raise ValueError("Repeated model or mixed actor sizes.")
                episodes[arm][seed] = rows
                hashes.setdefault(arm,{})[seed] = sha
        results = report(design,episodes,sizes)
        original = read_json(suite / "report.json")
        if original["protocol_sha256"] != digest:
            raise ValueError("Reference report has another protocol.")
        for k, value in results.items():
            if not agrees(original[k], value):
                raise ValueError(f"Historical comparison differs in {k}.")
        write_json(root / "report.json", {**results, "reproduced":True, "mode":args.mode,
                   "new_evaluation_decisions":0 if args.mode=="archive" else results["evaluation_decisions"],
                   "protocol_sha256":file_hash(root / "protocol.json"), "episode_sha256":hashes})
    run_with_status(root, execute)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=("archive","simulate"),default="archive")
    p.add_argument("--workers",type=int,default=3)
    run(p.parse_args())

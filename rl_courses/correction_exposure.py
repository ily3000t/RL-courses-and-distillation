"""Separate correction batch sampling density from the pool size and loss weight."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from .catalog import make_stress_holdout, serialize_catalog
from .correction_coverage import BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED, FULL
from .distillation import train_offline
from .distillation_report import _hard_indicators
from .evaluation import summarize
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .screening_ablation import _eval_job
from .warm_start import _completed_attempt, _new_attempt, file_hash


EXTRA_DRAWS_BATCH = 72


def freeze_exposure(reference, seeds, stress_seed, stress_count, output, allow_dirty):
    protocol_path = reference / "protocol.json"
    old = read_json(protocol_path)
    prior = old["config"]
    report = read_json(reference / "report.json")
    digest = file_hash(protocol_path)
    if report["manifest"]["protocol_sha256"] != digest:
        raise ValueError("The archived full-pool report differs from its training protocol.")
    seeds = sorted(seeds or prior["student_seeds"])
    if len(seeds) != len(set(seeds)) or not set(seeds) <= set(prior["student_seeds"]):
        raise ValueError("Use matched seeds with archived coverage runs.")
    cfg = prior["training_config"]
    draws = cfg["correction"]["batch_size"]
    if cfg["correction"]["supervision"] != "acceleration-equal" or draws != 16:
        raise ValueError("Use the matched 16-draw acceleration correction studies.")
    pools = {arm: {} for arm in (*prior["random_controls"], FULL)}
    for arm, records in pools.items():
        for seed in seeds:
            archived = prior["random_sources"].get(arm, {}).get(str(seed))
            run = (Path(archived["checkpoint"]).parent if archived else
                   _completed_attempt(reference / FULL / f"seed-{seed}" / "train"))
            ev = _completed_attempt(reference / arm / f"seed-{seed}" / "stress")
            if run is None or ev is None:
                raise ValueError(f"Incomplete archived 16-draw control for {arm}, seed {seed}.")
            checkpoint = run / "final.zip"
            checksum = read_json(run / "checkpoint.json")["sha256"]
            train = read_json(run / "manifest.json")
            stats = read_json(run / "training_summary.json")
            if (read_json(run / "status.json")["state"] != "completed"
                    or train["versions"] != old["versions"] or train["seed"] != seed or train["arm"] != arm
                    or stats["steps"] or stats["optimizer_updates"] != cfg["distillation"]["updates"]
                    or stats["correction_draws"] != draws * stats["optimizer_updates"]
                    or read_json(ev / "manifest.json")["checkpoint_sha256"] != checksum
                    or file_hash(checkpoint) != checksum or (archived and checksum != archived["sha256"])):
                raise ValueError(f"Archived training or evaluation differs: {run}.")
            records[str(seed)] = {"checkpoint": str(checkpoint), "sha256": checksum, "training_git_sha": train["git_sha"]}
    targets = {}
    for arm, records in pools.items():
        if arm == FULL:
            folder = reference / FULL / "targets"
            hashes = prior["target_hashes"]
        else:
            folder = Path(next(iter(records.values()))["checkpoint"]).parents[3] / "targets"
            meta = prior["random_controls"][arm]
            hashes = {"targets.npz": meta["targets_sha256"], "rows.json": meta["rows_sha256"]}
        if any(file_hash(folder / name) != value for name, value in hashes.items()):
            raise ValueError(f"The archived correction data have changed: {folder}.")
        targets[arm] = {"folder": str(folder), "hashes": hashes}
    catalog = prior["catalog"]
    scenes = serialize_catalog({"stress": make_stress_holdout(catalog, stress_seed, stress_count)})["stress"]
    used = {row["seed"] for row in prior["evaluation_catalog"]}
    for path in reference.parent.rglob("manifest.json"):
        used.update(row["seed"] for row in read_json(path).get("evaluation_catalog", ()))
    if used & {row["seed"] for row in scenes}:
        raise ValueError("Use a new pressure catalog with no overlap with earlier evaluations.")
    design = {
        "training_config": cfg, "teacher_data": prior["teacher_data"], "catalog": catalog,
        "steps_per_scene": prior["steps_per_scene"], "student_seeds": seeds, "evaluation_catalog": scenes,
        "stress_seed": stress_seed, "sources": pools, "targets": targets, "random_arms": list(prior["random_controls"]),
        "source_protocol_sha256": digest, "full_pool": prior["full_pool"],
        "baseline_draws_per_batch": draws, "increased_draws_per_batch": EXTRA_DRAWS_BATCH,
        "ordinary_rows_per_batch": cfg["distillation"]["batch_size"] - draws, "correction_loss_mass": draws,
        "primary": "effect_of_more_draws_in_full_pool_minus_effect_in_random_subsets",
        "evaluation_device": "cpu", "new_online_training_decisions": 0,
    }
    meta = manifest(design, seeds, cfg["sac"]["device"], allow_dirty)
    if meta["versions"] != old["versions"]:
        raise ValueError("Use the archived BC training runtime.")
    output = new_output(output)
    write_json(output / "protocol.json", meta)
    return output / "protocol.json"


def high_arm(arm):
    return f"{arm}-more-draws"


def _train_more(suite, design, meta):
    catalog = {key: [Scene(**row) for row in rows] for key, rows in design["catalog"].items()}
    dataset = Path(design["teacher_data"]["collection"]) / "trajectories.npz"
    if file_hash(dataset) != design["teacher_data"]["dataset_sha256"]:
        raise ValueError("The frozen teacher dataset changed.")
    updates = design["training_config"]["distillation"]["updates"]
    draws = design["increased_draws_per_batch"]
    for arm, target in design["targets"].items():
        folder = Path(target["folder"])
        if any(file_hash(folder / name) != digest for name, digest in target["hashes"].items()):
            raise ValueError(f"Frozen correction targets changed: {folder}.")
        weights = read_json(folder / "weights.json")["sampling_weights"] if arm == FULL else None
        for seed in design["student_seeds"]:
            group = high_arm(arm)
            identity = {"arm": group, "seed": seed, "protocol_sha256": meta["protocol_sha256"]}
            parent = suite / group / f"seed-{seed}" / "train"
            output = _completed_attempt(parent)
            if output is None:
                output = _new_attempt(parent)
                write_json(output / "manifest.json", {**meta, **identity, "target_hashes": target["hashes"]})

                def train():
                    train_offline(design["training_config"], catalog, seed, output, dataset, design["steps_per_scene"],
                                  folder, validate=False, correction_sampling_weights=weights,
                                  correction_draws_per_batch=draws)
                    write_json(output / "checkpoint.json", {"sha256": file_hash(output / "final.zip")})

                run_with_status(output, train)
                print(f"{group} seed {seed}: offline training complete.", flush=True)
            recorded = read_json(output / "manifest.json")
            stats = read_json(output / "training_summary.json")
            if (any(recorded[key] != value for key, value in identity.items()) or stats["steps"]
                    or stats["optimizer_updates"] != updates or stats["correction_draws"] != draws * updates
                    or stats["correction_batch_size"] != design["correction_loss_mass"]):
                raise ValueError(f"Unexpected high-draw training settings: {output}.")
            yield group, seed, output / "final.zip", read_json(output / "checkpoint.json")["sha256"]


def _exposure_report(design, episodes):
    seeds = design["student_seeds"]
    indicators = {arm: _hard_indicators(rows, seeds) for arm, rows in episodes.items()}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(design["evaluation_catalog"])
    a = rng.integers(len(seeds), size=(BOOTSTRAP_REPETITIONS, len(seeds), 1))
    b = rng.integers(n, size=(BOOTSTRAP_REPETITIONS, 1, n))
    comparisons = {}
    averages = {}
    for metric in ("success_rate", "missed_merge_rate", "pre_merge_timeout_rate", "collision_rate"):
        low_full = indicators[FULL][metric].astype(float)
        high_full = indicators[high_arm(FULL)][metric].astype(float)
        low_random = np.mean([indicators[arm][metric] for arm in design["random_arms"]], axis=0)
        high_random = np.mean([indicators[high_arm(arm)][metric] for arm in design["random_arms"]], axis=0)
        averages[metric] = {"random_16": float(low_random.mean()), "random_72": float(high_random.mean())}
        full_effect = high_full - low_full
        random_effect = high_random - low_random
        effects = {
            "full_more_minus_baseline": full_effect, "random_more_minus_baseline": random_effect,
            "interaction": full_effect - random_effect,
            "full_minus_random_at_16": low_full - low_random, "full_minus_random_at_72": high_full - high_random,
        }
        comparisons[metric] = {
            label: {
                "difference_pp": float(100 * diff.mean()),
                "per_seed_pp": (100 * diff.mean(axis=1)).tolist(),
                "exploratory_95_interval_pp": (100 * np.quantile(diff[a, b].mean(axis=(1, 2)), [0.025, 0.975])).tolist(),
            }
            for label, diff in effects.items()
        }
    return {
        "stress_seed": design["stress_seed"], "scenes": n, "student_seeds": seeds,
        "groups": {arm: summarize([row for rows in by_seed.values() for row in rows])
                   for arm, by_seed in episodes.items()},
        "random_averages": averages, "paired": comparisons, "new_online_training_decisions": 0,
        "bootstrap": {"axes": ["student_seed", "scene"], "seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPETITIONS},
    }


def _target_similarity(design):
    def arrays(arm):
        folder = Path(design["targets"][arm]["folder"])
        rows = read_json(folder / "rows.json")
        with np.load(folder / "targets.npz", allow_pickle=False) as data:
            return rows, data["observations"], data["actions"][:, 0]

    full_rows, full_obs, full_actions = arrays(FULL)

    def key(row):
        return row["pilot_seed"], row["scene_id"], row["decision"]

    results = {}
    for arm in design["random_arms"]:
        rows, obs, actions = arrays(arm)
        sampled = {key(row) for row in rows}
        added = np.array([i for i, row in enumerate(full_rows) if key(row) not in sampled], dtype=np.intp)
        full_scenes = np.array([row["scene_id"] for row in full_rows])
        subset_scenes = np.array([row["scene_id"] for row in rows])
        other_scene = full_scenes[added, None] != subset_scenes[None, :]
        distance = np.linalg.norm(full_obs[added, None, :] - obs[None, :, :], axis=-1)
        nearest = np.where(other_scene, distance, np.inf).argmin(axis=1)
        matched = other_scene[np.arange(len(added)), nearest]
        truth, label = full_actions[added[matched]], actions[nearest[matched]]
        pair_errors = np.abs(full_actions[added, None] - actions[None, :])[other_scene]
        results[arm] = {
            "added_rows": len(added), "nearest_rows_in_different_scenes": int(matched.sum()),
            "same_acceleration_sign_fraction": float((np.sign(truth) == np.sign(label)).mean()) if len(truth) else None,
            "median_absolute_acceleration_difference": float(np.median(np.abs(truth - label))) if len(truth) else None,
            "all_cross_scene_pairs_median_difference": float(np.median(pair_errors)) if len(pair_errors) else None,
        }
    return {
        "method": "Nearest normalized observation by Euclidean distance in the archived random subset, excluding the same scenario.",
        "results": results,
    }


def run_exposure(suite, workers, allow_dirty):
    path = suite / "protocol.json"
    frozen = read_json(path)
    design = frozen["config"]
    meta = manifest({"suite": str(suite), "workers": workers}, design["student_seeds"],
                    design["training_config"]["sac"]["device"], allow_dirty)
    if any(meta[k] != frozen[k] for k in ("git_sha", "git_status", "versions")):
        raise ValueError("Run the experiment at the frozen commit and runtime.")
    meta["protocol_sha256"] = file_hash(path)
    jobs = [(arm, int(seed), Path(source["checkpoint"]), source["sha256"])
            for arm, by_seed in design["sources"].items() for seed, source in by_seed.items()]
    if not 1 <= workers <= 2 * len(jobs):
        raise ValueError("Use a worker count between one and the total number of evaluations.")
    torch.set_num_threads(1)
    jobs.extend(_train_more(suite, design, meta))
    episodes = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for future in as_completed([
            executor.submit(_eval_job, suite, design, {**meta, "evaluation_device": "cpu"}, *job) for job in jobs
        ]):
            arm, seed, rows = future.result()
            episodes.setdefault(arm, {})[seed] = rows
    write_json(suite / "report.json", {
        **_exposure_report(design, episodes), "target_similarity": _target_similarity(design), "manifest": meta,
    })
    return suite / "report.json"

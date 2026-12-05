"""Test the full eligible acceleration-target pool at the original BC budget."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from .catalog import make_stress_holdout, serialize_catalog
from .correction_targets import (
    clip_targets, correction_replay_clips, matched_full_pool_weights, write_correction_targets,
)
from .distillation import train_offline
from .distillation_report import _hard_indicators
from .environment import OBSERVATION_FIELDS
from .evaluation import summarize
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .screening_ablation import _eval_job
from .warm_start import _completed_attempt, _new_attempt, file_hash


FULL = "full-pool"
BOOTSTRAP_SEED = 104731
BOOTSTRAP_REPETITIONS = 10000


def freeze_coverage(reference, seeds, stress_seed, stress_count, output, allow_dirty):
    protocol_path = reference / "protocol.json"
    frozen = read_json(protocol_path)
    report = read_json(reference / "report.json")
    prior = frozen["config"]
    if report["manifest"]["protocol_sha256"] != file_hash(protocol_path):
        raise ValueError("The archived screening report does not match its protocol.")
    seeds = sorted(seeds or prior["student_seeds"])
    if len(seeds) != len(set(seeds)) or not set(seeds) <= set(prior["student_seeds"]):
        raise ValueError("Use distinct student seeds with completed archived random controls.")
    config, catalog = prior["training_config"], prior["catalog"]
    data = prior["teacher_data"]
    data_path = Path(data["collection"])
    dataset_hash = file_hash(data_path / "trajectories.npz")
    if dataset_hash != data["dataset_sha256"] or read_json(data_path / "scenes.json") != catalog:
        raise ValueError("The frozen teacher dataset or its catalog has changed.")
    clips, replays = correction_replay_clips(
        [Path(row["directory"]) for row in prior["replays"]], read_json(data_path / "manifest.json"),
        dataset_hash, catalog["train"], include_unselected=True,
    )
    rows = clip_targets(clips)
    selected = [clip for clip in clips if clip.selected]
    if (replays != prior["replays"] or len(clips) != prior["pool"]["candidate_clips"]
            or len(selected) != prior["pool"]["selected_clips"]):
        raise ValueError("The full candidate pool differs from the screening study.")
    weights = matched_full_pool_weights(clips)
    expected_rows = Counter(clip.pilot_seed for clip in selected for _ in clip.steps)
    random_sources = {}
    for arm, targets in prior["random_controls"].items():
        folder = reference / arm / "targets"
        controls = read_json(folder / "rows.json")
        if (file_hash(folder / "targets.npz") != targets["targets_sha256"]
                or file_hash(folder / "rows.json") != targets["rows_sha256"]
                or Counter(row["pilot_seed"] for row in controls) != expected_rows):
            raise ValueError(f"The random control dataset differs: {folder}.")
        random_sources[arm] = {}
        for seed in seeds:
            parent = reference / arm / f"seed-{seed}"
            train = _completed_attempt(parent / "train")
            evaluation = _completed_attempt(parent / "stress")
            if train is None or evaluation is None:
                raise ValueError(f"The random control is incomplete: {parent}.")
            checkpoint = train / "final.zip"
            digest = read_json(train / "checkpoint.json")["sha256"]
            meta = read_json(train / "manifest.json")
            summary = read_json(train / "training_summary.json")
            if (meta["protocol_sha256"] != report["manifest"]["protocol_sha256"]
                    or meta["targets_sha256"] != targets["targets_sha256"] or meta["seed"] != seed
                    or meta["arm"] != arm or meta["versions"] != frozen["versions"]
                    or summary["steps"] != 0 or summary["optimizer_updates"] != config["distillation"]["updates"]
                    or digest != file_hash(checkpoint)
                    or digest != read_json(evaluation / "manifest.json")["checkpoint_sha256"]):
                raise ValueError(f"Archived random BC training differs: {train}.")
            random_sources[arm][str(seed)] = {
                "checkpoint": str(checkpoint), "sha256": digest, "training_git_sha": meta["git_sha"],
            }
    evaluation = serialize_catalog({"stress": make_stress_holdout(catalog, stress_seed, stress_count)})["stress"]
    seen = {row["seed"] for row in prior["evaluation_catalog"]}
    # A fresh catalog must also exclude previously viewed pressure evaluations.
    for path in reference.parent.rglob("manifest.json"):
        seen.update(row["seed"] for row in read_json(path).get("evaluation_catalog", ()))
    if seen & {row["seed"] for row in evaluation}:
        raise ValueError("The proposed stress catalog overlaps archived evaluation scenarios.")
    weighted_sources = Counter()
    for (seed, _, _), weight in zip(rows, weights, strict=True):
        weighted_sources[seed] += weight
    design = {
        "training_config": config, "catalog": catalog, "teacher_data": data, "steps_per_scene": prior["steps_per_scene"],
        "student_seeds": seeds, "evaluation_catalog": evaluation, "stress_seed": stress_seed,
        "random_controls": prior["random_controls"], "random_sources": random_sources,
        "source_protocol_sha256": file_hash(protocol_path), "archived_costs": prior["archived_costs"],
        "archived_random_rows_by_source_seed": expected_rows, "full_integer_weight_by_source_seed": weighted_sources,
        "full_pool": {"clips": len(clips), "rows": len(rows), "unique_scenes": len({clip.scene_id for clip in clips})},
        "primary": "full_pool_minus_average_random", "evaluation_device": "cpu", "new_online_training_decisions": 0,
    }
    meta = manifest(design, seeds, config["sac"]["device"], allow_dirty)
    if meta["versions"] != frozen["versions"]:
        raise ValueError("Use the same training runtime as the archived BC controls.")
    output = new_output(output)
    targets = new_output(output / FULL / "targets")

    def export():
        write_correction_targets(targets, rows, OBSERVATION_FIELDS)
        write_json(targets / "weights.json", {"sampling_weights": weights})

    run_with_status(targets, export)
    design["target_hashes"] = {name: file_hash(targets / name) for name in ("targets.npz", "rows.json", "weights.json")}
    write_json(output / "protocol.json", meta)
    return output / "protocol.json"


def _train_full(suite, design, meta):
    catalog = {split: [Scene(**row) for row in rows] for split, rows in design["catalog"].items()}
    dataset = Path(design["teacher_data"]["collection"]) / "trajectories.npz"
    targets = suite / FULL / "targets"
    if (file_hash(dataset) != design["teacher_data"]["dataset_sha256"]
            or any(file_hash(targets / name) != digest for name, digest in design["target_hashes"].items())):
        raise ValueError("Frozen full-pool inputs changed.")
    weights = read_json(targets / "weights.json")["sampling_weights"]
    config = design["training_config"]
    for seed in design["student_seeds"]:
        parent = suite / FULL / f"seed-{seed}" / "train"
        identity = {"arm": FULL, "seed": seed, "protocol_sha256": meta["protocol_sha256"]}
        output = _completed_attempt(parent)
        if output is None:
            output = _new_attempt(parent)
            write_json(output / "manifest.json", {**meta, **identity, "target_hashes": design["target_hashes"]})

            def train():
                train_offline(config, catalog, seed, output, dataset, design["steps_per_scene"], targets,
                              validate=False, correction_sampling_weights=weights)
                write_json(output / "checkpoint.json", {"sha256": file_hash(output / "final.zip")})

            run_with_status(output, train)
            print(f"{FULL} seed {seed}: offline training complete.", flush=True)
        recorded = read_json(output / "manifest.json")
        summary = read_json(output / "training_summary.json")
        if (any(recorded[key] != value for key, value in identity.items())
                or summary["steps"] or summary["optimizer_updates"] != config["distillation"]["updates"]
                or summary["correction_dataset_rows"] != len(weights)):
            raise ValueError(f"Unexpected full-pool training budget or provenance: {output}.")
        yield FULL, seed, output / "final.zip", read_json(output / "checkpoint.json")["sha256"]


def _report(design, episodes):
    seeds = design["student_seeds"]
    indicators = {arm: _hard_indicators(rows, seeds) for arm, rows in episodes.items()}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(design["evaluation_catalog"])
    a = rng.integers(len(seeds), size=(BOOTSTRAP_REPETITIONS, len(seeds), 1))
    b = rng.integers(n, size=(BOOTSTRAP_REPETITIONS, 1, n))
    comparisons = {}
    for metric in ("success_rate", "missed_merge_rate", "pre_merge_timeout_rate", "collision_rate"):
        actual = indicators[FULL][metric].astype(float)
        controls = {arm: indicators[arm][metric] for arm in design["random_controls"]}
        controls["random_average"] = np.mean(list(controls.values()), axis=0)
        comparisons[metric] = {}
        for arm, anchor in controls.items():
            diff = actual - anchor
            comparisons[metric][arm] = {
                "full_minus_control_pp": float(100 * diff.mean()),
                "per_student_seed_pp": (100 * diff.mean(axis=1)).tolist(),
                "exploratory_95_interval_pp": (100 * np.quantile(diff[a, b].mean(axis=(1, 2)), [0.025, 0.975])).tolist(),
            }
    return {
        "stress_seed": design["stress_seed"], "student_seeds": seeds, "scenarios": n, "full_pool": design["full_pool"],
        "groups": {arm: summarize([row for rows in by_seed.values() for row in rows])
                   for arm, by_seed in episodes.items()},
        "full_minus_control": comparisons, "new_online_training_decisions": 0,
        "bootstrap": {"axes": ["student_seed", "scene"], "seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPETITIONS},
        "random_average_scope": "The mean of two fixed data draws within each student seed and traffic scene.",
        "archived_preparation_costs": design["archived_costs"],
    }


def run_coverage(suite, workers, allow_dirty):
    path = suite / "protocol.json"
    frozen = read_json(path)
    design = frozen["config"]
    meta = manifest({"suite": str(suite), "workers": workers}, design["student_seeds"],
                    design["training_config"]["sac"]["device"], allow_dirty)
    if any(meta[key] != frozen[key] for key in ("git_sha", "git_status", "versions")):
        raise ValueError("Use the frozen coverage suite commit and runtime.")
    meta["protocol_sha256"] = file_hash(path)
    jobs = [(arm, int(seed), Path(source["checkpoint"]), source["sha256"])
            for arm, by_seed in design["random_sources"].items() for seed, source in by_seed.items()]
    if not 1 <= workers <= len(jobs) + len(design["student_seeds"]):
        raise ValueError("Use a worker count between one and the number of evaluation jobs.")
    torch.set_num_threads(1)
    jobs.extend(_train_full(suite, design, meta))
    episodes = {}
    evaluation_meta = {**meta, "evaluation_device": "cpu"}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_eval_job, suite, design, evaluation_meta, *job) for job in jobs]
        for future in as_completed(futures):
            arm, seed, rows = future.result()
            episodes.setdefault(arm, {})[seed] = rows
    write_json(suite / "report.json", {**_report(design, episodes), "manifest": meta})
    return suite / "report.json"

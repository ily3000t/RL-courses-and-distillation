"""Compare ordinary-Hard BC students from matched timing and PLR teachers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
import torch

from .catalog import make_stress_holdout
from .distillation import student_config, train_offline
from .environment import OBSERVATION_FIELDS, EnvConfig, MergeEnv
from .evaluation import OUTCOMES, evaluate, summarize
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import DEMAND, Scene
from .teacher_data import collect_trajectories
from .timing_placebo import CANDIDATE, paired
from .timing_replication import completed
from .timing_stage1 import FINAL, SEEDS, STUDENT_STEPS, recorded_scenes, trained_checkpoints
from .warm_start import file_hash

TEACHERS = {"timing_teacher": "timing_bc", "plr_teacher": "plr_bc"}
DIRECT = "direct_sac"
ARMS = (*TEACHERS, *TEACHERS.values(), DIRECT)
HARD_SEED = 202612117
HARD_COUNT = 96
COLLECTION_SEED = 104730
STEPS_PER_SCENE = 64
SMALL_PARAMETERS = 5058
TEACHER_PARAMETERS = 18306
MINIMUM_GAIN_PP = 3


def archives(archive, aligned, cfg):
    direct = archive / "stage1-small-sac-curriculum-v1"
    protocol = read_json(direct / "protocol.json")["config"]
    report = read_json(direct / "report.json")
    if (report["protocol_sha256"] != file_hash(direct / "protocol.json")
            or protocol["training_seeds"] != list(SEEDS)
            or protocol["scene_catalog"] != cfg["catalog"]
            or protocol["student_config"]["environment"] != cfg["stage1"]["environment"]):
        raise ValueError("The archived direct SAC uses a different evaluation setup.")
    refs = {arm: {} for arm in (*TEACHERS, DIRECT)}
    for seed in SEEDS:
        tag = str(seed)
        location = aligned / CANDIDATE / f"seed-{seed}" / "result.json"
        result = read_json(location)
        ledger_path = Path(result["training"])
        if (file_hash(ledger_path) != result["training_sha256"]
                or file_hash(Path(result["evaluation"])) != result["sha256"]):
            raise ValueError(f"Aligned timing evidence changed: {location}.")
        timing = trained_checkpoints(ledger_path.parent, cfg)[FINAL]
        plr = cfg["archives"]["plr"][tag]["checkpoints"][FINAL]
        entry = report["runs"]["uniform"][tag]
        source = Path(entry["training"])
        meta_path = source / "manifest.json"
        meta = read_json(meta_path)
        if (read_json(source / "status.json")["state"] != "completed"
                or read_json(source / "training_summary.json")["steps"] != STUDENT_STEPS
                or read_json(source / "scenes.json") != cfg["catalog"]
                or meta["git_status"] or meta["git_sha"] != entry["training_git_sha"]
                or meta["config"]["environment"] != cfg["stage1"]["environment"]
                or meta["config"]["sac"]["policy_kwargs"]["net_arch"] != [64, 64]
                or meta["observation_fields"] != list(OBSERVATION_FIELDS)
                or meta["seed"] != seed or meta["scratch_scene_sampling"] != "uniform"
                or file_hash(source / "best.zip") != entry["checkpoint_sha256"]):
            raise ValueError(f"Invalid archived scratch SAC: {source}.")
        checkpoint = source / FINAL
        refs["timing_teacher"][tag] = {**timing, "training_sha256": result["training_sha256"]}
        refs["plr_teacher"][tag] = {**plr, "training_sha256": cfg["archives"]["plr"][tag]["manifest_sha256"]}
        refs[DIRECT][tag] = {"path": str(checkpoint), "sha256": file_hash(checkpoint), "steps": STUDENT_STEPS,
                             "training_sha256": file_hash(meta_path)}
        for arm in refs:
            ref = refs[arm][tag]
            if ref["steps"] != STUDENT_STEPS or file_hash(Path(ref["path"])) != ref["sha256"]:
                raise ValueError(f"The frozen final checkpoint changed: {arm}, {seed}.")
    return refs


def freeze(archive, aligned, settings_path):
    stage1, _ = completed(aligned)
    checkpoints = archives(archive, aligned, stage1)
    settings = read_json(settings_path)
    if settings["net_arch"] != [64, 64] or settings["updates"] != 2000 or settings["batch_size"] != 256:
        raise ValueError("Use the historical 64x64 BC with 2,000 updates of 256 samples.")
    sources = (
        aligned / "protocol.json", aligned / "report.json",
        archive / "stage1-small-sac-curriculum-v1" / "protocol.json",
        archive / "stage1-small-sac-curriculum-v1" / "report.json",
        archive / "stage2-warm-start-budget-v1" / "protocol.json",
        archive / "stage3-small-policy-compare-v1" / "protocol.json",
    )
    reserved = [row for path in sources for row in recorded_scenes(read_json(path))]
    original = stage1["catalog"]
    draw = make_stress_holdout({**original, "previous": reserved}, HARD_SEED, HARD_COUNT)
    hard = [asdict(replace(scene, demand_vph=DEMAND["hard"])) for scene in draw]
    return {
        "seeds": list(SEEDS), "arms": list(ARMS), "checkpoints": checkpoints, "catalog": original,
        "environment": stage1["stage1"]["environment"],
        "student": student_config(stage1["stage1"], settings, "bc", "cpu"),
        "hard_holdout": hard, "hard_catalog_seed": HARD_SEED, "demand_vph": DEMAND["hard"],
        "collection_seeds": {str(s): COLLECTION_SEED + i for i, s in enumerate(SEEDS)},
        "steps_per_scene": STEPS_PER_SCENE, "collection_mode": "truncate",
        "timing_calibration_steps_per_teacher": stage1["calibration_steps"],
        "primary": ["timing_bc", "plr_bc"], "minimum_gain_pp": MINIMUM_GAIN_PP,
        "teacher_selection": "Use all archived final checkpoints at 120,000 decisions.",
        "student_selection": "Use the fixed final checkpoint at 2,000 BC updates.",
        "student_device": "cpu", "evaluation_device": "cpu",
        "references": {str(path): file_hash(path) for path in (*sources, settings_path)},
    }


def actor_parameters(model):
    actor = model.actor
    return sum(parameter.numel() for layer in (actor.features_extractor, actor.latent_pi, actor.mu)
               for parameter in layer.parameters())


def load_policy(ref, expected_parameters, device):
    path = Path(ref["path"])
    if file_hash(path) != ref["sha256"]:
        raise ValueError(f"Checkpoint changed: {path}.")
    model = SAC.load(path, device=device)
    if model.num_timesteps != ref["steps"] or actor_parameters(model) != expected_parameters:
        raise ValueError(f"Unexpected model size or decision count: {path}.")
    return model


def attempt(folder, label, receipt):
    paths = sorted(folder.glob(label + "-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    completed_path = next((p for p in reversed(paths) if (p / receipt).is_file()), None)
    if completed_path:
        return completed_path
    index = int(paths[-1].name.rsplit("-", 1)[-1]) + 1 if paths else 1
    return new_output(folder / f"{label}-{index}")


def fit_bc(folder, cfg, teacher, ref, seed, env_config):
    collection = attempt(folder, "collection", "collection_summary.json")
    train_scenes = [Scene(**row) for row in cfg["catalog"]["train"]]
    quota = cfg["steps_per_scene"]
    noise_seed = cfg["collection_seeds"][str(seed)]
    source = {"checkpoint_sha256": ref["sha256"], "collection_seed": noise_seed}
    summary_path = collection / "collection_summary.json"
    if not summary_path.is_file():
        write_json(collection / "source.json", source)
        with MergeEnv(collection, env_config) as env:
            collect_trajectories(teacher, env, train_scenes, noise_seed, quota, collection, cfg["collection_mode"])
    summary = read_json(summary_path)
    dataset = collection / "trajectories.npz"
    rows = quota * len(train_scenes)
    if (file_hash(dataset) != summary["dataset_sha256"] or read_json(collection / "source.json") != source
            or summary["decision_steps"] != rows or summary["rollout_decision_steps"] != rows):
        raise ValueError(f"Teacher collection quota or provenance changed: {collection}.")
    train = attempt(folder, "student", "checkpoint.json")
    final = train / FINAL
    checkpoint_path = train / "checkpoint.json"
    if not checkpoint_path.is_file():
        catalog = {"train": train_scenes}
        train_offline(cfg["student"], catalog, seed, train, dataset, quota, validate=False)
        write_json(checkpoint_path, {"path": str(final), "sha256": file_hash(final), "steps": 0,
                                     "dataset_sha256": summary["dataset_sha256"]})
    student_ref = read_json(checkpoint_path)
    work = read_json(train / "training_summary.json")
    settings = cfg["student"]["distillation"]
    if (student_ref["dataset_sha256"] != summary["dataset_sha256"] or work["steps"] != 0
            or work["optimizer_updates"] != settings["updates"] or work["batch_size"] != settings["batch_size"]
            or work["dataset_rows"] != rows):
        raise ValueError(f"Student budget or supervision changed: {train}.")
    student = load_policy(student_ref, SMALL_PARAMETERS, cfg["evaluation_device"])
    return student, {"collection_summary": str(summary_path), "summary_sha256": file_hash(summary_path),
                     "dataset": str(dataset), "dataset_sha256": summary["dataset_sha256"],
                     "student_checkpoint": student_ref, "training_summary": str(train / "training_summary.json"),
                     "training_sha256": file_hash(train / "training_summary.json")}


def job(root, arm, seed):
    cfg = read_json(root / "protocol.json")["config"]
    folder = root / arm / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "result.json"
    if result_path.is_file():
        return
    torch.set_num_threads(1)
    env_config = EnvConfig(**cfg["environment"])
    source = cfg["checkpoints"][arm][str(seed)]
    policy = load_policy(source, SMALL_PARAMETERS if arm == DIRECT else TEACHER_PARAMETERS, cfg["evaluation_device"])
    models = {arm: policy}
    evidence = {"source": source}
    if arm in TEACHERS:
        student, evidence["training"] = fit_bc(folder, cfg, policy, source, seed, env_config)
        models[TEACHERS[arm]] = student
    scenes = [Scene(**row) for row in cfg["hard_holdout"]]
    with MergeEnv(folder, env_config) as env:
        output = {key: evaluate(model, env, scenes)[1] for key, model in models.items()}
    path = folder / "episodes.json"
    write_json(path, output)
    write_json(result_path, {"evaluation_sha256": file_hash(path), **evidence})


def aggregate(root, cfg):
    seeds, scenes = cfg["seeds"], cfg["hard_holdout"]
    expected = [(s["scene_id"], s["seed"]) for s in scenes]
    arms = {arm: [] for arm in ARMS}
    costs = dict(archived_teacher_decisions=2 * len(seeds) * STUDENT_STEPS,
                 archived_direct_decisions=len(seeds) * STUDENT_STEPS,
                 allocated_timing_calibration_decisions=len(seeds) * cfg["timing_calibration_steps_per_teacher"],
                 new_teacher_rollout_decisions=0, new_student_online_decisions=0,
                 new_student_optimizer_updates=0, new_evaluation_decisions=0)
    provenance = {arm: {} for arm in (*TEACHERS, DIRECT)}
    for seed in seeds:
        for arm in (*TEACHERS, DIRECT):
            folder = root / arm / f"seed-{seed}"
            result = read_json(folder / "result.json")
            path = folder / "episodes.json"
            source = cfg["checkpoints"][arm][str(seed)]
            if (file_hash(path) != result["evaluation_sha256"] or result["source"] != source
                    or file_hash(Path(source["path"])) != source["sha256"]):
                raise ValueError(f"Archived policy or evaluation was modified: {folder}.")
            data = read_json(path)
            names = {arm, TEACHERS[arm]} if arm in TEACHERS else {arm}
            if set(data) != names:
                raise ValueError(f"Unexpected evaluation arms: {folder}.")
            for name, rows in data.items():
                if ([(r["scene_id"], r["scene_seed"]) for r in rows] != expected
                        or any(r["outcome"] not in OUTCOMES for r in rows)):
                    raise ValueError(f"Evaluation differs from the frozen Hard panel: {folder}.")
                arms[name].append(rows)
                costs["new_evaluation_decisions"] += sum(r["decisions"] for r in rows)
            if arm in TEACHERS:
                training = result["training"]
                student = training["student_checkpoint"]
                for name, digest in (("collection_summary", "summary_sha256"), ("dataset", "dataset_sha256"),
                                     ("training_summary", "training_sha256")):
                    if file_hash(Path(training[name])) != training[digest]:
                        raise ValueError(f"Student training evidence changed: {folder}.")
                if file_hash(Path(student["path"])) != student["sha256"]:
                    raise ValueError(f"Student checkpoint changed: {folder}.")
                costs["new_teacher_rollout_decisions"] += read_json(Path(training["collection_summary"]))["rollout_decision_steps"]
                costs["new_student_optimizer_updates"] += read_json(Path(training["training_summary"]))["optimizer_updates"]
            provenance[arm][seed] = result
    matrices = {arm: np.asarray([[int(row["outcome"] == "success") for row in batch] for batch in batches])
                for arm, batches in arms.items()}
    metrics = {arm: summarize([row for batch in batches for row in batch]) for arm, batches in arms.items()}
    contrasts = [
        tuple(cfg["primary"]), ("timing_teacher", "plr_teacher"),
        *((student, teacher) for teacher, student in TEACHERS.items()),
        *((student, DIRECT) for student in TEACHERS.values()),
    ]
    effects = {f"{a}_minus_{b}": paired(matrices, a, b, seeds, len(scenes)) for a, b in contrasts}
    primary = effects["_minus_".join(cfg["primary"])]
    return {
        "metrics": metrics, "paired": effects,
        "successes_by_seed": {arm: rows.sum(axis=1).tolist() for arm, rows in matrices.items()},
        "retention": {student: metrics[student]["success_rate"] / metrics[teacher]["success_rate"]
                      if metrics[teacher]["success_rate"] else None for teacher, student in TEACHERS.items()},
        "actor_parameters": {arm: TEACHER_PARAMETERS if arm in TEACHERS else SMALL_PARAMETERS for arm in ARMS},
        "timing_teacher_advantage_transferred": (
            primary["difference_pp"] >= cfg["minimum_gain_pp"] and primary["exploratory_95_pp"][0] > 0
            and metrics["timing_bc"]["collision_rate"] <= metrics["plr_bc"]["collision_rate"]),
        "provenance": provenance, "costs": costs, "protocol_sha256": file_hash(root / "protocol.json"),
    }


def run(args):
    root = args.output.resolve()
    if args.resume:
        frozen = read_json(root / "protocol.json")
        cfg = frozen["config"]
        current = manifest(cfg, cfg["seeds"], "cpu", False)
        if (any(current[key] != frozen[key] for key in ("git_sha", "versions"))
                or read_json(root / "status.json")["state"] != "failed"):
            raise ValueError("Resume a failed run in the same revision and environment.")
    else:
        cfg = freeze(args.archive.resolve(), args.aligned.resolve(), args.student_config.resolve())
        current = manifest(cfg, cfg["seeds"], "cpu", False)
        new_output(root)
        write_json(root / "protocol.json", current)

    def execute():
        if args.resume:
            index = len(list(root.glob("resume-*.json"))) + 1
            write_json(root / f"resume-{index}.json", current)
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            tasks = {executor.submit(job, root, arm, seed): (arm, seed)
                     for seed in cfg["seeds"] for arm in (*TEACHERS, DIRECT)}
            errors = []
            for done, task in enumerate(as_completed(tasks), 1):
                arm, seed = tasks[task]
                try:
                    task.result()
                except Exception as error:
                    errors.append(f"{arm} {seed}: {error}")
                    print(f"{done}/{len(tasks)} failed: {errors[-1]}", flush=True)
                else:
                    print(f"{done}/{len(tasks)} complete: {arm} {seed}", flush=True)
        if errors:
            raise RuntimeError(f"{len(errors)} tasks failed. First failure: {errors[0]}")
        write_json(root / "report.json", aggregate(root, cfg))

    run_with_status(root, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--aligned", type=Path, default=Path("runs/timing-stage1-aligned-v1"))
    parser.add_argument("--student-config", type=Path, default=Path("configs/distillation.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args)

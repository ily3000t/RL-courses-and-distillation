"""Test whether a frozen PLR teacher cuts the interaction cost of a small SAC."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .budgeted_student_training import DISTILL, METHODS, SCRATCH, WARM, charged_collection, train_budgeted
from .catalog import make_stress_holdout
from .environment import EnvConfig, MergeEnv
from .evaluation import OUTCOMES, evaluate, summarize
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import DEMAND, Scene
from .timing_hard_distillation import SMALL_PARAMETERS, attempt, load_policy
from .timing_placebo import paired
from .timing_replication import completed
from .timing_stage1 import SEEDS, recorded_scenes
from .warm_start import file_hash

TOTAL_BUDGETS = (10_000, 20_000, 30_000)
HARD_SEED = 202612120
HARD_COUNT = 96
TARGET_SUCCESS = 0.85
MINIMUM_GAIN_PP = 3


def freeze(source):
    cfg, report = completed(source)
    if cfg["seeds"] != list(SEEDS) or cfg["student"]["sac"]["policy_kwargs"]["net_arch"] != [64, 64]:
        raise ValueError("Expected the five-seed ordinary Hard comparison with a 64x64 student.")
    refs = {}
    collection_steps = cfg["steps_per_scene"] * len(cfg["catalog"]["train"])
    settings = cfg["student"]["distillation"]
    for seed in SEEDS:
        tag = str(seed)
        folder = source / "plr_teacher" / f"seed-{seed}"
        result = read_json(folder / "result.json")
        evidence = result["training"]
        teacher = cfg["checkpoints"]["plr_teacher"][tag]
        bc = evidence["student_checkpoint"]
        collection = Path(evidence["collection_summary"])
        summary = read_json(collection)
        work = read_json(Path(evidence["training_summary"]))
        noise = read_json(collection.parent / "source.json")
        if (result != report["provenance"]["plr_teacher"][tag] or result["source"] != teacher
                or noise != {"checkpoint_sha256": teacher["sha256"], "collection_seed": cfg["collection_seeds"][tag]}
                or any(file_hash(Path(evidence[name])) != evidence[digest] for name, digest in (
                    ("collection_summary", "summary_sha256"), ("dataset", "dataset_sha256"),
                    ("training_summary", "training_sha256")))
                or any(file_hash(Path(cp["path"])) != cp["sha256"] for cp in (teacher, bc))
                or bc["steps"] != 0 or bc["dataset_sha256"] != evidence["dataset_sha256"]
                or summary["rollout_decision_steps"] != collection_steps or summary["decision_steps"] != collection_steps
                or summary["dataset_sha256"] != evidence["dataset_sha256"]
                or work["optimizer_updates"] != settings["updates"] or work["dataset_rows"] != collection_steps):
            raise ValueError(f"PLR and BC inputs differ from the archived comparison for seed {seed}.")
        refs[tag] = {
            "teacher": teacher,
            "bc": {"checkpoint": bc["path"], "checkpoint_sha256": bc["sha256"]},
            "collection_sha256": evidence["summary_sha256"], "dataset_sha256": evidence["dataset_sha256"],
            "bc_training_sha256": evidence["training_sha256"],
        }
    if collection_steps != 9_216 or collection_steps >= TOTAL_BUDGETS[0]:
        raise ValueError("The archived demonstration cost differs from the planned budget.")
    paths = [source / "protocol.json", source / "report.json", *map(Path, cfg["references"])]
    reserved = [row for path in paths for row in recorded_scenes(read_json(path))]
    draw = make_stress_holdout({**cfg["catalog"], "prior": reserved}, HARD_SEED, HARD_COUNT)
    return {
        "methods": list(METHODS), "seeds": list(SEEDS), "total_budgets": list(TOTAL_BUDGETS),
        "catalog": cfg["catalog"], "online": cfg["student"], "references_by_seed": refs,
        "references": {str(path): file_hash(path) for path in paths},
        "hard_holdout": [asdict(replace(scene, demand_vph=DEMAND["hard"])) for scene in draw],
        "hard_catalog_seed": HARD_SEED, "demand_vph": DEMAND["hard"],
        "demonstration_decisions": collection_steps, "bc_updates": settings["updates"],
        "student_distill": {"rollout_steps": 1024, "epochs": 4, "batch_size": 256},
        "threshold_success": TARGET_SUCCESS, "minimum_gain_pp": MINIMUM_GAIN_PP,
        "primary": [DISTILL, SCRATCH], "primary_total_budget": TOTAL_BUDGETS[-1],
        "checkpoint_rule": "Evaluate all fixed allocations with no validation feedback during training.",
        "collection_accounting": "Charge archived demonstration decisions to each warm arm. Report new decisions separately.",
        "advance_rule": "At the primary budget require a gain of at least 3 pp, positive crossed 95% lower bound, and no collision increase against scratch. Report observed target crossings separately.",
    }


def training_records(folder, cfg, arm):
    ledger = read_json(folder / "training.json")
    snapshots = read_json(folder / "checkpoints.json")
    charge = charged_collection(cfg, arm)
    budgets = cfg["total_budgets"]
    final = budgets[-1] - charge
    expected_sac = 0 if arm == DISTILL else max(0, final - cfg["online"]["sac"]["learning_starts"])
    if ([r["step"] + charge for r in snapshots] != budgets or ledger["simulator_budget"] != budgets[-1]
            or ledger["online_decisions"] != final or ledger["charged_initial_demonstrations"] != charge
            or ledger["actor_parameters"] != SMALL_PARAMETERS or ledger["sac_updates"] != expected_sac
            or ledger["adaptation_teacher_queries"] != (final if arm == DISTILL else 0)
            or ledger["fresh_initial_demonstrations"] != 0):
        raise ValueError(f"Training differed from the frozen budget or update mode: {folder}.")
    for row in snapshots:
        if file_hash(folder / row["checkpoint"]) != row["sha256"]:
            raise ValueError(f"Budget checkpoint changed in {folder}.")
    return ledger, snapshots


def job(root, arm, seed):
    cfg = read_json(root / "protocol.json")["config"]
    folder = root / arm / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "result.json"
    if result.is_file():
        return
    trained = attempt(folder, "train", "training.json")
    if not (trained / "training.json").is_file():
        train_budgeted(cfg, arm, seed, trained)
    _, snapshots = training_records(trained, cfg, arm)
    scenes = [Scene(**row) for row in cfg["hard_holdout"]]
    torch.set_num_threads(1)
    output = {}
    with MergeEnv(folder, EnvConfig(**cfg["online"]["environment"])) as env:
        for point in snapshots:
            checkpoint = {"path": str(trained / point["checkpoint"]), "sha256": point["sha256"], "steps": point["step"]}
            policy = load_policy(checkpoint, SMALL_PARAMETERS, "cpu")
            total = point["step"] + charged_collection(cfg, arm)
            output[total] = evaluate(policy, env, scenes)[1]
    path = folder / "evaluation.json"
    write_json(path, output)
    write_json(result, {
        "attempt": trained.name, "training_sha256": file_hash(trained / "training.json"),
        "checkpoints_sha256": file_hash(trained / "checkpoints.json"), "evaluation_sha256": file_hash(path),
    })


def aggregate(root, cfg):
    seeds, budgets = cfg["seeds"], cfg["total_budgets"]
    scenes = [(r["scene_id"], r["seed"]) for r in cfg["hard_holdout"]]
    rows = {str(total): {arm: [] for arm in METHODS} for total in budgets}
    costs = {arm: {"fresh_training_decisions": 0, "charged_initial_demonstrations": 0,
                   "adaptation_teacher_queries": 0, "sac_updates": 0, "distillation_actor_updates": 0,
                   "evaluation_decisions": 0} for arm in METHODS}
    provenance = {arm: {} for arm in METHODS}
    for arm in METHODS:
        for seed in seeds:
            folder = root / arm / f"seed-{seed}"
            ref = read_json(folder / "result.json")
            train = folder / ref["attempt"]
            path = folder / "evaluation.json"
            if any(file_hash(p) != ref[k] for p, k in (
                    (train / "training.json", "training_sha256"), (train / "checkpoints.json", "checkpoints_sha256"),
                    (path, "evaluation_sha256"))):
                raise ValueError(f"Worker records changed in {folder}.")
            ledger, _ = training_records(train, cfg, arm)
            for key in ("charged_initial_demonstrations", "adaptation_teacher_queries",
                        "sac_updates", "distillation_actor_updates"):
                costs[arm][key] += ledger[key]
            costs[arm]["fresh_training_decisions"] += ledger["online_decisions"]
            episodes = read_json(path)
            if set(episodes) != set(rows):
                raise ValueError(f"Missing evaluation checkpoints: {folder}.")
            for budget, batch in episodes.items():
                if ([(r["scene_id"], r["scene_seed"]) for r in batch] != scenes
                        or any(r["outcome"] not in OUTCOMES for r in batch)):
                    raise ValueError(f"Unexpected Hard scene records: {folder}.")
                rows[budget][arm].append(batch)
                costs[arm]["evaluation_decisions"] += sum(r["decisions"] for r in batch)
            provenance[arm][seed] = ref

    points = {}
    first = dict.fromkeys(METHODS)
    contrasts = ((DISTILL, SCRATCH), (DISTILL, WARM), (WARM, SCRATCH))
    for budget, groups in rows.items():
        matrices = {arm: np.asarray([[int(r["outcome"] == "success") for r in batch] for batch in batches])
                    for arm, batches in groups.items()}
        metrics = {arm: summarize([r for batch in batches for r in batch]) for arm, batches in groups.items()}
        for arm, m in metrics.items():
            if first[arm] is None and m["success_rate"] >= cfg["threshold_success"] and m["collision_rate"] == 0:
                first[arm] = int(budget)
        points[budget] = {
            "metrics": metrics,
            "paired": {f"{a}_minus_{b}": paired(matrices, a, b, seeds, len(scenes)) for a, b in contrasts},
            "successes_by_seed": {arm: m.sum(axis=1).tolist() for arm, m in matrices.items()},
        }
    final = points[str(cfg["primary_total_budget"])]
    primary = final["paired"]["_minus_".join(cfg["primary"])]
    gate = {
        "minimum_gain": primary["difference_pp"] >= cfg["minimum_gain_pp"],
        "positive_lower_bound": primary["exploratory_95_pp"][0] > 0,
        "no_collision_increase": final["metrics"][DISTILL]["collision_rate"] <= final["metrics"][SCRATCH]["collision_rate"],
    }
    return {
        "points": points, "primary_gate": gate, "supports_student_distillation": all(gate.values()),
        "first_observed_budget_at_target": first, "costs": costs, "provenance": provenance,
        "unique_archived_demonstration_decisions": len(seeds) * cfg["demonstration_decisions"],
        "unique_archived_teacher_training_decisions": sum(v["teacher"]["steps"] for v in cfg["references_by_seed"].values()),
        "protocol_sha256": file_hash(root / "protocol.json"),
    }


def run(args):
    root = args.output.resolve()
    if args.resume:
        frozen = read_json(root / "protocol.json")
        cfg = frozen["config"]
        meta = manifest(cfg, cfg["seeds"], "cpu", False)
        if (any(meta[k] != frozen[k] for k in ("git_sha", "versions"))
                or read_json(root / "status.json")["state"] != "failed"):
            raise ValueError("Resume a failed run in the same committed revision and environment.")
    else:
        cfg = freeze(args.source.resolve())
        meta = manifest(cfg, cfg["seeds"], "cpu", False)
        new_output(root)
        write_json(root / "protocol.json", meta)

    def execute():
        if args.resume:
            index = len(list(root.glob("resume-*.json"))) + 1
            write_json(root / f"resume-{index}.json", meta)
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = {executor.submit(job, root, arm, seed): (arm, seed)
                    for seed in cfg["seeds"] for arm in METHODS}
            errors = []
            for done, future in enumerate(as_completed(jobs), 1):
                arm, seed = jobs[future]
                try:
                    future.result()
                except Exception as error:
                    errors.append(f"{arm} {seed}: {error}")
                    print(f"{done}/{len(jobs)} failed: {errors[-1]}", flush=True)
                else:
                    print(f"{done}/{len(jobs)} complete: {arm} {seed}", flush=True)
        if errors:
            raise RuntimeError(f"{len(errors)} tasks failed. First failure: {errors[0]}")
        write_json(root / "report.json", aggregate(root, cfg))

    run_with_status(root, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/timing-hard-distill-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 15:
        parser.error("Use between 1 and 15 worker processes.")
    run(args)

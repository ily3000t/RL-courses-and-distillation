"""Compare the timing edit against the archived 128x128, 120k SAC baselines."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from stable_baselines3 import SAC
import torch

from .catalog import make_stress_holdout
from .environment import EnvConfig, MergeEnv
from .evaluation import OUTCOMES, evaluate, summarize
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .timing_placebo import CANDIDATE, paired
from .timing_replication import completed
from .timing_stage1_training import COST_CHECKPOINT, train_family
from .timing_train import FAMILY_ORIGINAL
from .warm_start import file_hash

SEEDS = (42, 43, 44, 45, 46)
STRESS_SEED = 202612115
STRESS_COUNT = 96
STUDENT_STEPS = 120_000
SAMPLING_STEPS = 500
MINIMUM_GAIN_PP = 3
FAMILIES = (CANDIDATE, FAMILY_ORIGINAL)
LEGACY = {
    **{method: "stage1-baselines-v1" for method in ("uniform", "plr", "hard", "fixed", "shuffled")},
    "merge-failure": "stage1-merge-curriculum-dev-v1",
    "merge-reference-weighted": "stage1-merge-weighted-only-dev-v1",
}
FINAL = "final.zip"
BEST = "best.zip"
CHECKPOINTS = (FINAL, BEST)
ENV_KEYS = ("python", "torch", "cuda_compiled", "cuda_device", "numpy", "gymnasium",
            "stable-baselines3", "traci", "sumolib", "sumo")


def archived_controls(archive):
    refs = {method: {} for method in LEGACY}
    anchor = archive / LEGACY["merge-failure"] / "merge-failure" / "seed-42" / "train"
    config = read_json(anchor / "manifest.json")["config"]
    catalog = read_json(anchor / "scenes.json")
    common = {key: config[key] for key in ("environment", "budget", "sac", "scenarios")}
    versions = None
    for method, suite in LEGACY.items():
        for seed in SEEDS:
            folder = archive / suite / method / f"seed-{seed}" / "train"
            meta = read_json(folder / "manifest.json")
            ledger = read_json(folder / "training_summary.json")
            version = {key: meta["versions"][key] for key in ENV_KEYS}
            if versions is None:
                versions = version
            if (read_json(folder / "status.json")["state"] != "completed"
                    or meta["git_status"] or meta["seed"] != seed or meta["config"]["method"] != method
                    or any(meta["config"][key] != val for key, val in common.items())
                    or ledger["steps"] != STUDENT_STEPS or version != versions
                    or read_json(folder / "scenes.json") != catalog):
                raise ValueError(f"Archived stage-one configuration differs in {folder}.")
            best_steps = read_json(folder / "best.json")["step"]
            checkpoints = {
                name: {"path": str(folder / name), "sha256": file_hash(folder / name), "steps": steps}
                for name, steps in ((FINAL, STUDENT_STEPS), (BEST, best_steps))
            }
            stress_meta = folder.parent / "stress" / "manifest.json"
            if stress_meta.is_file():
                stress = read_json(stress_meta)
                if (Path(stress["checkpoint"]).name == BEST
                        and stress["checkpoint_sha256"] != checkpoints[BEST]["sha256"]):
                    raise ValueError(f"The archived best checkpoint changed in {folder}.")
            refs[method][str(seed)] = {
                "git_sha": meta["git_sha"], "manifest_sha256": file_hash(folder / "manifest.json"),
                "scene_manifest_sha256": file_hash(folder / "scenes.json"), "checkpoints": checkpoints,
            }
    return {**common, "merge_curriculum": config["merge_curriculum"]}, catalog, versions, refs


def recorded_scenes(value):
    if isinstance(value, dict):
        if "scene_id" in value and isinstance(value.get("seed"), int):
            yield value
        for child in value.values():
            yield from recorded_scenes(child)
    elif isinstance(value, list):
        for child in value:
            yield from recorded_scenes(child)


def freeze(archive, bank_source, replication):
    stage1, catalog, versions, archives = archived_controls(archive)
    original, report = completed(bank_source)
    recent, _ = completed(replication)
    bank_path = bank_source / "bank" / "bank.json"
    bank = read_json(bank_path)
    digest = file_hash(bank_path)
    if (digest != report["calibrated_bank_sha256"] or digest != recent["bank_sha256"]
            or bank["calibration_sha256"] != file_hash(bank_path.with_name("calibration.json"))
            or original["base_train"] != catalog["train"]
            or any(f["parent"] not in catalog["train"] for f in bank["families"])
            or stage1["sac"]["policy_kwargs"]["net_arch"] != [128, 128]
            or stage1["sac"]["device"] != "cuda"
            or stage1["budget"] != {"block_steps": 10_000, "blocks_per_difficulty": 4}):
        raise ValueError("Expected the archived calibrated bank and legacy stage-one protocol.")
    pinned = (
        archive / "stage1-merge-weighting-holdout-v1" / "freeze.json",
        archive / "stage2-warm-start-budget-v1" / "protocol.json",
        archive / "stage3-small-policy-compare-v1" / "protocol.json",
        bank_source / "protocol.json", bank_source / "report.json",
        replication / "protocol.json", replication / "report.json",
        bank_source.parent / "timing-placebo-v1" / "protocol.json",
    )
    reserved = [row for path in pinned for row in recorded_scenes(read_json(path))]
    stress = make_stress_holdout({**catalog, "previous": reserved}, STRESS_SEED, STRESS_COUNT)
    return {
        "stage1": stage1, "catalog": catalog, "reference_versions": versions, "archives": archives,
        "seeds": list(SEEDS), "families": list(FAMILIES),
        "bank": str(bank_path), "bank_sha256": digest, "calibration_steps": bank["cost"]["decisions"],
        "student_steps": STUDENT_STEPS, "sampling_steps": SAMPLING_STEPS,
        "equal_cost_steps": STUDENT_STEPS - bank["cost"]["decisions"],
        "stress_seed": STRESS_SEED, "minimum_gain_pp": MINIMUM_GAIN_PP,
        "references": {str(path): file_hash(path) for path in pinned},
        "evaluation_device": "cpu",
        "panels": {"hard": [s for s in catalog["test"] if s["difficulty"] == "hard"],
                   "stress": [asdict(scene) for scene in stress]},
        "primary": [CANDIDATE, FAMILY_ORIGINAL],
        "teacher_references": ["merge-failure", "plr", "merge-reference-weighted"],
        "criteria": "Stress gain >= 3 pp and crossed paired 95% lower > 0, with no observed collision increase.",
    }


def fingerprint(cfg):
    current = manifest(cfg, cfg["seeds"], cfg["stage1"]["sac"]["device"], False)
    for key, value in cfg["reference_versions"].items():
        if current["versions"][key] != value:
            raise ValueError(f"Training environment differs from the archived controls: {key}.")
    return current


def trained_checkpoints(folder, cfg):
    ledger = read_json(folder / "training.json")
    exposure = ledger["exposure"]
    if (ledger["student_steps"] != cfg["student_steps"]
            or ledger["allocated_calibration_decisions"] != cfg["calibration_steps"]
            or ledger["optimizer_updates"] != cfg["student_steps"] - cfg["stage1"]["sac"]["learning_starts"]
            or sum(exposure[k] for k in ("family_steps", "normal_steps")) != cfg["student_steps"]
            or sum(ledger["steps_by_difficulty"].values()) != cfg["student_steps"]
            or set(ledger["checkpoints"]) != {FINAL, BEST, COST_CHECKPOINT}):
        raise ValueError(f"Training ledger does not match the frozen protocol in {folder}.")
    return {key: {**val, "path": str(folder / key)} for key, val in ledger["checkpoints"].items()}


def evaluate_checkpoints(folder, cfg, checkpoints):
    env_config = EnvConfig(**cfg["stage1"]["environment"])
    panels = {key: [Scene(**r) for r in rows] for key, rows in cfg["panels"].items()}
    torch.set_num_threads(1)
    output = {}
    with MergeEnv(folder, env_config) as env:
        for name, ref in checkpoints.items():
            path = Path(ref["path"])
            if file_hash(path) != ref["sha256"]:
                raise ValueError(f"Checkpoint hash changed: {path}.")
            policy = SAC.load(path, device=cfg["evaluation_device"])
            if policy.num_timesteps != ref["steps"]:
                raise ValueError(f"Unexpected number of training steps in {path}.")
            output[name] = {panel: evaluate(policy, env, scenes)[1] for panel, scenes in panels.items()}
    write_json(folder / "evaluation.json", output)


def job(root, method, seed):
    cfg = read_json(root / "protocol.json")["config"]
    folder = root / method / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "result.json"
    if result.is_file():
        return
    if method in FAMILIES:
        attempts = sorted(folder.glob("attempt-*"), key=lambda p: int(p.name.split("-")[-1]))
        attempt = next((p for p in reversed(attempts) if (p / "training.json").is_file()), None)
        if attempt is None:
            number = int(attempts[-1].name.split("-")[-1]) + 1 if attempts else 1
            attempt = folder / f"attempt-{number}"
            bank_path = root / "bank.json"
            if file_hash(bank_path) != cfg["bank_sha256"]:
                raise ValueError("Local calibration bank has changed.")
            train_family(cfg, read_json(bank_path), method, seed, attempt)
        folder = attempt
        checkpoints = trained_checkpoints(folder, cfg)
    else:
        checkpoints = cfg["archives"][method][str(seed)]["checkpoints"]
    evaluate_checkpoints(folder, cfg, checkpoints)
    write_json(result, {
        "evaluation": str(folder / "evaluation.json"),
        "sha256": file_hash(folder / "evaluation.json"),
        "training": str(folder / "training.json") if method in FAMILIES else None,
        "training_sha256": file_hash(folder / "training.json") if method in FAMILIES else None,
    })


def collect(root, cfg):
    methods = (*FAMILIES, *LEGACY)
    results = {}
    costs = {"student_decisions": 0, "allocated_calibration_decisions": 0,
             "validation_decisions": 0, "evaluation_decisions": 0}
    training = {method: {} for method in FAMILIES}
    for method in methods:
        for seed in cfg["seeds"]:
            ref = read_json(root / method / f"seed-{seed}" / "result.json")
            evaluation = Path(ref["evaluation"])
            if file_hash(evaluation) != ref["sha256"]:
                raise ValueError(f"Evaluation changed: {evaluation}.")
            if method in FAMILIES:
                ledger_path = Path(ref["training"])
                if file_hash(ledger_path) != ref["training_sha256"]:
                    raise ValueError(f"Training metadata changed: {ledger_path}.")
                ledger = read_json(ledger_path)
                checkpoints = trained_checkpoints(ledger_path.parent, cfg)
                training[method][seed] = ledger
                for key in ("student_decisions", "allocated_calibration_decisions", "validation_decisions"):
                    costs[key] += ledger["student_steps" if key == "student_decisions" else key]
            else:
                checkpoints = cfg["archives"][method][str(seed)]["checkpoints"]
            if any(file_hash(Path(v["path"])) != v["sha256"] for v in checkpoints.values()):
                raise ValueError(f"Checkpoint changed after evaluation: {method} {seed}.")
            rows = read_json(evaluation)
            if set(rows) != set(checkpoints):
                raise ValueError(f"Evaluation is missing a checkpoint: {evaluation}.")
            for split in rows.values():
                if set(split) != set(cfg["panels"]):
                    raise ValueError(f"Evaluation is missing a scenario panel: {evaluation}.")
                for panel, records in split.items():
                    if ([(r["scene_id"], r["scene_seed"]) for r in records]
                            != [(s["scene_id"], s["seed"]) for s in cfg["panels"][panel]]
                            or any(r["outcome"] not in OUTCOMES for r in records)):
                        raise ValueError(f"Scenario records differ from the frozen panel: {evaluation}.")
                    costs["evaluation_decisions"] += sum(r["decisions"] for r in records)
            results[method, seed] = rows
    return results, costs, training


def aggregate(root, cfg):
    results, costs, training = collect(root, cfg)
    methods, seeds = (*FAMILIES, *LEGACY), cfg["seeds"]
    panels = {}
    pairs = [(CANDIDATE, arm) for arm in methods if arm != CANDIDATE]
    for panel, scenes in cfg["panels"].items():
        panels[panel] = {}
        for kind in (*CHECKPOINTS, COST_CHECKPOINT):
            if kind == COST_CHECKPOINT:
                keys = {CANDIDATE: kind, FAMILY_ORIGINAL: kind, "merge-failure": FINAL}
                contrasts = [(CANDIDATE, FAMILY_ORIGINAL), (CANDIDATE, "merge-failure")]
            else:
                keys = dict.fromkeys(methods, kind)
                contrasts = pairs
            groups = {arm: [results[arm, seed][checkpoint][panel] for seed in seeds]
                      for arm, checkpoint in keys.items()}
            matrices = {m: np.asarray([[int(row["outcome"] == "success") for row in batch]
                                       for batch in batches]) for m, batches in groups.items()}
            panels[panel][kind] = {
                "metrics": {m: summarize([row for batch in v for row in batch]) for m, v in groups.items()},
                "paired": {f"{a}_minus_{b}": paired(matrices, a, b, seeds, len(scenes))
                           for a, b in contrasts},
                "successes_by_seed": {m: v.sum(axis=1).tolist() for m, v in matrices.items()},
            }
    final = panels["stress"][FINAL]
    cost = panels["stress"][COST_CHECKPOINT]

    def criterion(data, control):
        effect = data["paired"][f"{CANDIDATE}_minus_{control}"]
        metrics = data["metrics"]
        return {
            "minimum_gain": effect["difference_pp"] >= cfg["minimum_gain_pp"],
            "positive_lower_bound": effect["exploratory_95_pp"][0] > 0,
            "no_collision_increase": metrics[CANDIDATE]["collision_rate"] <= metrics[control]["collision_rate"],
        }

    gate = {"equal_training_family": criterion(final, FAMILY_ORIGINAL),
            "equal_total_failure": criterion(cost, "merge-failure")}
    gate.update({f"equal_training_{m}": criterion(final, m) for m in cfg["teacher_references"]})
    return {"panels": panels, "gate": gate,
            "supports_timing_edit": all(gate["equal_training_family"].values()),
            "supports_teacher_confirmation": all(all(tests.values()) for tests in gate.values()),
            "cost": costs, "training": training, "protocol_sha256": file_hash(root / "protocol.json")}


def run(args):
    root = args.output.resolve()
    if args.resume:
        frozen = read_json(root / "protocol.json")
        cfg = frozen["config"]
        current = fingerprint(cfg)
        if (any(current[key] != frozen[key] for key in ("git_sha", "versions"))
                or read_json(root / "status.json")["state"] != "failed"):
            raise ValueError("Resume a failed run with the same revision and environment.")
    else:
        cfg = freeze(args.archive.resolve(), args.bank_source.resolve(), args.prior_replication.resolve())
        current = fingerprint(cfg)
        new_output(root)
        write_json(root / "protocol.json", current)

    def execute():
        if args.resume:
            write_json(root / f"resume-{1 + len(list(root.glob('resume-*.json')))}.json", current)
        bank = root / "bank.json"
        if not bank.is_file():
            copyfile(cfg["bank"], bank)
        if file_hash(bank) != cfg["bank_sha256"]:
            raise ValueError("Copied calibration bank differs from the frozen input.")
        with (ProcessPoolExecutor(max_workers=args.train_workers) as trainers,
              ProcessPoolExecutor(max_workers=args.eval_workers) as evaluators):
            jobs = {trainers.submit(job, root, method, seed): (method, seed)
                    for seed in cfg["seeds"] for method in FAMILIES}
            jobs.update({evaluators.submit(job, root, method, seed): (method, seed)
                         for seed in cfg["seeds"] for method in LEGACY})
            errors = []
            for done, future in enumerate(as_completed(jobs), 1):
                method, seed = jobs[future]
                try:
                    future.result()
                except Exception as error:
                    errors.append(f"{method} {seed}: {error}")
                    print(f"{done}/{len(jobs)} failed: {errors[-1]}", flush=True)
                else:
                    print(f"{done}/{len(jobs)} complete: {method} {seed}", flush=True)
        if errors:
            raise RuntimeError(f"{len(errors)} jobs failed. First failure: {errors[0]}")
        write_json(root / "report.json", aggregate(root, cfg))

    run_with_status(root, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bank-source", type=Path, default=Path("runs/timing-train-v1"))
    parser.add_argument("--prior-replication", type=Path, default=Path("runs/timing-replication-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.train_workers, args.eval_workers) < 1:
        parser.error("Both worker counts must be positive.")
    run(args)

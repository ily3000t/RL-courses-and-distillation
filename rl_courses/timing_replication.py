"""Replicate the uniform timing edit on fresh policies and unedited traffic."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from .catalog import make_stress_holdout
from .evaluation import OUTCOMES, summarize
from .records import manifest, new_output, read_json, run_with_status, write_json
from .timing_placebo import CANDIDATE, paired
from .timing_train import BLOCK, BUDGET, FAMILY_ORIGINAL, evaluate_job, train_job
from .warm_start import file_hash

METHODS = (CANDIDATE, FAMILY_ORIGINAL, "failure")
SEEDS = tuple(range(3101, 3117))
STRESS_SEED = 202612114
SCENE_COUNT = 96
MINIMUM_GAIN_PP = 3


def completed(root):
    protocol = root / "protocol.json"
    report = root / "report.json"
    evidence = read_json(report)
    if (read_json(root / "status.json")["state"] != "completed"
            or file_hash(protocol) != evidence["protocol_sha256"]):
        raise ValueError(f"Expected a completed source experiment in {root}.")
    return read_json(protocol)["config"], evidence


def freeze(source, placebo, archive, probe):
    old, old_report = completed(source)
    control, _ = completed(placebo)
    bank_path = source / "bank" / "bank.json"
    bank = read_json(bank_path)
    bank_hash = file_hash(bank_path)
    if (old["train_budget"] != BUDGET or old["block_steps"] != BLOCK
            or bank_hash != old_report["calibrated_bank_sha256"]
            or bank_hash != control["bank_sha256"]
            or bank["calibration_sha256"] != file_hash(bank_path.with_name("calibration.json"))
            or control["source_protocol_sha256"] != file_hash(source / "protocol.json")
            or set(SEEDS).intersection((*old["seeds"], *control["seeds"]))):
        raise ValueError("Prior studies differ from the expected bank, seeds, or budget.")
    online_protocol = archive / "stage2-warm-start-budget-v1" / "protocol.json"
    small_protocol = archive / "stage3-small-policy-compare-v1" / "protocol.json"
    probe_protocol = probe / "protocol.json"
    online = read_json(online_protocol)["config"]
    if old["online"] != online["online"] or old["base_train"] != online["catalog"]["train"]:
        raise ValueError("Archived training configuration differs from the source study.")
    reserved = {
        **online["catalog"],
        **online["evaluation_catalogs"],
        "small_final": read_json(small_protocol)["config"]["evaluation_catalog"],
        "timing_probe": [f["parent"] for f in read_json(probe_protocol)["config"]["families"]],
        "timing_previous": old["panels"]["stress"],
        "timing_placebo": control["panels"]["stress"],
    }
    scenes = make_stress_holdout(reserved, STRESS_SEED, SCENE_COUNT)
    cost = bank["cost"]["decisions"]
    return {
        "methods": list(METHODS), "seeds": list(SEEDS),
        "source": str(source), "bank_sha256": bank_hash,
        "references": {str(p): file_hash(p) for p in (
            source / "protocol.json", source / "report.json", placebo / "protocol.json",
            placebo / "report.json", online_protocol, small_protocol, probe_protocol,
        )},
        "online": old["online"], "base_train": old["base_train"],
        "panels": {"stress": [asdict(s) for s in scenes]}, "stress_seed": STRESS_SEED,
        "block_steps": BLOCK, "decision_cap": BUDGET, "calibration_steps": cost,
        "shared_student_steps": BUDGET - cost,
        "checkpoint": "final.zip at each arm's fixed decision cap",
        "primary": f"{CANDIDATE}_minus_{FAMILY_ORIGINAL}",
        "minimum_gain_pp": MINIMUM_GAIN_PP,
        "advance": "Primary gain at least 3 pp, crossed paired 95% lower bound above zero, no increase in primary collision rate.",
        "cost_scope": "Charge the reused calibration in full to each family run; count new training and evaluation separately.",
    }


def verify_training(folder, method, cfg, ledger):
    family = method != "failure"
    steps = cfg["shared_student_steps"] if family else cfg["decision_cap"]
    cost = cfg["calibration_steps"] if family else 0
    block = cfg["block_steps"]
    family_steps = steps // (2 * block) * block + max(0, steps % (2 * block) - block) if family else 0
    exposure = ledger["exposure"]
    if (ledger["student_steps"] != steps or ledger["calibration_steps"] != cost
            or steps + cost != cfg["decision_cap"] or exposure["timing_steps"] != family_steps
            or exposure["normal_steps"] != steps - family_steps or exposure.get("adaptive_episodes", 0) != 0
            or file_hash(folder / "final.zip") != ledger["checkpoints"]["final.zip"]):
        raise ValueError(f"Unexpected training budget, exposure, or checkpoint in {folder}.")


def job(root, method, seed):
    cfg = read_json(root / "protocol.json")["config"]
    parent = root / method / f"seed-{seed}"
    parent.mkdir(parents=True, exist_ok=True)
    attempts = sorted(parent.glob("attempt-*"), key=lambda p: int(p.name.split("-")[-1]))
    folder = next((p for p in reversed(attempts) if (p / "training.json").is_file()), None)
    torch.set_num_threads(1)
    if folder is None:
        number = int(attempts[-1].name.split("-")[-1]) + 1 if attempts else 1
        folder = parent / f"attempt-{number}"
        spec = (root, method, seed, cfg["shared_student_steps"], cfg["bank_sha256"])
        train_job(spec, attempt=folder, final_only=True)
    trained = folder / "training.json"
    evaluated = folder / "evaluation.json"
    verify_training(folder, method, cfg, read_json(trained))
    if not evaluated.is_file():
        evaluate_job(folder, cfg, final_only=True)
    evidence = {"attempt": folder.name, "training_sha256": file_hash(trained),
                "evaluation_sha256": file_hash(evaluated)}
    result = parent / "result.json"
    if result.is_file() and read_json(result) != evidence:
        raise ValueError(f"Archived result changed in {parent}.")
    write_json(result, evidence)


def aggregate(root, cfg):
    methods, seeds = cfg["methods"], cfg["seeds"]
    scenes = [(r["scene_id"], r["seed"]) for r in cfg["panels"]["stress"]]
    by_method = {m: [] for m in methods}
    evidence = {m: {} for m in methods}
    training = {m: {} for m in methods}
    evaluation_decisions = 0
    for seed in seeds:
        for method in methods:
            parent = root / method / f"seed-{seed}"
            ref = read_json(parent / "result.json")
            folder = parent / ref["attempt"]
            trained = folder / "training.json"
            evaluated = folder / "evaluation.json"
            if (file_hash(trained) != ref["training_sha256"] or file_hash(evaluated) != ref["evaluation_sha256"]):
                raise ValueError(f"Worker output changed in {folder}.")
            ledger = read_json(trained)
            verify_training(folder, method, cfg, ledger)
            rows = read_json(evaluated)["final.zip"]["stress"]
            if ([(r["scene_id"], r["scene_seed"]) for r in rows] != scenes
                    or any(r["outcome"] not in OUTCOMES for r in rows)):
                raise ValueError(f"Evaluation differs from the frozen stress panel in {folder}.")
            by_method[method].append(rows)
            evidence[method][seed] = ref
            training[method][seed] = ledger
            evaluation_decisions += sum(r["decisions"] for r in rows)
    matrices = {method: np.array([[int(r["outcome"] == "success") for r in rows] for rows in batches])
                for method, batches in by_method.items()}
    metrics = {method: summarize([r for rows in batches for r in rows]) for method, batches in by_method.items()}
    comparisons = ((CANDIDATE, FAMILY_ORIGINAL), (CANDIDATE, "failure"), (FAMILY_ORIGINAL, "failure"))
    differences = {f"{a}_minus_{b}": paired(matrices, a, b, seeds, len(scenes)) for a, b in comparisons}
    primary = differences[cfg["primary"]]
    gates = {
        "minimum_gain": primary["difference_pp"] >= cfg["minimum_gain_pp"],
        "positive_lower_bound": primary["exploratory_95_pp"][0] > 0,
        "no_collision_increase": metrics[CANDIDATE]["collision_rate"] <= metrics[FAMILY_ORIGINAL]["collision_rate"],
    }
    return {
        "metrics": metrics, "paired": differences, "primary_gates": gates,
        "supports_timing_edit": all(gates.values()),
        "successes_by_seed": {m: x.sum(axis=1).tolist() for m, x in matrices.items()},
        "cost": {"student_decisions": sum(v["student_steps"] for arm in training.values() for v in arm.values()),
                 "allocated_calibration_decisions": sum(v["calibration_steps"] for arm in training.values() for v in arm.values()),
                 "evaluation_decisions": evaluation_decisions},
        "training": training, "evidence": evidence,
        "protocol_sha256": file_hash(root / "protocol.json"),
    }


def run(args):
    root = args.output.resolve()
    if args.resume:
        frozen = read_json(root / "protocol.json")
        cfg = frozen["config"]
        current = manifest(cfg, cfg["seeds"], "cpu", False)
        if any(current[key] != frozen[key] for key in ("git_sha", "versions")):
            raise ValueError("Resume requires the same committed revision and simulator environment.")
        if read_json(root / "status.json")["state"] != "failed":
            raise ValueError("Resume requires a failed run with no active workers.")
    else:
        cfg = freeze(args.source.resolve(), args.placebo.resolve(), args.archive.resolve(), args.probe.resolve())
        current = manifest(cfg, cfg["seeds"], "cpu", False)
        new_output(root)
        write_json(root / "protocol.json", current)

    def execute():
        if args.resume:
            attempt = len(list(root.glob("resume-*.json"))) + 1
            write_json(root / f"resume-{attempt}.json", current)
        bank = root / "bank" / "bank.json"
        if not bank.is_file():
            bank.parent.mkdir(exist_ok=True)
            copyfile(Path(cfg["source"]) / "bank" / "bank.json", bank)
        if file_hash(bank) != cfg["bank_sha256"]:
            raise ValueError("Local replication bank differs from the frozen bank.")
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            tasks = {executor.submit(job, root, method, seed): (method, seed)
                     for seed in cfg["seeds"] for method in cfg["methods"]}
            errors = []
            for done, task in enumerate(as_completed(tasks), 1):
                method, seed = tasks[task]
                try:
                    task.result()
                except Exception as error:
                    errors.append(f"{method} {seed}: {error}")
                    print(f"{done}/{len(tasks)} failed: {errors[-1]}", flush=True)
                else:
                    print(f"{done}/{len(tasks)} verified: {method} {seed}", flush=True)
        if errors:
            raise RuntimeError(f"{len(errors)} jobs failed. First failure: {errors[0]}")
        write_json(root / "report.json", aggregate(root, cfg))

    run_with_status(root, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/timing-train-v1"))
    parser.add_argument("--placebo", type=Path, default=Path("runs/timing-placebo-v1"))
    parser.add_argument("--probe", type=Path, default=Path("runs/timing-probe-v1"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("--workers must be positive")
    run(options)

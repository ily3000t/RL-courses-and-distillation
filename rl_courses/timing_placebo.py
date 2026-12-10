"""Isolate departure timing edits from exposure to the chosen scene families."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from stable_baselines3 import SAC

from .catalog import make_stress_holdout
from .environment import EnvConfig, MergeEnv
from .evaluation import OUTCOMES, evaluate, summarize
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .timing_train import BUDGET, BLOCK, BOOTSTRAP_SEED, FAMILY_ORIGINAL, train_job
from .warm_start import file_hash

CANDIDATE = "uniform_timing"
MATCHED = "failure_matched_student"
ARCHIVED = {CANDIDATE: (CANDIDATE, "final.zip"), "failure": ("failure", "final.zip"),
            MATCHED: ("failure", "matched-student.zip")}
STRESS_SEED = 202612113


def freeze(source):
    protocol_path = source / "protocol.json"
    old = read_json(protocol_path)["config"]
    report_path = source / "report.json"
    result = read_json(report_path)
    bank_path = source / "bank" / "bank.json"
    bank = read_json(bank_path)
    if (read_json(source / "status.json")["state"] != "completed"
            or result["protocol_sha256"] != file_hash(protocol_path)
            or result["calibrated_bank_sha256"] != file_hash(bank_path)
            or bank["calibration_sha256"] != file_hash(source / "bank" / "calibration.json")
            or old["train_budget"] != BUDGET or old["block_steps"] != BLOCK):
        raise ValueError("Expected a completed timing study with the original bank and budget.")
    protocol_hash = file_hash(protocol_path)
    refs = {}
    shared_steps = old["train_budget"] - bank["cost"]["decisions"]
    for seed in old["seeds"]:
        refs[str(seed)] = {}
        for label, (arm, checkpoint) in ARCHIVED.items():
            folder = source / arm / f"seed-{seed}"
            ledger = read_json(folder / "training.json")
            expected = result["training"][arm][str(seed)]
            if ledger != expected or file_hash(folder / checkpoint) != expected["checkpoints"][checkpoint]:
                raise ValueError("Archived training result changed.")
            evaluation = folder / "evaluation.json"
            if file_hash(evaluation) != result["evaluation_sha256"][arm][str(seed)]:
                raise ValueError("Archived evaluations changed.")
            if arm == CANDIDATE and (ledger["student_steps"] != shared_steps
                    or ledger["calibration_steps"] != bank["cost"]["decisions"]):
                raise ValueError("Uniform timing used a different budget.")
            refs[str(seed)][label] = {"checkpoint": str(folder / checkpoint),
                                      "checkpoint_sha256": expected["checkpoints"][checkpoint],
                                      "evaluation": str(evaluation),
                                      "evaluation_sha256": file_hash(evaluation),
                                      "student_steps": BUDGET if label == "failure" else shared_steps}
    previous_stress = old["panels"]["stress"]
    stress = make_stress_holdout({"train": old["base_train"], **old["panels"]}, STRESS_SEED, 96)
    return {"source": str(source), "source_protocol_sha256": protocol_hash, "source_report_sha256": file_hash(report_path),
            "bank_sha256": file_hash(bank_path), "online": old["online"], "seeds": old["seeds"],
            "base_train": old["base_train"], "refs": refs, "shared_student_steps": shared_steps,
            "calibration_steps": bank["cost"]["decisions"], "total_decision_cap": BUDGET,
            "panels": {"stress": [asdict(s) for s in stress], "previous_stress": previous_stress,
                       "hard": old["panels"]["hard"]},
            "fresh_stress_seed": STRESS_SEED, "minimum_gain_pp": 3, "bootstrap_seed": BOOTSTRAP_SEED,
            "comparison": "Uniform timing against original-only traffic in the same scene families.",
            "advance": "Fresh unedited stress gain >= 3 pp, >= 3 positive seeds, paired interval lower > 0, no increase in collisions.",
            "control": "Same family/variant draw streams as uniform timing; variant tags write the unedited route.",
            "cost": "Charge the archived shared bank in each family arm. Report new training and evaluation separately."}


def evaluate_archive(job):
    root, seed = job
    cfg = read_json(root / "protocol.json")["config"]
    folder = new_output(root / "archived" / f"seed-{seed}")
    torch.set_num_threads(1)
    scenes = [Scene(**s) for s in cfg["panels"]["stress"]]
    data = {}
    with MergeEnv(folder, EnvConfig(**cfg["online"]["environment"])) as env:
        for label, ref in cfg["refs"][str(seed)].items():
            model_path, evaluation_path = (Path(ref[name]) for name in ("checkpoint","evaluation"))
            if (file_hash(model_path) != ref["checkpoint_sha256"]
                    or file_hash(evaluation_path) != ref["evaluation_sha256"]):
                raise ValueError("Archived policy or evaluation changed.")
            model = SAC.load(model_path, device="cpu")
            if model.num_timesteps != ref["student_steps"]:
                raise ValueError("Archived model has different training steps.")
            _, rows = evaluate(model, env, scenes)
            old = read_json(evaluation_path)[model_path.name]
            data[label] = {"stress": rows, "previous_stress": old["stress"], "hard": old["hard"]}
    write_json(folder / "evaluation.json", data)
    print(f"Reevaluated archived controls for seed {seed}", flush=True)


def paired(matrices, left, right, seeds, scene_count):
    effect = matrices[left] - matrices[right]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    s = rng.integers(len(seeds), size=(10000, len(seeds), 1))
    t = rng.integers(scene_count, size=(10000, 1, scene_count))
    draws = effect[s, t].mean(axis=(1, 2))
    return {"difference_pp": 100 * float(effect.mean()),
            "exploratory_95_pp": (100 * np.quantile(draws,[.025,.975])).tolist(),
            "per_seed_net": effect.sum(axis=1).tolist(),
            "rescues": int((effect > 0).sum()), "losses": int((effect < 0).sum())}


def aggregate(root, cfg):
    groups = {k: {a: [] for a in (*ARCHIVED, FAMILY_ORIGINAL)} for k in cfg["panels"]}
    evaluations, train = {}, {}
    eval_decisions = 0
    for seed in cfg["seeds"]:
        participant = root / FAMILY_ORIGINAL / f"seed-{seed}"
        original = read_json(participant / "training.json")
        if (original["student_steps"] != cfg["shared_student_steps"]
                or original["calibration_steps"] != cfg["calibration_steps"]
                or original["exposure"]["adaptive_episodes"] != 0
                or file_hash(participant / "final.zip") != original["checkpoints"]["final.zip"]):
            raise ValueError("Unexpected original-family exposure or checkpoint.")
        source_folder = Path(cfg["source"]) / CANDIDATE / f"seed-{seed}"
        edited = read_json(source_folder / "training.json")
        for k in ("timing_steps","normal_steps"):
            if original["exposure"][k] != edited["exposure"][k]:
                raise ValueError("Family arms have different phase weights.")
        train[seed] = original
        old_file = root / "archived" / f"seed-{seed}" / "evaluation.json"
        new_file = participant / "evaluation.json"
        evaluations[seed] = {"archive": file_hash(old_file), "family_original": file_hash(new_file)}
        outputs = {**read_json(old_file), FAMILY_ORIGINAL: read_json(new_file)["final.zip"]}
        for arm, splits in outputs.items():
            for split, records in splits.items():
                if ([(r["scene_id"],r["scene_seed"]) for r in records]
                        != [(r["scene_id"],r["seed"]) for r in cfg["panels"][split]]
                        or any(r["outcome"] not in OUTCOMES for r in records)):
                    raise ValueError("Evaluation differs from the frozen matched panel.")
                groups[split][arm].append(records)
                if arm == FAMILY_ORIGINAL or split == "stress":
                    eval_decisions += sum(r["decisions"] for r in records)
    contrasts = ((CANDIDATE,FAMILY_ORIGINAL),(FAMILY_ORIGINAL,"failure"),(FAMILY_ORIGINAL,MATCHED),
                 (CANDIDATE,"failure"),(CANDIDATE,MATCHED))
    panels = {}
    for split, arms in groups.items():
        if any(len(rows) != len(cfg["seeds"]) for rows in arms.values()):
            raise ValueError("Unbalanced seed panel.")
        matrices = {arm:np.array([[int(r["outcome"] == "success") for r in rows] for rows in batches])
                    for arm,batches in arms.items()}
        panels[split] = {
            "metrics": {arm: summarize([r for row in batches for r in row]) for arm,batches in arms.items()},
            "paired": {f"{a}_minus_{b}": paired(matrices,a,b,cfg["seeds"],len(cfg["panels"][split]))
                       for a,b in contrasts},
        }
    primary = panels["stress"]["paired"][f"{CANDIDATE}_minus_{FAMILY_ORIGINAL}"]
    metrics = panels["stress"]["metrics"]
    proceed = (primary["difference_pp"] >= cfg["minimum_gain_pp"] and sum(n > 0 for n in primary["per_seed_net"]) >= 3
               and primary["exploratory_95_pp"][0] > 0
               and metrics[CANDIDATE]["collision_rate"] <= metrics[FAMILY_ORIGINAL]["collision_rate"])
    return {"panels": panels, "supports_timing_edit": proceed, "new_training": train,
            "new_evaluation_decisions": eval_decisions, "evaluation_sha256": evaluations,
            "protocol_sha256": file_hash(root / "protocol.json")}


def run(args):
    cfg = freeze(args.source.resolve())
    root = new_output(args.output)
    write_json(root / "protocol.json", manifest(cfg, cfg["seeds"], "cpu", False))

    def execute():
        bank = new_output(root / "bank")
        copyfile(Path(cfg["source"]) / "bank" / "bank.json", bank / "bank.json")
        if file_hash(bank / "bank.json") != cfg["bank_sha256"]:
            raise ValueError("Copied timing bank failed validation.")
        jobs = [(root,FAMILY_ORIGINAL,seed,cfg["shared_student_steps"],cfg["bank_sha256"]) for seed in cfg["seeds"]]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            learners = [executor.submit(train_job,job) for job in jobs]
            list(executor.map(evaluate_archive,[(root,seed) for seed in cfg["seeds"]]))
            for job in learners:
                job.result()
        write_json(root / "report.json", aggregate(root,cfg))

    run_with_status(root, execute)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    run(p.parse_args())

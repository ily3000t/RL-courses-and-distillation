"""Compare zero, half and full acceleration correction at identical training anchors."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from .catalog import make_stress_holdout
from .correction_replay import _branch, _student_episode, _terminal_outcome
from .correction_targets import write_correction_targets
from .environment import EnvConfig, MergeEnv, OBSERVATION_FIELDS
from .paired_study import checked_file, design
from .phase_sampling import PRIORITY_PHASES
from .records import ROOT, manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash


DOSES = ("zero", "half", "full")
ARMS = (*DOSES, "minimum", "permuted")
SEEDS = (42, 43, 44, 45, 46)
PERMUTATION_SEED = 104736
STRESS_SEED = 202612143


def minimum(outcomes):
    return next((i / 2 for i, arm in enumerate(DOSES) if outcomes[arm] == "success"), None)


def supervision(rows):
    eligible = [r for r in rows if r["minimum"] is not None]
    doses = np.asarray([r["minimum"] for r in eligible])
    shuffled = doses.copy()
    groups = defaultdict(list)
    for i, row in enumerate(eligible):
        groups[row["pilot"]].append(i)
    rng = np.random.default_rng(PERMUTATION_SEED)
    for indices in groups.values():
        order = rng.permutation(indices)
        shuffled[order] = doses[np.roll(order, 1)]
    samples = {arm: [] for arm in ARMS}
    for i, r in enumerate(eligible):
        base, teacher = r["pilot_action"], r["teacher_action"]
        for arm, weight in zip(ARMS, (0, .5, 1, doses[i], shuffled[i]), strict=True):
            action = [(1-weight)*base[0] + weight*teacher[0], base[1]]
            step = {"decision": r["decision"], "observation": r["observation"], "teacher_action": action}
            samples[arm].append((r["pilot"], r["scene_id"], step))
    return samples


def verified_anchors(source, teacher, env, scenes, horizon):
    folder = Path(source["directory"])
    meta = read_json(checked_file(folder / "manifest.json", source["manifest_sha256"]))["config"]
    if (meta["split"] != "train" or meta["intervention_steps"] != horizon or
            meta["environment"] != asdict(env.config)):
        raise ValueError("Archived probe protocol differs.")
    checkpoint = checked_file(Path(meta["student"]["checkpoint"]), source["student_checkpoint_sha256"])
    model = SAC.load(checkpoint, device="cpu")
    def pilot(obs):
        return model.predict(obs, deterministic=True)[0]
    with checked_file(folder / "branches.jsonl", source["branches_sha256"]).open(encoding="utf-8") as stream:
        archive = [r for r in map(json.loads, stream) if r["phase"] == PRIORITY_PHASES[0]]
    if len(archive) != len(scenes) or {r["scene_id"] for r in archive} != set(scenes):
        raise ValueError("Training anchors differ across pilots.")
    for record in archive:
        scene = scenes[record["scene_id"]]
        obs, actions, anchors, baseline = _student_episode(env, scene, pilot)
        anchor = anchors[PRIORITY_PHASES[0]]
        control = record["branches"]["student"]
        full = record["branches"]["acceleration"]
        if (scene.seed != record["scene_seed"] or anchor.state != record["anchor_state"]
                or anchor.decision != record["anchor_decision"]
                or obs[anchor.decision].tolist() != record["anchor_observation"]
                or not np.array_equal(actions[:anchor.decision], record["prefix_actions"])
                or baseline["decisions"] != control["decisions"] or _terminal_outcome(baseline) != control["terminal_outcome"]):
            raise ValueError("Training anchor replay diverged.")
        first = full["intervention"][0]
        if (teacher(obs[anchor.decision]).tolist() != first["teacher_action"]
                or actions[anchor.decision].tolist() != first["student_action"]):
            raise ValueError("Frozen action labels diverged at the anchor.")
        yield meta["student"]["seed"], scene, pilot, obs, actions, baseline, anchor, record


def pilot_probe(source, teacher, env, scenes, horizon):
    rows, cost = [], Counter()
    for seed, scene, pilot, obs, actions, baseline, anchor, record in verified_anchors(source, teacher, env, scenes, horizon):
        def half(observation):
            return .5 * pilot(observation) + .5 * teacher(observation)
        control = record["branches"]["student"]
        full = record["branches"]["acceleration"]
        first = full["intervention"][0]
        trial = _branch(env, scene, pilot, half, obs, actions, baseline, anchor, (True, False), horizon)
        outcomes = {"zero": control["terminal_outcome"], "half": trial["terminal_outcome"], "full": full["terminal_outcome"]}
        rows.append({"pilot": seed, "scene_id": scene.scene_id, "scene_seed": scene.seed,
                     "decision": anchor.decision, "observation": record["anchor_observation"],
                     "pilot_action": first["student_action"], "teacher_action": first["teacher_action"],
                     "outcomes": outcomes, "minimum": minimum(outcomes)})
        cost.update(baseline_decisions=len(actions), half_branch_decisions=trial["decisions"],
                    teacher_calls=trial["teacher_decisions"] + 1)
    return rows, cost


def prepare(archive, output):
    prior, frozen, _, _, parents, ordinary = design(read_json(ROOT / "configs/paired.json"), archive)
    reserved = {**prior["catalog"], "paired": [asdict(s) for group in parents.values() for s in group],
                "ordinary": [asdict(s) for s in ordinary], "previous_screening": prior["evaluation_catalog"]}
    reserved["label_controls"] = [asdict(s) for s in make_stress_holdout(reserved, 202612142, 96)]
    holdout = make_stress_holdout(reserved, STRESS_SEED, 96)
    protocol = {"archive": str(archive.resolve()), "seeds": SEEDS, "stress_seed": STRESS_SEED,
                "stress": [asdict(s) for s in holdout], "arms": ARMS, "permutation_seed": PERMUTATION_SEED,
                "cohort": "all hard training anchors; identical first observation; share all solvable anchors in every matched arm",
                "selection": "smallest of 0, 0.5, 1 producing success after 4 closed-loop decisions then pilot continuation",
                "gate": "retained baseline successes and nonzero rescues must each span at least two distinct training scenes",
                "primary": ["minimum vs half", "minimum vs full"], "primary_metrics": ["success", "pre_merge_timeout"],
                "selection_checkpoint": "final", "prior": prior["teacher_data"], "archive_cost": prior["archived_costs"],
                "replays": prior["replays"], "training": prior["training_config"], "steps_per_scene": prior["steps_per_scene"],
                "catalog": prior["catalog"], "versions_at_probe": frozen}
    write_json(output / "protocol.json", manifest(protocol, list(SEEDS), "cpu", False))
    model = SAC.load(checked_file(Path(prior["teacher_data"]["teacher"]["checkpoint"]),
                     prior["teacher_data"]["teacher"]["checkpoint_sha256"]), device="cpu")
    scenes = {r["scene_id"]: Scene(**r) for r in prior["catalog"]["train"] if r["difficulty"] == "hard"}
    rows, cost = [], Counter()
    with MergeEnv(output, EnvConfig(**frozen["environment"])) as env:
        for source in prior["replays"]:
            found, incurred = pilot_probe(source, lambda obs: model.predict(obs, deterministic=True)[0], env, scenes, 4)
            rows.extend(found)
            cost.update(incurred)
            print(f"Verified pilot {found[0]['pilot']}: {len(found)} anchors", flush=True)
    rows.sort(key=lambda r: (r["pilot"], r["scene_id"]))
    if [r["pilot"] for r in rows[::len(scenes)]] != list(SEEDS):
        raise ValueError("Probe pilot seeds differ from the protocol.")
    write_json(output / "anchors.json", rows)
    eligible = [r for r in rows if r["minimum"] is not None]
    retain = {r["scene_id"] for r in eligible if r["minimum"] == 0}
    rescue = {r["scene_id"] for r in eligible if r["minimum"] > 0}
    gate = min(len(retain), len(rescue)) >= 2
    digests = {}
    if gate:
        for arm, samples in supervision(rows).items():
            path = new_output(output / "targets" / arm)
            run_with_status(path, lambda: write_correction_targets(path, samples, OBSERVATION_FIELDS))
            digests[arm] = file_hash(path / "targets.npz")
    summary = {"anchors": len(rows), "distinct_scenes": len(scenes), "patterns_zero_half_full":
               dict(Counter("/".join(r["outcomes"][arm] for arm in DOSES) for r in rows)),
               "minimum_counts": dict(Counter(str(r["minimum"]) for r in rows)),
               "retained_scenes": len(retain), "rescued_scenes": len(rescue), "eligible_rows": len(eligible),
               "gate": gate, "additional_cost": dict(cost), "targets_sha256": digests,
               "anchors_sha256": file_hash(output / "anchors.json"), "protocol_sha256": file_hash(output / "protocol.json")}
    write_json(output / "probe_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = new_output(args.output)
    run_with_status(out, lambda: prepare(args.archive, out))

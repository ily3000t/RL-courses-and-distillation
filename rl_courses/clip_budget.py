"""Freeze equal-budget head and consecutive-state supervision from archived SUMO corrections."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .catalog import make_stress_holdout
from .correction_targets import write_correction_targets
from .dose_probe import SEEDS
from .environment import OBSERVATION_FIELDS
from .paired_study import checked_file, design
from .phase_sampling import PRIORITY_PHASES
from .records import ROOT, manifest, new_output, read_json, run_with_status, write_json
from .warm_start import file_hash


ARMS = ("first", "clip")
DRAW_SEED = 104737
STRESS_SEED = 202612144


def allocate(groups, anchors, first):
    """Replace slots within each rescue stratum, retaining the ordinary and protected slots."""
    rng = np.random.default_rng(DRAW_SEED)
    selected = dict(first)
    for key in sorted(groups):
        pool = sorted(groups[key])
        order = [pool[i] for i in rng.permutation(len(pool))]
        for start in range(0, len(order), 4):
            slots = order[start:start + 4]
            donor = slots[0]
            for offset, slot in enumerate(slots):
                selected[slot] = (*donor, anchors[donor][offset])
    return {"first": [first[k] for k in sorted(first)], "clip": [selected[k] for k in sorted(first)]}


def make_targets(protocol, duration_rows, dose_rows):
    first, clips, strata, visited = {}, {}, defaultdict(list), set()
    expected = {(seed, r["scene_id"]) for seed in SEEDS for r in protocol["catalog"]["train"]
                if r["difficulty"] == "hard"}
    def index(rows):
        mapping = {(r["pilot"], r["scene_id"]): r for r in rows}
        if len(rows) != len(mapping) or set(mapping) != expected:
            raise ValueError("Incomplete or duplicated training anchors.")
        return mapping
    dose, duration = index(dose_rows), index(duration_rows)
    for source in protocol["replays"]:
        folder = Path(source["directory"])
        cfg = read_json(checked_file(folder / "manifest.json", source["manifest_sha256"]))["config"]
        pilot = cfg["student"]["seed"]
        if cfg["split"] != "train" or cfg["intervention_steps"] != 4:
            raise ValueError("Expected four-decision training replay.")
        with checked_file(folder / "branches.jsonl", source["branches_sha256"]).open(encoding="utf-8") as stream:
            for record in map(json.loads, stream):
                if record["phase"] != PRIORITY_PHASES[0]:
                    continue
                key = (pilot, record["scene_id"])
                old, trial = dose[key], duration[key]
                full = record["branches"]["acceleration"]
                baseline = record["branches"]["student"]["terminal_outcome"]
                if (key in visited or old["decision"] != trial["anchor_decision"] or old["decision"] != record["anchor_decision"]
                        or old["observation"] != record["anchor_observation"]
                        or old["scene_seed"] != record["scene_seed"] or trial["scene_seed"] != old["scene_seed"]
                        or baseline != old["outcomes"]["zero"] or baseline != trial["zero"]
                        or full["terminal_outcome"] != trial["four"]["full"] or full["terminal_outcome"] != old["outcomes"]["full"]):
                    raise ValueError("Archived scene, decision or terminal outcome changed.")
                visited.add(key)
                if baseline == "success":
                    first[key] = (*key, {"decision": old["decision"], "observation": old["observation"],
                                         "teacher_action": old["pilot_action"]})
                    continue
                if full["terminal_outcome"] != "success":
                    continue
                steps = full["intervention"]
                if (len(steps) != 4 or steps[0]["observation"] != old["observation"]
                        or steps[0]["student_action"] != old["pilot_action"]
                        or steps[0]["teacher_action"] != old["teacher_action"] or full["teacher_channels"] != [True, False]):
                    raise ValueError("Rescued clip has an unexpected duration or anchor action.")
                for offset, step in enumerate(steps):
                    if (step["decision"] != old["decision"] + offset
                            or step["applied_action"] != [step["teacher_action"][0], step["student_action"][1]]):
                        raise ValueError("Archived correction differs from full acceleration supervision.")
                clips[key] = [{**s, "teacher_action": s["applied_action"]} for s in steps]
                first[key] = (*key, clips[key][0])
                strata[pilot, trial["one"]["full"] == "success"].append(key)
    if visited != expected or not clips:
        raise ValueError("Replay coverage differs from the frozen pilot catalog.")
    arms = allocate(strata, clips, first)
    counts = {}
    for arm, samples in arms.items():
        keys = [(p, s, st["decision"]) for p, s, st in samples]
        if len(set(keys)) != len(first):
            raise ValueError("Budget requires distinct pilot, scene and decision labels.")
        rescue = [(p,s,st["decision"] - dose[p,s]["decision"]) for p,s,st in samples if (p,s) in clips]
        counts[arm] = {"unique_labels": len(keys), "protected_anchors": len(first) - len(clips),
                       "distinct_anchors": len({(p,s) for p,s,_ in keys}), "rescue_labels": len(rescue),
                       "rescue_clips": len({(p,s) for p,s,_ in rescue}), "rescue_scenes": len({s for _,s,_ in rescue}),
                       "rescue_offsets": dict(sorted(Counter(o for _,_,o in rescue).items()))}
    return arms, counts


def holdout(protocol):
    archive = Path(protocol["archive"])
    prior, _, _, _, parents, ordinary = design(read_json(ROOT / "configs/paired.json"), archive)
    reserved = {**prior["catalog"], "paired": [asdict(p) for group in parents.values() for p in group],
                "natural": [asdict(p) for p in ordinary]}
    reserved["label_controls"] = [asdict(s) for s in make_stress_holdout(reserved, 202612142, 96)]
    reserved["dose"] = protocol["stress"]
    for path in sorted(archive.glob("stage2-*/protocol.json")):
        document = read_json(path)
        saved = document.get("config", document)
        for field in ("catalog", "catalogs", "evaluation_catalogs"):
            for name, scenes in saved.get(field, {}).items():
                reserved[f"{path.parent.name}/{field}/{name}"] = scenes
        for field in ("training_catalog", "evaluation_catalog"):
            if field in saved:
                reserved[f"{path.parent.name}/{field}"] = saved[field]
    return [asdict(s) for s in make_stress_holdout(reserved, STRESS_SEED, 96)]


def freeze(dose_dir, duration_dir, output):
    if any(read_json(p / "status.json")["state"] != "completed" for p in (dose_dir, duration_dir)):
        raise ValueError("Both input probes must be complete.")
    report = read_json(duration_dir / "report.json")
    if not report["decision"]["proceed"]:
        raise ValueError("The frozen duration criterion did not pass.")
    source = read_json(checked_file(duration_dir / "manifest.json", report["manifest_sha256"]))["config"]
    previous = read_json(checked_file(dose_dir / "protocol.json", source["source_protocol_sha256"]))["config"]
    dose = read_json(checked_file(dose_dir / "anchors.json", source["anchors_sha256"]))
    duration = read_json(checked_file(duration_dir / "episodes.json", report["episodes_sha256"]))
    samples, counts = make_targets(previous, duration, dose)
    config = {k: previous[k] for k in ("catalog", "training", "steps_per_scene", "prior", "archive_cost")}
    config.update(stress=holdout(previous), stress_seed=STRESS_SEED, draw_seed=DRAW_SEED, arms=ARMS,
                  primary="clip minus first success on unassisted final checkpoints",
                  allocation="keep protected pilot actions; random consecutive prefix per group of up to four rescued anchors within pilot and one-step rescue status",
                  source_protocol_sha256=source["source_protocol_sha256"], source_anchors_sha256=source["anchors_sha256"],
                  duration_report_sha256=file_hash(duration_dir / "report.json"), coverage=counts)
    meta = manifest(config, list(SEEDS), config["training"]["sac"]["device"], False)
    write_json(output / "protocol.json", meta)
    probe = {"protocol_sha256": file_hash(output / "protocol.json"), "eligible_rows": len(samples["first"]),
             "coverage": counts, "targets_sha256": {}, "rows_sha256": {}, "new_teacher_queries": 0,
             "new_online_training_decisions": 0}
    for arm, rows in samples.items():
        folder = new_output(output / "targets" / arm)
        run_with_status(folder, lambda: write_correction_targets(folder, rows, OBSERVATION_FIELDS))
        probe["targets_sha256"][arm] = file_hash(folder / "targets.npz")
        probe["rows_sha256"][arm] = file_hash(folder / "rows.json")
    write_json(output / "probe_summary.json", probe)
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dose", type=Path, required=True)
    parser.add_argument("--duration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = new_output(args.output)
    run_with_status(root, lambda: freeze(args.dose, args.duration, root))

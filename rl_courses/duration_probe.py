"""Compare one decision of longitudinal correction with frozen four-decision branches."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from .correction_replay import _branch
from .dose_probe import SEEDS, verified_anchors
from .environment import EnvConfig, MergeEnv
from .paired_study import checked_file
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .warm_start import file_hash


DOSES = ("half", "full")
GATE = {"primary": "full", "retention_stop": "either one-step dose rescues at least half of the four-step rescues",
        "minimum_extra_scenes": 3, "minimum_extra_pilots": 3,
        "harm_limit": "at most one new loss of an original success per two four-step-only rescues at full dose",
        "net": "four-step full must improve overall success over one-step full"}


def coverage(rows):
    return {"n": len(rows), "scenes": sorted({r["scene_id"] for r in rows}),
            "pilots": sorted({r["pilot"] for r in rows}),
            "per_pilot": dict(sorted(Counter(r["pilot"] for r in rows).items()))}


def successful(row, window, dose):
    return any(row[window][key] == "success" for key in (DOSES if dose == "either" else (dose,)))


def compare(rows, dose):
    result = {}
    for name, initial_success in (("original_failure", False), ("original_success", True)):
        cells = {"neither": [], "one_only": [], "four_only": [], "both": []}
        for row in rows:
            if (row["zero"] == "success") == initial_success:
                one = successful(row, "one", dose)
                four = successful(row, "four", dose)
                key = ("neither", "one_only", "four_only", "both")[int(one) + 2 * int(four)]
                cells[key].append(row)
        result[name] = {k: coverage(v) for k, v in cells.items()}
    result["success_totals"] = {w: sum(successful(r, w, dose) for r in rows) for w in ("one", "four")}
    return result


def decision(comparisons):
    failures = comparisons["either"]["original_failure"]
    retained = failures["both"]["n"]
    reference = retained + failures["four_only"]["n"]
    full = comparisons["full"]
    extra = full["original_failure"]["four_only"]
    harmed = full["original_success"]["one_only"]["n"]
    checks = {"one_step_retains_less_than_half": bool(reference and retained * 2 < reference),
              "replicated_across_scenes": len(extra["scenes"]) >= GATE["minimum_extra_scenes"],
              "replicated_across_pilots": len(extra["pilots"]) >= GATE["minimum_extra_pilots"],
              "limited_added_harm": 2 * harmed <= extra["n"],
              "positive_net_success": full["success_totals"]["four"] > full["success_totals"]["one"]}
    return {"checks": checks, "proceed": all(checks.values()), "one_step_retained": retained,
            "four_step_rescues": reference}


def paired_difference(rows, dose):
    seeds = sorted({r["pilot"] for r in rows})
    scenes = sorted({r["scene_id"] for r in rows})
    values = {(r["pilot"], r["scene_id"]): int(successful(r, "four", dose)) - int(successful(r, "one", dose))
              for r in rows}
    if len(values) != len(rows) or len(rows) != len(seeds) * len(scenes):
        raise ValueError("Expected one anchor for each parent scene and pilot.")
    d = np.array([[values[s, c] for c in scenes] for s in seeds])
    rng = np.random.default_rng(104731)
    a = rng.integers(len(seeds), size=(10000, len(seeds), 1))
    b = rng.integers(len(scenes), size=(10000, 1, len(scenes)))
    return {"four_minus_one_pp": float(100*d.mean()), "per_pilot_net": d.sum(axis=1).tolist(),
            "paired_exploratory_95_pp": (100*np.quantile(d[a,b].mean(axis=(1,2)), [.025,.975])).tolist()}


def run(suite, output):
    if read_json(suite / "status.json")["state"] != "completed":
        raise ValueError("Incomplete dose probe.")
    summary = read_json(suite / "probe_summary.json")
    protocol = read_json(checked_file(suite / "protocol.json", summary["protocol_sha256"]))["config"]
    archive = read_json(checked_file(suite / "anchors.json", summary["anchors_sha256"]))
    expected = {(r["pilot"], r["scene_id"]): r for r in archive}
    scenes = {s["scene_id"]: Scene(**s) for s in protocol["catalog"]["train"] if s["difficulty"] == "hard"}
    if len(archive) != len(expected) or set(expected) != {(s, c) for s in SEEDS for c in scenes}:
        raise ValueError("Frozen dose study must contain every pilot and training scene exactly once.")
    teacher_info = protocol["prior"]["teacher"]
    cfg = protocol["training"]["environment"]
    meta = manifest({"suite": str(suite.resolve()), "source_protocol_sha256": summary["protocol_sha256"],
                     "anchors_sha256": summary["anchors_sha256"], "environment": cfg, "primary_gate": GATE,
                     "new_windows": [1], "archived_windows": [0, 4], "doses": DOSES, "bootstrap_seed": 104731,
                     "bootstrap_replicates": 10000, "teacher_sha256": teacher_info["checkpoint_sha256"]},
                    list(SEEDS), "cpu", False)
    write_json(output / "manifest.json", meta)
    teacher_model = SAC.load(checked_file(Path(teacher_info["checkpoint"]), teacher_info["checkpoint_sha256"]),
                             device="cpu")
    def teacher(obs):
        return teacher_model.predict(obs, deterministic=True)[0]
    results, cost = [], Counter()
    with MergeEnv(output, EnvConfig(**cfg)) as env:
        for source in protocol["replays"]:
            for seed, scene, pilot, obs, actions, base, anchor, record in verified_anchors(source, teacher, env, scenes, 4):
                prior = expected[(seed, scene.scene_id)]
                full = record["branches"]["acceleration"]
                if (prior["observation"] != record["anchor_observation"] or prior["decision"] != anchor.decision
                        or prior["scene_seed"] != scene.seed or prior["outcomes"]["full"] != full["terminal_outcome"]
                        or prior["outcomes"]["zero"] != record["branches"]["student"]["terminal_outcome"]
                        or prior["teacher_action"] != full["intervention"][0]["teacher_action"]
                        or prior["pilot_action"] != actions[anchor.decision].tolist()):
                    raise ValueError("Four-step results and reconstructed pilot anchor differ.")
                one = {}
                cost.update(baseline_decisions=len(actions), teacher_queries=1)
                for dose in DOSES:
                    def half(observation):
                        return .5 * pilot(observation) + .5 * teacher(observation)
                    branch = _branch(env, scene, pilot, half if dose == "half" else teacher,
                                     obs, actions, base, anchor, (True, False), 1)
                    p, t = np.asarray(prior["pilot_action"], np.float32), np.asarray(prior["teacher_action"], np.float32)
                    target = (.5*p + .5*t)[0] if dose == "half" else t[0]
                    if (branch["teacher_decisions"] != 1
                            or branch["intervention"][0]["applied_action"] != [target, p[1]]):
                        raise ValueError("One-step branch changed the intended first action or its duration.")
                    one[dose] = branch["terminal_outcome"]
                    cost.update(branch_decisions=branch["decisions"], teacher_queries=1)
                results.append({"scene_id": scene.scene_id, "scene_seed": scene.seed, "pilot": seed,
                                "anchor_decision": anchor.decision, "zero": prior["outcomes"]["zero"],
                                "one": one, "four": {d: prior["outcomes"][d] for d in DOSES}})
            print(f"Completed {len(results)} paired anchors", flush=True)
    if {(r["pilot"], r["scene_id"]) for r in results} != set(expected):
        raise ValueError("Missing replay results.")
    results.sort(key=lambda r: (r["pilot"], r["scene_id"]))
    comparisons = {d: compare(results, d) for d in (*DOSES, "either")}
    write_json(output / "episodes.json", results)
    write_json(output / "report.json", {"anchors": len(results), "comparisons": comparisons,
               "paired": {d: paired_difference(results, d) for d in DOSES}, "decision": decision(comparisons),
               "cost": dict(cost), "manifest_sha256": file_hash(output / "manifest.json"),
               "episodes_sha256": file_hash(output / "episodes.json")})
    print(decision(comparisons), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = new_output(args.output)
    run_with_status(directory, lambda: run(args.suite, directory))

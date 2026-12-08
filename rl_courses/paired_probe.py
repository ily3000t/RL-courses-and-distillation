"""Measure action-outcome reversals in matched edits of one vehicle's departure."""
from collections import Counter
from dataclasses import asdict

import numpy as np

from .correction_replay import _branch, _student_episode, _terminal_outcome
from .environment import EGO, MERGE_END_X, OBSERVATION_FIELDS
from .phase_sampling import PRIORITY_PHASES
from .scenarios import ShiftedScene, traffic_departures


def select_vehicle(scene, anchor, env_config, shift):
    traffic = anchor.state["vehicles"]
    ego_x = traffic[EGO]["position"][0]
    horizon = env_config.sim_step * env_config.steps_per_action * env_config.max_decisions
    shiftable = {name for depart, name, *_ in traffic_departures(scene, env_config.warmup_seconds, horizon)
                 if depart >= shift}
    candidates = [(abs(row["position"][0] - ego_x), name) for name, row in traffic.items()
                  if name in shiftable and row["position"][0] < MERGE_END_X]
    return min(candidates)[1] if candidates else None


def reversal(sides):
    """A success-only flip between the *same* hold and brake interventions."""
    if len(sides) != 2 or any("branches" not in side for side in sides):
        return False
    signs = []
    for side in sides:
        branches = side["branches"]
        signs.append(int(branches["hold"]["outcome"] == "success")
                     - int(branches["brake"]["outcome"] == "success"))
    return signs[0] * signs[1] == -1


def probe_parent(env, scene, student, teacher, settings):
    phase = PRIORITY_PHASES[0]
    _, _, anchors, base = _student_episode(env, scene, student)
    cost = Counter(simulator_decisions=base["decisions"], teacher_decisions=0)
    result = {"parent": asdict(scene), "base_outcome": _terminal_outcome(base), "sides": [],
              "reversal": False, "cost": cost}
    shift = settings["shift_seconds"]
    vehicle = select_vehicle(scene, anchors[phase], env.config, shift) if phase in anchors else None
    if vehicle is None:
        result["exclusion"] = "no_anchor_or_shiftable_neighbor"
        return result
    policies = {"teacher": teacher, "hold": lambda obs: np.array([0.0, 0.0], dtype=np.float32),
                "brake": lambda obs: np.array([settings["brake"], 0.0], dtype=np.float32)}
    for side_name, offset in (("early", -shift), ("late", shift)):
        variant = ShiftedScene(f"{scene.scene_id}-{side_name}", scene.difficulty, scene.seed,
                               scene.demand_vph, vehicle, offset)
        obs, actions, anchors, baseline = _student_episode(env, variant, student)
        cost["simulator_decisions"] += baseline["decisions"]
        side = {"scene": asdict(variant), "baseline": _terminal_outcome(baseline)}
        result["sides"].append(side)
        if phase not in anchors:
            continue
        anchor = anchors[phase]
        side.update(observation=obs[anchor.decision].tolist(), decision=anchor.decision,
                    branches={"student": {"outcome": _terminal_outcome(baseline),
                                           "action": float(actions[anchor.decision][0])}})
        for name, policy in policies.items():
            trial = _branch(env, variant, student, policy, obs, actions, baseline,
                            anchor, (True, False), settings["horizon"])
            cost["simulator_decisions"] += trial["decisions"]
            if name == "teacher":
                cost["teacher_decisions"] += trial["teacher_decisions"]
            side["branches"][name] = {"outcome": trial["terminal_outcome"],
                                     "action": trial["intervention"][0]["applied_action"][0]}
    result["reversal"] = reversal(result["sides"])
    return result


def observability(rows):
    """Leave one entire parent out. Only use deployment observations to identify hold/brake."""
    pairs = [row for row in rows if row["reversal"]]
    if len(pairs) < 2:
        return {"parents": len(pairs), "leave_one_parent_out_both_correct": None}
    obs = np.asarray([[side["observation"] for side in row["sides"]] for row in pairs])
    labels = np.asarray([[side["branches"]["hold"]["outcome"] == "success" for side in row["sides"]]
                         for row in pairs])
    predicted, gap_predictions = [], []
    gap_columns = [OBSERVATION_FIELDS.index(k) for k in
                   ("front_gap", "front_relative_speed", "rear_gap", "rear_relative_speed")]
    for index, pair in enumerate(obs):
        keep = np.arange(len(obs)) != index
        train_x = obs[keep].reshape(-1, obs.shape[-1])
        train_y = labels[keep].ravel()
        scale = np.maximum(train_x.std(axis=0), 0.01)
        distances = np.square((pair[:, None] - train_x) / scale).sum(axis=-1)
        predicted.append(train_y[distances.argmin(axis=1)])
        # Low-complexity baseline: choose one gap or relative-speed threshold on other parents.
        best, rule_prediction = -1, None
        for col in gap_columns:
            for threshold in np.unique(train_x[:, col]):
                for sign in (False, True):
                    score = np.sum(((train_x[:, col] > threshold) ^ sign) == train_y)
                    if score > best:
                        best = score
                        rule_prediction = (pair[:, col] > threshold) ^ sign
        gap_predictions.append(rule_prediction)
    correct = np.asarray(predicted) == labels
    return {"parents": len(pairs), "leave_one_parent_out_both_correct": float(correct.all(axis=1).mean()),
            "leave_one_parent_out_side_accuracy": float(correct.mean()),
            "single_gap_threshold_both_correct": float((np.asarray(gap_predictions) == labels).all(axis=1).mean())}

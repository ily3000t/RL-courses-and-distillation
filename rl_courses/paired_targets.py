"""Side-specific and between-side acceleration supervision at matched anchor observations."""
from collections import defaultdict

import numpy as np
import torch


def winner_targets(rows):
    observations, accelerations, flips = [], [], []
    for row in rows:
        sides = row["sides"]
        if len(sides) != 2 or any("branches" not in side for side in sides):
            continue
        targets = []
        for side in sides:
            branches = side["branches"]
            # Preserve a successful pilot. Otherwise prefer a successful teacher before a rule.
            candidates = [branches[name] for name in ("student", "teacher", "hold", "brake")
                          if branches[name]["outcome"] == "success"]
            if candidates:
                targets.append(candidates[0]["action"])
        if len(targets) == 2:
            observations.append([s["observation"] for s in sides])
            accelerations.append(targets)
            flips.append(row["reversal"])
    if not observations:
        raise ValueError("No training parent has a successful candidate on both sides.")
    return (np.asarray(observations, dtype=np.float32), np.asarray(accelerations, dtype=np.float32),
            np.asarray(flips, dtype=bool))


def paired_loss(prediction, target, flips, relational):
    errors = prediction - target
    pointwise = errors.square().mean(dim=1)
    if relational:
        # Same trace of quadratic loss as pointwise MSE, with more weight on the cross-side difference.
        contrast = (errors[:, 0] - errors[:, 1]).square() / 2
        pointwise = torch.where(flips, (pointwise + contrast) / 2, pointwise)
    return pointwise.mean()


def control_clips(clips, mode, seed):
    """Shuffle intact clips by pilot and length or fit one student-to-teacher offset on training rows."""
    from dataclasses import replace
    if mode == "true":
        return clips
    groups = defaultdict(list)
    delta = []
    for i, clip in enumerate(clips):
        groups[clip.pilot_seed, len(clip.steps)].append(i)
        delta.extend(s["teacher_action"][0] - s["student_action"][0] for s in clip.steps)
    offset = float(np.median(delta))
    rng = np.random.default_rng(seed)
    result = list(clips)
    for indices in groups.values():
        order = rng.permutation(indices)
        if mode == "shuffle" and len(order) < 2:
            raise ValueError("Each pilot and length stratum needs two distinct clips for shuffling.")
        for i, donor in zip(order, np.roll(order, 1), strict=True):
            revised = []
            for step, other in zip(clips[i].steps, clips[donor].steps, strict=True):
                if mode == "shuffle":
                    if clips[i].scene_id == clips[donor].scene_id:
                        raise ValueError("Shuffled donor cannot share the recipient scene.")
                    value = other["teacher_action"][0]
                elif mode == "offset":
                    value = float(np.clip(step["student_action"][0] + offset, -1, 1))
                else:
                    raise ValueError("Unknown correction control.")
                revised.append({**step, "teacher_action": [value, step["teacher_action"][1]]})
            result[i] = replace(clips[i], steps=revised)
    return result

"""Train fixed-size SAC students with hard actions or Gaussian policy targets."""

from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import SAC
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as F

from .correction_targets import load_correction_targets
from .environment import EnvConfig, MergeEnv
from .records import write_json
from .training import CheckpointEvaluation


STUDENT_METHODS = ("scratch", "bc", "soft")
CORRECTION_SUPERVISION = ("both", "acceleration", "acceleration-equal")


def student_config(config, settings, method, device):
    if set(settings) != {"net_arch", "updates", "batch_size", "validate_every"}:
        raise ValueError("Student config requires net_arch, updates, batch_size and validate_every.")
    architecture = settings["net_arch"]
    if (not isinstance(architecture, list) or not architecture
            or any(type(width) is not int or width < 1 for width in architecture)):
        raise ValueError("Use a nonempty list of positive integer student layer widths.")
    if any(type(settings[key]) is not int or settings[key] < 1
           for key in ("updates", "batch_size", "validate_every")):
        raise ValueError("Student optimization settings must be positive integers.")
    return {**config, "method": method, "distillation": settings,
            "sac": {**config["sac"], "device": device or config["sac"]["device"],
                    "policy_kwargs": {**config["sac"]["policy_kwargs"], "net_arch": architecture}}}


def load_teacher_targets(dataset, observation_shape, action_shape, expected_rows, steps_per_scene):
    with np.load(dataset, allow_pickle=False) as data:
        indices = data["scene_indices"]
        scene_count = expected_rows // steps_per_scene
        if not np.array_equal(indices, np.repeat(np.arange(scene_count), steps_per_scene)):
            raise ValueError("Teacher data do not match the fixed per-scene collection quota.")
        columns = []
        for key, shape in (("observations", observation_shape), ("actions", action_shape),
                           ("means", action_shape), ("log_stds", action_shape)):
            values = data[key]
            if values.shape != (expected_rows, *shape) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"Invalid teacher array: {key}.")
            columns.append(values)
        return columns


def gaussian_policy_loss(teacher_mean, teacher_log_std, student_mean, student_log_std):
    teacher = Normal(teacher_mean, teacher_log_std.exp())
    student = Normal(student_mean, student_log_std.exp())
    return kl_divergence(teacher, student).sum(dim=-1).mean()


def correction_bc_loss(actions, targets, ordinary_rows, supervision, *, correction_mass=None):
    error = (actions - targets).square()
    if supervision == "both" and correction_mass is None:
        return error.mean()
    ordinary_error = error[:ordinary_rows].mean(dim=-1)
    correction_error = (error[ordinary_rows:].mean(dim=-1) if supervision == "both"
                        else error[ordinary_rows:, 0])
    if supervision == "acceleration-equal":
        correction_error = correction_error / error.shape[-1]
    if correction_mass is not None:
        return (ordinary_error.sum() + correction_mass * correction_error.mean()) / (ordinary_rows + correction_mass)
    return torch.cat((ordinary_error, correction_error)).mean()


def train_offline(config, catalog, seed, output, dataset, steps_per_scene, correction_directory=None, *,
                  validate=True, correction_sampling_weights=None, correction_draws_per_batch=None,
                  pair_targets=None):
    start = perf_counter()
    settings = config["distillation"]
    env = MergeEnv(output, EnvConfig(**config["environment"]))
    try:
        model = SAC("MlpPolicy", env, seed=seed, **config["sac"])
        if model.actor.use_sde:
            raise ValueError("Distillation requires a diagonal Gaussian SAC actor without gSDE.")
        targets = load_teacher_targets(dataset, env.observation_space.shape, env.action_space.shape,
                                       len(catalog["train"]) * steps_per_scene, steps_per_scene)
        observations, actions, means, log_stds = [torch.as_tensor(array, device=model.device) for array in targets]
        correction = config.get("correction")
        correction_batch = correction["batch_size"] if correction else 0
        ordinary_batch = settings["batch_size"] - correction_batch
        more_draws = correction_draws_per_batch is not None
        if more_draws and (not correction or type(correction_draws_per_batch) is not int
                           or correction_draws_per_batch <= correction_batch):
            raise ValueError("Extra correction draws require supervised correction and a larger draw count.")
        paired = pair_targets is not None
        if paired:
            from .paired_targets import paired_loss
            if not correction_batch or correction_batch % 2 or more_draws or correction_sampling_weights is not None:
                raise ValueError("Use an even correction minibatch and equal paired sampling.")
            pair_obs, pair_acc, flips = [torch.as_tensor(col, device=model.device) for col in pair_targets]
            if config["method"] == "pair-contrast" and not flips.any():
                raise ValueError("Between-side distillation needs observed action reversals.")
        if correction and not paired:
            verified = load_correction_targets(correction_directory, env.observation_space.shape, env.action_space.shape)
            corrected_obs, corrected_actions = [torch.as_tensor(array, device=model.device) for array in verified]
        weight_boundaries = None
        if correction_sampling_weights is not None:
            if (not correction or len(correction_sampling_weights) != len(corrected_obs)
                    or any(type(weight) is not int or weight <= 0 for weight in correction_sampling_weights)
                    or sum(correction_sampling_weights) >= 2**31):
                raise ValueError("Use one positive integer sampling weight per correction row and a 31-bit total.")
            weight_boundaries = torch.tensor(correction_sampling_weights, device=model.device).cumsum(0)
            sampling_limit = sum(correction_sampling_weights)
        audit_draws = weight_boundaries is not None or more_draws
        if audit_draws:
            sampled_indices = []
        generator = torch.Generator(device=model.device).manual_seed(seed)
        # Preserve the archived ordinary batch and first correction draws. The extra draws have their own stream.
        if more_draws:
            extra_generator = torch.Generator(device=model.device).manual_seed(seed + 2**31)
        optimizer = model.actor.optimizer
        validation = CheckpointEvaluation(env, catalog["validation"], settings["validate_every"], output) if validate else None
        updates = settings["updates"]
        for update in range(1, updates + 1):
            model.actor.train()
            indices = torch.randint(len(observations), (ordinary_batch,),
                                    device=model.device, generator=generator)
            obs_batch = observations[indices]
            if paired:
                selected = torch.randint(len(pair_obs), (correction_batch // 2,),
                                         device=model.device, generator=generator)
                obs_batch = torch.cat((obs_batch, pair_obs[selected].flatten(0, 1)))
            elif correction:
                bound = len(corrected_obs) if weight_boundaries is None else sampling_limit
                selected = torch.randint(bound, (correction_batch,),
                                         device=model.device, generator=generator)
                if more_draws:
                    extra = torch.randint(bound, (correction_draws_per_batch - correction_batch,),
                                          device=model.device, generator=extra_generator)
                    selected = torch.cat((selected, extra))
                if weight_boundaries is not None:
                    selected = torch.searchsorted(weight_boundaries, selected, right=True)
                if audit_draws:
                    sampled_indices.append(selected)
                obs_batch = torch.cat((obs_batch, corrected_obs[selected]))
            mean, log_std, _ = model.actor.get_action_dist_params(obs_batch)
            if paired:
                predicted = mean.tanh()
                ordinary = F.mse_loss(predicted[:ordinary_batch], actions[indices])
                auxiliary = paired_loss(predicted[ordinary_batch:, 0].reshape(-1, 2),
                                        pair_acc[selected], flips[selected], config["method"] == "pair-contrast")
                loss = (ordinary_batch * ordinary + correction_batch * auxiliary / 2) / settings["batch_size"]
            elif correction:
                labels = torch.cat((actions[indices], corrected_actions[selected]))
                loss = correction_bc_loss(mean.tanh(), labels, ordinary_batch, correction["supervision"],
                                          correction_mass=correction_batch if more_draws else None)
            elif config["method"] == "bc":
                loss = F.mse_loss(mean.tanh(), actions[indices])
            else:
                loss = gaussian_policy_loss(means[indices], log_stds[indices], mean, log_std)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite student loss at optimizer step {update}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            if validation is not None and (update % settings["validate_every"] == 0 or update == updates):
                print(f"update {update}: {config['method']} loss {float(loss.detach()):.6g}", flush=True)
                validation.checkpoint(model, update)
        model.save(output / "final")
        summary = {
            "steps": 0, "optimizer_updates": updates, "batch_size": settings["batch_size"],
            "dataset_rows": len(observations), "validation_decision_steps": validation.decision_steps if validation else 0,
            "wall_seconds": perf_counter() - start,
        }
        if paired:
            summary.update(training_pairs=len(pair_obs), reversal_pairs=int(flips.sum()),
                           correction_batch_size=correction_batch, correction_draws=updates * correction_batch)
        elif correction:
            draws = correction_draws_per_batch if more_draws else correction_batch
            summary.update(correction_dataset_rows=len(corrected_obs), correction_batch_size=correction_batch,
                           correction_draws=updates * draws, correction_supervision=correction["supervision"])
            if more_draws:
                summary["correction_draws_per_batch"] = draws
        if audit_draws:
            draws_by_row = torch.bincount(torch.cat(sampled_indices), minlength=len(corrected_obs)).tolist()
            summary["correction_unique_rows_sampled"] = sum(count > 0 for count in draws_by_row)
            write_json(output / "correction_sampling.json", {"draws_by_row": draws_by_row})
        write_json(output / "training_summary.json", summary)
    finally:
        env.close()

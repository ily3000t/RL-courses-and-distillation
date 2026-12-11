"""Budget-matched SAC and student-driven actor distillation in SUMO."""

from time import perf_counter

import numpy as np
from stable_baselines3 import SAC
import torch

from .distillation import gaussian_policy_loss
from .environment import EnvConfig, MergeEnv
from .records import append_json, write_json
from .sampling import BaselineSampler
from .scenarios import Scene
from .timing_hard_distillation import SMALL_PARAMETERS, TEACHER_PARAMETERS, actor_parameters, load_policy
from .training import TrainingEnv
from .warm_start import BudgetCheckpoints, initialize_actor

SCRATCH = "scratch"
WARM = "bc_sac"
DISTILL = "student_distill"
METHODS = (SCRATCH, WARM, DISTILL)


def charged_collection(cfg, arm):
    return 0 if arm == SCRATCH else cfg["demonstration_decisions"]


def train_student_distill(model, teacher, env, cfg, snapshots, targets, seed):
    settings = cfg["student_distill"]
    rng = torch.Generator().manual_seed(seed)
    updates = 0
    queries = 0
    observation, _ = env.reset(seed=seed)
    teacher.actor.eval()
    snapshots.init_callback(model)
    for target in targets:
        while env.decisions < target:
            count = min(settings["rollout_steps"], target - env.decisions)
            states = []
            for _ in range(count):
                states.append(observation.copy())
                action, _ = model.predict(observation, deterministic=False)
                observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    observation, _ = env.reset()

            observations = torch.from_numpy(np.stack(states))
            with torch.no_grad():
                mean, log_std, _ = teacher.actor.get_action_dist_params(observations)
            queries += len(observations)
            model.actor.train()
            for _ in range(settings["epochs"]):
                batches = torch.randperm(count, generator=rng).split(settings["batch_size"])
                for indices in batches:
                    student_mean, student_log_std, _ = model.actor.get_action_dist_params(observations[indices])
                    loss = gaussian_policy_loss(mean[indices], log_std[indices], student_mean, student_log_std)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite teacher-student KL.")
                    model.actor.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 10, error_if_nonfinite=True)
                    model.actor.optimizer.step()
                    updates += 1
            model.num_timesteps = env.decisions
            append_json(snapshots.output / "distillation_rounds.jsonl", {
                "online_decisions": env.decisions, "rollout_steps": count, "teacher_queries": queries,
                "actor_updates": updates, "last_minibatch_kl": float(loss.detach()),
            })
            write_json(snapshots.output / "progress.json", {"online_decisions": env.decisions})
        snapshots.save_due()
    if snapshots.steps or queries != env.decisions:
        raise RuntimeError("A fixed budget checkpoint or teacher label was skipped.")
    return updates, queries


def train_budgeted(cfg, arm, seed, output):
    start = perf_counter()
    seed_ref = cfg["references_by_seed"][str(seed)]
    online = cfg["online"]
    charge = charged_collection(cfg, arm)
    targets = [total - charge for total in cfg["total_budgets"]]
    sampler = BaselineSampler("uniform", [Scene(**row) for row in cfg["catalog"]["train"]],
                              seed, **online["budget"])
    torch.set_num_threads(1)
    teacher = load_policy(seed_ref["teacher"], TEACHER_PARAMETERS, "cpu") if arm == DISTILL else None
    with MergeEnv(output, EnvConfig(**online["environment"])) as sim:
        env = TrainingEnv(sim, sampler.pick, online["budget"]["block_steps"], output)
        model = SAC("MlpPolicy", env, seed=seed, **online["sac"])
        if arm != SCRATCH:
            initialize_actor(model, seed_ref["bc"])
        snapshots = BudgetCheckpoints(output, targets, env)
        if arm == DISTILL:
            actor_updates, queries = train_student_distill(model, teacher, env, cfg, snapshots, targets, seed)
        else:
            model.learn(total_timesteps=targets[-1], callback=snapshots)
            actor_updates, queries = 0, 0
        if model.num_timesteps != targets[-1] or env.decisions != targets[-1] or actor_parameters(model) != SMALL_PARAMETERS:
            raise ValueError("The learner exceeded its allocation or differs from the frozen actor size.")
        write_json(output / "training.json", {
            "online_decisions": env.decisions, "simulator_budget": env.decisions + charge,
            "charged_initial_demonstrations": charge, "fresh_initial_demonstrations": 0,
            "archived_bc_updates": 0 if arm == SCRATCH else cfg["bc_updates"],
            "sac_updates": model._n_updates, "distillation_actor_updates": actor_updates,
            "adaptation_teacher_queries": queries, "steps_by_difficulty": env.steps_by_difficulty,
            "actor_parameters": SMALL_PARAMETERS, "wall_seconds": perf_counter() - start,
        })

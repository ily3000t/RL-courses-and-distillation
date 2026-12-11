"""Train the two timing-family arms using the original stage-one SAC protocol."""

from collections import Counter
import json

from stable_baselines3 import SAC
import torch

from .environment import EnvConfig, MergeEnv
from .merge_curriculum import MergeCurriculumSampler
from .records import append_json, new_output, write_json
from .scenarios import Scene
from .timing_family import RouteEdits, variants
from .timing_sampler import TimingSampler
from .timing_train import FAMILY_ORIGINAL
from .training import BlockCallback, CheckpointEvaluation, TrainingEnv
from .warm_start import file_hash

COST_CHECKPOINT = "equal-cost.zip"


class Stage1Checkpoints(BlockCallback):
    def __init__(self, evaluation, folder, equal_cost_steps):
        super().__init__(evaluation)
        self.folder = folder
        self.equal_cost_steps = equal_cost_steps

    def _on_rollout_start(self):
        super()._on_rollout_start()
        if self.model.num_timesteps == self.equal_cost_steps:
            self.model.save(self.folder / COST_CHECKPOINT)


def train_family(cfg, bank, method, seed, output):
    folder = new_output(output)
    torch.set_num_threads(1)
    args = cfg["stage1"]
    env_config = EnvConfig(**args["environment"])
    block_steps = args["budget"]["block_steps"]
    base = [Scene(**row) for row in cfg["catalog"]["train"]]
    validation = [Scene(**row) for row in cfg["catalog"]["validation"]]
    families = bank["families"]
    normal = MergeCurriculumSampler(base, seed, **args["merge_curriculum"])
    timing = TimingSampler(families, seed, adaptive=False)
    variant_ids = {s.scene_id for family in families for s in variants(family).values()}

    def pick(step):
        if step // cfg["sampling_steps"] % 2:
            return timing.pick()
        return normal.pick(step)

    def observe(scene, info, step):
        if scene.scene_id in variant_ids:
            timing.observe(scene, info["outcome"])
            append_json(folder / "timing_selection.jsonl", {
                "step": step, **timing.selection, "outcome": info["outcome"],
            })
        else:
            normal.observe(scene, info)

    route = RouteEdits(() if method == FAMILY_ORIGINAL else families)
    with MergeEnv(folder, env_config, route_writer=route) as sim, MergeEnv(folder, env_config) as dev:
        env = TrainingEnv(sim, pick, block_steps, folder)
        env.observe_episode = observe
        model = SAC("MlpPolicy", env, seed=seed, **args["sac"])
        evaluation = CheckpointEvaluation(dev, validation, block_steps, folder)
        callback = Stage1Checkpoints(evaluation, folder, cfg["equal_cost_steps"])
        model.learn(total_timesteps=cfg["student_steps"], callback=callback)
        evaluation.checkpoint(model, model.num_timesteps)
        model.save(folder / "final.zip")
        if model.num_timesteps != cfg["student_steps"] or env.decisions != cfg["student_steps"]:
            raise ValueError("Training deviated from the stage-one decision count.")

    exposure = Counter()
    rows = map(json.loads, (folder / "training_episodes.jsonl").read_text(encoding="utf-8").splitlines())
    last_step = 0
    for row in rows:
        end_step = row["global_step"]
        start_step = end_step - row["episode_steps"]
        family = row["scene_id"] in variant_ids
        if start_step != last_step or family != bool(start_step // cfg["sampling_steps"] % 2):
            raise ValueError("Logged scene does not match the scheduled pool.")
        if row["outcome"] == "schedule_cut" and end_step % block_steps:
            raise ValueError("A training episode was cut outside the legacy block boundaries.")
        exposure["family_steps" if family else "normal_steps"] += row["episode_steps"]
        exposure["schedule_cuts"] += int(row["outcome"] == "schedule_cut")
        last_step = end_step
    if last_step != cfg["student_steps"]:
        raise ValueError("Training episode ledger does not cover the full budget.")
    write_json(folder / "training.json", {
        "student_steps": model.num_timesteps,
        "optimizer_updates": model._n_updates,
        "allocated_calibration_decisions": bank["cost"]["decisions"],
        "validation_decisions": evaluation.decision_steps,
        "exposure": dict(exposure),
        "steps_by_difficulty": env.steps_by_difficulty,
        "checkpoints": {
            kind: {"sha256": file_hash(folder / kind), "steps": steps}
            for kind, steps in (
                ("final.zip", cfg["student_steps"]),
                ("best.zip", evaluation_step(folder)),
                (COST_CHECKPOINT, cfg["equal_cost_steps"]),
            )
        },
    })


def evaluation_step(folder):
    return json.loads((folder / "best.json").read_text(encoding="utf-8"))["step"]
